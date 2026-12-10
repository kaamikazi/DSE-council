"""Aggregate the Pillar 2 seed-variance arm into mean +/- sd, under pre-registered rules.

Reads the per-seed `metrics_qwen3_4b_distilled_seed<n>.json` files produced by running
`eval_harness` against each seed's Q4_K_M GGUF through Ollama, and emits a summary JSON
plus a markdown table for `docs/research/DSE_PILLAR2_FINAL_RESULTS.md` Section 5.

Read-only with respect to every frozen artifact. It never writes a `metrics_*.json`,
`preds_*.jsonl`, ledger, split or filter-report file, and it refuses to run if asked to
write to a frozen filename.

The interpretation rules this implements are pre-registered in Section 5 of
`docs/research/DSE_PILLAR2_FINAL_RESULTS.md`, fixed before any seed was scored:

  R1  Report the mean across seeds. Never the best seed.
  R2  The headline point estimate stays seed 42 (the deployed artifact); the seed spread
      is a precision envelope on it, because the mean of k seeds is not a shippable model.
  R3  Seed sd and the Wilson 95% CI are different noise sources. Report both, never summed.
  R4  A small sd on an at-floor metric is degeneracy, not precision.
  R5  Overall Primary clears its majority+CI threshold by only 1.02 pp. If
      (seed mean - seed sd) falls below that threshold, the clearance claim is withdrawn.
  R6  Fewer than 3 completed seeds: report the values, report no sd.
  R7  Seed 42 is the reproduction check against the frozen run; a mismatch indicates
      library drift (versions are recorded per seed in the notebook manifests) and is
      reported before any other seed is interpreted.
  R8  Configuration parity: a seed is admitted only if its manifest confirms the frozen
      training procedure -- empty effective_config.config_drift, packing False or
      "unsupported", and a (train rows, optimizer steps) pair that is arithmetically
      consistent with the frozen batch size. Failing seeds are excluded with reasons,
      never silently dropped and never averaged in. Admitted seeds must additionally all
      share ONE such pair, or the spread is reported as procedurally mixed.
  R9  Hardware parity: if admitted seeds span more than one (gpu, dtype) pair, the sd is
      reported as hardware-confounded.
  R10 Scoring parity: a seed is admitted only if its metrics file records a scoring_config
      equal to the pre-registered one. Seeds that fail are excluded with reasons. Admitted
      seeds must additionally all share one scoring configuration. The frozen
      metrics_qwen3_4b_distilled.json records no scoring_config, so the pre-registered value
      rests on the measured reproduction of the frozen headline figures under eval_harness's
      defaults, not on a recorded field. A seed with no scoring_config is excluded, never
      admitted with a warning.
  R11 Artifact distinctness: seeds whose metrics record the same served GGUF blob SHA-256
      were scored from one artifact, not two training runs, and are all excluded with
      reasons. Seeds that record no blob SHA-256 are admitted but listed as unverified.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

from .corpus_builder import REPO_ROOT

FROZEN_REPORT_DIR = REPO_ROOT / "reports" / "llm_distillation"
# Seed outputs are quarantined in a subdirectory. They must NOT sit beside the frozen
# metrics_*.json: eval_harness.append_additive_diagnostics_to_metrics globs `metrics_*.json`
# and feeds every match into compute_majority_baselines, then writes the result back. A seed
# file left in the frozen directory would therefore rewrite `best_model_run` / `best_model_pct`
# inside the frozen metrics on the next `--render-only` (and in fact at the end of
# `evaluate_ollama_model`), and add seed rows to benchmark_summary.md.
SEED_DIR = FROZEN_REPORT_DIR / "seed_variance"
DRIVE_SEED_VARIANCE_PATH = "DSE_AutoTrader_Distillation/seed_variance"

# Names that must never be overwritten by this module.
FROZEN_BASENAMES = frozenset(
    {
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
        "preds_qwen3_4b_distilled.jsonl",
        "preds_qwen3_4b_zeroshot.jsonl",
        "preds_qwen3_4b_constrained_1shot.jsonl",
        "distillation_filter_report.json",
        "benchmark_summary.md",
        "human_adjudication_worksheet.jsonl",
        "task_b_attention_divergence_breakdown.json",
    }
)

REFERENCE_SEED = 42
MIN_SEEDS_FOR_SD = 3

# R8/R9 provenance enforcement. Provenance must travel with the numbers: with this True,
# aggregate() refuses to score any seed that lacks a notebook manifest.json. Set False (or
# pass require_manifests=False) only for a deliberate exception.
REQUIRE_MANIFESTS = True

# Accepted (train rows used by the trainer -> total optimizer steps) pairs.
#
# 223 is the frozen train split. 10 of those rows exceed max_seq_length=3072, so truncation
# strips the assistant turn and every label becomes -100; they are the 10 longest rows, all
# task_b_watchtower_triage dense-JSON records. Recent Unsloth filters them out before
# training (213 rows), older versions keep them as all--100 rows (223). Those rows carry no
# gradient either way, so both are the frozen procedure; only the step count differs, and it
# is the arithmetic consequence of the row count at the frozen 2 x 4 effective batch:
#   ceil(213 / 8) * 3 = 81      ceil(223 / 8) * 3 = 84
# A pair outside this map means packing, a changed tokenizer, or a changed sequence length.
ACCEPTED_ROWS_TO_STEPS = {223: 84, 213: 81}

# R10 pre-registered scoring configuration: eval_harness's defaults, i.e. Ollama `think: false`
# sent, plain `format: "json"` (no schema grammar), no few-shot exemplar, the whole test split,
# and the generation options the frozen benchmark was scored under. This is written out as a
# literal on purpose rather than imported from eval_harness: if the harness defaults ever move,
# a seed scored under the new defaults must fail R10 instead of the rule silently following.
# The frozen metrics record no scoring_config, so this value is not read from the frozen run; it
# is the configuration that reproduced the frozen headline figures exactly (DSE_PILLAR2 §5.3).
PREREGISTERED_SCORING_CONFIG: dict[str, Any] = {
    "disable_thinking": True,
    "schema_constrained": False,
    "few_shot": False,
    "max_items": None,
    "generation_options": {
        "temperature": 0.0,
        "num_predict": 512,
        "num_ctx": 4096,
        "repeat_penalty": 1.05,
    },
}

# How a deviating scoring_config value was most likely produced, for R10 exclusion reasons.
_R10_FLAG_HINTS = {
    "disable_thinking": "scored with --no-think-flag",
    "schema_constrained": "scored with --schema-constrained",
    "few_shot": "scored with --few-shot",
    "max_items": "scored with --max-items",
}

# Frozen single-run values, for the seed-42 reproduction check (R7).
FROZEN_DISTILLED = {
    "overall_verifier_pass_pct": 91.53,
    "schema_valid_pct": 98.31,
    "gate_populated_pct": 100.0,
    "task_b_attention_label_matches_rule_pct": 86.96,
    "primary_agreement_pct": 84.75,
    "secondary_agreement_pct": 77.68,
    "mean_latency_ms": 11858.3,
    "p95_latency_ms": 24551.8,
}

# Pre-registered threshold for overall Primary: majority 74.58% + Wilson half-width 9.15 pp.
OVERALL_PRIMARY_THRESHOLD_PCT = 83.73

# Metrics that sit at their constant-predictor floor in the frozen run (R4).
AT_FLOOR_METRICS = frozenset(
    {
        "task_b_attention_label_matches_rule_pct",
        "by_task.task_b_watchtower_triage.primary_agreement_pct",
        "by_task.task_c_regulatory_grounding.primary_agreement_pct",
    }
)

# Two-sided 95% chi-square quantiles, df 1..9, for the sd's own interval.
_CHI2_95 = {
    1: (0.000982, 5.023886),
    2: (0.050636, 7.377759),
    3: (0.215795, 9.348404),
    4: (0.484419, 11.143287),
    5: (0.831212, 12.832502),
    6: (1.237344, 14.449375),
    7: (1.689869, 16.012764),
    8: (2.179731, 17.534546),
    9: (2.700389, 19.022768),
}

METRIC_LABELS = [
    ("overall_verifier_pass_pct", "Verifier Conformity %"),
    ("schema_valid_pct", "Schema Valid %"),
    ("gate_populated_pct", "Gate Populated % (Task B, n=23)"),
    ("task_b_attention_label_matches_rule_pct", "Task B Prompt-Rule Conformity %"),
    ("primary_agreement_pct", "Teacher Agreement (Primary) %"),
    ("secondary_agreement_pct", "Teacher Agreement (Secondary) %"),
    ("by_task.task_a_disclosure.primary_agreement_pct", "Task A Primary %"),
    ("by_task.task_b_watchtower_triage.primary_agreement_pct", "Task B Primary %"),
    ("by_task.task_b_watchtower_triage.secondary_agreement_pct", "Task B Gate Jaccard %"),
    ("by_task.task_c_regulatory_grounding.primary_agreement_pct", "Task C Primary %"),
    ("mean_latency_ms", "Mean Latency (ms)"),
    ("p95_latency_ms", "p95 Latency (ms)"),
]

SEED_LABEL_RE = re.compile(r"^metrics_qwen3_4b_distilled_seed(\d+)\.json$")
MANIFEST_DIR_RE = re.compile(r"^seed_(\d+)$")
MANIFEST_FILE_RE = re.compile(r"^manifest_seed(\d+)\.json$")


def _assert_not_frozen(path: Path) -> None:
    if path.name in FROZEN_BASENAMES:
        raise ValueError(
            f"Refusing to write {path.name}: it is a frozen Pillar 2 artifact. "
            "The seed-variance arm is strictly additive."
        )


def _dig(data: dict[str, Any], dotted: str) -> float | None:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return None if cur is None else float(cur)


def derive_gate_populated_pct(report_dir: Path, run_label: str) -> float | None:
    """Gate Populated % for Task B, by the same derivation the benchmark renderer uses.

    Counts Task B predictions whose `parsed_output.blocking_gates` is non-empty. This
    reproduces the published 8.7 / 0.0 / 100.0 exactly for the three frozen runs, whose
    preds predate the additive `gates_populated` verifier check and carry it as null.
    """
    preds_file = report_dir / f"preds_{run_label}.jsonl"
    if not preds_file.exists():
        return None
    preds = [
        json.loads(line)
        for line in preds_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    task_b = [p for p in preds if p.get("task_type") == "task_b_watchtower_triage"]
    if not task_b:
        return None
    hits = sum(1 for p in task_b if bool((p.get("parsed_output") or {}).get("blocking_gates")))
    return round(100.0 * hits / len(task_b), 2)


def load_seed_metrics(report_dir: Path) -> dict[int, dict[str, Any]]:
    """Load every per-seed metrics file, keyed by seed. Frozen files are not included."""
    out: dict[int, dict[str, Any]] = {}
    for path in sorted(report_dir.glob("metrics_qwen3_4b_distilled_seed*.json")):
        match = SEED_LABEL_RE.match(path.name)
        if match is None:
            continue
        seed = int(match.group(1))
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("gate_populated_pct") is None:
            gp = data.get("task_b_gates_populated_pct")
            if gp is None:
                gp = derive_gate_populated_pct(report_dir, str(data.get("run_label", "")))
            data["gate_populated_pct"] = gp
        out[seed] = data
    return out


def load_seed_manifests(seed_dir: Path) -> dict[int, dict[str, Any]]:
    """Load per-seed training manifests written by the Colab notebook, keyed by seed.

    Primary layout:  `<seed_dir>/seed_<n>/manifest.json`
    Fallback layout: `<seed_dir>/manifest_seed<n>.json`
    If both exist for the same seed, the primary path takes precedence.
    """
    manifests: dict[int, dict[str, Any]] = {}
    if not seed_dir.exists():
        return manifests

    # Fallback path first so primary overrides it if both exist.
    for path in sorted(seed_dir.glob("manifest_seed*.json")):
        match = MANIFEST_FILE_RE.match(path.name)
        if match is None:
            continue
        seed = int(match.group(1))
        manifests[seed] = json.loads(path.read_text(encoding="utf-8"))

    # Primary path: seed_<n>/manifest.json
    for child in sorted(seed_dir.glob("seed_*")):
        if not child.is_dir():
            continue
        match = MANIFEST_DIR_RE.match(child.name)
        if match is None:
            continue
        manifest_path = child / "manifest.json"
        if not manifest_path.is_file():
            continue
        seed = int(match.group(1))
        manifests[seed] = json.loads(manifest_path.read_text(encoding="utf-8"))

    return manifests


def _check_r8_config_parity(manifest: dict[str, Any]) -> list[str]:
    """Return a list of R8 exclusion reasons for a seed manifest (empty list = admitted)."""
    reasons: list[str] = []
    eff = manifest.get("effective_config")
    if not isinstance(eff, dict):
        return ["R8: manifest missing effective_config block"]

    drift = eff.get("config_drift")
    if not isinstance(drift, list):
        reasons.append(f"R8: effective_config.config_drift missing or not a list ({drift!r})")
    elif len(drift) > 0:
        reasons.append(
            "R8: non-empty effective_config.config_drift ("
            + "; ".join(str(item) for item in drift)
            + ")"
        )

    steps = eff.get("total_optimizer_steps")
    rows = manifest.get("rows")
    train_used = rows.get("train_used_by_trainer") if isinstance(rows, dict) else None
    if isinstance(train_used, bool) or train_used not in ACCEPTED_ROWS_TO_STEPS:
        reasons.append(
            f"R8: rows.train_used_by_trainer={train_used!r} not in "
            f"{sorted(ACCEPTED_ROWS_TO_STEPS)} (packing, or a changed tokenizer "
            "or max_seq_length)"
        )
    else:
        want = ACCEPTED_ROWS_TO_STEPS[train_used]
        if isinstance(steps, bool) or steps != want:
            reasons.append(
                f"R8: effective_config.total_optimizer_steps={steps!r} != {want} "
                f"implied by {train_used} train rows at the frozen 2 x 4 batch"
            )

    packing = eff.get("packing")
    # Strict identity check for False so integer 0 is not accidentally accepted as False.
    if not (packing is False or packing == "unsupported"):
        reasons.append(
            f"R8: effective_config.packing={packing!r} (must be False or 'unsupported')"
        )

    return reasons


def _check_r8_procedural_parity(
    manifests: dict[int, dict[str, Any]], admitted: list[int]
) -> dict[str, Any]:
    """R8, across seeds: every admitted seed must share one (rows, steps) pair.

    One seed at 213/81 and another at 223/84 differ by three optimizer updates on the same
    gradient content, so neither is excluded -- but averaging them silently would fold a
    procedural difference into the sd, so it is surfaced the way R9 surfaces hardware.
    """
    pairs: set[tuple[Any, Any]] = set()
    for seed in admitted:
        eff = manifests.get(seed, {}).get("effective_config") or {}
        rows = manifests.get(seed, {}).get("rows") or {}
        pairs.add((rows.get("train_used_by_trainer"), eff.get("total_optimizer_steps")))
    sorted_pairs = sorted(pairs, key=lambda pr: (str(pr[0]), str(pr[1])))
    mixed = len(sorted_pairs) > 1
    summary: dict[str, Any] = {
        "pairs": [{"train_rows": r, "total_optimizer_steps": st} for r, st in sorted_pairs],
        "mixed": mixed,
    }
    if mixed:
        text = ", ".join(f"{r} rows/{st} steps" for r, st in sorted_pairs)
        summary["warning"] = (
            f"R8: procedurally mixed - admitted seeds span multiple (rows, steps) pairs "
            f"({text}); the reported sd mixes a training-length difference with seed noise."
        )
    return summary


def _canonical(value: Any) -> str:
    # Type-strict comparison: True != 1 and 1.05 != "1.05" here, unlike plain `==`.
    return json.dumps(value, sort_keys=True)


def _r10_rescore_command(metrics: dict[str, Any]) -> str:
    label = metrics.get("run_label") or "qwen3_4b_distilled_seed<n>"
    model = metrics.get("model_name") or "<seed model>"
    return (
        f"python -m app.research.llm_distillation.eval_harness --model {model} --label {label} "
        "--report-dir ..\\reports\\llm_distillation\\seed_variance"
    )


def _check_r10_scoring_parity(metrics: dict[str, Any]) -> list[str]:
    """Return a list of R10 exclusion reasons for a seed metrics file (empty list = admitted).

    Fails closed: a file that records no scoring_config is excluded, because the configuration
    it was scored under cannot be known, and --no-think-flag alone was measured to move overall
    Primary by 1.69 pp on the deployed artifact.
    """
    rescore = (
        f"re-score with `{_r10_rescore_command(metrics)}` (no --no-think-flag, "
        "--schema-constrained, --few-shot or --max-items), using an eval_harness that records "
        "scoring_config"
    )
    config = metrics.get("scoring_config")
    if config is None:
        return [
            "R10: metrics file records no scoring_config, so the configuration it was scored "
            f"under is unknown; {rescore}"
        ]
    if not isinstance(config, dict):
        return [f"R10: scoring_config is not an object ({config!r}); {rescore}"]

    reasons: list[str] = []
    want = PREREGISTERED_SCORING_CONFIG
    for key in sorted(set(want) | set(config)):
        if key not in config:
            reasons.append(f"R10: scoring_config.{key} missing (pre-registered {want[key]!r})")
        elif key not in want:
            reasons.append(f"R10: scoring_config.{key}={config[key]!r} is not a pre-registered key")
        elif _canonical(config[key]) != _canonical(want[key]):
            hint = _R10_FLAG_HINTS.get(key, "generation options differ from the frozen benchmark's")
            reasons.append(
                f"R10: scoring_config.{key}={config[key]!r} != pre-registered {want[key]!r} ({hint})"
            )
    if reasons:
        reasons.append(f"R10: {rescore}")
    return reasons


def _check_r10_scoring_uniformity(
    per_seed: dict[int, dict[str, Any]], admitted: list[int]
) -> dict[str, Any]:
    """R10, across seeds: every admitted seed must share one scoring configuration.

    While the per-seed check demands exact equality with PREREGISTERED_SCORING_CONFIG, two
    admitted seeds cannot differ, so through aggregate() this can only fire if that check is
    relaxed or bypassed. It is kept so that the condition the sd depends on is checked directly
    rather than inferred, and it is surfaced the way R8 surfaces a procedurally mixed arm.
    """
    groups: dict[str, tuple[Any, list[int]]] = {}
    for seed in admitted:
        config = per_seed.get(seed, {}).get("scoring_config")
        groups.setdefault(_canonical(config), (config, []))[1].append(seed)
    ordered = sorted(groups.values(), key=lambda group: group[1][0])
    mixed = len(ordered) > 1
    summary: dict[str, Any] = {
        "preregistered": PREREGISTERED_SCORING_CONFIG,
        "configs": [{"scoring_config": cfg, "seeds": seeds} for cfg, seeds in ordered],
        "mixed": mixed,
    }
    if mixed:
        text = " vs ".join(
            "[" + ", ".join(str(s) for s in seeds) + "]" for _cfg, seeds in ordered
        )
        summary["warning"] = (
            f"R10: scoring-mixed - admitted seeds were scored under {len(ordered)} different "
            f"scoring configurations (seeds {text}); the reported sd mixes a scoring "
            "difference with seed noise."
        )
    return summary


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _served_blob(metrics: dict[str, Any]) -> str | None:
    served = metrics.get("served_model")
    blob = served.get("gguf_blob_sha256") if isinstance(served, dict) else None
    return blob if isinstance(blob, str) and _SHA256_HEX_RE.match(blob) else None


def _check_r11_distinct_artifacts(
    per_seed: dict[int, dict[str, Any]],
) -> tuple[dict[int, list[str]], dict[str, Any]]:
    """R11: no two scored seeds may have been served from the same GGUF.

    Different seeds change LoRA initialisation, data order and global RNG, so two training runs
    cannot produce byte-identical GGUFs; a shared blob means one artifact was registered under
    two seed labels (an `ollama create` run in the wrong seed folder). Its predictions would be
    counted twice and shrink the sd. Which label the artifact really belongs to cannot be told
    from the metrics, so every seed in the group is excluded. This is checked over all scored
    seeds, not only admitted ones: a duplicate of an excluded seed is just as suspect.

    A seed that records no blob (scored before served_model existed, or Ollama did not report
    one) cannot be checked. It is not excluded, since a failed identity lookup must not cost a
    seed, but it is listed so the table says the check did not cover it.
    """
    by_blob: dict[str, list[int]] = {}
    per_seed_ids: dict[int, dict[str, Any]] = {}
    unverified: list[int] = []
    for seed in sorted(per_seed):
        served = per_seed[seed].get("served_model")
        served = served if isinstance(served, dict) else {}
        blob = _served_blob(per_seed[seed])
        per_seed_ids[seed] = {
            "gguf_blob_sha256": blob,
            "ollama_manifest_digest": served.get("ollama_manifest_digest"),
            "model_name": served.get("model_name") or per_seed[seed].get("model_name"),
        }
        if blob is None:
            unverified.append(seed)
        else:
            by_blob.setdefault(blob, []).append(seed)

    reasons: dict[int, list[str]] = {}
    groups: list[tuple[str, list[int]]] = [
        (blob, members)
        for blob, members in sorted(by_blob.items(), key=lambda item: item[1][0])
        if len(members) > 1
    ]
    for blob, members in groups:
        for member in members:
            others = ", ".join(str(s) for s in members if s != member)
            reasons[member] = [
                f"R11: served GGUF blob sha256 {blob[:12]}... is identical "
                f"to seed(s) {others}; one artifact was scored under more than one seed label. "
                "Re-register each seed from its own seed_<n> folder (`ollama create` with that "
                "seed's Modelfile and GGUF) and re-score"
            ]
    summary: dict[str, Any] = {
        "per_seed": per_seed_ids,
        "duplicates": [{"gguf_blob_sha256": blob, "seeds": members} for blob, members in groups],
        "unverified_seeds": unverified,
    }
    return reasons, summary


def sd_interval(sd: float, n: int) -> tuple[float, float] | None:
    """Two-sided 95% interval for a sample sd from n observations (chi-square, df = n-1).

    With a handful of seeds the sd is itself very imprecise; at n = 5 the interval runs
    from about 0.60x to 2.87x the point estimate. Reporting the sd without this is how a
    5-seed arm gets mistaken for a precision claim.
    """
    df = n - 1
    if df not in _CHI2_95:
        return None
    lo_q, hi_q = _CHI2_95[df]
    return (sd * math.sqrt(df / hi_q), sd * math.sqrt(df / lo_q))


def collect_seed_outputs(
    frozen_dir: Path = FROZEN_REPORT_DIR, seed_dir: Path = SEED_DIR
) -> list[tuple[Path, Path]]:
    """Move seed-labelled eval outputs out of the frozen report directory.

    `eval_harness` always writes to `reports/llm_distillation`, so a scored seed lands beside
    the frozen artifacts. Left there it would be picked up by
    `append_additive_diagnostics_to_metrics`'s `metrics_*.json` glob and silently rewrite the
    frozen baselines. This moves only files whose name carries a `_seed<n>` suffix, and refuses
    any frozen basename outright.
    """
    seed_dir.mkdir(parents=True, exist_ok=True)
    moved: list[tuple[Path, Path]] = []
    patterns = ("metrics_qwen3_4b_distilled_seed*.json", "preds_qwen3_4b_distilled_seed*.jsonl")
    for pattern in patterns:
        for src in sorted(frozen_dir.glob(pattern)):
            if src.name in FROZEN_BASENAMES:
                raise ValueError(f"Refusing to move frozen artifact {src.name}")
            if not re.search(r"_seed\d+\.(json|jsonl)$", src.name):
                raise ValueError(f"Refusing to move {src.name}: no _seed<n> suffix")
            dest = seed_dir / src.name
            _assert_not_frozen(dest)
            src.replace(dest)
            moved.append((src, dest))
    return moved


def collect_seed_manifests(
    src_dir: Path, seed_dir: Path = SEED_DIR
) -> list[tuple[Path, Path]]:
    """Copy per-seed `seed_<n>/manifest.json` files from Drive (or a local copy) into `seed_dir`.

    Copies rather than moves so the Drive copy remains the original provenance record.
    Applies the same frozen-basename refusals as `collect_seed_outputs`, and refuses to
    overwrite an existing destination manifest whose contents differ (identical content is
    a no-op).
    """
    if not src_dir.is_dir():
        raise FileNotFoundError(
            f"Manifest source directory does not exist: {src_dir}. "
            f"Pass `--manifests-from` pointing to a local copy of `{DRIVE_SEED_VARIANCE_PATH}`."
        )
    seed_dir.mkdir(parents=True, exist_ok=True)
    copied: list[tuple[Path, Path]] = []
    for child in sorted(src_dir.glob("seed_*")):
        if not child.is_dir():
            continue
        match = MANIFEST_DIR_RE.match(child.name)
        if match is None:
            continue
        seed = int(match.group(1))
        src = child / "manifest.json"
        if not src.is_file():
            continue
        if src.name in FROZEN_BASENAMES:
            raise ValueError(f"Refusing to copy frozen artifact {src.name}")
        dest = seed_dir / f"seed_{seed}" / "manifest.json"
        _assert_not_frozen(dest)
        if dest.exists():
            if src.resolve() == dest.resolve() or src.read_bytes() == dest.read_bytes():
                continue
            raise FileExistsError(
                f"Refusing to overwrite existing manifest {dest} with differing source {src}. "
                "Resolve the discrepancy manually rather than silently clobbering provenance."
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        copied.append((src, dest))
    return copied


def aggregate(
    report_dir: Path,
    *,
    require_manifests: bool | None = None,
) -> dict[str, Any]:
    per_seed = load_seed_metrics(report_dir)
    seeds = sorted(per_seed)
    n = len(seeds)

    enforce_manifests = REQUIRE_MANIFESTS if require_manifests is None else bool(require_manifests)
    manifests = load_seed_manifests(report_dir)
    missing_manifests = [s for s in seeds if s not in manifests]
    if enforce_manifests and missing_manifests:
        missing_str = ", ".join(str(s) for s in missing_manifests)
        raise FileNotFoundError(
            f"Missing training manifest.json for seed(s): [{missing_str}] in {report_dir}. "
            f"Re-run with `--manifests-from <dir>` pointing to your local copy of Google Drive "
            f"`{DRIVE_SEED_VARIANCE_PATH}` (containing `seed_<n>/manifest.json`), or copy each "
            f"`seed_<n>/manifest.json` into `{report_dir}` so R8/R9 provenance travels with the "
            "numbers. Pass `--allow-missing-manifests` (or set REQUIRE_MANIFESTS = False / "
            "require_manifests=False) only for a deliberate exception."
        )

    # R8 - configuration parity gate: admit only seeds matching the frozen training procedure.
    # R10 - scoring parity gate: admit only seeds scored under the pre-registered configuration.
    # R11 - artifact distinctness: no two scored seeds may share one served GGUF.
    r11_reasons, artifact_summary = _check_r11_distinct_artifacts(per_seed)
    admitted_seeds: list[int] = []
    excluded_seeds: dict[int, list[str]] = {}
    for seed in seeds:
        manifest = manifests.get(seed)
        # manifest is None only when require_manifests is explicitly overridden to False; R8
        # then has nothing to check, but R10 reads the metrics file and still applies.
        reasons = [] if manifest is None else _check_r8_config_parity(manifest)
        reasons += _check_r10_scoring_parity(per_seed[seed])
        reasons += r11_reasons.get(seed, [])
        if reasons:
            excluded_seeds[seed] = reasons
        else:
            admitted_seeds.append(seed)

    # R8 across seeds - every admitted seed must share one (rows, steps) pair.
    procedure_summary = _check_r8_procedural_parity(manifests, admitted_seeds)
    # R10 across seeds - every admitted seed must share one scoring configuration.
    scoring_summary = _check_r10_scoring_uniformity(per_seed, admitted_seeds)
    artifact_summary["unverified_admitted_seeds"] = [
        s for s in admitted_seeds if s in artifact_summary["unverified_seeds"]
    ]

    # R9 - hardware parity across admitted seeds only.
    hw_by_admitted: dict[int, dict[str, Any]] = {}
    distinct_hw_tuples: set[tuple[Any, Any]] = set()
    for seed in admitted_seeds:
        manifest = manifests.get(seed)
        if manifest is None:
            continue
        hw = manifest.get("hardware") if isinstance(manifest.get("hardware"), dict) else {}
        gpu = hw.get("gpu")
        dtype = hw.get("dtype")
        hw_by_admitted[seed] = {"gpu": gpu, "dtype": dtype}
        if gpu is not None or dtype is not None:
            distinct_hw_tuples.add((gpu, dtype))

    sorted_pairs = sorted(
        distinct_hw_tuples, key=lambda pair: (str(pair[0] or ""), str(pair[1] or ""))
    )
    hw_confounded = len(sorted_pairs) > 1
    hardware_summary: dict[str, Any] = {
        "pairs": [{"gpu": g, "dtype": d} for g, d in sorted_pairs],
        "per_seed": hw_by_admitted,
        "confounded": hw_confounded,
    }
    if hw_confounded:
        pair_text = ", ".join(f"{g} / {d}" for g, d in sorted_pairs)
        hardware_summary["warning"] = (
            f"R9: hardware-confounded — admitted seeds span multiple (gpu, dtype) pairs "
            f"({pair_text}); the reported sd mixes hardware/precision differences with seed noise."
        )

    # Every statistic is computed strictly over admitted_seeds.
    metrics: dict[str, Any] = {}
    for key, label in METRIC_LABELS:
        values = {s: _dig(per_seed[s], key) for s in admitted_seeds}
        present = {s: v for s, v in values.items() if v is not None}
        entry: dict[str, Any] = {
            "label": label,
            "n_seeds": len(present),
            "per_seed": present,
            "at_floor_in_frozen_run": key in AT_FLOOR_METRICS,
            "frozen_single_run": FROZEN_DISTILLED.get(key),
        }
        if present:
            vals = list(present.values())
            entry["mean"] = round(statistics.mean(vals), 4)
            entry["min"] = min(vals)
            entry["max"] = max(vals)
            entry["range_pp"] = round(max(vals) - min(vals), 4)
            entry["seed_42"] = present.get(REFERENCE_SEED)
            if len(vals) >= MIN_SEEDS_FOR_SD:
                sd = statistics.stdev(vals)
                entry["sd"] = round(sd, 4)
                interval = sd_interval(sd, len(vals))
                if interval is not None:
                    entry["sd_95ci"] = [round(interval[0], 4), round(interval[1], 4)]
            else:
                entry["sd"] = None
                entry["sd_suppressed_reason"] = (
                    f"R6: {len(vals)} admitted seed(s); fewer than {MIN_SEEDS_FOR_SD} "
                    "is too few for a meaningful sd."
                )
            if entry["at_floor_in_frozen_run"]:
                entry["floor_warning"] = (
                    "R4: this metric is at its constant-predictor floor in the frozen run. "
                    "A small sd here reflects a degenerate target, not model precision."
                )
        metrics[key] = entry

    # R7 - seed 42 reproduction check (only when seed 42 is admitted).
    seed_42_admitted = REFERENCE_SEED in admitted_seeds
    repro: dict[str, Any] = {"seed_42_present": seed_42_admitted, "deltas": {}}
    if REFERENCE_SEED in excluded_seeds:
        repro["seed_42_excluded_reasons"] = excluded_seeds[REFERENCE_SEED]
    if seed_42_admitted:
        for key, frozen_value in FROZEN_DISTILLED.items():
            got = metrics.get(key, {}).get("per_seed", {}).get(REFERENCE_SEED)
            if got is not None:
                repro["deltas"][key] = round(got - frozen_value, 4)
        pct_deltas = [
            abs(v) for k, v in repro["deltas"].items() if not k.endswith("_latency_ms")
        ]
        repro["max_abs_pct_delta_pp"] = round(max(pct_deltas), 4) if pct_deltas else None
        repro["note"] = (
            "Percentage-point deltas of seed 42 against the frozen single run. Latency is "
            "excluded from the drift check: it depends on the host machine's thermal and "
            "load state, not on the seed. A non-trivial delta on the conformity or "
            "agreement metrics means the library set moved (the original run's versions "
            "were never recorded); resolve that before interpreting the other seeds."
        )

    # R5 - does the marginal overall-Primary clearance survive seed variance (admitted seeds only)?
    primary = metrics.get("primary_agreement_pct", {})
    clearance: dict[str, Any] = {
        "threshold_pct": OVERALL_PRIMARY_THRESHOLD_PCT,
        "threshold_basis": "majority 74.58% + Wilson 95% half-width 9.15 pp",
        "frozen_single_run_pct": FROZEN_DISTILLED["primary_agreement_pct"],
        "frozen_margin_pp": round(
            FROZEN_DISTILLED["primary_agreement_pct"] - OVERALL_PRIMARY_THRESHOLD_PCT, 4
        ),
    }
    if primary.get("mean") is not None:
        clearance["seed_mean_pct"] = primary["mean"]
        clearance["seed_mean_margin_pp"] = round(
            primary["mean"] - OVERALL_PRIMARY_THRESHOLD_PCT, 4
        )
        if primary.get("sd") is not None:
            lower = primary["mean"] - primary["sd"]
            clearance["mean_minus_sd_pct"] = round(lower, 4)
            clearance["survives_seed_variance"] = bool(lower >= OVERALL_PRIMARY_THRESHOLD_PCT)
            clearance["verdict"] = (
                "Clearance holds at mean - 1 sd. It remains marginal and still averages "
                "over two at-floor components."
                if clearance["survives_seed_variance"]
                else "R5: WITHDRAW the clearance claim. Mean - 1 sd falls below the "
                "majority+CI threshold, so the 1.02 pp margin is not distinguishable "
                "from training noise."
            )
        else:
            clearance["survives_seed_variance"] = None
            clearance["verdict"] = (
                "Undetermined: too few admitted seeds for an sd, so the clearance claim can be "
                "neither confirmed nor withdrawn."
            )
    elif excluded_seeds:
        clearance["survives_seed_variance"] = None
        clearance["verdict"] = (
            "No admitted seeds: all scored seeds were excluded by R8, R10 or R11."
        )
    else:
        clearance["survives_seed_variance"] = None
        clearance["verdict"] = "No seed results available."

    return {
        "arm": "pillar2_seed_variance",
        "n_seeds_completed": n,
        "seeds_completed": seeds,
        "n_seeds_admitted": len(admitted_seeds),
        "admitted_seeds": admitted_seeds,
        "excluded_seeds": excluded_seeds,
        "require_manifests": enforce_manifests,
        "manifest_override_used": not enforce_manifests,
        "missing_manifests": missing_manifests,
        "hardware": hardware_summary,
        "procedure": procedure_summary,
        "scoring": scoring_summary,
        "artifacts": artifact_summary,
        "reference_seed": REFERENCE_SEED,
        "reproduction_check": repro,
        "overall_primary_clearance": clearance,
        "metrics": metrics,
        "scope": (
            "Training-seed variance only, measured on the frozen 59-item test set through "
            "the audited Ollama eval path. It does not address test-set sampling noise "
            "(reported separately as Wilson 95% CIs), teacher error, the cross-task ticker "
            "overlap, or the open Task B attention_label specification questions."
        ),
        "rules": "R1-R11, pre-registered in DSE_PILLAR2_FINAL_RESULTS.md Section 5.",
    }


def render_markdown(summary: dict[str, Any]) -> str:
    n_completed = summary["n_seeds_completed"]
    admitted = summary.get("admitted_seeds", summary["seeds_completed"])
    n_admitted = len(admitted)
    excluded: dict[Any, list[str]] = summary.get("excluded_seeds") or {}
    hardware: dict[str, Any] = summary.get("hardware") or {}
    procedure: dict[str, Any] = summary.get("procedure") or {}
    scoring: dict[str, Any] = summary.get("scoring") or {}
    artifacts: dict[str, Any] = summary.get("artifacts") or {}

    lines: list[str] = []
    if excluded:
        admitted_str = ", ".join(str(s) for s in admitted) if admitted else "none"
        lines.append(
            f"**Seeds admitted: {n_admitted} of {n_completed} scored** (`{admitted_str}`). "
            f"Reference seed `{summary['reference_seed']}` = the deployed artifact."
        )
    else:
        lines.append(
            f"**Seeds completed: {n_completed}** (`{', '.join(str(s) for s in admitted)}`). "
            f"Reference seed `{summary['reference_seed']}` = the deployed artifact."
        )
    lines.append("")

    if excluded:
        lines.append(
            "> **Excluded seeds (R8 — configuration parity; R10 — scoring parity; "
            "R11 — artifact distinctness):**"
        )
        for seed in sorted(excluded, key=int):
            reasons = "; ".join(excluded[seed])
            lines.append(f"> - Seed `{seed}`: {reasons}")
        lines.append("")

    if n_admitted == 0:
        lines.append(
            f"> **No seeds admitted:** 0 of {n_completed} scored seed(s) passed R8 configuration "
            "parity, R10 scoring parity and R11 artifact distinctness, so no aggregate "
            "statistics or metric table are reported."
        )
        lines.append("")
        cl = summary["overall_primary_clearance"]
        lines.append(f"**Verdict:** {cl['verdict']}")
        return "\n".join(lines) + "\n"

    if procedure.get("mixed"):
        ppairs = procedure.get("pairs") or []
        ptext = ", ".join(
            f"`{p['train_rows']} rows / {p['total_optimizer_steps']} steps`" for p in ppairs
        )
        lines.append(
            f"> **R8 — procedurally mixed:** admitted seeds span {ptext}. The spread below "
            "mixes a training-length difference with seed noise; it is not a clean seed sd."
        )
        lines.append("")

    if scoring.get("mixed"):
        groups = scoring.get("configs") or []
        gtext = " / ".join(
            "`" + ", ".join(str(s) for s in g.get("seeds") or []) + "`" for g in groups
        )
        lines.append(
            f"> **R10 — scoring-mixed:** admitted seeds were scored under {len(groups)} "
            f"different scoring configurations (seeds {gtext}). The spread below mixes a "
            "scoring difference with training-seed noise; it is not a clean seed sd."
        )
        lines.append("")

    unverified = artifacts.get("unverified_admitted_seeds") or []
    if unverified:
        lines.append(
            "> **Artifact distinctness unverified (R11):** admitted seed(s) `"
            + ", ".join(str(s) for s in unverified)
            + "` record no served GGUF blob SHA-256, so R11 could not confirm they were scored "
            "from distinct artifacts."
        )
        lines.append("")

    if hardware.get("confounded"):
        pairs = hardware.get("pairs") or []
        pair_text = ", ".join(f"`{p['gpu']} / {p['dtype']}`" for p in pairs)
        lines.append(
            f"> **Hardware-confounded sd (R9):** admitted seeds span multiple `(gpu, dtype)` "
            f"pairs ({pair_text}). Reported standard deviations are **hardware-confounded** "
            "and mix precision/GPU differences with training-seed noise."
        )
        lines.append("")

    repro = summary["reproduction_check"]
    if not repro["seed_42_present"]:
        lines.append(
            "> **Reproduction check not available:** seed 42 has not been admitted, so there is "
            "no check against the frozen run. Interpret the remaining seeds with that gap in mind."
        )
    else:
        mx = repro.get("max_abs_pct_delta_pp")
        lines.append(
            f"> **Reproduction check (R7):** seed 42 vs. the frozen single run — largest "
            f"absolute delta on a conformity/agreement metric is **{mx} pp**. "
            f"Per-metric deltas are in `seed_variance_summary.json`."
        )
    lines.append("")

    if n_admitted < MIN_SEEDS_FOR_SD:
        lines.append(
            f"> **No standard deviations reported (R6):** {n_admitted} admitted seed(s) is fewer than "
            f"{MIN_SEEDS_FOR_SD}. Per-seed values are listed; no spread is claimed."
        )
        lines.append("")

    sd_header = (
        "Seed sd [95% CI on sd] (hardware-confounded)"
        if hardware.get("confounded")
        else "Seed sd [95% CI on sd]"
    )
    lines.append(
        f"| Metric | Frozen single run (seed 42) | Seed mean | {sd_header} | Min | Max | Range | Seeds |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, _label in METRIC_LABELS:
        e = summary["metrics"].get(key) or {}
        if not e.get("per_seed"):
            continue
        label = e["label"]
        if e.get("at_floor_in_frozen_run"):
            label += " `[AT FLOOR]`"
        frozen = e.get("frozen_single_run")
        sd_cell = "n/a"
        if e.get("sd") is not None:
            sd_cell = f"{e['sd']:.3f}"
            if e.get("sd_95ci"):
                lo, hi = e["sd_95ci"]
                sd_cell += f" [{lo:.3f}, {hi:.3f}]"
        lines.append(
            f"| {label} | {'—' if frozen is None else f'{frozen}'} | {e['mean']:.2f} | "
            f"{sd_cell} | {e['min']:.2f} | {e['max']:.2f} | {e['range_pp']:.2f} | {e['n_seeds']} |"
        )
    lines.append("")

    cl = summary["overall_primary_clearance"]
    lines.append(
        f"**Overall Primary clearance under seed variance (R5):** threshold "
        f"**{cl['threshold_pct']}%** ({cl['threshold_basis']}); frozen run "
        f"**{cl['frozen_single_run_pct']}%** (margin **{cl['frozen_margin_pp']} pp**)."
    )
    if cl.get("mean_minus_sd_pct") is not None:
        lines.append(
            f"Seed mean **{cl['seed_mean_pct']:.2f}%** (margin "
            f"**{cl['seed_mean_margin_pp']:.2f} pp**); mean - 1 sd = "
            f"**{cl['mean_minus_sd_pct']:.2f}%**."
        )
    lines.append("")
    lines.append(f"**Verdict:** {cl['verdict']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report-dir",
        default=str(FROZEN_REPORT_DIR),
        help="Report directory holding frozen outputs and newly scored seed files to collect "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--seed-dir",
        default=None,
        help="Quarantined directory holding per-seed metrics/preds/manifests "
        "(default: <report-dir>/seed_variance)",
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="First move any seed-labelled eval outputs out of --report-dir into --seed-dir. "
        "Run this after scoring each seed.",
    )
    parser.add_argument(
        "--manifests-from",
        default=None,
        help="Google Drive folder (or local copy of DSE_AutoTrader_Distillation/seed_variance) "
        "containing seed_<n>/manifest.json files to copy into --seed-dir.",
    )
    parser.add_argument(
        "--allow-missing-manifests",
        action="store_true",
        help="Override REQUIRE_MANIFESTS=True for a deliberate exception when manifests are absent.",
    )
    parser.add_argument("--summary-out", default="seed_variance_summary.json")
    parser.add_argument("--table-out", default="seed_variance_table.md")
    args = parser.parse_args(argv)

    # The summary and table are written to disk before anything is printed, but a Windows
    # console defaults to cp1252 and cannot encode every character the table may carry, so
    # an unencodable character would abort a finished aggregate with a traceback and a
    # non-zero exit. Degrade the console output instead; the files on disk stay UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

    frozen_dir = Path(args.report_dir)
    seed_dir = Path(args.seed_dir) if args.seed_dir is not None else (frozen_dir / "seed_variance")

    if args.collect:
        moved = collect_seed_outputs(frozen_dir=frozen_dir, seed_dir=seed_dir)
        for src, dest in moved:
            print(f"moved {src.name} -> {dest.parent.name}/")
        if not moved:
            print("Nothing to collect: no seed-labelled files in the frozen report directory.")

    if args.manifests_from is not None:
        copied = collect_seed_manifests(Path(args.manifests_from), seed_dir=seed_dir)
        for src, dest in copied:
            print(f"copied {src} -> {dest}")
        if not copied:
            print(f"No new manifests copied from {args.manifests_from}.")

    seed_dir.mkdir(parents=True, exist_ok=True)
    summary_path = seed_dir / args.summary_out
    table_path = seed_dir / args.table_out
    _assert_not_frozen(summary_path)
    _assert_not_frozen(table_path)

    try:
        summary = aggregate(
            seed_dir,
            require_manifests=(False if args.allow_missing_manifests else None),
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if summary["n_seeds_completed"] == 0:
        print(
            f"No per-seed metrics found in {seed_dir}. Expected files named "
            "metrics_qwen3_4b_distilled_seed<n>.json, produced by running eval_harness "
            "against each seed's GGUF with --label qwen3_4b_distilled_seed<n> and "
            f"--report-dir {seed_dir} (or swept here afterwards with --collect)."
        )
        return 1

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    table = render_markdown(summary)
    table_path.write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print(f"Wrote {summary_path}")
    print(f"Wrote {table_path}")
    return 0 if summary["n_seeds_admitted"] > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
