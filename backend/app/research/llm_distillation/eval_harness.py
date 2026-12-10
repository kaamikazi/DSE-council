"""Unified evaluation harness for comparing Teacher, Base Student, Fair Baselines, and Distilled Student models.

Supports:
  - Local Ollama models (zero-shot, 1-shot + JSON-Schema constrained decoding, and QLoRA-distilled)
  - Programmatic split-overlap auditing (document/chunk group_key + cross-task ticker overlap)
  - Wilson 95% confidence intervals on all overall and per-task proportions
  - Explicit provenance naming of teacher models, filter-conformity caveats, and p95 latency
Produces JSON + Markdown comparison tables under reports/llm_distillation/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from .corpus_builder import DEFAULT_OUTPUT_DIR, REPO_ROOT
from .schemas import TASK_SCHEMA_MAP, TaskType
from .verifier import (
    derive_expected_attention_label,
    extract_json_object,
    load_valid_trading_codes,
    verify_output,
)

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_SHOW_URL = "http://127.0.0.1:11434/api/show"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

# Ollama generation options sent with every scored request. They live here rather than inline
# in `_query_ollama` so that they are recorded verbatim in each metrics file's `scoring_config`
# and so that any change to them shows up in a diff. These are the values the frozen benchmark
# was scored under; changing one makes every later run incomparable to it (seed_variance R10).
OLLAMA_GENERATION_OPTIONS: dict[str, Any] = {
    "temperature": 0.0,
    "num_predict": 512,
    "num_ctx": 4096,
    "repeat_penalty": 1.05,
}

# Ollama stores every layer as a content-addressed blob named after the SHA-256 of its bytes,
# and `/api/show` reports the weights layer as `FROM <models>/blobs/sha256-<hex>` in `modelfile`
# (the separator is `-` on disk and `:` in some releases). For a model created from a GGUF,
# that hex is the SHA-256 of the GGUF file itself.
_MODELFILE_BLOB_RE = re.compile(r"sha256[-:]([0-9a-f]{64})(?![0-9a-f])")
_HEX64_RE = re.compile(r"^(?:sha256[-:])?([0-9a-f]{64})$")


def wilson_ci_95(successes: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval returned as percentage (lo, hi)."""
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1))


def fmt_pct_ci(pct: float, n: int) -> str:
    lo, hi = wilson_ci_95((pct / 100.0) * n, n)
    return f"{pct:.1f}% [{lo:.1f}, {hi:.1f}]"


def _extract_tickers_from_record(row: dict[str, Any], valid_codes: frozenset[str]) -> set[str]:
    tickers: set[str] = set()
    gk = str(row.get("group_key", ""))
    for pref in ("psi_", "wt_"):
        if gk.startswith(pref):
            cand = gk[len(pref) :].upper()
            if cand in valid_codes:
                tickers.add(cand)
    em = row.get("expected_metadata") or {}
    for k in ("trading_code", "expected_trading_code"):
        val = str(em.get(k) or "").strip().upper()
        if val in valid_codes:
            tickers.add(val)
    go = row.get("gold_output") or {}
    g_code = str(go.get("trading_code") or "").strip().upper()
    if g_code in valid_codes:
        tickers.add(g_code)
    return tickers


def compute_split_overlap(
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Programmatically compute document/chunk and ticker overlap across train, val, and test JSONLs."""
    valid_codes = load_valid_trading_codes(repo_root / "config" / "watchtower_instrument_master.csv")
    splits: dict[str, list[dict[str, Any]]] = {}
    for name in ("train", "val", "test"):
        p = corpus_dir / f"{name}.jsonl"
        splits[name] = (
            [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if p.exists()
            else []
        )

    tr_val = splits["train"] + splits["val"]
    test = splits["test"]

    tr_groups = {r["group_key"] for r in tr_val}
    te_groups = {r["group_key"] for r in test}
    doc_overlap = sorted(tr_groups & te_groups)

    tr_tickers: set[str] = set()
    tr_by_task: dict[str, set[str]] = {}
    for r in tr_val:
        ts = _extract_tickers_from_record(r, valid_codes)
        tr_tickers |= ts
        tr_by_task.setdefault(r["task_type"], set()).update(ts)

    te_tickers: set[str] = set()
    te_by_task: dict[str, set[str]] = {}
    for r in test:
        ts = _extract_tickers_from_record(r, valid_codes)
        te_tickers |= ts
        te_by_task.setdefault(r["task_type"], set()).update(ts)

    within_task_overlap: dict[str, list[str]] = {}
    for t in sorted(set(tr_by_task.keys()) | set(te_by_task.keys())):
        ov = sorted(tr_by_task.get(t, set()) & te_by_task.get(t, set()))
        if ov:
            within_task_overlap[t] = ov

    cross_task_overlap = sorted(tr_tickers & te_tickers)
    return {
        "document_chunk_overlap_count": len(doc_overlap),
        "document_chunk_overlap": doc_overlap,
        "within_task_ticker_overlap_count": sum(len(v) for v in within_task_overlap.values()),
        "within_task_ticker_overlap": within_task_overlap,
        "distinct_test_tickers": len(te_tickers),
        "cross_task_ticker_overlap_count": len(cross_task_overlap),
        "cross_task_ticker_overlap": cross_task_overlap,
    }


def _load_one_shot_exemplars(corpus_dir: Path) -> dict[str, tuple[str, str]]:
    """Select one deterministic, compact verified train.jsonl example per task for fair few-shot prompting."""
    train_path = corpus_dir / "train.jsonl"
    if not train_path.exists():
        return {}
    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    exemplars: dict[str, tuple[str, str]] = {}
    for task_type in ("task_a_disclosure", "task_b_watchtower_triage", "task_c_regulatory_grounding"):
        cands = [r for r in rows if r["task_type"] == task_type]
        if not cands:
            continue
        # Pick a compact representative exemplar (<= 1400 chars user prompt) so context stays comfortably inside 4096.
        cands.sort(key=lambda r: len(r["messages"][1]["content"]))
        chosen = cands[min(len(cands) // 4, len(cands) - 1)]
        exemplars[task_type] = (chosen["messages"][1]["content"], chosen["messages"][2]["content"])
    return exemplars


def _query_ollama(
    client: httpx.Client,
    *,
    model: str,
    messages: list[dict[str, str]],
    disable_thinking: bool = True,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, float]:
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "format": json_schema if json_schema is not None else "json",
        "options": dict(OLLAMA_GENERATION_OPTIONS),
        "messages": messages,
    }
    if disable_thinking:
        payload["think"] = False

    last_exc: Exception | None = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            resp = client.post(OLLAMA_CHAT_URL, json=payload, timeout=180.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 200:
                data = resp.json()
                content = str((data.get("message") or {}).get("content", "")).strip()
                return content, elapsed_ms
            last_exc = RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:250]}")
        except Exception as exc:
            last_exc = exc
        time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Ollama failed after 3 attempts: {last_exc}")


def build_scoring_config(
    *,
    disable_thinking: bool,
    schema_constrained: bool,
    few_shot: bool,
    max_items: int | None,
) -> dict[str, Any]:
    """The configuration a run was scored under, as written to `metrics_<label>.json`.

    Everything here changes what the model is asked or how it decodes, so two runs are only
    comparable if this block is equal. `max_items` is the value this run was given (None = the
    whole test split). The served model's identity is deliberately NOT part of this block: it
    differs per seed by design, and seed_variance R10 compares this block for equality.
    """
    return {
        "disable_thinking": bool(disable_thinking),
        "schema_constrained": bool(schema_constrained),
        "few_shot": bool(few_shot),
        "max_items": max_items,
        "generation_options": dict(OLLAMA_GENERATION_OPTIONS),
    }


# Per-record keys that pin how a cached prediction was generated. Records written before
# disable_thinking and generation_options were recorded carry only the first two.
_RECORD_CONFIG_KEYS = ("disable_thinking", "schema_constrained", "few_shot", "generation_options")


def _cached_record_conflicts(rec: dict[str, Any], scoring_config: dict[str, Any]) -> list[str]:
    """How a cached prediction's recorded generation config contradicts this run (empty = none).

    Only keys the record actually carries are compared; a key it lacks cannot be checked.
    """
    return [
        f"{key}: cached {rec[key]!r}, this run {scoring_config[key]!r}"
        for key in _RECORD_CONFIG_KEYS
        if key in rec
        and json.dumps(rec[key], sort_keys=True) != json.dumps(scoring_config[key], sort_keys=True)
    ]


def fetch_served_model_identity(client: httpx.Client, model_name: str) -> dict[str, Any]:
    """Ask Ollama which exact artifact `model_name` resolves to. Never raises.

    `/api/show` has no `digest` field; its stable identifier is the weights blob named in
    `modelfile` (`gguf_blob_sha256`, the SHA-256 of the GGUF file). `/api/tags` reports the
    manifest digest (`ollama_manifest_digest`), which also covers the template and parameter
    layers. Any identifier that cannot be read unambiguously is recorded as None with the
    reason in `lookup_errors`; nothing is guessed, and a failure never stops a scoring run.
    """
    identity: dict[str, Any] = {
        "model_name": model_name,
        "gguf_blob_sha256": None,
        "ollama_manifest_digest": None,
        "details": None,
        "source": "ollama /api/show modelfile FROM blob; /api/tags digest",
        "lookup_errors": [],
    }
    errors: list[str] = identity["lookup_errors"]

    try:
        resp = client.post(OLLAMA_SHOW_URL, json={"model": model_name}, timeout=10.0)
    except Exception as exc:
        # Ollama is unreachable; /api/tags would fail the same way, so do not wait on it too.
        errors.append(f"/api/show: {type(exc).__name__}: {str(exc)[:200]}")
        return identity
    try:
        if resp.status_code != 200:
            errors.append(f"/api/show: HTTP {resp.status_code}")
        else:
            data = resp.json()
            modelfile = data.get("modelfile") if isinstance(data, dict) else None
            blobs: list[str] = []
            if isinstance(modelfile, str):
                for line in modelfile.splitlines():
                    if line.strip().upper().startswith("FROM "):
                        blobs.extend(_MODELFILE_BLOB_RE.findall(line))
            if len(set(blobs)) == 1:
                identity["gguf_blob_sha256"] = blobs[0]
            elif blobs:
                errors.append(f"/api/show: {len(set(blobs))} distinct FROM blobs; not choosing one")
            else:
                errors.append("/api/show: no FROM sha256 blob in modelfile")
            details = data.get("details") if isinstance(data, dict) else None
            if isinstance(details, dict):
                identity["details"] = {
                    k: details[k]
                    for k in ("format", "family", "parameter_size", "quantization_level")
                    if k in details
                }
    except Exception as exc:
        errors.append(f"/api/show: unreadable response: {type(exc).__name__}: {str(exc)[:200]}")

    try:
        resp = client.get(OLLAMA_TAGS_URL, timeout=10.0)
        if resp.status_code != 200:
            errors.append(f"/api/tags: HTTP {resp.status_code}")
        else:
            data = resp.json()
            wanted = {model_name} if ":" in model_name else {model_name, f"{model_name}:latest"}
            entries = data.get("models") if isinstance(data, dict) else None
            matches = [
                m
                for m in (entries if isinstance(entries, list) else [])
                if isinstance(m, dict) and (m.get("name") in wanted or m.get("model") in wanted)
            ]
            digests = {
                hit.group(1)
                for m in matches
                if isinstance(m.get("digest"), str)
                for hit in [_HEX64_RE.match(m["digest"].strip().lower())]
                if hit
            }
            if len(digests) == 1:
                identity["ollama_manifest_digest"] = digests.pop()
            else:
                errors.append(
                    f"/api/tags: {len(digests)} usable digest(s) for {model_name!r}; recording none"
                )
    except Exception as exc:
        errors.append(f"/api/tags: {type(exc).__name__}: {str(exc)[:200]}")

    return identity


def _score_against_teacher_ref(
    task_type: str,
    pred: dict[str, Any] | None,
    teacher_ref: dict[str, Any],
) -> dict[str, float]:
    """Compute teacher-fidelity agreement against verifier-filtered Gemini teacher output."""
    if pred is None:
        return {"primary_agreement": 0.0, "secondary_agreement": 0.0}

    if task_type == "task_a_disclosure":
        dse_match = float(bool(pred.get("is_dse_listed_event")) == bool(teacher_ref.get("is_dse_listed_event")))
        event_match = float(pred.get("event_type") == teacher_ref.get("event_type"))
        return {"primary_agreement": dse_match, "secondary_agreement": event_match}

    if task_type == "task_b_watchtower_triage":
        label_match = float(pred.get("attention_label") == teacher_ref.get("attention_label"))
        p_gates = set(pred.get("blocking_gates") or [])
        g_gates = set(teacher_ref.get("blocking_gates") or [])
        jaccard = (
            1.0
            if (not p_gates and not g_gates)
            else len(p_gates & g_gates) / max(1, len(p_gates | g_gates))
        )
        return {"primary_agreement": label_match, "secondary_agreement": jaccard}

    if task_type == "task_c_regulatory_grounding":
        ans_match = float(
            bool(pred.get("answerable_from_excerpt")) == bool(teacher_ref.get("answerable_from_excerpt"))
        )
        doc_match = float(pred.get("source_document") == teacher_ref.get("source_document"))
        return {"primary_agreement": ans_match, "secondary_agreement": doc_match}

    return {"primary_agreement": 0.0, "secondary_agreement": 0.0}


def evaluate_ollama_model(
    *,
    model_name: str,
    run_label: str,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    repo_root: Path = REPO_ROOT,
    report_dir: Path | None = None,
    max_items: int | None = None,
    disable_thinking: bool = True,
    schema_constrained: bool = False,
    few_shot: bool = False,
) -> dict[str, Any]:
    valid_codes = load_valid_trading_codes(repo_root / "config" / "watchtower_instrument_master.csv")
    test_path = corpus_dir / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test split at {test_path}")

    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items is not None:
        test_rows = test_rows[:max_items]

    exemplars = _load_one_shot_exemplars(corpus_dir) if few_shot else {}
    target_report_dir = (
        Path(report_dir)
        if report_dir is not None
        else (repo_root / "reports" / "llm_distillation")
    )
    target_report_dir.mkdir(parents=True, exist_ok=True)
    preds_path = target_report_dir / f"preds_{run_label}.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if preds_path.exists():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["example_id"]] = rec

    scoring_config = build_scoring_config(
        disable_thinking=disable_thinking,
        schema_constrained=schema_constrained,
        few_shot=few_shot,
        max_items=max_items,
    )

    # A resumed run reuses cached predictions, so the scoring_config this run records is only
    # true if those predictions were generated the same way. Refuse before scoring anything.
    wanted_ids = {row["example_id"] for row in test_rows}
    conflicts = {
        ex_id: found
        for ex_id, rec in existing.items()
        if ex_id in wanted_ids
        for found in [_cached_record_conflicts(rec, scoring_config)]
        if found
    }
    if conflicts:
        first_id = sorted(conflicts)[0]
        raise ValueError(
            f"Refusing to resume {preds_path}: {len(conflicts)} cached prediction(s) were "
            f"generated under a different configuration (e.g. {first_id}: "
            f"{'; '.join(conflicts[first_id])}). Their scores would be recorded under this "
            "run's scoring_config. Delete the file or score under a new --label."
        )

    results: list[dict[str, Any]] = []
    with httpx.Client() as client, preds_path.open("a", encoding="utf-8") as out_handle:
        served_model = fetch_served_model_identity(client, model_name)
        for idx, row in enumerate(test_rows, start=1):
            ex_id = row["example_id"]
            task_type: TaskType = row["task_type"]
            msgs = row["messages"]
            sys_prompt = msgs[0]["content"]
            user_prompt = msgs[1]["content"]

            if ex_id in existing:
                rec = existing[ex_id]
            else:
                chat_messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
                if few_shot and task_type in exemplars:
                    ex_u, ex_a = exemplars[task_type]
                    chat_messages.append({"role": "user", "content": ex_u})
                    chat_messages.append({"role": "assistant", "content": ex_a})
                chat_messages.append({"role": "user", "content": user_prompt})

                schema_dict = (
                    TASK_SCHEMA_MAP[task_type].model_json_schema() if schema_constrained else None
                )
                gen_err: str | None = None
                try:
                    raw_out, latency_ms = _query_ollama(
                        client,
                        model=model_name,
                        messages=chat_messages,
                        disable_thinking=disable_thinking,
                        json_schema=schema_dict,
                    )
                except Exception as exc:
                    raw_out = ""
                    latency_ms = 0.0
                    gen_err = str(exc)[:200]
                ver = verify_output(
                    task_type=task_type,
                    raw_text=raw_out,
                    source_input=user_prompt,
                    valid_codes=valid_codes,
                    expected_metadata=row.get("expected_metadata"),
                )
                violations = list(ver.violations)
                if gen_err:
                    violations.insert(0, f"generation_error:{gen_err}")
                scores = _score_against_teacher_ref(task_type, ver.parsed_output, row["gold_output"])
                rec = {
                    "example_id": ex_id,
                    "task_type": task_type,
                    "source_origin": row["source_origin"],
                    "model_name": model_name,
                    "run_label": run_label,
                    "schema_constrained": schema_constrained,
                    "few_shot": few_shot,
                    "disable_thinking": bool(disable_thinking),
                    "generation_options": dict(OLLAMA_GENERATION_OPTIONS),
                    "latency_ms": round(latency_ms, 2),
                    "raw_output": raw_out,
                    "verifier_passed": ver.passed,
                    "verifier_checks": ver.checks,
                    "verifier_violations": violations,
                    "parsed_output": ver.parsed_output,
                    "scores": scores,
                }
                out_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_handle.flush()
                if idx % 10 == 0 or idx == len(test_rows):
                    print(
                        f"[EVAL {run_label}] {idx}/{len(test_rows)} | "
                        f"pass={ver.passed} | latency={latency_ms:.0f}ms"
                    )
            results.append(rec)

    summary = summarize_eval_records(results, run_label=run_label, model_name=model_name)
    # Provenance is attached here, after the summary is built, rather than threaded into
    # summarize_eval_records: that function is a pure reduction of the per-item records, and the
    # records do not carry the whole configuration (disable_thinking, max_items and the
    # generation options are properties of this invocation, not of any one record). Keeping its
    # signature and output unchanged also means re-summarising any existing preds file still
    # yields exactly the keys the frozen metrics carry. Both keys are appended after every
    # existing key; no existing key or value changes.
    summary["scoring_config"] = scoring_config
    summary["served_model"] = served_model
    (target_report_dir / f"metrics_{run_label}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    render_comparison_markdown(target_report_dir, corpus_dir=corpus_dir, repo_root=repo_root)
    return summary


def summarize_eval_records(
    records: list[dict[str, Any]], *, run_label: str, model_name: str
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"run_label": run_label, "model_name": model_name, "n": 0}

    def pct(flag_fn: Any) -> float:
        return round(100.0 * sum(1 for r in records if flag_fn(r)) / n, 2)

    latencies = [float(r["latency_ms"]) for r in records if r.get("latency_ms") is not None]
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0

    by_task: dict[str, dict[str, Any]] = {}
    for task_name in sorted({r["task_type"] for r in records}):
        sub = [r for r in records if r["task_type"] == task_name]
        sn = len(sub)
        task_entry: dict[str, Any] = {
            "n": sn,
            "verifier_pass_pct": round(100.0 * sum(1 for r in sub if r["verifier_passed"]) / sn, 2),
            "schema_valid_pct": round(100.0 * sum(1 for r in sub if r["verifier_checks"]["schema_valid"]) / sn, 2),
            "numeric_date_grounded_pct": round(100.0 * sum(1 for r in sub if r["verifier_checks"]["numeric_date_grounded"]) / sn, 2),
            "safety_pass_pct": round(100.0 * sum(1 for r in sub if r["verifier_checks"]["safety_invariant_pass"]) / sn, 2),
            "primary_agreement_pct": round(100.0 * sum(r["scores"]["primary_agreement"] for r in sub) / sn, 2),
            "secondary_agreement_pct": round(100.0 * sum(r["scores"]["secondary_agreement"] for r in sub) / sn, 2),
        }
        if task_name == "task_b_watchtower_triage":
            gp_hits = sum(
                1
                for r in sub
                if (
                    r["verifier_checks"]["gates_populated"]
                    if r["verifier_checks"].get("gates_populated") is not None
                    else bool((r.get("parsed_output") or {}).get("blocking_gates"))
                )
            )
            task_entry["gates_populated_pct"] = round(100.0 * gp_hits / sn, 2)
        else:
            task_entry["gates_populated_pct"] = None
        by_task[task_name] = task_entry

    tb_info = by_task.get("task_b_watchtower_triage") or {}
    return {
        "run_label": run_label,
        "model_name": model_name,
        "n": n,
        "overall_verifier_pass_pct": pct(lambda r: r["verifier_passed"]),
        "schema_valid_pct": pct(lambda r: r["verifier_checks"]["schema_valid"]),
        "ticker_doc_valid_pct": pct(lambda r: r["verifier_checks"]["ticker_valid"]),
        "numeric_date_grounded_pct": pct(lambda r: r["verifier_checks"]["numeric_date_grounded"]),
        "evidence_grounded_pct": pct(lambda r: r["verifier_checks"]["evidence_grounded"]),
        "safety_invariant_pass_pct": pct(lambda r: r["verifier_checks"]["safety_invariant_pass"]),
        "task_b_n": tb_info.get("n", 0),
        "task_b_gates_populated_pct": tb_info.get("gates_populated_pct"),
        "primary_agreement_pct": round(100.0 * sum(r["scores"]["primary_agreement"] for r in records) / n, 2),
        "secondary_agreement_pct": round(100.0 * sum(r["scores"]["secondary_agreement"] for r in records) / n, 2),
        "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": round(p95, 1),
        "by_task": by_task,
    }


def compute_majority_baselines(
    corpus_dir: Path,
    metrics_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute majority-class baselines and `at_floor` verdicts from `test.jsonl` `gold_output`.

    A categorical agreement metric is marked `at_floor: True` when the best model's score
    does not exceed the majority-class baseline by more than its Wilson 95% CI half-width.
    """
    test_path = corpus_dir / "test.jsonl"
    if not test_path.exists():
        return {"overall": {}, "by_task": {}}

    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_task_rows: dict[str, list[dict[str, Any]]] = {}
    for row in test_rows:
        by_task_rows.setdefault(row["task_type"], []).append(row)

    def _verdict(
        *,
        field: str,
        values: list[Any],
        model_scores: list[tuple[str, float]],
    ) -> dict[str, Any]:
        n = len(values)
        if n == 0:
            return {"field": field, "n": 0, "majority_pct": 0.0, "at_floor": True}
        maj_val, maj_cnt = Counter(values).most_common(1)[0]
        maj_pct = round(100.0 * maj_cnt / n, 2)
        if model_scores:
            best_run, best_pct = max(model_scores, key=lambda item: item[1])
            lo, hi = wilson_ci_95((best_pct / 100.0) * n, n)
            half_width = round((hi - lo) / 2.0, 2)
            at_floor = bool(best_pct <= maj_pct + half_width)
        else:
            best_run, best_pct, half_width, at_floor = None, 0.0, 0.0, True
        return {
            "field": field,
            "n": n,
            "majority_class": maj_val,
            "majority_count": maj_cnt,
            "majority_pct": maj_pct,
            "best_model_run": best_run,
            "best_model_pct": round(float(best_pct), 2),
            "best_model_wilson_half_width_pp": half_width,
            "at_floor": at_floor,
        }

    def _task_scores(tname: str, key: str) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for r in metrics_rows:
            td = (r.get("by_task") or {}).get(tname)
            if td and key in td:
                out.append((str(r["run_label"]), float(td[key])))
        return out

    ta = by_task_rows.get("task_a_disclosure", [])
    tb = by_task_rows.get("task_b_watchtower_triage", [])
    tc = by_task_rows.get("task_c_regulatory_grounding", [])

    tb_rule_targets = [
        lbl
        for r in tb
        if (lbl := derive_expected_attention_label(r["messages"][1]["content"], r.get("expected_metadata")))
        is not None
    ]
    tb_rule_scores = [
        (str(r["run_label"]), float(r["task_b_attention_label_matches_rule_pct"]))
        for r in metrics_rows
        if r.get("task_b_attention_label_matches_rule_pct") is not None
    ]
    tb_rule_verdict = _verdict(
        field="attention_label_prompt_rule_target",
        values=tb_rule_targets,
        model_scores=tb_rule_scores,
    )
    tb_rule_verdict["note"] = (
        "Constant 'always DATA_ISSUE' scores 20/23 = 86.96% (identical to qwen3_4b_distilled); "
        "this diagnostic is at floor as a model metric and measures conformity to the prompts.py:46 "
        "composite rule rather than semantic correctness (value lies in flagging target inconsistency, "
        "not ranking models)."
    )

    by_task: dict[str, Any] = {
        "task_a_disclosure": {
            "primary": _verdict(
                field="is_dse_listed_event",
                values=[bool(r["gold_output"]["is_dse_listed_event"]) for r in ta],
                model_scores=_task_scores("task_a_disclosure", "primary_agreement_pct"),
            ),
            "secondary": _verdict(
                field="event_type",
                values=[str(r["gold_output"]["event_type"]) for r in ta],
                model_scores=_task_scores("task_a_disclosure", "secondary_agreement_pct"),
            ),
        },
        "task_b_watchtower_triage": {
            "primary": _verdict(
                field="attention_label",
                values=[str(r["gold_output"]["attention_label"]) for r in tb],
                model_scores=_task_scores("task_b_watchtower_triage", "primary_agreement_pct"),
            ),
            "secondary": {
                "field": "blocking_gates",
                "n": len(tb),
                "metric_type": "multi_label_jaccard",
                "majority_pct": None,
                "at_floor": None,
                "note": "Multi-label set Jaccard (not a single-class categorical metric).",
            },
            "attention_label_prompt_rule_conformity": tb_rule_verdict,
        },
        "task_c_regulatory_grounding": {
            "primary": _verdict(
                field="answerable_from_excerpt",
                values=[bool(r["gold_output"]["answerable_from_excerpt"]) for r in tc],
                model_scores=_task_scores("task_c_regulatory_grounding", "primary_agreement_pct"),
            ),
            "secondary": _verdict(
                field="source_document",
                values=[str(r["gold_output"]["source_document"]) for r in tc],
                model_scores=_task_scores("task_c_regulatory_grounding", "secondary_agreement_pct"),
            ),
        },
    }

    # Overall task-weighted primary majority baseline across all 59 items
    n_all = len(test_rows)
    ov_prim_hits = sum(
        int(by_task[t]["primary"]["majority_count"])
        for t in ("task_a_disclosure", "task_b_watchtower_triage", "task_c_regulatory_grounding")
        if by_task[t]["primary"]["n"] > 0
    )
    ov_prim_maj = round(100.0 * ov_prim_hits / n_all, 2) if n_all else 0.0
    ov_prim_scores = [(str(r["run_label"]), float(r["primary_agreement_pct"])) for r in metrics_rows]
    if ov_prim_scores and n_all:
        best_ov_run, best_ov_pct = max(ov_prim_scores, key=lambda x: x[1])
        lo, hi = wilson_ci_95((best_ov_pct / 100.0) * n_all, n_all)
        ov_hw = round((hi - lo) / 2.0, 2)
        ov_at_floor = bool(best_ov_pct <= ov_prim_maj + ov_hw)
    else:
        best_ov_run, best_ov_pct, ov_hw, ov_at_floor = None, 0.0, 0.0, True

    at_floor_prim_tasks = [
        f"{t}.primary"
        for t in ("task_a_disclosure", "task_b_watchtower_triage", "task_c_regulatory_grounding")
        if by_task[t]["primary"].get("at_floor")
    ]

    # Overall categorical-only secondary majority baseline (Task A event_type + Task C source_document)
    n_sec_cat = len(ta) + len(tc)
    sec_cat_hits = int(by_task["task_a_disclosure"]["secondary"].get("majority_count", 0)) + int(
        by_task["task_c_regulatory_grounding"]["secondary"].get("majority_count", 0)
    )
    sec_cat_maj = round(100.0 * sec_cat_hits / n_sec_cat, 2) if n_sec_cat else 0.0
    sec_cat_model_scores: list[tuple[str, float]] = []
    for r in metrics_rows:
        bt = r.get("by_task") or {}
        if "task_a_disclosure" in bt and "task_c_regulatory_grounding" in bt and n_sec_cat:
            hits_m = (
                (float(bt["task_a_disclosure"]["secondary_agreement_pct"]) / 100.0) * len(ta)
                + (float(bt["task_c_regulatory_grounding"]["secondary_agreement_pct"]) / 100.0) * len(tc)
            )
            sec_cat_model_scores.append((str(r["run_label"]), round(100.0 * hits_m / n_sec_cat, 2)))
    if sec_cat_model_scores and n_sec_cat:
        best_sc_run, best_sc_pct = max(sec_cat_model_scores, key=lambda x: x[1])
        lo_s, hi_s = wilson_ci_95((best_sc_pct / 100.0) * n_sec_cat, n_sec_cat)
        sc_hw = round((hi_s - lo_s) / 2.0, 2)
        sc_at_floor = bool(best_sc_pct <= sec_cat_maj + sc_hw)
    else:
        best_sc_run, best_sc_pct, sc_hw, sc_at_floor = None, 0.0, 0.0, True

    ov_threshold = round(ov_prim_maj + ov_hw, 2)
    ov_margin_over_threshold = round(float(best_ov_pct) - ov_threshold, 2)
    if ov_at_floor:
        ov_margin_interp = (
            f"at floor — best model ({best_ov_pct:.2f}%) does not exceed majority baseline "
            f"({ov_prim_maj:.2f}%) plus Wilson 95% CI half-width ({ov_hw:.2f} pp; threshold {ov_threshold:.2f}%)."
        )
    elif ov_margin_over_threshold <= 3.0:
        ov_margin_interp = (
            f"marginal — best model ({best_ov_pct:.2f}%) clears the majority baseline ({ov_prim_maj:.2f}%) "
            f"plus Wilson 95% CI half-width ({ov_hw:.2f} pp; threshold {ov_threshold:.2f}%) by only "
            f"{ov_margin_over_threshold:.2f} pp, and is a task-weighted average including two at-floor components."
        )
    else:
        ov_margin_interp = (
            f"clears majority baseline ({ov_prim_maj:.2f}%) plus Wilson 95% CI half-width "
            f"({ov_hw:.2f} pp; threshold {ov_threshold:.2f}%) by {ov_margin_over_threshold:.2f} pp."
        )

    return {
        "overall": {
            "primary": {
                "n": n_all,
                "majority_count": ov_prim_hits,
                "majority_pct": ov_prim_maj,
                "best_model_run": best_ov_run,
                "best_model_pct": round(float(best_ov_pct), 2),
                "best_model_wilson_half_width_pp": ov_hw,
                "at_floor": ov_at_floor,
                "includes_at_floor_components": at_floor_prim_tasks,
                "threshold_pct": ov_threshold,
                "margin_over_threshold_pp": ov_margin_over_threshold,
                "margin_interpretation": ov_margin_interp,
            },
            "secondary_categorical_only": {
                "n": n_sec_cat,
                "majority_count": sec_cat_hits,
                "majority_pct": sec_cat_maj,
                "best_model_run": best_sc_run,
                "best_model_pct": round(float(best_sc_pct), 2),
                "best_model_wilson_half_width_pp": sc_hw,
                "at_floor": sc_at_floor,
                "note": "Covers Task A event_type (n=28) and Task C source_document (n=8); Task B blocking_gates is multi-label Jaccard.",
            },
        },
        "by_task": by_task,
    }


def compute_task_b_attention_rule_pct(
    report_dir: Path,
    run_label: str,
    corpus_dir: Path,
) -> tuple[float | None, int]:
    """Compute additive Task B `attention_label_matches_rule` % from existing preds_*.jsonl and test.jsonl."""
    preds_file = report_dir / f"preds_{run_label}.jsonl"
    test_file = corpus_dir / "test.jsonl"
    if not preds_file.exists() or not test_file.exists():
        return None, 0

    test_by_id = {
        r["example_id"]: r
        for r in (json.loads(l) for l in test_file.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    preds = [json.loads(l) for l in preds_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    tb_preds = [
        p
        for p in preds
        if (p.get("task_type") or (test_by_id.get(p["example_id"]) or {}).get("task_type"))
        == "task_b_watchtower_triage"
    ]
    if not tb_preds:
        return None, 0

    hits = 0
    for pred in tb_preds:
        test_item = test_by_id.get(pred["example_id"])
        if test_item is None:
            continue
        expected_lbl = derive_expected_attention_label(
            test_item["messages"][1]["content"],
            test_item.get("expected_metadata"),
        )
        parsed = pred.get("parsed_output")
        if expected_lbl is not None and isinstance(parsed, dict) and parsed.get("attention_label") == expected_lbl:
            hits += 1
    return round(100.0 * hits / len(tb_preds), 2), len(tb_preds)


def compute_retained_teacher_attention_rule_failures(corpus_dir: Path) -> dict[str, int] | None:
    """Diagnostic count of how many of the 328 retained teacher traces fail `attention_label_matches_rule`."""
    raw_path = corpus_dir / "raw_corpus.jsonl"
    teacher_path = corpus_dir / "teacher_raw_responses.jsonl"
    if not raw_path.exists() or not teacher_path.exists():
        return None
    raw_by_id = {
        r["example_id"]: r
        for r in (json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    teacher_rows = [
        json.loads(l) for l in teacher_path.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    total_retained = 0
    tb_retained = 0
    tb_failed = 0
    for rec in teacher_rows:
        if not rec.get("verifier_passed"):
            continue
        total_retained += 1
        if rec.get("task_type") != "task_b_watchtower_triage":
            continue
        tb_retained += 1
        raw_ex = raw_by_id.get(rec["example_id"])
        if raw_ex is None:
            continue
        expected_lbl = derive_expected_attention_label(
            raw_ex["user_prompt"], raw_ex.get("expected_metadata")
        )
        parsed = rec.get("parsed_output") or {}
        if expected_lbl is not None and parsed.get("attention_label") != expected_lbl:
            tb_failed += 1
    return {
        "total_retained": total_retained,
        "task_b_retained": tb_retained,
        "task_b_failed_rule": tb_failed,
    }


DIVERGENCE_CLASS_1 = "undetermined_pending_precedence_decision"
DIVERGENCE_CLASS_2 = "explained_by_else_branch_notation_ambiguity"
DIVERGENCE_CLASS_3 = "teacher_error_under_any_reading"
DIVERGENCE_BREAKDOWN_FILENAME = "task_b_attention_divergence_breakdown.json"


def classify_task_b_attention_divergences(
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    report_dir: Path | None = None,
    write_report: bool = False,
) -> dict[str, Any] | None:
    """Classify every retained Task B teacher trace where `gold_output.attention_label`
    diverges from `derive_expected_attention_label` (`prompts.py:46` composite rule).

    Exact three-class definition:
      B   = derive_expected_attention_label(...)  # prompts.py:46 composite as implemented
      A   = record["report_label"]                # gate-wins reading (Option A)
      raw = record["raw_attention_label"], reconstructed via watchtower.py:1904-1906 when null

      class 1: gold == A                    -> "undetermined_pending_precedence_decision"
      class 2: gold != A and gold == raw    -> "explained_by_else_branch_notation_ambiguity"
      class 3: otherwise                    -> "teacher_error_under_any_reading"
    """
    raw_path = corpus_dir / "raw_corpus.jsonl"
    teacher_path = corpus_dir / "teacher_raw_responses.jsonl"
    if not raw_path.exists() or not teacher_path.exists():
        return None

    raw_by_id = {
        r["example_id"]: r
        for r in (json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    teacher_rows = [
        json.loads(l) for l in teacher_path.read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    classes = (DIVERGENCE_CLASS_1, DIVERGENCE_CLASS_2, DIVERGENCE_CLASS_3)
    class_counts: dict[str, int] = {c: 0 for c in classes}
    overall_splits: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    by_class_splits: dict[str, dict[str, int]] = {
        c: {"train": 0, "val": 0, "test": 0} for c in classes
    }
    example_ids_by_class: dict[str, list[str]] = {c: [] for c in classes}
    traces: list[dict[str, Any]] = []

    total_retained = 0
    tb_retained = 0
    for rec in teacher_rows:
        if not rec.get("verifier_passed"):
            continue
        total_retained += 1
        if rec.get("task_type") != "task_b_watchtower_triage":
            continue
        tb_retained += 1
        ex_id = str(rec["example_id"])
        raw_ex = raw_by_id.get(ex_id)
        if raw_ex is None:
            continue

        src_text = raw_ex["user_prompt"]
        parsed_src, _ = extract_json_object(src_text)
        src_obj = parsed_src if isinstance(parsed_src, dict) else {}
        score = int((src_obj.get("attention_score") or {}).get("total", 0))
        raw_in = src_obj.get("raw_attention_label")
        raw_recon = (
            str(raw_in)
            if raw_in in {"HIGH_ATTENTION", "WATCH", "NORMAL"}
            else ("HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL")
        )
        opt_a = src_obj.get("report_label")
        opt_b = derive_expected_attention_label(src_text, raw_ex.get("expected_metadata"))
        gold = (rec.get("parsed_output") or {}).get("attention_label")

        if opt_b is None or gold == opt_b:
            continue

        if gold == opt_a:
            cls = DIVERGENCE_CLASS_1
        elif gold != opt_a and gold == raw_recon:
            cls = DIVERGENCE_CLASS_2
        else:
            cls = DIVERGENCE_CLASS_3

        split = str(rec.get("split", "unknown"))
        class_counts[cls] += 1
        overall_splits[split] = overall_splits.get(split, 0) + 1
        by_class_splits[cls][split] = by_class_splits[cls].get(split, 0) + 1
        example_ids_by_class[cls].append(ex_id)
        traces.append(
            {
                "example_id": ex_id,
                "split": split,
                "trading_code": src_obj.get("trading_code"),
                "score": score,
                "raw_attention_label_in_record": raw_in,
                "raw_attention_label_reconstructed": raw_recon,
                "option_a_report_label": opt_a,
                "option_b_prompt_composite": opt_b,
                "teacher_gold": gold,
                "divergence_class": cls,
            }
        )

    result: dict[str, Any] = {
        "total_retained_traces": total_retained,
        "total_retained_task_b_traces": tb_retained,
        "total_divergent": sum(class_counts.values()),
        "definitions": {
            "B": "derive_expected_attention_label(...) — prompts.py:46 composite as implemented",
            "A": "record.report_label — gate-wins reading (Option A / watchtower.py:_classify)",
            "raw": "record.raw_attention_label, reconstructed via watchtower.py:1904-1906 when null",
            DIVERGENCE_CLASS_1: "gold == A",
            DIVERGENCE_CLASS_2: "gold != A and gold == raw",
            DIVERGENCE_CLASS_3: "otherwise (matches neither A, B, nor raw)",
        },
        "class_counts": class_counts,
        "per_split_counts": {
            "overall": overall_splits,
            "by_class": by_class_splits,
        },
        "example_ids_by_class": example_ids_by_class,
        "traces": traces,
    }
    if write_report:
        out_dir = report_dir or (REPO_ROOT / "reports" / "llm_distillation")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / DIVERGENCE_BREAKDOWN_FILENAME).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return result


TASK_B_RULE_CONFORMITY_SEMANTICS = (
    "Measures conformity to the prompts.py:46 composite rule (with watchtower.py:1904-1906 "
    "raw_attention_label reconstruction for legacy v0.1.0/v0.2.0 records), NOT semantic correctness; "
    "watchtower.py reports raw_attention_label and report_label side by side and establishes no "
    "precedence between them."
)


def append_additive_diagnostics_to_metrics(
    report_dir: Path,
    *,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Additively append diagnostic fields to existing `metrics_*.json` files without altering
    any pre-existing keys or values.
    """
    metric_files = sorted(report_dir.glob("metrics_*.json"))
    loaded: list[tuple[Path, dict[str, Any]]] = [
        (p, json.loads(p.read_text(encoding="utf-8"))) for p in metric_files
    ]
    # Ensure task_b_attention_label_matches_rule_pct is computed before baseline evaluation.
    for _, data in loaded:
        if "task_b_attention_label_matches_rule_pct" not in data:
            attn_rule_pct, _ = compute_task_b_attention_rule_pct(
                report_dir, str(data["run_label"]), corpus_dir
            )
            data["task_b_attention_label_matches_rule_pct"] = attn_rule_pct

    rows = [d for _, d in loaded]
    baselines = compute_majority_baselines(corpus_dir, rows)

    updated_rows: list[dict[str, Any]] = []
    for path, data in loaded:
        existing_text = path.read_text(encoding="utf-8")
        attn_rule_pct, _ = compute_task_b_attention_rule_pct(
            report_dir, str(data["run_label"]), corpus_dir
        )
        # Strictly additive: never mutate any pre-existing metric value, and skip disk write if unchanged.
        data["majority_baselines"] = baselines
        data["task_b_attention_label_matches_rule_pct"] = attn_rule_pct
        data["task_b_attention_label_matches_rule_semantics"] = TASK_B_RULE_CONFORMITY_SEMANTICS
        rendered = json.dumps(data, indent=2, ensure_ascii=False)
        if rendered != existing_text:
            path.write_text(rendered, encoding="utf-8")
        updated_rows.append(data)
    return updated_rows, baselines


def render_comparison_markdown(
    report_dir: Path,
    *,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    repo_root: Path = REPO_ROOT,
) -> Path:
    rows, baselines = append_additive_diagnostics_to_metrics(report_dir, corpus_dir=corpus_dir)
    # Stable display order: zeroshot floor -> constrained/few-shot fair baselines -> distilled student
    def _sort_key(r: dict[str, Any]) -> tuple[int, str]:
        lb = str(r.get("run_label", ""))
        if "zeroshot" in lb:
            return (0, lb)
        if "distilled" in lb:
            return (2, lb)
        return (1, lb)

    rows.sort(key=_sort_key)
    overlap = compute_split_overlap(corpus_dir=corpus_dir, repo_root=repo_root)
    has_fair_baseline = any(
        "zeroshot" not in str(r.get("run_label", "")) and "distilled" not in str(r.get("run_label", ""))
        for r in rows
    )

    ov_tickers = ", ".join(overlap["cross_task_ticker_overlap"]) if overlap["cross_task_ticker_overlap"] else "none"
    hygiene_line = (
        f"Data-hygiene audit (computed directly from `train.jsonl`, `val.jsonl`, `test.jsonl`): "
        f"**{overlap['document_chunk_overlap_count']}** document/chunk `group_key` overlaps and "
        f"**{overlap['within_task_ticker_overlap_count']}** within-task ticker overlaps with train/val; "
        f"cross-task ticker overlap is **{overlap['cross_task_ticker_overlap_count']}** of "
        f"**{overlap['distinct_test_tickers']}** distinct test tickers (`{ov_tickers}`)."
    )

    def _task_b_gate_pct(row: dict[str, Any]) -> tuple[float | None, int]:
        gp = row.get("task_b_gates_populated_pct")
        tb_n = int(row.get("task_b_n") or ((row.get("by_task") or {}).get("task_b_watchtower_triage") or {}).get("n", 0))
        if gp is not None:
            return float(gp), tb_n
        preds_file = report_dir / f"preds_{row['run_label']}.jsonl"
        if not preds_file.exists():
            return None, tb_n
        preds = [json.loads(l) for l in preds_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        tb = [p for p in preds if p["task_type"] == "task_b_watchtower_triage"]
        if not tb:
            return None, 0
        hits = sum(1 for p in tb if bool((p.get("parsed_output") or {}).get("blocking_gates")))
        return round(100.0 * hits / len(tb), 2), len(tb)

    ov_bl = baselines.get("overall") or {}
    ov_prim_bl = ov_bl.get("primary") or {}
    ov_sec_cat_bl = ov_bl.get("secondary_categorical_only") or {}
    ov_n = int(ov_prim_bl.get("n", rows[0]["n"] if rows else 0))
    tb_rule_bl = (
        ((baselines.get("by_task") or {}).get("task_b_watchtower_triage") or {}).get(
            "attention_label_prompt_rule_conformity"
        )
        or {}
    )
    tb_rule_at_floor_tag = " `[AT FLOOR]`" if tb_rule_bl.get("at_floor") else ""

    lines = [
        "# DSE Watchtower LLM Distillation Benchmark",
        "",
        hygiene_line,
        "",
        "## Overall Results (`test.jsonl`, Wilson 95% CIs)",
        "",
        "| Model Run | N | Verifier Conformity % [95% CI] | Schema Valid % [95% CI] | Ticker/Doc Valid % [95% CI] | Num/Date Grounded % [95% CI] | Evidence Grounded % [95% CI] | Safety (No Buy/Sell) % [95% CI] | Gate Populated % (Task B) [95% CI] | Task B Prompt-Rule Conformity % [95% CI] | Teacher Agreement (Primary) [95% CI] | Teacher Agreement (Secondary) [95% CI] | Mean Latency (ms) | p95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if ov_prim_bl:
        ov_sec_cell = (
            f"{fmt_pct_ci(ov_sec_cat_bl['majority_pct'], int(ov_sec_cat_bl['n']))} (cat. n={ov_sec_cat_bl['n']})"
            if ov_sec_cat_bl.get("n")
            else "n/a"
        )
        if tb_rule_bl.get("n"):
            tb_rule_flag = " **`[AT FLOOR]`**" if tb_rule_bl.get("at_floor") else ""
            ov_rule_bl_cell = (
                f"{fmt_pct_ci(tb_rule_bl['majority_pct'], int(tb_rule_bl['n']))} (`{tb_rule_bl['majority_class']}`){tb_rule_flag}"
            )
        else:
            ov_rule_bl_cell = "n/a"
        lines.append(
            f"| *`majority_class_baseline` (constant predictor)* | {ov_n} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | {ov_rule_bl_cell} | "
            f"**{fmt_pct_ci(ov_prim_bl['majority_pct'], ov_n)}** | {ov_sec_cell} | n/a | n/a |"
        )

    for r in rows:
        n = int(r["n"])
        gp_pct, tb_n = _task_b_gate_pct(r)
        gp_cell = fmt_pct_ci(gp_pct, tb_n) if gp_pct is not None and tb_n > 0 else "n/a"
        ar_pct = r.get("task_b_attention_label_matches_rule_pct")
        ar_cell = (
            f"{fmt_pct_ci(float(ar_pct), tb_n)}{tb_rule_at_floor_tag}"
            if ar_pct is not None and tb_n > 0
            else "n/a"
        )
        lines.append(
            f"| `{r['run_label']}` (`{r['model_name']}`) | {n} | "
            f"**{fmt_pct_ci(r['overall_verifier_pass_pct'], n)}** | "
            f"{fmt_pct_ci(r['schema_valid_pct'], n)} | "
            f"{fmt_pct_ci(r['ticker_doc_valid_pct'], n)} | "
            f"{fmt_pct_ci(r['numeric_date_grounded_pct'], n)} | "
            f"{fmt_pct_ci(r['evidence_grounded_pct'], n)} | "
            f"{fmt_pct_ci(r['safety_invariant_pass_pct'], n)} | "
            f"{gp_cell} | "
            f"{ar_cell} | "
            f"{fmt_pct_ci(r['primary_agreement_pct'], n)} | "
            f"{fmt_pct_ci(r['secondary_agreement_pct'], n)} | "
            f"{r['mean_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} |"
        )

    div_breakdown = classify_task_b_attention_divergences(
        corpus_dir, report_dir=report_dir, write_report=True
    )
    if div_breakdown:
        cc = div_breakdown["class_counts"]
        sp = div_breakdown["per_split_counts"]["by_class"]
        c1, c2, c3 = (
            cc[DIVERGENCE_CLASS_1],
            cc[DIVERGENCE_CLASS_2],
            cc[DIVERGENCE_CLASS_3],
        )
        c1s, c2s, c3s = (
            sp[DIVERGENCE_CLASS_1],
            sp[DIVERGENCE_CLASS_2],
            sp[DIVERGENCE_CLASS_3],
        )
        teacher_rule_note = (
            f" Across all {div_breakdown['total_retained_traces']} retained teacher traces, "
            f"**{div_breakdown['total_divergent']} of {div_breakdown['total_retained_task_b_traces']}** "
            f"retained Task B traces (14 train / 3 val / 5 test) diverge from the `prompts.py:46` composite, "
            f"falling into three classes (`{DIVERGENCE_BREAKDOWN_FILENAME}`): "
            f"**{c1}** `{DIVERGENCE_CLASS_1}` ({c1s['train']} train / {c1s['val']} val / {c1s['test']} test), "
            f"**{c2}** `{DIVERGENCE_CLASS_2}` ({c2s['train']} train / {c2s['val']} val / {c2s['test']} test), and "
            f"**{c3}** `{DIVERGENCE_CLASS_3}` ({c3s['train']} train / {c3s['val']} val / {c3s['test']} test, e.g. `task_b_0019` emitting `HIGH_ATTENTION` at `score = 4` when `watchtower.py:1905` requires `score >= 8`). "
            f"Class 3 alone establishes that the teacher is demonstrably unreliable on Task B `attention_label`, while classes 1 and 2 remain open under the two sub-questions in `docs/KNOWN_LIMITATIONS.md` (2026-12-08)."
        )
    else:
        teacher_rule_note = ""

    lines.extend(
        [
            "",
            "> **Metric caveats (read before interpreting):**",
            "> 1. **Verifier Conformity % is circular as an accuracy claim:** it is scored by the *same* deterministic verifier (`verifier.verify_output`) that filtered the 328/351 teacher traces used to train the student, so it measures conformity to the training filter rather than independent correctness.",
            "> 2. **Teacher Agreement (Primary / Secondary) is teacher fidelity, not human-adjudicated accuracy:** reference outputs are verifier-filtered Gemini teacher generations (no human-adjudicated gold set exists in this pipeline yet).",
            "> 3. **Zero-shot baseline interpretation:** `qwen3_4b_zeroshot` is an **unprompted-format floor** (its Task B collapse of 8.7% is driven by schema non-compliance, not purely reasoning failure). Compare `qwen3_4b_distilled` against the schema-constrained / few-shot base `qwen3:4b` row to isolate genuine distillation gains beyond formatting."
            if has_fair_baseline
            else "> 3. **Zero-shot baseline warning:** No few-shot or schema-constrained baseline row is present yet; `qwen3_4b_zeroshot` is an unprompted-format floor, so `39.0% -> 91.5%` must NOT be presented as a pure distillation effect.",
            "> 4. **Empty gate list caveat (`Gate Populated %`):** A schema-valid Task B triage answer with `blocking_gates: []` counted as full conformity under the frozen 328/351 training filter (which is why `qwen3_4b_constrained_1shot` scores 100.0% Task B Verifier Conformity despite 0.0% Gate Populated). `gates_populated` is reported additively here without altering the frozen filter's pass/fail semantics.",
            f"> 5. **At-floor metrics & marginal overall Primary average warning:** Overall `Teacher Agreement (Primary)` (`84.75%` distilled vs. `74.58%` trivial majority-class floor + `9.15 pp` Wilson 95% CI half-width = `83.73%`) clears the threshold by only **1.02 pp (marginal)**, and is a **task-weighted average that includes two at-floor components** — Task B `attention_label` (`78.3%` majority floor; `[AT FLOOR]`) and Task C `answerable_from_excerpt` (`75.0%` majority floor at `n = 8`; `[AT FLOOR]`) — where **no model demonstrates skill above a constant predictor**. Reporting overall Primary agreement without its floor overstates demonstrated capability.",
            f"> 6. **Task B `attention_label` prompt-rule conformity (not correctness, and also at floor as a model metric):** `Task B Prompt-Rule Conformity %` (`task_b_attention_label_matches_rule_pct`) measures conformity to the `prompts.py:46` composite rule (reconstructing legacy `raw_attention_label=None` via `watchtower.py:1904-1906`), **not** semantic correctness — `watchtower.py` reports `raw_attention_label` and `report_label` side by side and establishes no precedence between them. Because the derived rule target is 20/23 `DATA_ISSUE`, a constant `'always DATA_ISSUE'` predictor scores **87.0%** (identical to `qwen3_4b_distilled`'s `87.0%`, with `qwen3_4b_constrained_1shot` at `91.3%`; **`at_floor: true`**), so this diagnostic is also at its floor as a model metric; its value lies in **flagging target inconsistency rather than in ranking models**.{teacher_rule_note}",
            "",
            "## Per-Task Breakdown (Wilson 95% CIs; note small per-task `n`)",
            "",
            "| Model Run | Task | n | Verifier Conformity % [95% CI] | Schema Valid % [95% CI] | Num/Date Grounded % [95% CI] | Gate Populated % [95% CI] | Task B Prompt-Rule Conformity % [95% CI] | Teacher Agreement (Primary) [95% CI] | Teacher Agreement (Secondary) [95% CI] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    by_task_bl = baselines.get("by_task") or {}
    task_names = sorted(
        {tname for r in rows for tname in (r.get("by_task") or {}).keys()}
        | set(by_task_bl.keys())
    )
    for tname in task_names:
        tbl = by_task_bl.get(tname) or {}
        p_bl = tbl.get("primary") or {}
        s_bl = tbl.get("secondary") or {}
        r_bl = tbl.get("attention_label_prompt_rule_conformity") or {}
        tn = int(p_bl.get("n", 0))
        if tn > 0:
            p_flag = " **`[AT FLOOR]`**" if p_bl.get("at_floor") else ""
            p_cell = f"{fmt_pct_ci(p_bl['majority_pct'], tn)} (`{p_bl['majority_class']}`){p_flag}"
            if s_bl.get("majority_pct") is not None:
                s_flag = " **`[AT FLOOR]`**" if s_bl.get("at_floor") else ""
                s_cell = f"{fmt_pct_ci(s_bl['majority_pct'], tn)}{s_flag}"
            else:
                s_cell = "n/a (multi-label)"
            if r_bl.get("n"):
                r_flag = " **`[AT FLOOR]`**" if r_bl.get("at_floor") else ""
                r_bl_cell = f"{fmt_pct_ci(r_bl['majority_pct'], int(r_bl['n']))} (`{r_bl['majority_class']}`){r_flag}"
            else:
                r_bl_cell = "n/a"
            lines.append(
                f"| *`majority_class_baseline` (constant)* | `{tname}` | {tn} | n/a | n/a | n/a | n/a | {r_bl_cell} | {p_cell} | {s_cell} |"
            )

        for r in rows:
            td = (r.get("by_task") or {}).get(tname)
            if not td:
                continue
            sn = int(td["n"])
            gp_pct_overall, _ = _task_b_gate_pct(r)
            if tname == "task_b_watchtower_triage":
                t_gp = td.get("gates_populated_pct")
                if t_gp is None:
                    t_gp = gp_pct_overall
                t_gp_cell = fmt_pct_ci(float(t_gp), sn) if t_gp is not None else "n/a"
                ar_pct = r.get("task_b_attention_label_matches_rule_pct")
                t_ar_cell = (
                    f"{fmt_pct_ci(float(ar_pct), sn)}{tb_rule_at_floor_tag}"
                    if ar_pct is not None
                    else "n/a"
                )
            else:
                t_gp_cell = "n/a"
                t_ar_cell = "n/a"

            p_at_floor = " `[AT FLOOR]`" if p_bl.get("at_floor") else ""
            s_at_floor = " `[AT FLOOR]`" if s_bl.get("at_floor") else ""
            lines.append(
                f"| `{r['run_label']}` | `{tname}` | {sn} | "
                f"{fmt_pct_ci(td['verifier_pass_pct'], sn)} | "
                f"{fmt_pct_ci(td['schema_valid_pct'], sn)} | "
                f"{fmt_pct_ci(td['numeric_date_grounded_pct'], sn)} | "
                f"{t_gp_cell} | "
                f"{t_ar_cell} | "
                f"{fmt_pct_ci(td['primary_agreement_pct'], sn)}{p_at_floor} | "
                f"{fmt_pct_ci(td['secondary_agreement_pct'], sn)}{s_at_floor} |"
            )

    lines.append("")
    lines.append(
        "*Note: `[AT FLOOR]` marks metrics where the best model does not exceed the constant majority-class baseline by more than its Wilson 95% CI half-width — **no model demonstrates skill above a constant predictor** on Task B `attention_label` Teacher Agreement (`78.3%` floor), Task B Prompt-Rule Conformity (`87.0%` floor), or Task C `answerable_from_excerpt` (`75.0%` floor at `n = 8`). Task C (`n = 8`) also has Wilson 95% CIs roughly ±25–30 pp wide and is statistically underpowered on its own.*"
    )

    filter_report_path = report_dir / "distillation_filter_report.json"
    if filter_report_path.exists():
        fr = json.loads(filter_report_path.read_text(encoding="utf-8"))
        by_model = fr.get("by_model") or {}
        teacher_str = ", ".join(f"`{m}` ({cnt} generations)" for m, cnt in sorted(by_model.items()))
        lines.extend(
            [
                "",
                "## Teacher Provenance & Verifier-Filtering Statistics (Before Student Training)",
                "",
                f"- Teacher models used: {teacher_str or 'unknown'}",
                f"- Total raw teacher generations audited: **{fr.get('total_cached', 0)}**",
                f"- Verifier-passed (kept for distillation): **{fr.get('total_passed', 0)}** ({fr.get('teacher_pass_rate_pct', 0.0):.2f}%)",
                f"- Rejected by deterministic verifier: **{fr.get('total_rejected', 0)}**",
                f"- Exported verified split sizes: `{fr.get('exported_counts', {})}`",
                f"- Violation breakdown: `{fr.get('violation_counts', {})}`",
            ]
        )

    from .adjudication import (
        HUMAN_GOLD_METRICS_FILENAME,
        render_human_gold_markdown,
        render_pending_human_gold_markdown,
    )

    human_gold_path = report_dir / HUMAN_GOLD_METRICS_FILENAME
    lines.append("")
    if human_gold_path.exists():
        hg_report = json.loads(human_gold_path.read_text(encoding="utf-8"))
        lines.append(render_human_gold_markdown(hg_report))
    else:
        lines.append(render_pending_human_gold_markdown())

    md_path = report_dir / "benchmark_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate local Ollama student model on held-out test set.")
    parser.add_argument("--model", help="Ollama model name, e.g. qwen3:4b")
    parser.add_argument("--label", help="Run label, e.g. qwen3_4b_zeroshot")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help=(
            "Directory for preds_<label>.jsonl, metrics_<label>.json, and benchmark_summary.md "
            "(default: reports/llm_distillation). Pass reports/llm_distillation/seed_variance "
            "for seed runs so the additive pass runs inside the quarantine directory."
        ),
    )
    parser.add_argument(
        "--no-think-flag",
        action="store_true",
        help=(
            "Omit Ollama think=false API field (for custom Modelfile templates). Not the "
            "configuration the frozen benchmark was scored under: seed runs scored with it "
            "are excluded by seed_variance R10."
        ),
    )
    parser.add_argument(
        "--schema-constrained",
        action="store_true",
        help="Pass strict Pydantic JSON schema grammar to Ollama structured outputs",
    )
    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Prepend 1 deterministic verified train.jsonl exemplar per task",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Regenerate benchmark_summary.md from existing metrics_*.json without running inference",
    )
    args = parser.parse_args(argv)

    if args.render_only:
        target_report_dir = (
            args.report_dir
            if args.report_dir is not None
            else (REPO_ROOT / "reports" / "llm_distillation")
        )
        md = render_comparison_markdown(target_report_dir, repo_root=REPO_ROOT)
        print(f"Regenerated {md}")
        return

    if not args.model or not args.label:
        parser.error("--model and --label are required unless --render-only is set")

    summary = evaluate_ollama_model(
        model_name=args.model,
        run_label=args.label,
        repo_root=REPO_ROOT,
        report_dir=args.report_dir,
        max_items=args.max_items,
        disable_thinking=not args.no_think_flag,
        schema_constrained=args.schema_constrained,
        few_shot=args.few_shot,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
