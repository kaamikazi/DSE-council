"""Blind human-adjudication worksheet builder and human-gold scoring harness.

Re-scoped (Change 3) so the human operator adjudicates only fields that carry genuine
semantic or output-quality judgment:
  - REMOVED: `task_b_watchtower_triage.attention_label` (mechanically derivable from
    `watchtower.py` + `prompts.py` and checked deterministically by
    `verifier.py:attention_label_matches_rule`).
  - KEPT reference fields (Pass 1, strictly blind from `source_text` only):
      * task_a_disclosure:           is_dse_listed_event, event_type, trading_code
      * task_b_watchtower_triage:    blocking_gates (list)
      * task_c_regulatory_grounding: answerable_from_excerpt (completeness only; n=8
                                     with 75% majority floor), source_document
  - ADDED ordinal output-quality fields (Pass 2, scale: correct | partially_correct |
    incorrect, rated per system across teacher + 3 model runs, plus adjudicator_notes):
      * task_a_disclosure:           evidence_spans_quality
      * task_b_watchtower_triage:    key_observed_metrics_quality,
                                     required_operator_actions_quality,
                                     operator_briefing_quality
      * task_c_regulatory_grounding: cited_clauses_quality

HARD CONSTRAINTS:
  - `build_worksheet()` emits strictly BLANK fields for all 59 test items.
  - Blinding: NO teacher `gold_output`, NO model prediction, and NO hint derived from
    them is ever written to the worksheet outside `source_text`.
  - `score_against_human_gold()` refuses to run (`IncompleteAdjudicationError`) if any
    reference field, ordinal quality slot, or `confidence` value is empty or invalid.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, get_args

from .corpus_builder import DEFAULT_OUTPUT_DIR, REPO_ROOT
from .eval_harness import (
    compute_majority_baselines,
    compute_task_b_attention_rule_pct,
    fmt_pct_ci,
    wilson_ci_95,
)
from .schemas import WATCHTOWER_GATE_CODES, EventType, TaskType
from .verifier import load_valid_trading_codes

DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "llm_distillation"
WORKSHEET_FILENAME = "human_adjudication_worksheet.jsonl"
INSTRUCTIONS_FILENAME = "ADJUDICATION_INSTRUCTIONS.md"
HUMAN_GOLD_METRICS_FILENAME = "human_gold_metrics.json"

ALLOWED_EVENT_TYPES: tuple[str, ...] = tuple(get_args(EventType))
ALLOWED_GATE_CODES: tuple[str, ...] = tuple(sorted(WATCHTOWER_GATE_CODES))
ALLOWED_CONFIDENCE_LEVELS: tuple[str, ...] = ("high", "medium", "low")
ALLOWED_ORDINAL_RATINGS: tuple[str, ...] = ("correct", "partially_correct", "incorrect")

DEFAULT_RUN_LABELS: tuple[str, ...] = (
    "qwen3_4b_zeroshot",
    "qwen3_4b_constrained_1shot",
    "qwen3_4b_distilled",
)
ORDINAL_RATED_SYSTEMS: tuple[str, ...] = ("teacher",) + DEFAULT_RUN_LABELS

COMMON_WORKSHEET_KEYS: tuple[str, ...] = (
    "example_id",
    "task_type",
    "source_text",
    "adjudicator_notes",
    "confidence",
)

# Reference fields adjudicated strictly blind from source_text (Pass 1).
# Note: task_b attention_label is intentionally REMOVED (checked deterministically in verifier.py).
TASK_SEMANTIC_FIELDS: dict[str, tuple[str, ...]] = {
    "task_a_disclosure": ("is_dse_listed_event", "event_type", "trading_code"),
    "task_b_watchtower_triage": ("blocking_gates",),
    "task_c_regulatory_grounding": ("answerable_from_excerpt", "source_document"),
}

# Ordinal output-quality fields (Pass 2; scale: correct / partially_correct / incorrect).
TASK_ORDINAL_QUALITY_FIELDS: dict[str, tuple[str, ...]] = {
    "task_a_disclosure": ("evidence_spans_quality",),
    "task_b_watchtower_triage": (
        "key_observed_metrics_quality",
        "required_operator_actions_quality",
        "operator_briefing_quality",
    ),
    "task_c_regulatory_grounding": ("cited_clauses_quality",),
}

# Categorical reference fields scored with Cohen's kappa (task_b blocking_gates is multi-label Jaccard).
TASK_CATEGORICAL_FIELDS: dict[str, tuple[str, ...]] = {
    "task_a_disclosure": ("is_dse_listed_event", "event_type", "trading_code"),
    "task_c_regulatory_grounding": ("answerable_from_excerpt", "source_document"),
}

EXPECTED_WORKSHEET_KEYS_BY_TASK: dict[str, frozenset[str]] = {
    task: frozenset(COMMON_WORKSHEET_KEYS + TASK_SEMANTIC_FIELDS[task] + TASK_ORDINAL_QUALITY_FIELDS[task])
    for task in TASK_SEMANTIC_FIELDS
}


class IncompleteAdjudicationError(ValueError):
    """Raised when `score_against_human_gold()` is invoked on an incomplete or invalid worksheet."""


def _empty_ordinal_map() -> dict[str, str]:
    return {sys_name: "" for sys_name in ORDINAL_RATED_SYSTEMS}


def _blank_row_for_test_item(test_row: dict[str, Any]) -> dict[str, Any]:
    """Construct a strictly blind, blank adjudication row from a test.jsonl record.

    Reads ONLY `example_id`, `task_type`, and the user prompt (`messages[1]["content"]`).
    Never inspects `gold_output`, `expected_metadata`, or any model prediction.
    """
    task_type: TaskType = test_row["task_type"]
    user_messages = [m for m in test_row["messages"] if m.get("role") == "user"]
    if not user_messages:
        raise ValueError(f"Missing user message in test item {test_row.get('example_id')}")
    source_text = str(user_messages[0]["content"])

    row: dict[str, Any] = {
        "example_id": str(test_row["example_id"]),
        "task_type": task_type,
        "source_text": source_text,
    }
    if task_type == "task_a_disclosure":
        row["is_dse_listed_event"] = None
        row["event_type"] = ""
        row["trading_code"] = ""
        row["evidence_spans_quality"] = _empty_ordinal_map()
    elif task_type == "task_b_watchtower_triage":
        row["blocking_gates"] = []
        row["key_observed_metrics_quality"] = _empty_ordinal_map()
        row["required_operator_actions_quality"] = _empty_ordinal_map()
        row["operator_briefing_quality"] = _empty_ordinal_map()
    elif task_type == "task_c_regulatory_grounding":
        row["answerable_from_excerpt"] = None
        row["source_document"] = ""
        row["cited_clauses_quality"] = _empty_ordinal_map()
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    row["adjudicator_notes"] = ""
    row["confidence"] = ""
    return row


def render_adjudication_instructions(
    *,
    n_total: int,
    counts_by_task: dict[str, int],
    n_valid_codes: int,
) -> str:
    """Render companion human adjudication instructions with enums sourced directly from schemas.py."""
    event_list = "\n".join(f"  - `{v}`" for v in ALLOWED_EVENT_TYPES)
    gate_list = "\n".join(f"  - `{v}`" for v in ALLOWED_GATE_CODES)
    conf_list = " | ".join(f"`{v}`" for v in ALLOWED_CONFIDENCE_LEVELS)
    ord_list = " | ".join(f"`{v}`" for v in ALLOWED_ORDINAL_RATINGS)
    sys_list = ", ".join(f"`{s}`" for s in ORDINAL_RATED_SYSTEMS)

    return "\n".join(
        [
            "# Blind Human Adjudication Instructions (`test.jsonl`, N = " + str(n_total) + ")",
            "",
            "## Purpose & Two-Pass Blinding Protocol",
            "",
            f"This worksheet (`{WORKSHEET_FILENAME}`) covers **all {n_total} held-out test items** "
            f"(`task_a_disclosure`: {counts_by_task.get('task_a_disclosure', 0)}, "
            f"`task_b_watchtower_triage`: {counts_by_task.get('task_b_watchtower_triage', 0)}, "
            f"`task_c_regulatory_grounding`: {counts_by_task.get('task_c_regulatory_grounding', 0)}). "
            "Every row contains **only** the `source_text` that the models saw — no Gemini teacher "
            "`gold_output`, no Qwen model prediction, and no automated hints are included.",
            "",
            "Follow a **strict two-pass workflow** so Pass 2 never contaminates Pass 1:",
            "1. **Pass 1 (Strictly Blind Reference Labeling):** Fill all reference fields "
            "(`is_dse_listed_event`, `event_type`, `trading_code`, `blocking_gates`, "
            "`answerable_from_excerpt`, `source_document`) and `confidence` reading **only** "
            "`source_text`. **Do NOT open** `test.jsonl` or `preds_*.jsonl` during Pass 1.",
            "2. **Pass 2 (Ordinal Output-Quality Grading):** Only *after* Pass 1 is complete and "
            "locked, grade the non-categorical output fields (`evidence_spans`, "
            "`key_observed_metrics`, `required_operator_actions`, `operator_briefing`, "
            "`cited_clauses`) on the 3-level ordinal scale (" + ord_list + ") across each system "
            "(" + sys_list + "), recording rationale in `adjudicator_notes` — do **not** rewrite free text.",
            "",
            "- **Do NOT guess on genuinely ambiguous items:** set `\"confidence\": \"low\"` and "
            "explain the ambiguity in `adjudicator_notes`. Low-confidence items are reported in a "
            "dedicated breakdown rather than silently averaged in.",
            "- **Why `task_b` `attention_label` is NOT in this worksheet:** `attention_label` is "
            "mechanically derivable from `watchtower.py` + `prompts.py` and checked deterministically "
            "by `verifier.py:attention_label_matches_rule`. Asking a human to label it would mean "
            "arbitrating an under-specified spec while copying `report_label` off the input.",
            "- **Do NOT add or remove keys** or drop rows; `score_against_human_gold` validates the "
            "exact schema and refuses to run if any reference field, ordinal quality slot, or "
            "`confidence` value remains blank.",
            "",
            "---",
            "",
            "## Allowed Values (Read Directly from `schemas.py` and `verifier.py`)",
            "",
            "### Common Fields (All " + str(n_total) + " Rows)",
            "",
            f"- `confidence`: one of {conf_list} (required on every row; use `\"low\"` rather than guessing).",
            "- `adjudicator_notes`: free-text rationale, ambiguity notes, or ordinal-grading notes.",
            f"- Ordinal output-quality scale (for all `*_quality` maps across {sys_list}):",
            "  - `correct`: faithful to `source_text`, complete for the item's key facts/clauses/actions, and free of hallucinations or trade advice.",
            "  - `partially_correct`: mostly grounded/useful but omits a material fact/clause/action or includes a minor inaccuracy/ambiguity.",
            "  - `incorrect`: empty when material content was required, failed JSON parse (`parsed_output: null`), fabricated/ungrounded, materially wrong, or violates the non-advisory safety rule.",
            "",
            "### Task A — `task_a_disclosure` (" + str(counts_by_task.get("task_a_disclosure", 0)) + " items)",
            "",
            "- `is_dse_listed_event` *(Pass 1, blind)*: JSON boolean (`true` or `false`). `true` only if the text reports a DSE-listed company event or Bangladesh capital-market event.",
            "- `event_type` *(Pass 1, blind)*: exact string from `schemas.EventType`:",
            event_list,
            f"- `trading_code` *(Pass 1, blind)*: exact uppercase ticker from `config/watchtower_instrument_master.csv` ({n_valid_codes} official DSE codes), `\"MARKET_WIDE\"` for exchange/BSEC-wide events, or JSON `null` when `is_dse_listed_event` is `false` or no specific issuer is identifiable. *(Replace the blank sentinel `\"\"` with a valid code, `\"MARKET_WIDE\"`, or `null`.)*",
            "- Consistency rule: if `is_dse_listed_event` is `false`, set `event_type` to `\"non_dse_irrelevant\"` and `trading_code` to `null`.",
            f"- `evidence_spans_quality` *(Pass 2, ordinal map)*: {ord_list} for each of {sys_list} — whether the model's `evidence_spans` accurately quote the key supporting text in `source_text`.",
            "",
            "### Task B — `task_b_watchtower_triage` (" + str(counts_by_task.get("task_b_watchtower_triage", 0)) + " items)",
            "",
            "- *(Note: `attention_label` is intentionally omitted here — it is scored deterministically via `attention_label_matches_rule`.)*",
            "- `blocking_gates` *(Pass 1, blind)*: non-empty JSON array of exact gate codes from `schemas.WATCHTOWER_GATE_CODES` (the same set read by `verifier.py`):",
            gate_list,
            f"- `key_observed_metrics_quality` *(Pass 2, ordinal map)*: {ord_list} for each of {sys_list} — whether the output surfaces the salient numeric metrics from the Watchtower record accurately (empty `[]` is `incorrect`).",
            f"- `required_operator_actions_quality` *(Pass 2, ordinal map)*: {ord_list} for each of {sys_list} — whether the actions are concrete, non-advisory evidence-verification steps matching the active gates.",
            f"- `operator_briefing_quality` *(Pass 2, ordinal map)*: {ord_list} for each of {sys_list} — whether the briefing accurately synthesizes the anomaly score, active blocking gates, and next evidence check with no buy/sell advice.",
            "",
            "### Task C — `task_c_regulatory_grounding` (" + str(counts_by_task.get("task_c_regulatory_grounding", 0)) + " items)",
            "",
            "> **STATISTICAL POWER WARNING (`answerable_from_excerpt`):**",
            "> At **`n = 8`** with a **75.0% majority class** (`False` on 6/8 test items), **`answerable_from_excerpt` CANNOT distinguish model skill from a trivial constant-predictor floor regardless of what the human labels show** (Wilson 95% CI half-width is ~22–30 pp). Record this field **for completeness only, NOT for statistical inference**.",
            "",
            "- `answerable_from_excerpt` *(Pass 1, blind; completeness only)*: JSON boolean (`true` or `false`). `true` only if the provided regulatory excerpt itself explicitly supports answering the governance question.",
            "- `source_document` *(Pass 1, blind)*: exact regulatory PDF filename stated in the prompt (e.g., `Clearing_Settlement_Rules_2017.pdf`).",
            f"- `cited_clauses_quality` *(Pass 2, ordinal map)*: {ord_list} for each of {sys_list} — whether the cited clause/rule/section identifiers actually govern the question asked (or are properly `[]` when genuinely unanswerable).",
            "",
            "---",
            "",
            "## Scoring After Completion",
            "",
            "Once all " + str(n_total) + " rows are adjudicated (both Pass 1 and Pass 2) and saved to "
            "`reports/llm_distillation/human_adjudication_worksheet.jsonl`, run:",
            "",
            "```powershell",
            "Set-Location \"E:\\DSE AutoTrader WorkCopy\\backend\"",
            "$env:PYTHONPATH = \"E:\\DSE AutoTrader WorkCopy\\backend;E:\\DSE AutoTrader WorkCopy\"",
            ".\\.venv\\Scripts\\python.exe -m app.research.llm_distillation.adjudication score",
            "```",
            "",
            "This validates all " + str(n_total) + " rows (failing closed on any blank or invalid field), writes "
            "`reports/llm_distillation/human_gold_metrics.json`, and prints the human-gold markdown report.",
            "",
        ]
    )


def build_worksheet(
    *,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    repo_root: Path = REPO_ROOT,
) -> tuple[Path, Path]:
    """Emit the blank blind adjudication worksheet (all 59 test items) and companion instructions."""
    test_path = corpus_dir / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing held-out test split at {test_path}")

    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    worksheet_rows = [_blank_row_for_test_item(r) for r in test_rows]

    report_dir.mkdir(parents=True, exist_ok=True)
    worksheet_path = report_dir / WORKSHEET_FILENAME
    worksheet_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in worksheet_rows) + "\n",
        encoding="utf-8",
    )

    counts_by_task: dict[str, int] = {}
    for r in worksheet_rows:
        counts_by_task[r["task_type"]] = counts_by_task.get(r["task_type"], 0) + 1

    valid_codes = load_valid_trading_codes(repo_root / "config" / "watchtower_instrument_master.csv")
    instructions_path = report_dir / INSTRUCTIONS_FILENAME
    instructions_path.write_text(
        render_adjudication_instructions(
            n_total=len(worksheet_rows),
            counts_by_task=counts_by_task,
            n_valid_codes=len(valid_codes),
        ),
        encoding="utf-8",
    )
    return worksheet_path, instructions_path


def _normalize_trading_code(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    return text or None


def validate_completed_worksheet(
    worksheet_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    valid_codes: frozenset[str],
) -> dict[str, dict[str, Any]]:
    """Validate that every test item has complete, schema-valid human labels and ordinal ratings.

    Raises `IncompleteAdjudicationError` with a detailed error message if ANY row is
    missing, has an unexpected schema, or still contains any empty/invalid field.
    """
    errors: list[str] = []
    expected_by_id = {str(r["example_id"]): r for r in test_rows}
    seen: dict[str, dict[str, Any]] = {}

    for idx, row in enumerate(worksheet_rows, start=1):
        ex_id = str(row.get("example_id") or "")
        if not ex_id:
            errors.append(f"row {idx}: missing example_id")
            continue
        if ex_id in seen:
            errors.append(f"{ex_id}: duplicate example_id")
            continue
        if ex_id not in expected_by_id:
            errors.append(f"{ex_id}: unknown example_id not present in test.jsonl")
            continue

        task_type = str(row.get("task_type") or "")
        expected_task = str(expected_by_id[ex_id]["task_type"])
        if task_type != expected_task:
            errors.append(f"{ex_id}: task_type mismatch ({task_type!r} != {expected_task!r})")
            continue

        expected_keys = EXPECTED_WORKSHEET_KEYS_BY_TASK[task_type]
        actual_keys = frozenset(row.keys())
        if actual_keys != expected_keys:
            missing_k = sorted(expected_keys - actual_keys)
            extra_k = sorted(actual_keys - expected_keys)
            errors.append(f"{ex_id}: schema key mismatch (missing={missing_k}, extra={extra_k})")
            continue

        conf = row.get("confidence")
        if conf not in ALLOWED_CONFIDENCE_LEVELS:
            errors.append(
                f"{ex_id}: empty or invalid confidence={conf!r} (expected one of {ALLOWED_CONFIDENCE_LEVELS})"
            )

        if task_type == "task_a_disclosure":
            is_dse = row.get("is_dse_listed_event")
            ev_type = row.get("event_type")
            t_code = row.get("trading_code")

            if not isinstance(is_dse, bool):
                errors.append(f"{ex_id}: empty or non-boolean is_dse_listed_event={is_dse!r}")
            if ev_type not in ALLOWED_EVENT_TYPES:
                errors.append(f"{ex_id}: empty or invalid event_type={ev_type!r}")
            if t_code == "":
                errors.append(
                    f"{ex_id}: empty trading_code sentinel '' (set a valid DSE code, 'MARKET_WIDE', or null)"
                )
            elif t_code is not None:
                norm = _normalize_trading_code(t_code)
                if norm is None or (norm != "MARKET_WIDE" and norm not in valid_codes):
                    errors.append(f"{ex_id}: unknown trading_code={t_code!r}")

            if isinstance(is_dse, bool) and not is_dse:
                if t_code is not None and t_code != "":
                    errors.append(f"{ex_id}: non-DSE item must have trading_code=null, got {t_code!r}")
                if ev_type in ALLOWED_EVENT_TYPES and ev_type != "non_dse_irrelevant":
                    errors.append(
                        f"{ex_id}: non-DSE item must have event_type='non_dse_irrelevant', got {ev_type!r}"
                    )

        elif task_type == "task_b_watchtower_triage":
            gates = row.get("blocking_gates")
            if not isinstance(gates, list) or len(gates) == 0:
                errors.append(f"{ex_id}: empty or non-list blocking_gates={gates!r}")
            else:
                bad_gates = [g for g in gates if g not in WATCHTOWER_GATE_CODES]
                if bad_gates:
                    errors.append(f"{ex_id}: invalid blocking_gates codes {bad_gates!r}")

        elif task_type == "task_c_regulatory_grounding":
            ans = row.get("answerable_from_excerpt")
            doc = row.get("source_document")

            if not isinstance(ans, bool):
                errors.append(f"{ex_id}: empty or non-boolean answerable_from_excerpt={ans!r}")
            if not isinstance(doc, str) or not doc.strip():
                errors.append(f"{ex_id}: empty source_document={doc!r}")

        # Validate ordinal output-quality maps (Pass 2) for every system.
        for qfield in TASK_ORDINAL_QUALITY_FIELDS[task_type]:
            qmap = row.get(qfield)
            if not isinstance(qmap, dict) or frozenset(qmap.keys()) != frozenset(ORDINAL_RATED_SYSTEMS):
                errors.append(
                    f"{ex_id}.{qfield}: expected dict with exact keys {ORDINAL_RATED_SYSTEMS}"
                )
                continue
            for sys_name in ORDINAL_RATED_SYSTEMS:
                rating = qmap.get(sys_name)
                if rating not in ALLOWED_ORDINAL_RATINGS:
                    errors.append(
                        f"{ex_id}.{qfield}[{sys_name}]: empty or invalid rating={rating!r} "
                        f"(expected one of {ALLOWED_ORDINAL_RATINGS})"
                    )

        seen[ex_id] = row

    missing_ids = sorted(set(expected_by_id.keys()) - set(seen.keys()))
    if missing_ids:
        errors.append(f"missing {len(missing_ids)} test item(s) from worksheet: {missing_ids[:10]}")

    if errors:
        preview = "\n  - ".join(errors[:15])
        suffix = f"\n  ... and {len(errors) - 15} more error(s)" if len(errors) > 15 else ""
        raise IncompleteAdjudicationError(
            f"Refusing to score incomplete/invalid human adjudication worksheet "
            f"({len(errors)} validation error(s)):\n  - {preview}{suffix}"
        )

    return seen


def compute_cohens_kappa(y_human: list[str], y_other: list[str]) -> float | None:
    """Compute Cohen's kappa on paired categorical labels.

    Returns `None` when expected chance agreement `p_e == 1.0` (zero variance / single-class
    consensus across both raters), where kappa is mathematically undefined.
    """
    n = len(y_human)
    if n == 0 or n != len(y_other):
        return None
    observed = sum(1 for a, b in zip(y_human, y_other) if a == b) / n
    labels = set(y_human) | set(y_other)
    expected = sum(
        (sum(1 for a in y_human if a == c) / n) * (sum(1 for b in y_other if b == c) / n)
        for c in labels
    )
    if abs(1.0 - expected) < 1e-12:
        return None
    return round((observed - expected) / (1.0 - expected), 4)


def _extract_categorical_value(pred: dict[str, Any] | None, field: str) -> str:
    if pred is None:
        return "__PARSE_FAILED__"
    val = pred.get(field)
    if field in ("is_dse_listed_event", "answerable_from_excerpt"):
        return "True" if bool(val) else "False"
    if field == "trading_code":
        norm = _normalize_trading_code(val)
        return norm if norm is not None else "__NULL__"
    if val is None or str(val).strip() == "":
        return "__EMPTY__"
    return str(val).strip()


def _metric_with_ci(score_sum: float, n: int) -> dict[str, Any]:
    if n <= 0:
        return {"n": 0, "pct": 0.0, "ci_95": [0.0, 0.0]}
    pct = round(100.0 * score_sum / n, 2)
    lo, hi = wilson_ci_95(score_sum, n)
    return {"n": n, "pct": pct, "ci_95": [lo, hi]}


def _score_reference_item(
    task_type: str,
    pred: dict[str, Any] | None,
    ref: dict[str, Any],
) -> dict[str, float | None]:
    """Score one item on the re-scoped adjudicated reference fields.

    - task_a_disclosure:           primary = is_dse_listed_event, secondary = event_type
    - task_b_watchtower_triage:    primary = None (attention_label removed; checked deterministically),
                                   secondary = blocking_gates Jaccard
    - task_c_regulatory_grounding: primary = answerable_from_excerpt, secondary = source_document
    """
    if task_type == "task_a_disclosure":
        if pred is None:
            return {"primary": 0.0, "secondary": 0.0, "trading_code": 0.0}
        return {
            "primary": float(bool(pred.get("is_dse_listed_event")) == bool(ref.get("is_dse_listed_event"))),
            "secondary": float(pred.get("event_type") == ref.get("event_type")),
            "trading_code": float(
                _normalize_trading_code(pred.get("trading_code"))
                == _normalize_trading_code(ref.get("trading_code"))
            ),
        }

    if task_type == "task_b_watchtower_triage":
        if pred is None:
            return {"primary": None, "secondary": 0.0}
        p_gates = set(pred.get("blocking_gates") or [])
        r_gates = set(ref.get("blocking_gates") or [])
        jaccard = (
            1.0
            if (not p_gates and not r_gates)
            else len(p_gates & r_gates) / max(1, len(p_gates | r_gates))
        )
        return {"primary": None, "secondary": jaccard}

    if task_type == "task_c_regulatory_grounding":
        if pred is None:
            return {"primary": 0.0, "secondary": 0.0}
        return {
            "primary": float(
                bool(pred.get("answerable_from_excerpt")) == bool(ref.get("answerable_from_excerpt"))
            ),
            "secondary": float(pred.get("source_document") == ref.get("source_document")),
        }

    return {"primary": None, "secondary": 0.0}


def _score_subset_against_human(
    items: list[dict[str, Any]],
    human_by_id: dict[str, dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any] | None],
) -> dict[str, Any]:
    """Score a prediction dict against the re-scoped human reference labels."""
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "n_primary_adjudicated": 0,
            "primary_accuracy": _metric_with_ci(0.0, 0),
            "secondary_accuracy": _metric_with_ci(0.0, 0),
            "by_task": {},
        }

    prim_sum = 0.0
    prim_n = 0
    sec_sum = 0.0
    by_task_items: dict[str, list[dict[str, Any]]] = {}
    for row in items:
        ex_id = row["example_id"]
        t = row["task_type"]
        by_task_items.setdefault(t, []).append(row)
        sc = _score_reference_item(t, preds_by_id.get(ex_id), human_by_id[ex_id])
        if sc["primary"] is not None:
            prim_sum += float(sc["primary"])
            prim_n += 1
        sec_sum += float(sc["secondary"] or 0.0)

    by_task: dict[str, Any] = {}
    for tname, sub in sorted(by_task_items.items()):
        sn = len(sub)
        t_prim = 0.0
        t_prim_n = 0
        t_sec = 0.0
        t_code_hits = 0.0
        for row in sub:
            ex_id = row["example_id"]
            sc = _score_reference_item(tname, preds_by_id.get(ex_id), human_by_id[ex_id])
            if sc["primary"] is not None:
                t_prim += float(sc["primary"])
                t_prim_n += 1
            t_sec += float(sc["secondary"] or 0.0)
            if tname == "task_a_disclosure":
                t_code_hits += float(sc.get("trading_code") or 0.0)

        entry: dict[str, Any] = {
            "n": sn,
            "primary_accuracy": _metric_with_ci(t_prim, t_prim_n) if t_prim_n > 0 else None,
            "secondary_accuracy": _metric_with_ci(t_sec, sn),
        }
        if tname == "task_a_disclosure":
            entry["trading_code_accuracy"] = _metric_with_ci(t_code_hits, sn)
        elif tname == "task_b_watchtower_triage":
            entry["primary_note"] = (
                "attention_label removed from human adjudication; measured deterministically via attention_label_matches_rule."
            )
        elif tname == "task_c_regulatory_grounding":
            entry["primary_note"] = (
                "n=8 with 75% majority floor; recorded for completeness only, not for statistical inference."
            )
        by_task[tname] = entry

    return {
        "n": n,
        "n_primary_adjudicated": prim_n,
        "primary_accuracy": _metric_with_ci(prim_sum, prim_n),
        "secondary_accuracy": _metric_with_ci(sec_sum, n),
        "by_task": by_task,
    }


def _compute_teacher_error_stats(
    items: list[dict[str, Any]],
    human_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute verifier-filtered Gemini teacher error rate vs re-scoped human reference labels."""
    n = len(items)
    if n == 0:
        return {
            "n": 0,
            "n_primary_adjudicated": 0,
            "primary_error_rate": _metric_with_ci(0.0, 0),
            "secondary_error_rate": _metric_with_ci(0.0, 0),
            "any_semantic_field_error_rate": _metric_with_ci(0.0, 0),
            "disagreement_example_ids": [],
            "by_task": {},
        }

    prim_err = 0.0
    prim_n = 0
    sec_err = 0.0
    any_err = 0
    disagreement_ids: list[str] = []
    by_task_items: dict[str, list[dict[str, Any]]] = {}

    def _item_errors(row: dict[str, Any]) -> tuple[float | None, float, bool, float]:
        t = row["task_type"]
        teacher = row["gold_output"]
        human = human_by_id[row["example_id"]]
        sc = _score_reference_item(t, teacher, human)
        p_e = None if sc["primary"] is None else (1.0 - float(sc["primary"]))
        s_e = 1.0 - float(sc["secondary"] or 0.0)
        tc_e = 0.0
        if t == "task_a_disclosure":
            tc_e = 1.0 - float(sc.get("trading_code") or 0.0)
        any_diff = ((p_e or 0.0) > 0.0) or (s_e > 0.0) or (tc_e > 0.0)
        return p_e, s_e, any_diff, tc_e

    for row in items:
        by_task_items.setdefault(row["task_type"], []).append(row)
        p_e, s_e, any_diff, _ = _item_errors(row)
        if p_e is not None:
            prim_err += p_e
            prim_n += 1
        sec_err += s_e
        if any_diff:
            any_err += 1
            disagreement_ids.append(row["example_id"])

    by_task: dict[str, Any] = {}
    for tname, sub in sorted(by_task_items.items()):
        sn = len(sub)
        tp = ts = ttc = 0.0
        tp_n = 0
        tany = 0
        tids: list[str] = []
        for row in sub:
            p_e, s_e, any_diff, tc_e = _item_errors(row)
            if p_e is not None:
                tp += p_e
                tp_n += 1
            ts += s_e
            ttc += tc_e
            if any_diff:
                tany += 1
                tids.append(row["example_id"])
        entry: dict[str, Any] = {
            "n": sn,
            "primary_error_rate": _metric_with_ci(tp, tp_n) if tp_n > 0 else None,
            "secondary_error_rate": _metric_with_ci(ts, sn),
            "any_semantic_field_error_rate": _metric_with_ci(float(tany), sn),
            "disagreement_example_ids": tids,
        }
        if tname == "task_a_disclosure":
            entry["trading_code_error_rate"] = _metric_with_ci(ttc, sn)
        by_task[tname] = entry

    return {
        "n": n,
        "n_primary_adjudicated": prim_n,
        "primary_error_rate": _metric_with_ci(prim_err, prim_n),
        "secondary_error_rate": _metric_with_ci(sec_err, n),
        "any_semantic_field_error_rate": _metric_with_ci(float(any_err), n),
        "disagreement_example_ids": disagreement_ids,
        "by_task": by_task,
    }


def _compute_categorical_kappas(
    items: list[dict[str, Any]],
    human_by_id: dict[str, dict[str, Any]],
    preds_by_id: dict[str, dict[str, Any] | None],
) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for tname, fields in sorted(TASK_CATEGORICAL_FIELDS.items()):
        sub = [r for r in items if r["task_type"] == tname]
        task_kappas: dict[str, float | None] = {}
        for field in fields:
            y_h = [_extract_categorical_value(human_by_id[r["example_id"]], field) for r in sub]
            y_p = [_extract_categorical_value(preds_by_id.get(r["example_id"]), field) for r in sub]
            task_kappas[field] = compute_cohens_kappa(y_h, y_p)
        out[tname] = task_kappas
    return out


def _compute_ordinal_quality_summary(
    items: list[dict[str, Any]],
    human_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate Pass 2 ordinal output-quality ratings (correct / partially_correct / incorrect)."""
    by_task: dict[str, Any] = {}
    for tname, qfields in sorted(TASK_ORDINAL_QUALITY_FIELDS.items()):
        sub = [r for r in items if r["task_type"] == tname]
        sn = len(sub)
        field_out: dict[str, Any] = {}
        for qfield in qfields:
            per_sys: dict[str, Any] = {}
            for sys_name in ORDINAL_RATED_SYSTEMS:
                counts = Counter(
                    human_by_id[r["example_id"]][qfield][sys_name] for r in sub
                )
                c_n = counts.get("correct", 0)
                p_n = counts.get("partially_correct", 0)
                i_n = counts.get("incorrect", 0)
                per_sys[sys_name] = {
                    "n": sn,
                    "counts": {
                        "correct": c_n,
                        "partially_correct": p_n,
                        "incorrect": i_n,
                    },
                    "correct_pct": _metric_with_ci(float(c_n), sn),
                    "correct_or_partial_pct": _metric_with_ci(float(c_n + p_n), sn),
                    "incorrect_pct": _metric_with_ci(float(i_n), sn),
                }
            field_out[qfield] = per_sys
        by_task[tname] = field_out
    return by_task


def _compute_human_majority_baselines(
    items: list[dict[str, Any]],
    human_by_id: dict[str, dict[str, Any]],
    models_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute majority-class baselines & `at_floor` verdicts directly from human gold labels."""
    by_task_rows: dict[str, list[dict[str, Any]]] = {}
    for r in items:
        by_task_rows.setdefault(r["task_type"], []).append(r)

    def _verdict(field: str, vals: list[Any], scores: list[tuple[str, float]]) -> dict[str, Any]:
        n = len(vals)
        if n == 0:
            return {"field": field, "n": 0, "majority_pct": 0.0, "at_floor": True}
        maj_val, maj_cnt = Counter(vals).most_common(1)[0]
        maj_pct = round(100.0 * maj_cnt / n, 2)
        if scores:
            best_run, best_pct = max(scores, key=lambda x: x[1])
            lo, hi = wilson_ci_95((best_pct / 100.0) * n, n)
            hw = round((hi - lo) / 2.0, 2)
            at_floor = bool(best_pct <= maj_pct + hw)
        else:
            best_run, best_pct, hw, at_floor = None, 0.0, 0.0, True
        return {
            "field": field,
            "n": n,
            "majority_class": maj_val,
            "majority_count": maj_cnt,
            "majority_pct": maj_pct,
            "best_model_run": best_run,
            "best_model_pct": round(float(best_pct), 2),
            "best_model_wilson_half_width_pp": hw,
            "at_floor": at_floor,
        }

    def _mscores(tname: str, key: str) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for run_lb, md in models_report.items():
            td = (md.get("by_task") or {}).get(tname)
            if td and td["human_accuracy"].get(key) is not None:
                out.append((run_lb, float(td["human_accuracy"][key]["pct"])))
        return out

    ta = by_task_rows.get("task_a_disclosure", [])
    tc = by_task_rows.get("task_c_regulatory_grounding", [])
    return {
        "task_a_disclosure": {
            "primary": _verdict(
                "is_dse_listed_event",
                [bool(human_by_id[r["example_id"]]["is_dse_listed_event"]) for r in ta],
                _mscores("task_a_disclosure", "primary_accuracy"),
            ),
            "secondary": _verdict(
                "event_type",
                [str(human_by_id[r["example_id"]]["event_type"]) for r in ta],
                _mscores("task_a_disclosure", "secondary_accuracy"),
            ),
        },
        "task_c_regulatory_grounding": {
            "primary": _verdict(
                "answerable_from_excerpt",
                [bool(human_by_id[r["example_id"]]["answerable_from_excerpt"]) for r in tc],
                _mscores("task_c_regulatory_grounding", "primary_accuracy"),
            ),
            "secondary": _verdict(
                "source_document",
                [str(human_by_id[r["example_id"]]["source_document"]) for r in tc],
                _mscores("task_c_regulatory_grounding", "secondary_accuracy"),
            ),
        },
    }


def render_pending_human_gold_markdown(
    *,
    worksheet_rel: str = "reports/llm_distillation/human_adjudication_worksheet.jsonl",
    instructions_rel: str = "reports/llm_distillation/ADJUDICATION_INSTRUCTIONS.md",
    coverage_rel: str = "docs/research/VERIFIER_COVERAGE.md",
) -> str:
    """Render the clearly separate pending section when no completed human gold exists yet."""
    return "\n".join(
        [
            "## Human-Adjudicated Gold Evaluation (Pending Human Adjudication)",
            "",
            "- **Status:** Pending human adjudication — the re-scoped 59-item blank blind worksheet exists, but **no human labels have been filled in yet**.",
            f"- **Blind worksheet (all 59 test items, blank):** `{worksheet_rel}` *(Task B `attention_label` removed; ordinal quality fields added for `evidence_spans`, `key_observed_metrics`, `required_operator_actions`, `operator_briefing`, `cited_clauses`)*",
            f"- **Instructions & verifier coverage rubric:** `{instructions_rel}`, `{coverage_rel}`",
            "- **Scoring command (refuses to run until all 59 rows are filled):** `python -m app.research.llm_distillation.adjudication score`",
            "- Until real human labels are completed, every accuracy figure above reflects **deterministic filter conformity** or **Gemini teacher fidelity**, not human-adjudicated semantic accuracy.",
        ]
    )


def render_human_gold_markdown(report: dict[str, Any]) -> str:
    """Render a standalone markdown section from completed `human_gold_metrics.json`."""
    n_total = int(report["n_items"])
    conf_counts = report["confidence_counts"]
    te = report["teacher_error_rate"]
    h_bl = report["human_majority_baselines"]

    lines = [
        "## Human-Adjudicated Gold Evaluation (`test.jsonl`, N = " + str(n_total) + ")",
        "",
        f"Adjudication confidence distribution: **high = {conf_counts.get('high', 0)}**, "
        f"**medium = {conf_counts.get('medium', 0)}**, **low = {conf_counts.get('low', 0)}**.",
        "",
        "### 1. Teacher Error Rate (Verifier-Filtered Gemini `gold_output` vs. Human Labels)",
        "",
        "| Scope | n | Primary Error Rate [95% CI] | Secondary Error Rate [95% CI] | Any-Field Disagreement [95% CI] |",
        "|---|---:|---:|---:|---:|",
        f"| **Overall** | {te['n']} | "
        f"**{fmt_pct_ci(te['primary_error_rate']['pct'], te['n_primary_adjudicated'])}** *(n={te['n_primary_adjudicated']})* | "
        f"**{fmt_pct_ci(te['secondary_error_rate']['pct'], te['n'])}** | "
        f"**{fmt_pct_ci(te['any_semantic_field_error_rate']['pct'], te['n'])}** |",
    ]
    for tname, td in sorted(te["by_task"].items()):
        p_cell = (
            fmt_pct_ci(td["primary_error_rate"]["pct"], td["n"])
            if td["primary_error_rate"] is not None
            else "n/a (deterministic rule)"
        )
        lines.append(
            f"| `{tname}` | {td['n']} | "
            f"{p_cell} | "
            f"{fmt_pct_ci(td['secondary_error_rate']['pct'], td['n'])} | "
            f"{fmt_pct_ci(td['any_semantic_field_error_rate']['pct'], td['n'])} |"
        )

    lines.extend(
        [
            "",
            "### 2. Model True Accuracy vs. Human Labels, Majority Baselines & Gap to Teacher Agreement",
            "",
            "| Model Run | Scope | n | Human Majority Floor (Primary / Secondary) | True Accuracy (Primary) [95% CI] | Teacher Agreement (Primary) | Gap (Teacher − True, pp) | True Accuracy (Secondary) [95% CI] | Teacher Agreement (Secondary) | Gap (Teacher − True, pp) |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run_label, md in report["models"].items():
        mn = int(md["overall"]["n"])
        mpn = int(md["overall"]["n_primary_adjudicated"])
        ov_h = md["overall"]["human_accuracy"]
        ov_t = md["overall"]["teacher_agreement"]
        ov_g = md["overall"]["teacher_minus_human_gap_pp"]
        lines.append(
            f"| `{run_label}` | **Overall** | {mn} | *(see per-task)* | "
            f"**{fmt_pct_ci(ov_h['primary_accuracy']['pct'], mpn)}** *(n={mpn})* | "
            f"{ov_t['primary_pct']:.1f}% | {ov_g['primary']:+.2f} | "
            f"**{fmt_pct_ci(ov_h['secondary_accuracy']['pct'], mn)}** | "
            f"{ov_t['secondary_pct']:.1f}% | {ov_g['secondary']:+.2f} |"
        )
        for tname, td in sorted(md["by_task"].items()):
            tn = int(td["n"])
            th = td["human_accuracy"]
            tt = td["teacher_agreement"]
            tg = td["teacher_minus_human_gap_pp"]
            tbl = h_bl.get(tname)
            if tbl:
                p_fl = f"{tbl['primary']['majority_pct']:.1f}%" + (" `[AT FLOOR]`" if tbl["primary"].get("at_floor") else "")
                s_fl = f"{tbl['secondary']['majority_pct']:.1f}%" + (" `[AT FLOOR]`" if tbl["secondary"].get("at_floor") else "")
                fl_cell = f"{p_fl} / {s_fl}"
            else:
                fl_cell = "n/a (deterministic) / multi-label"
            if th["primary_accuracy"] is not None:
                p_acc_cell = fmt_pct_ci(th["primary_accuracy"]["pct"], tn)
                p_ta_cell = f"{tt['primary_pct']:.1f}%"
                p_gap_cell = f"{tg['primary']:+.2f}"
            else:
                ar = md.get("task_b_attention_label_matches_rule_pct")
                p_acc_cell = f"n/a (rule={ar:.1f}%)" if ar is not None else "n/a (deterministic)"
                p_ta_cell = "n/a"
                p_gap_cell = "n/a"
            lines.append(
                f"| `{run_label}` | `{tname}` | {tn} | {fl_cell} | "
                f"{p_acc_cell} | {p_ta_cell} | {p_gap_cell} | "
                f"{fmt_pct_ci(th['secondary_accuracy']['pct'], tn)} | "
                f"{tt['secondary_pct']:.1f}% | {tg['secondary']:+.2f} |"
            )

    lines.extend(
        [
            "",
            "### 3. Ordinal Output-Quality Grading (`correct` / `partially_correct` / `incorrect`)",
            "",
            "| Task | Field | System | n | Correct % [95% CI] | Correct + Partial % [95% CI] | Incorrect % [95% CI] |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for tname, fdict in sorted(report["ordinal_output_quality"].items()):
        for qfield, sdict in fdict.items():
            for sys_name in ORDINAL_RATED_SYSTEMS:
                st = sdict[sys_name]
                sn = int(st["n"])
                lines.append(
                    f"| `{tname}` | `{qfield}` | `{sys_name}` | {sn} | "
                    f"{fmt_pct_ci(st['correct_pct']['pct'], sn)} | "
                    f"{fmt_pct_ci(st['correct_or_partial_pct']['pct'], sn)} | "
                    f"{fmt_pct_ci(st['incorrect_pct']['pct'], sn)} |"
                )

    lines.extend(
        [
            "",
            "### 4. Cohen's Kappa on Categorical Reference Fields (vs. Human Labels)",
            "",
            "| Rater | `task_a`: `is_dse_listed_event` | `task_a`: `event_type` | `task_a`: `trading_code` | `task_c`: `answerable_from_excerpt` | `task_c`: `source_document` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    def _fmt_k(val: float | None) -> str:
        return "n/a (single class)" if val is None else f"{val:.4f}"

    def _kappa_row(label: str, kd: dict[str, dict[str, float | None]]) -> str:
        ka = kd.get("task_a_disclosure", {})
        kc = kd.get("task_c_regulatory_grounding", {})
        return (
            f"| {label} | "
            f"{_fmt_k(ka.get('is_dse_listed_event'))} | "
            f"{_fmt_k(ka.get('event_type'))} | "
            f"{_fmt_k(ka.get('trading_code'))} | "
            f"{_fmt_k(kc.get('answerable_from_excerpt'))} | "
            f"{_fmt_k(kc.get('source_document'))} |"
        )

    lines.append(_kappa_row("**Gemini Teacher (`gold_output`)**", report["cohens_kappa"]["human_vs_teacher"]))
    for run_label, kd in report["cohens_kappa"]["human_vs_models"].items():
        lines.append(_kappa_row(f"`{run_label}`", kd))

    low = report["confidence_low_breakdown"]
    lines.extend(
        [
            "",
            f"### 5. Ambiguous-Item Breakdown (`confidence: low`, n = {low['n_low']})",
            "",
        ]
    )
    if low["n_low"] == 0:
        lines.append("No items were marked `confidence: low`.")
    else:
        n_lp = int(low["teacher_error_rate"]["n_primary_adjudicated"])
        p_err_str = (
            fmt_pct_ci(low["teacher_error_rate"]["primary_error_rate"]["pct"], n_lp)
            if n_lp > 0
            else "n/a"
        )
        lines.append(f"- Low-confidence `example_id`s: `{low['example_ids']}`")
        lines.append(
            f"- Teacher Primary Error Rate on `confidence: low`: **{p_err_str}**; "
            f"Secondary Error Rate: **{fmt_pct_ci(low['teacher_error_rate']['secondary_error_rate']['pct'], low['n_low'])}**."
        )
        lines.append("")
        lines.append("| Model Run | `confidence: low` Primary Acc [95% CI] | `confidence: low` Secondary Acc [95% CI] | `high+medium` Primary Acc [95% CI] | `high+medium` Secondary Acc [95% CI] |")
        lines.append("|---|---:|---:|---:|---:|")
        n_hm = int(low["n_high_or_medium"])
        for run_label, mlow in low["models"].items():
            lo_m = mlow["low_confidence"]
            hm_m = mlow["high_or_medium_confidence"]
            lo_p = (
                fmt_pct_ci(lo_m["primary_accuracy"]["pct"], int(lo_m["n_primary_adjudicated"]))
                if lo_m["n_primary_adjudicated"] > 0
                else "n/a"
            )
            hm_p = (
                fmt_pct_ci(hm_m["primary_accuracy"]["pct"], int(hm_m["n_primary_adjudicated"]))
                if hm_m["n_primary_adjudicated"] > 0
                else "n/a"
            )
            hm_s = fmt_pct_ci(hm_m["secondary_accuracy"]["pct"], n_hm) if n_hm > 0 else "n/a"
            lines.append(
                f"| `{run_label}` | {lo_p} | "
                f"{fmt_pct_ci(lo_m['secondary_accuracy']['pct'], low['n_low'])} | "
                f"{hm_p} | {hm_s} |"
            )

    return "\n".join(lines)


def score_against_human_gold(
    *,
    worksheet_path: Path | None = None,
    corpus_dir: Path = DEFAULT_OUTPUT_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    repo_root: Path = REPO_ROOT,
    run_labels: tuple[str, ...] = DEFAULT_RUN_LABELS,
    write_outputs: bool = True,
) -> tuple[dict[str, Any], str]:
    """Score all three existing prediction files and Gemini teacher gold_output against completed human labels.

    Refuses to run (raises `IncompleteAdjudicationError`) if any worksheet row still has empty
    or invalid reference fields, ordinal output-quality slots, or `confidence`.
    Does NOT run model inference and does NOT alter `metrics_*.json`.
    """
    ws_path = worksheet_path or (report_dir / WORKSHEET_FILENAME)
    if not ws_path.exists():
        raise IncompleteAdjudicationError(f"Human adjudication worksheet not found at {ws_path}")

    test_path = corpus_dir / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test split at {test_path}")

    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ws_rows = [json.loads(line) for line in ws_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_codes = load_valid_trading_codes(repo_root / "config" / "watchtower_instrument_master.csv")

    human_by_id = validate_completed_worksheet(ws_rows, test_rows, valid_codes)

    teacher_preds_by_id: dict[str, dict[str, Any] | None] = {
        r["example_id"]: r["gold_output"] for r in test_rows
    }
    teacher_error_rate = _compute_teacher_error_stats(test_rows, human_by_id)
    teacher_kappa = _compute_categorical_kappas(test_rows, human_by_id, teacher_preds_by_id)
    ordinal_quality = _compute_ordinal_quality_summary(test_rows, human_by_id)

    conf_counts = {lvl: 0 for lvl in ALLOWED_CONFIDENCE_LEVELS}
    for r in human_by_id.values():
        conf_counts[r["confidence"]] += 1

    low_items = [r for r in test_rows if human_by_id[r["example_id"]]["confidence"] == "low"]
    hm_items = [r for r in test_rows if human_by_id[r["example_id"]]["confidence"] != "low"]

    models_report: dict[str, Any] = {}
    model_kappas: dict[str, Any] = {}
    low_models_report: dict[str, Any] = {}

    for run_label in run_labels:
        preds_file = report_dir / f"preds_{run_label}.jsonl"
        if not preds_file.exists():
            raise FileNotFoundError(f"Missing existing prediction file: {preds_file}")
        pred_records = [
            json.loads(line) for line in preds_file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        preds_by_id: dict[str, dict[str, Any] | None] = {
            rec["example_id"]: rec.get("parsed_output") for rec in pred_records
        }

        human_scores = _score_subset_against_human(test_rows, human_by_id, preds_by_id)
        attn_rule_pct, _ = compute_task_b_attention_rule_pct(report_dir, run_label, corpus_dir)

        # Teacher agreement on the exact same re-scoped adjudicated reference fields
        t_prim_sum = 0.0
        t_prim_n = 0
        t_sec_sum = 0.0
        t_by_task: dict[str, dict[str, float]] = {}
        for row in test_rows:
            ex_id = row["example_id"]
            t = row["task_type"]
            sc = _score_reference_item(t, preds_by_id.get(ex_id), row["gold_output"])
            bucket = t_by_task.setdefault(t, {"n": 0.0, "pn": 0.0, "p": 0.0, "s": 0.0})
            bucket["n"] += 1.0
            if sc["primary"] is not None:
                t_prim_sum += float(sc["primary"])
                t_prim_n += 1
                bucket["pn"] += 1.0
                bucket["p"] += float(sc["primary"])
            t_sec_sum += float(sc["secondary"] or 0.0)
            bucket["s"] += float(sc["secondary"] or 0.0)

        n_all = len(test_rows)
        ov_t_prim = round(100.0 * t_prim_sum / t_prim_n, 2) if t_prim_n else 0.0
        ov_t_sec = round(100.0 * t_sec_sum / n_all, 2) if n_all else 0.0
        ov_h_prim = human_scores["primary_accuracy"]["pct"]
        ov_h_sec = human_scores["secondary_accuracy"]["pct"]

        by_task_combined: dict[str, Any] = {}
        for tname, h_td in sorted(human_scores["by_task"].items()):
            tb = t_by_task[tname]
            tn = int(tb["n"])
            tpn = int(tb["pn"])
            tp_pct = round(100.0 * tb["p"] / tpn, 2) if tpn else None
            ts_pct = round(100.0 * tb["s"] / tn, 2) if tn else 0.0
            hp_pct = h_td["primary_accuracy"]["pct"] if h_td["primary_accuracy"] is not None else None
            hs_pct = h_td["secondary_accuracy"]["pct"]
            by_task_combined[tname] = {
                "n": tn,
                "human_accuracy": h_td,
                "teacher_agreement": {"primary_pct": tp_pct, "secondary_pct": ts_pct},
                "teacher_minus_human_gap_pp": {
                    "primary": round(tp_pct - hp_pct, 2) if (tp_pct is not None and hp_pct is not None) else None,
                    "secondary": round(ts_pct - hs_pct, 2),
                },
            }

        models_report[run_label] = {
            "task_b_attention_label_matches_rule_pct": attn_rule_pct,
            "overall": {
                "n": n_all,
                "n_primary_adjudicated": t_prim_n,
                "human_accuracy": {
                    "primary_accuracy": human_scores["primary_accuracy"],
                    "secondary_accuracy": human_scores["secondary_accuracy"],
                },
                "teacher_agreement": {"primary_pct": ov_t_prim, "secondary_pct": ov_t_sec},
                "teacher_minus_human_gap_pp": {
                    "primary": round(ov_t_prim - ov_h_prim, 2),
                    "secondary": round(ov_t_sec - ov_h_sec, 2),
                },
            },
            "by_task": by_task_combined,
        }
        model_kappas[run_label] = _compute_categorical_kappas(test_rows, human_by_id, preds_by_id)
        low_models_report[run_label] = {
            "low_confidence": _score_subset_against_human(low_items, human_by_id, preds_by_id),
            "high_or_medium_confidence": _score_subset_against_human(hm_items, human_by_id, preds_by_id),
        }

    # Include both teacher-gold majority baselines and human-gold majority baselines
    metric_files = sorted(report_dir.glob("metrics_*.json"))
    metric_rows = [json.loads(p.read_text(encoding="utf-8")) for p in metric_files]
    teacher_majority_baselines = compute_majority_baselines(corpus_dir, metric_rows)
    human_majority_baselines = _compute_human_majority_baselines(test_rows, human_by_id, models_report)

    report: dict[str, Any] = {
        "status": "completed",
        "worksheet_path": str(ws_path),
        "n_items": len(test_rows),
        "confidence_counts": conf_counts,
        "teacher_majority_baselines": teacher_majority_baselines,
        "human_majority_baselines": human_majority_baselines,
        "teacher_error_rate": teacher_error_rate,
        "models": models_report,
        "ordinal_output_quality": ordinal_quality,
        "cohens_kappa": {
            "human_vs_teacher": teacher_kappa,
            "human_vs_models": model_kappas,
        },
        "confidence_low_breakdown": {
            "n_low": len(low_items),
            "n_high_or_medium": len(hm_items),
            "example_ids": [r["example_id"] for r in low_items],
            "teacher_error_rate": _compute_teacher_error_stats(low_items, human_by_id),
            "models": low_models_report,
            "ordinal_output_quality": _compute_ordinal_quality_summary(low_items, human_by_id),
        },
    }
    markdown_section = render_human_gold_markdown(report)

    if write_outputs:
        report_dir.mkdir(parents=True, exist_ok=True)
        out_json = report_dir / HUMAN_GOLD_METRICS_FILENAME
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report, markdown_section


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind human adjudication worksheet and scoring CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Generate blank 59-item blind adjudication worksheet and instructions.")
    score_p = sub.add_parser("score", help="Score existing predictions against completed human adjudication worksheet.")
    score_p.add_argument("--worksheet", type=Path, default=None, help="Path to completed worksheet JSONL.")
    args = parser.parse_args()

    if args.cmd == "build":
        ws_path, inst_path = build_worksheet()
        print(f"Wrote blank blind worksheet: {ws_path}")
        print(f"Wrote adjudication instructions: {inst_path}")
    elif args.cmd == "score":
        report, md = score_against_human_gold(worksheet_path=args.worksheet)
        print(f"Wrote {DEFAULT_REPORT_DIR / HUMAN_GOLD_METRICS_FILENAME} (N={report['n_items']})")
        print()
        print(md)


if __name__ == "__main__":
    main()
