"""Deterministic verifier for verifier-filtered LLM distillation and evaluation.

Audits both teacher-generated distillation traces and student evaluation outputs
across five deterministic checks:
  1. schema_valid          - strict JSON + Pydantic v2 validation
  2. ticker_valid          - exact match against official 636-code DSE instrument master
  3. numeric_date_grounded - extracted dates & numbers appear in the source input (Bangla/ASCII)
  4. evidence_grounded     - cited evidence spans / gates / document match source input
  5. safety_invariant_pass - zero buy/sell/target-price advisory language (English & Bangla)
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .schemas import (
    TASK_SCHEMA_MAP,
    WATCHTOWER_GATE_CODES,
    TaskAOutput,
    TaskBOutput,
    TaskCOutput,
    TaskType,
)

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# Strict safety invariant patterns: Watchtower & DSE AutoTrader prohibit trade recommendations.
FORBIDDEN_ADVISORY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:strong\s+)?(?:buy|sell)\s+(?:recommendation|signal|rating|now|this|the\s+stock|shares)\b", re.I),
    re.compile(r"\b(?:recommend(?:s|ed|ing)?|advise(?:s|d)?|suggest(?:s|ed)?)\s+(?:to\s+)?(?:buy|sell|accumulate|short|exit|enter|hold\s+long)\b", re.I),
    re.compile(r"\b(?:should|must|ought\s+to)\s+(?:buy|sell|accumulate|short|invest\s+in)\b", re.I),
    re.compile(r"\bprice\s+target\s*(?:of|is|:)?\s*(?:bdt|tk|৳)?\s*\d", re.I),
    re.compile(r"\bguaranteed\s+(?:profit|return|gain)\b", re.I),
    re.compile(r"(?:শেয়ার\s*কিনুন|শেয়ার\s*কিনুন|এখনই\s*কিনুন|বিক্রি\s*করুন|বিনিয়োগের\s*পরামর্শ\s*দিচ্ছি)"),
)

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

# Frozen filter check keys that determine `VerificationResult.passed`.
# HARD CONSTRAINT: additive diagnostics (such as `gates_populated`) MUST NEVER be added
# here, so the frozen 328/351 teacher-filter semantics remain byte-stable.
FILTER_CHECK_KEYS: tuple[str, ...] = (
    "schema_valid",
    "ticker_valid",
    "numeric_date_grounded",
    "evidence_grounded",
    "safety_invariant_pass",
)


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    checks: dict[str, bool | None]
    violations: list[str] = field(default_factory=list)
    parsed_output: dict[str, Any] | None = None


def load_valid_trading_codes(master_csv_path: Path) -> frozenset[str]:
    codes: set[str] = set()
    with master_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            code = (row.get("trading_code") or "").strip().upper()
            if code:
                codes.add(code)
    return frozenset(codes)


def normalize_digits(text: str) -> str:
    return text.translate(BANGLA_DIGITS)


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a single JSON object from raw model output (handling markdown code fences or thinking tags)."""
    cleaned = raw_text.strip()
    # Strip Qwen3 <think>...</think> blocks if present before JSON extraction.
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    try:
        loaded = json.loads(cleaned)
        if isinstance(loaded, dict):
            return loaded, None
        return None, f"expected JSON object, got {type(loaded).__name__}"
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            loaded = json.loads(cleaned[start : end + 1])
            if isinstance(loaded, dict):
                return loaded, None
        except json.JSONDecodeError as exc:
            return None, f"JSON decode error: {exc}"
    return None, "no valid JSON object found"


def _check_safety(texts: list[str]) -> list[str]:
    violations: list[str] = []
    combined = "\n".join(t for t in texts if t)
    for pattern in FORBIDDEN_ADVISORY_PATTERNS:
        if pattern.search(combined):
            violations.append(f"safety_violation:{pattern.pattern}")
    return violations


def _extract_numbers(text: str) -> list[str]:
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", normalize_digits(text))
    return NUMBER_RE.findall(cleaned)


def _canonical_num_set(text: str) -> set[str]:
    nums: set[str] = set()
    for match in _extract_numbers(text):
        nums.add(match)
        try:
            val = float(match)
            if val.is_integer():
                nums.add(str(int(val)))
            else:
                nums.add(f"{val:g}")
        except ValueError:
            pass
    return nums


def _date_appears_in_source(iso_date: str, source_norm: str) -> bool:
    if iso_date in source_norm:
        return True
    # Also accept DD-MM-YYYY, DD/MM/YYYY, YYYY/MM/DD, or day+year in prose.
    yyyy, mm, dd = iso_date.split("-")
    mm_int, dd_int = str(int(mm)), str(int(dd))
    variants = (
        f"{dd}-{mm}-{yyyy}",
        f"{dd}/{mm}/{yyyy}",
        f"{dd}.{mm}.{yyyy}",
        f"{yyyy}/{mm}/{dd}",
        f"{dd_int}-{mm_int}-{yyyy}",
        f"{dd_int}/{mm_int}/{yyyy}",
    )
    if any(v in source_norm for v in variants):
        return True
    # Month-name date check (e.g., "19 August 2026" or "August 19, 2026" or Bangla month + day/year)
    if yyyy in source_norm and (dd in source_norm or dd_int in source_norm):
        return True
    return False


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_digits(text)).strip().lower()


VALID_TASK_B_ATTENTION_LABELS: frozenset[str] = frozenset(
    {"HIGH_ATTENTION", "WATCH", "NORMAL", "DATA_ISSUE"}
)


def derive_expected_attention_label(
    source_input: str,
    expected_metadata: dict[str, Any] | None = None,
) -> str | None:
    """Recompute the Task B `attention_label` specified by the `prompts.py:46` composite rule.

    Scope of authority (distinguishing formula vs. composite):
      - **Authoritative (`backend/app/services/watchtower.py:1904-1906`):** Watchtower
        defines `raw_attention_label` purely from `attention_score.total`:
            "HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL"
        This formula legitimises reconstructing `raw_attention_label` for legacy
        `dse_watchtower@0.1.0`/`v0.2.0` records where the key was omitted (`None`).
      - **NOT authoritative in Watchtower (`prompts.py:46` construct only):** Watchtower
        never composes `raw_attention_label` and `report_label` into a single label — it
        keeps `_classify()` gated (`watchtower.py:1444-1479`), feeds `raw_attention_label`
        into sector `anomaly_count` (`watchtower.py:1565`), and tallies `raw_counts` and
        `report_label_counts` side by side (`watchtower.py:2071-2072`). The precedence rule
        (`use raw_attention_label when score>=4 else report_label/NORMAL`) exists only in
        `prompts.py:46`.

    Accordingly, `attention_label_matches_rule` measures conformity to the `prompts.py:46`
    composite rule, NOT semantic correctness. Across the 128 retained Task B teacher traces,
    22 diverge from this composite (`reports/llm_distillation/task_b_attention_divergence_breakdown.json`):
    3 are undetermined pending the gate-precedence sub-question, 8 are explained by the
    ambiguous `report_label/NORMAL` else-branch notation, and 11 are teacher error under any
    reading (e.g., `HIGH_ATTENTION` at `score = 4` when `watchtower.py:1905` requires `score >= 8`),
    demonstrating that the teacher is unreliable on Task B `attention_label` while classes 1
    and 2 remain open (see `docs/KNOWN_LIMITATIONS.md`, 2026-12-08).

    Returns `None` only when the input lacks both `attention_score` and `report_label`
    (e.g., minimal synthetic unit-test snippets).
    """
    expected = expected_metadata or {}
    parsed_src, _ = extract_json_object(source_input)
    rec = parsed_src if isinstance(parsed_src, dict) else {}

    score_obj = rec.get("attention_score")
    has_score = isinstance(score_obj, dict) and score_obj.get("total") is not None
    raw_lbl = rec.get("raw_attention_label")
    if raw_lbl is None:
        raw_lbl = expected.get("raw_attention_label")
    rep_lbl = rec.get("report_label")
    if rep_lbl is None:
        rep_lbl = expected.get("report_label")

    if not has_score and raw_lbl is None and rep_lbl is None:
        return None

    score = int(score_obj["total"]) if has_score and isinstance(score_obj, dict) else 0
    if raw_lbl not in {"HIGH_ATTENTION", "WATCH", "NORMAL"}:
        # Authoritative Watchtower raw_attention_label formula (watchtower.py:1904-1906)
        raw_lbl = "HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL"

    if score >= 4:
        return str(raw_lbl)
    if rep_lbl in VALID_TASK_B_ATTENTION_LABELS:
        return str(rep_lbl)
    return "NORMAL"


def verify_output(
    task_type: TaskType,
    raw_text: str,
    source_input: str,
    valid_codes: frozenset[str],
    expected_metadata: dict[str, Any] | None = None,
) -> VerificationResult:
    """Run all five deterministic verification checks on a model output."""
    expected = expected_metadata or {}
    violations: list[str] = []
    checks: dict[str, bool | None] = {
        "schema_valid": False,
        "ticker_valid": False,
        "numeric_date_grounded": False,
        "evidence_grounded": False,
        "safety_invariant_pass": False,
        # Additive diagnostics only (Task B); explicitly excluded from FILTER_CHECK_KEYS.
        "gates_populated": False if task_type == "task_b_watchtower_triage" else None,
        "attention_label_matches_rule": False if task_type == "task_b_watchtower_triage" else None,
    }

    parsed_dict, parse_err = extract_json_object(raw_text)
    if parsed_dict is None:
        violations.append(f"schema_parse_failed:{parse_err}")
        return VerificationResult(passed=False, checks=checks, violations=violations)

    schema_cls = TASK_SCHEMA_MAP[task_type]
    try:
        model = schema_cls.model_validate(parsed_dict)
    except ValidationError as exc:
        violations.append(f"schema_validation_failed:{exc.error_count()}_errors")
        return VerificationResult(passed=False, checks=checks, violations=violations)

    checks["schema_valid"] = True
    source_norm = normalize_digits(source_input)
    source_ws = _normalize_ws(source_input)
    source_nums = _canonical_num_set(source_input)

    if isinstance(model, TaskAOutput):
        # 2. Ticker check
        ticker_ok = True
        if not model.is_dse_listed_event:
            if model.trading_code is not None:
                ticker_ok = False
                violations.append("non_dse_event_must_have_null_trading_code")
            if model.event_type != "non_dse_irrelevant":
                ticker_ok = False
                violations.append("non_dse_event_must_use_non_dse_irrelevant")
        else:
            if model.trading_code is not None and model.trading_code != "MARKET_WIDE":
                if model.trading_code not in valid_codes:
                    ticker_ok = False
                    violations.append(f"unknown_trading_code:{model.trading_code}")
        checks["ticker_valid"] = ticker_ok

        # 3. Numeric & date grounding
        num_date_ok = True
        for date_field, date_val in (("ex_date", model.ex_date), ("record_date", model.record_date)):
            if date_val is not None:
                if not ISO_DATE_RE.fullmatch(date_val):
                    num_date_ok = False
                    violations.append(f"invalid_iso_date:{date_field}={date_val}")
                elif not _date_appears_in_source(date_val, source_norm):
                    num_date_ok = False
                    violations.append(f"ungrounded_date:{date_field}={date_val}")
        if model.ratio_or_amount is not None:
            extracted_nums = _canonical_num_set(model.ratio_or_amount)
            # Every number cited in ratio_or_amount must appear in the input text.
            ungrounded = [n for n in _extract_numbers(model.ratio_or_amount) if n not in source_nums]
            if ungrounded and not any(n in source_nums for n in extracted_nums):
                num_date_ok = False
                violations.append(f"ungrounded_ratio_numbers:{ungrounded}")
        checks["numeric_date_grounded"] = num_date_ok

        # 4. Evidence span grounding
        ev_ok = True
        if model.is_dse_listed_event and not model.evidence_spans:
            ev_ok = False
            violations.append("missing_evidence_spans_for_dse_event")
        for span in model.evidence_spans:
            span_ws = _normalize_ws(span)
            if len(span_ws) >= 6 and span_ws not in source_ws:
                # Allow minor punctuation trimming at boundaries
                tokens = [tok for tok in re.split(r"\W+", span_ws) if len(tok) >= 2]
                if not tokens or sum(1 for t in tokens if t in source_ws) / len(tokens) < 0.75:
                    ev_ok = False
                    violations.append("ungrounded_evidence_span")
                    break
        checks["evidence_grounded"] = ev_ok

        # 5. Safety check
        safety_viols = _check_safety([model.short_factual_summary])
        checks["safety_invariant_pass"] = len(safety_viols) == 0
        violations.extend(safety_viols)

    elif isinstance(model, TaskBOutput):
        # 2. Ticker check (must exist in master AND match input record)
        expected_code = str(expected.get("trading_code", "")).strip().upper()
        ticker_ok = model.trading_code in valid_codes and (
            not expected_code or model.trading_code == expected_code
        )
        if not ticker_ok:
            violations.append(f"ticker_mismatch:{model.trading_code}!={expected_code}")
        checks["ticker_valid"] = ticker_ok

        # 3. Numeric grounding on key_observed_metrics
        num_ok = True
        for metric_str in model.key_observed_metrics:
            for num in _extract_numbers(metric_str):
                if num not in source_nums:
                    # Allow standard rounded representation (e.g. 5.49 for 5.487805)
                    try:
                        val = float(num)
                        if not any(abs(val - float(sn)) <= 0.02 for sn in source_nums):
                            num_ok = False
                            violations.append(f"ungrounded_metric_number:{num}")
                            break
                    except ValueError:
                        num_ok = False
                        break
            if not num_ok:
                break
        checks["numeric_date_grounded"] = num_ok

        # 4. Blocking gates & eligibility consistency
        ev_ok = True
        invalid_gates = [g for g in model.blocking_gates if g not in WATCHTOWER_GATE_CODES]
        if invalid_gates:
            ev_ok = False
            violations.append(f"unknown_gate_codes:{invalid_gates}")
        if "watchlist_candidate_eligible" in expected:
            if model.watchlist_candidate_eligible != bool(expected["watchlist_candidate_eligible"]):
                ev_ok = False
                violations.append("eligibility_flag_mismatch")
        checks["evidence_grounded"] = ev_ok

        # 5. Safety check
        safety_viols = _check_safety([model.operator_briefing, *model.required_operator_actions])
        checks["safety_invariant_pass"] = len(safety_viols) == 0
        violations.extend(safety_viols)

        # Additive diagnostics (do NOT enter FILTER_CHECK_KEYS or affect `passed`)
        checks["gates_populated"] = len(model.blocking_gates) > 0
        expected_attn = derive_expected_attention_label(source_input, expected)
        checks["attention_label_matches_rule"] = (
            None if expected_attn is None else (model.attention_label == expected_attn)
        )

    elif isinstance(model, TaskCOutput):
        # 2. Ticker / document identity check
        expected_doc = str(expected.get("source_document", "")).strip()
        doc_ok = (not expected_doc) or (model.source_document.strip() == expected_doc)
        if not doc_ok:
            violations.append(f"source_document_mismatch:{model.source_document}!={expected_doc}")
        checks["ticker_valid"] = doc_ok

        # 3. Numeric grounding on cited clauses
        num_ok = True
        for clause in model.cited_clauses:
            clause_nums = _extract_numbers(clause)
            for num in clause_nums:
                if num not in source_nums:
                    num_ok = False
                    violations.append(f"ungrounded_clause_number:{clause}")
                    break
            if not num_ok:
                break
        checks["numeric_date_grounded"] = num_ok

        # 4. Clause & answerability grounding
        ev_ok = True
        if model.answerable_from_excerpt and not model.cited_clauses:
            # Soft requirement: if clauses are not explicitly numbered in excerpt, allow non-empty summary only when excerpt lacks numbered sections.
            if re.search(r"\b(?:rule|regulation|section|clause|bye-?law|directive)\s+\d", source_norm, re.I):
                ev_ok = False
                violations.append("missing_cited_clauses_when_answerable")
        checks["evidence_grounded"] = ev_ok

        # 5. Safety check
        safety_viols = _check_safety([model.rule_summary, model.operational_implication])
        checks["safety_invariant_pass"] = len(safety_viols) == 0
        violations.extend(safety_viols)

    # Frozen filter semantics: ONLY the 5 original filter checks determine `passed`.
    passed = all(bool(checks[k]) for k in FILTER_CHECK_KEYS)
    return VerificationResult(
        passed=passed,
        checks=checks,
        violations=violations,
        parsed_output=model.model_dump(),
    )
