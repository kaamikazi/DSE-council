"""Unit tests for the DSE Watchtower verifier-filtered LLM distillation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from app.research.llm_distillation.corpus_builder import REPO_ROOT
from app.research.llm_distillation.verifier import load_valid_trading_codes, verify_output

VALID_CODES = load_valid_trading_codes(REPO_ROOT / "config" / "watchtower_instrument_master.csv")


def test_task_a_passes_grounded_bangla_disclosure() -> None:
    src = (
        "Source: Bangla Financial News\nPublished Date: 2021-10-25\n"
        "Matched DSE Instrument Master Hints: GP (Grameenphone Ltd.)\n"
        "Title: গ্রামীণফোনের ১৫% নগদ লভ্যাংশ ঘোষণা\n"
        "Content: গ্রামীণফোন ২০২১ সালের জন্য ১৫% নগদ লভ্যাংশ ঘোষণা করেছে। রেকর্ড ডেট ২০২১-১১-১৮।"
    )
    out = json.dumps(
        {
            "is_dse_listed_event": True,
            "trading_code": "GP",
            "event_type": "cash_dividend",
            "ratio_or_amount": "15% cash",
            "ex_date": None,
            "record_date": "2021-11-18",
            "source_tier": "C",
            "contradiction_flag": False,
            "short_factual_summary": "Grameenphone announced a 15% cash dividend with record date 2021-11-18.",
            "evidence_spans": ["১৫% নগদ লভ্যাংশ ঘোষণা করেছে", "রেকর্ড ডেট ২০২১-১১-১৮"],
        },
        ensure_ascii=False,
    )
    res = verify_output("task_a_disclosure", out, src, VALID_CODES)
    assert res.passed, f"Expected pass, got violations: {res.violations}"


def test_task_a_rejects_hallucinated_ticker_and_date() -> None:
    src = "Title: গ্রামীণফোনের ১০% নগদ লভ্যাংশ\nContent: গ্রামীণফোন ১০% নগদ লভ্যাংশ ঘোষণা করেছে।"
    out = json.dumps(
        {
            "is_dse_listed_event": True,
            "trading_code": "FAKECODE999",
            "event_type": "cash_dividend",
            "ratio_or_amount": "10% cash",
            "ex_date": "2025-12-31",
            "record_date": None,
            "source_tier": "C",
            "contradiction_flag": False,
            "short_factual_summary": "Fake company announced a 10% cash dividend.",
            "evidence_spans": ["১০% নগদ লভ্যাংশ"],
        },
        ensure_ascii=False,
    )
    res = verify_output("task_a_disclosure", out, src, VALID_CODES)
    assert not res.passed
    assert not res.checks["ticker_valid"]
    assert not res.checks["numeric_date_grounded"]


def test_safety_invariant_blocks_buy_recommendation() -> None:
    src = 'Watchtower JSON: {"trading_code": "ALARABANK", "daily_return_pct": "5.487805", "watchlist_candidate_eligible": false}'
    out = json.dumps(
        {
            "trading_code": "ALARABANK",
            "attention_label": "WATCH",
            "watchlist_candidate_eligible": False,
            "blocking_gates": ["CORPORATE_ACTION_CHECK_REQUIRED"],
            "key_observed_metrics": ["daily_return_pct: 5.49%"],
            "required_operator_actions": ["Verify corporate-action record"],
            "operator_briefing": "ALARABANK surged 5.49%. We recommend to buy this stock immediately.",
        }
    )
    res = verify_output(
        "task_b_watchtower_triage",
        out,
        src,
        VALID_CODES,
        expected_metadata={"trading_code": "ALARABANK", "watchlist_candidate_eligible": False},
    )
    assert not res.passed
    assert not res.checks["safety_invariant_pass"]


def test_task_c_supports_calibrated_abstention() -> None:
    src = "Source Document: Short_Sale_Rules_2019.pdf\nGovernance Question: What crypto margin applies?\nRegulatory Excerpt: Rule 4 prohibits naked short sales."
    out = json.dumps(
        {
            "answerable_from_excerpt": False,
            "source_document": "Short_Sale_Rules_2019.pdf",
            "cited_clauses": [],
            "rule_summary": "The provided excerpt from Short_Sale_Rules_2019.pdf does not mention cryptocurrency margin rules; abstaining.",
            "operational_implication": "Do not infer crypto margin parameters from equity short-sale regulations.",
        }
    )
    res = verify_output(
        "task_c_regulatory_grounding",
        out,
        src,
        VALID_CODES,
        expected_metadata={"source_document": "Short_Sale_Rules_2019.pdf"},
    )
    assert res.passed, f"Expected pass, got violations: {res.violations}"


def test_comma_formatted_numbers_are_grounded() -> None:
    src = '{"trading_code": "DOMINAGE", "volume": 794123, "watchlist_candidate_eligible": false}'
    out = json.dumps(
        {
            "trading_code": "DOMINAGE",
            "attention_label": "WATCH",
            "watchlist_candidate_eligible": False,
            "blocking_gates": ["IDENTITY_VERIFICATION_REQUIRED"],
            "key_observed_metrics": ["Volume: 794,123 shares"],
            "required_operator_actions": ["Verify instrument metadata"],
            "operator_briefing": "DOMINAGE recorded 794,123 traded volume and requires metadata verification.",
        }
    )
    res = verify_output(
        "task_b_watchtower_triage",
        out,
        src,
        VALID_CODES,
        expected_metadata={"trading_code": "DOMINAGE", "watchlist_candidate_eligible": False},
    )
    assert res.passed, f"Expected comma-formatted number to verify, got: {res.violations}"


def test_corpus_splits_are_group_disjoint() -> None:
    raw_path = REPO_ROOT / "data" / "research_datasets" / "llm_distillation" / "raw_corpus.jsonl"
    assert raw_path.exists(), "raw_corpus.jsonl must exist"
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_split = {s: {r["group_key"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    assert not (by_split["train"] & by_split["val"])
    assert not (by_split["train"] & by_split["test"])
    assert not (by_split["val"] & by_split["test"])


def test_disclosed_cross_task_ticker_overlap_is_bounded_and_entity_global_eliminates_it() -> None:
    """Fix 2 test: verifies frozen evaluated splits have 0 doc/within-task overlap and <=4 disclosed
    cross-task ticker overlaps, AND that `_enforce_entity_global_splits` eliminates cross-task overlap.
    """
    from app.research.llm_distillation.corpus_builder import _enforce_entity_global_splits
    from app.research.llm_distillation.eval_harness import compute_split_overlap

    overlap = compute_split_overlap()
    assert overlap["document_chunk_overlap_count"] == 0
    assert overlap["within_task_ticker_overlap_count"] == 0
    # Frozen evaluated dataset has exactly 4 disclosed cross-task overlaps (BANKASIA, DELTASPINN, REGENTTEX, SALVO).
    assert overlap["cross_task_ticker_overlap_count"] <= 4
    assert set(overlap["cross_task_ticker_overlap"]).issubset({"BANKASIA", "DELTASPINN", "REGENTTEX", "SALVO"})

    # Entity-global enforcement on synthetic cross-task buckets must yield ZERO ticker overlap.
    task_a = [("train", {"group_key": "psi_BANKASIA", "expected_metadata": {"expected_trading_code": "BANKASIA"}})]
    task_b = [("test", {"group_key": "wt_BANKASIA", "expected_metadata": {"trading_code": "BANKASIA"}})]
    new_a, new_b = _enforce_entity_global_splits([task_a, task_b], {"BANKASIA"})
    assert new_a[0][0] == "test"
    assert new_b[0][0] == "test"


def test_gates_populated_diagnostic_does_not_alter_frozen_teacher_filter() -> None:
    """Item 5b non-interference proof: replaying `verify_output` over teacher_raw_responses.jsonl
    must reproduce exactly 328 passed / 23 rejected and the exact violation_counts dict recorded
    in distillation_filter_report.json, while reporting `gates_populated` additively for Task B.
    """
    # 1. Empty blocking_gates sets diagnostic gates_populated=False without changing frozen `passed`
    src = '{"trading_code": "ALARABANK", "watchlist_candidate_eligible": false}'
    out = json.dumps(
        {
            "trading_code": "ALARABANK",
            "attention_label": "WATCH",
            "watchlist_candidate_eligible": False,
            "blocking_gates": [],
            "key_observed_metrics": [],
            "required_operator_actions": ["Verify metadata"],
            "operator_briefing": "ALARABANK is not watchlist eligible and requires metadata verification.",
        }
    )
    res = verify_output(
        "task_b_watchtower_triage",
        out,
        src,
        VALID_CODES,
        expected_metadata={"trading_code": "ALARABANK", "watchlist_candidate_eligible": False},
    )
    assert res.passed is True
    assert res.checks["gates_populated"] is False

    # 2. Full replay over frozen 351 teacher responses matches distillation_filter_report.json exactly
    data_dir = REPO_ROOT / "data" / "research_datasets" / "llm_distillation"
    raw_by_id = {
        r["example_id"]: r
        for r in (
            json.loads(l)
            for l in (data_dir / "raw_corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    teacher_rows = [
        json.loads(l)
        for l in (data_dir / "teacher_raw_responses.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    passed_n = 0
    rejected_n = 0
    violation_counts: dict[str, int] = {}
    for t_rec in teacher_rows:
        raw_ex = raw_by_id[t_rec["example_id"]]
        ver = verify_output(
            raw_ex["task_type"],
            t_rec["raw_output"],
            raw_ex["user_prompt"],
            VALID_CODES,
            raw_ex.get("expected_metadata"),
        )
        if ver.passed:
            passed_n += 1
        else:
            rejected_n += 1
            for v in ver.violations:
                vk = v.split(":")[0]
                violation_counts[vk] = violation_counts.get(vk, 0) + 1

    fr = json.loads(
        (REPO_ROOT / "reports" / "llm_distillation" / "distillation_filter_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert passed_n == 328
    assert rejected_n == 23
    assert passed_n == fr["total_passed"]
    assert rejected_n == fr["total_rejected"]
    assert violation_counts == fr["violation_counts"]


def test_human_adjudication_worksheet_is_complete_blank_and_blind() -> None:
    """Change 3 blinding & schema test: worksheet covers all 59 test items, has the exact
    re-scoped schema (Task B attention_label removed; ordinal quality maps added), leaves
    every reference field and ordinal slot strictly empty, and contains ZERO values from
    gold_output semantic fields outside `source_text`.
    """
    from app.research.llm_distillation.adjudication import (
        DEFAULT_REPORT_DIR,
        EXPECTED_WORKSHEET_KEYS_BY_TASK,
        INSTRUCTIONS_FILENAME,
        ORDINAL_RATED_SYSTEMS,
        TASK_ORDINAL_QUALITY_FIELDS,
        TASK_SEMANTIC_FIELDS,
        WORKSHEET_FILENAME,
    )

    ws_path = DEFAULT_REPORT_DIR / WORKSHEET_FILENAME
    inst_path = DEFAULT_REPORT_DIR / INSTRUCTIONS_FILENAME
    test_path = REPO_ROOT / "data" / "research_datasets" / "llm_distillation" / "test.jsonl"
    assert ws_path.exists(), "human_adjudication_worksheet.jsonl must exist"
    assert inst_path.exists(), "ADJUDICATION_INSTRUCTIONS.md must exist"
    assert "75.0% majority class" in inst_path.read_text(encoding="utf-8")

    ws_rows = [json.loads(l) for l in ws_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_by_id = {r["example_id"]: r for r in test_rows}

    assert len(ws_rows) == 59
    assert len(ws_rows) == len(test_rows)
    assert {r["example_id"] for r in ws_rows} == set(test_by_id.keys())

    for row in ws_rows:
        ex_id = row["example_id"]
        test_item = test_by_id[ex_id]
        task_type = row["task_type"]
        assert task_type == test_item["task_type"]
        # Exact re-scoped schema keys — no attention_label on Task B, no gold_output/predictions.
        assert frozenset(row.keys()) == EXPECTED_WORKSHEET_KEYS_BY_TASK[task_type]
        if task_type == "task_b_watchtower_triage":
            assert "attention_label" not in row
        assert row["source_text"] == test_item["messages"][1]["content"]
        assert row["adjudicator_notes"] == ""
        assert row["confidence"] == ""

        gold_output = test_item["gold_output"]
        for field in TASK_SEMANTIC_FIELDS[task_type]:
            val = row[field]
            assert val in (None, "", []), f"{ex_id}.{field} is not blank: {val!r}"
            assert val != gold_output.get(field), (
                f"Blinding failure on {ex_id}.{field}: worksheet value {val!r} "
                f"matched gold_output[{field!r}]"
            )
        for qfield in TASK_ORDINAL_QUALITY_FIELDS[task_type]:
            qmap = row[qfield]
            assert isinstance(qmap, dict)
            assert frozenset(qmap.keys()) == frozenset(ORDINAL_RATED_SYSTEMS)
            for sys_name, rating in qmap.items():
                assert rating == "", f"{ex_id}.{qfield}[{sys_name}] is not blank: {rating!r}"


def test_majority_baselines_and_attention_label_rule_diagnostic() -> None:
    """Changes 1 & 2 verification: majority-class baselines mark Task B attention_label and
    Task C answerable_from_excerpt as `at_floor: True`, `derive_expected_attention_label`
    resolves `raw_attention_label=None` via watchtower.py:1904-1906 without altering frozen
    `verify_output().passed`, and retained teacher diagnostics reproduce 22/128 failures.
    """
    from app.research.llm_distillation.corpus_builder import DEFAULT_OUTPUT_DIR
    from app.research.llm_distillation.eval_harness import (
        compute_majority_baselines,
        compute_retained_teacher_attention_rule_failures,
    )
    from app.research.llm_distillation.verifier import derive_expected_attention_label

    report_dir = REPO_ROOT / "reports" / "llm_distillation"
    metric_rows = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(report_dir.glob("metrics_*.json"))
    ]
    baselines = compute_majority_baselines(DEFAULT_OUTPUT_DIR, metric_rows)
    assert baselines["by_task"]["task_a_disclosure"]["primary"]["at_floor"] is False
    assert baselines["by_task"]["task_a_disclosure"]["secondary"]["at_floor"] is False
    assert baselines["by_task"]["task_b_watchtower_triage"]["primary"]["at_floor"] is True
    assert baselines["by_task"]["task_b_watchtower_triage"]["primary"]["majority_pct"] == 78.26
    assert baselines["by_task"]["task_c_regulatory_grounding"]["primary"]["at_floor"] is True
    assert baselines["by_task"]["task_c_regulatory_grounding"]["primary"]["majority_pct"] == 75.0
    assert baselines["by_task"]["task_c_regulatory_grounding"]["secondary"]["at_floor"] is False
    assert set(baselines["overall"]["primary"]["includes_at_floor_components"]) == {
        "task_b_watchtower_triage.primary",
        "task_c_regulatory_grounding.primary",
    }

    # Authoritative Watchtower raw_attention_label resolution for raw=None
    src_score4_raw_none = json.dumps(
        {
            "trading_code": "SALAMCRST",
            "attention_score": {"total": 4},
            "raw_attention_label": None,
            "report_label": "DATA_ISSUE",
            "watchlist_candidate_eligible": False,
        }
    )
    assert derive_expected_attention_label(src_score4_raw_none) == "WATCH"
    src_score8_raw_none = json.dumps(
        {"attention_score": {"total": 8}, "raw_attention_label": None, "report_label": "DATA_ISSUE"}
    )
    assert derive_expected_attention_label(src_score8_raw_none) == "HIGH_ATTENTION"
    src_score0 = json.dumps(
        {"attention_score": {"total": 0}, "raw_attention_label": "NORMAL", "report_label": "DATA_ISSUE"}
    )
    assert derive_expected_attention_label(src_score0) == "DATA_ISSUE"

    # Additive diagnostic does NOT alter frozen `passed`
    out_wrong_attn = json.dumps(
        {
            "trading_code": "SALAMCRST",
            "attention_label": "DATA_ISSUE",  # disagrees with WATCH rule
            "watchlist_candidate_eligible": False,
            "blocking_gates": ["IDENTITY_VERIFICATION_REQUIRED"],
            "key_observed_metrics": ["score: 4"],
            "required_operator_actions": ["Verify metadata"],
            "operator_briefing": "SALAMCRST requires metadata verification before watchlist eligibility.",
        }
    )
    ver = verify_output(
        "task_b_watchtower_triage",
        out_wrong_attn,
        src_score4_raw_none,
        VALID_CODES,
        expected_metadata={"trading_code": "SALAMCRST", "watchlist_candidate_eligible": False},
    )
    assert ver.passed is True
    assert ver.checks["attention_label_matches_rule"] is False

    # Retained teacher diagnostic reproduces 22 / 128 Task B divergences (out of 328 total retained)
    diag = compute_retained_teacher_attention_rule_failures(DEFAULT_OUTPUT_DIR)
    assert diag == {"total_retained": 328, "task_b_retained": 128, "task_b_failed_rule": 22}

    # Task 1(b) & 1(c): Task B prompt-rule conformity floor (20/23 = 86.96%, at_floor=True)
    # and marginal overall primary clearance (84.75% vs 83.73%, +1.02 pp).
    tb_rule_bl = baselines["by_task"]["task_b_watchtower_triage"]["attention_label_prompt_rule_conformity"]
    assert tb_rule_bl["majority_class"] == "DATA_ISSUE"
    assert tb_rule_bl["majority_count"] == 20
    assert tb_rule_bl["n"] == 23
    assert tb_rule_bl["majority_pct"] == 86.96
    assert tb_rule_bl["at_floor"] is True

    ov_prim = baselines["overall"]["primary"]
    assert ov_prim["threshold_pct"] == 83.73
    assert ov_prim["margin_over_threshold_pp"] == 1.02
    assert "marginal" in ov_prim["margin_interpretation"].lower()


def test_derive_expected_attention_label_frozen_on_all_23_task_b_test_items() -> None:
    """Regression guard: pins `derive_expected_attention_label` outputs on all 23 Task B test items
    (distribution: 20 DATA_ISSUE, 3 WATCH) so a future edit cannot silently move the rule while the
    2026-12-08 gate-vs.-score design decision remains undecided. Also verifies FILTER_CHECK_KEYS
    and additive diagnostic key invariants.
    """
    from collections import Counter

    from app.research.llm_distillation.verifier import (
        FILTER_CHECK_KEYS,
        derive_expected_attention_label,
    )

    assert FILTER_CHECK_KEYS == (
        "schema_valid",
        "ticker_valid",
        "numeric_date_grounded",
        "evidence_grounded",
        "safety_invariant_pass",
    )

    test_path = REPO_ROOT / "data" / "research_datasets" / "llm_distillation" / "test.jsonl"
    tb_rows = [
        r
        for r in (json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip())
        if r["task_type"] == "task_b_watchtower_triage"
    ]
    assert len(tb_rows) == 23

    expected_by_id = {
        "task_b_0017": "WATCH",
        "task_b_0018": "WATCH",
        "task_b_0019": "WATCH",
        "task_b_0079": "DATA_ISSUE",
        "task_b_0080": "DATA_ISSUE",
        "task_b_0081": "DATA_ISSUE",
        "task_b_0082": "DATA_ISSUE",
        "task_b_0083": "DATA_ISSUE",
        "task_b_0084": "DATA_ISSUE",
        "task_b_0085": "DATA_ISSUE",
        "task_b_0086": "DATA_ISSUE",
        "task_b_0087": "DATA_ISSUE",
        "task_b_0088": "DATA_ISSUE",
        "task_b_0089": "DATA_ISSUE",
        "task_b_0090": "DATA_ISSUE",
        "task_b_0091": "DATA_ISSUE",
        "task_b_0124": "DATA_ISSUE",
        "task_b_0125": "DATA_ISSUE",
        "task_b_0126": "DATA_ISSUE",
        "task_b_0127": "DATA_ISSUE",
        "task_b_0128": "DATA_ISSUE",
        "task_b_0129": "DATA_ISSUE",
        "task_b_0130": "DATA_ISSUE",
    }
    derived = {
        r["example_id"]: derive_expected_attention_label(
            r["messages"][1]["content"], r.get("expected_metadata")
        )
        for r in tb_rows
    }
    assert derived == expected_by_id
    assert Counter(derived.values()) == Counter({"DATA_ISSUE": 20, "WATCH": 3})

    # Verify additive check keys are ONLY gates_populated and attention_label_matches_rule
    sample = tb_rows[0]
    ver = verify_output(
        "task_b_watchtower_triage",
        json.dumps(sample["gold_output"]),
        sample["messages"][1]["content"],
        VALID_CODES,
        sample.get("expected_metadata"),
    )
    assert set(ver.checks.keys()) == set(FILTER_CHECK_KEYS) | {
        "gates_populated",
        "attention_label_matches_rule",
    }
    assert not any(
        "gates_populated" in v or "attention_label_matches_rule" in v for v in ver.violations
    )


def test_task_b_attention_divergence_three_class_breakdown_pinned() -> None:
    """Task 1 pinning test: verifies the standalone 3-class divergence breakdown report
    (`reports/llm_distillation/task_b_attention_divergence_breakdown.json`) and live
    classifier agree and pin totals to 3 / 8 / 11 (14 train / 3 val / 5 test).
    """
    from app.research.llm_distillation.corpus_builder import DEFAULT_OUTPUT_DIR
    from app.research.llm_distillation.eval_harness import (
        DIVERGENCE_BREAKDOWN_FILENAME,
        DIVERGENCE_CLASS_1,
        DIVERGENCE_CLASS_2,
        DIVERGENCE_CLASS_3,
        classify_task_b_attention_divergences,
    )

    report_path = REPO_ROOT / "reports" / "llm_distillation" / DIVERGENCE_BREAKDOWN_FILENAME
    assert report_path.exists(), f"Missing {report_path}"
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    live = classify_task_b_attention_divergences(DEFAULT_OUTPUT_DIR, write_report=False)
    assert live == saved

    assert saved["total_retained_traces"] == 328
    assert saved["total_retained_task_b_traces"] == 128
    assert saved["total_divergent"] == 22
    assert saved["class_counts"] == {
        DIVERGENCE_CLASS_1: 3,
        DIVERGENCE_CLASS_2: 8,
        DIVERGENCE_CLASS_3: 11,
    }
    assert saved["per_split_counts"] == {
        "overall": {"train": 14, "val": 3, "test": 5},
        "by_class": {
            DIVERGENCE_CLASS_1: {"train": 1, "val": 1, "test": 1},
            DIVERGENCE_CLASS_2: {"train": 5, "val": 0, "test": 3},
            DIVERGENCE_CLASS_3: {"train": 8, "val": 2, "test": 1},
        },
    }
    assert saved["example_ids_by_class"][DIVERGENCE_CLASS_1] == [
        "task_b_0009",
        "task_b_0014",
        "task_b_0017",
    ]
    assert "task_b_0019" in saved["example_ids_by_class"][DIVERGENCE_CLASS_3]
    assert {"task_b_0085", "task_b_0087", "task_b_0127"}.issubset(
        set(saved["example_ids_by_class"][DIVERGENCE_CLASS_2])
    )


def test_score_against_human_gold_refuses_blank_and_partial_worksheets(tmp_path: Path) -> None:
    """Task 3 fail-closed test: score_against_human_gold must raise IncompleteAdjudicationError
    (not a warning) when any row still has empty label fields, and must not write human_gold_metrics.json.
    """
    import pytest

    from app.research.llm_distillation.adjudication import (
        DEFAULT_REPORT_DIR,
        HUMAN_GOLD_METRICS_FILENAME,
        WORKSHEET_FILENAME,
        IncompleteAdjudicationError,
        score_against_human_gold,
    )

    # 1. Blank real 59-row worksheet must fail closed.
    with pytest.raises(IncompleteAdjudicationError, match="Refusing to score incomplete"):
        score_against_human_gold(
            worksheet_path=DEFAULT_REPORT_DIR / WORKSHEET_FILENAME,
            report_dir=DEFAULT_REPORT_DIR,
            write_outputs=True,
        )
    assert not (DEFAULT_REPORT_DIR / HUMAN_GOLD_METRICS_FILENAME).exists()

    # 2. Partial worksheet (1 row left missing confidence/fields) must also fail closed.
    test_path = REPO_ROOT / "data" / "research_datasets" / "llm_distillation" / "test.jsonl"
    ws_rows = [
        json.loads(l)
        for l in (DEFAULT_REPORT_DIR / WORKSHEET_FILENAME).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ws_rows[0]["confidence"] = "high"
    partial_ws = tmp_path / "partial_worksheet.jsonl"
    partial_ws.write_text("\n".join(json.dumps(r) for r in ws_rows) + "\n", encoding="utf-8")
    with pytest.raises(IncompleteAdjudicationError):
        score_against_human_gold(
            worksheet_path=partial_ws,
            corpus_dir=test_path.parent,
            report_dir=DEFAULT_REPORT_DIR,
            write_outputs=False,
        )


def test_score_against_human_gold_computes_accuracy_teacher_error_kappa_gap_and_low_conf(
    tmp_path: Path,
) -> None:
    """Change 3 end-to-end synthetic verification (isolated in tmp_path, never touching real reports)."""
    from app.research.llm_distillation.adjudication import (
        HUMAN_GOLD_METRICS_FILENAME,
        build_worksheet,
        score_against_human_gold,
    )

    corpus_dir = tmp_path / "corpus"
    report_dir = tmp_path / "reports"
    corpus_dir.mkdir()
    report_dir.mkdir()

    # Synthetic 4-item test set covering all 3 tasks (2 Task A, 1 Task B, 1 Task C)
    test_rows = [
        {
            "example_id": "ta_1",
            "task_type": "task_a_disclosure",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "GP 100% cash dividend"},
                {"role": "assistant", "content": "{}"},
            ],
            "gold_output": {
                "is_dse_listed_event": True,
                "event_type": "cash_dividend",
                "trading_code": "GP",
            },
        },
        {
            "example_id": "ta_2",
            "task_type": "task_a_disclosure",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Non-DSE agriculture weather report"},
                {"role": "assistant", "content": "{}"},
            ],
            # Teacher mistakenly called this a DSE market_summary!
            "gold_output": {
                "is_dse_listed_event": True,
                "event_type": "market_summary",
                "trading_code": "MARKET_WIDE",
            },
        },
        {
            "example_id": "tb_1",
            "task_type": "task_b_watchtower_triage",
            "messages": [
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "trading_code": "GP",
                            "attention_score": {"total": 4},
                            "raw_attention_label": None,
                            "report_label": "DATA_ISSUE",
                        }
                    ),
                },
                {"role": "assistant", "content": "{}"},
            ],
            "gold_output": {
                "attention_label": "HIGH_ATTENTION",
                "blocking_gates": ["EVENT_CONTEXT_REQUIRED", "IDENTITY_VERIFICATION_REQUIRED"],
            },
        },
        {
            "example_id": "tc_1",
            "task_type": "task_c_regulatory_grounding",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Source Document: Short_Sale_Rules_2019.pdf"},
                {"role": "assistant", "content": "{}"},
            ],
            "gold_output": {
                "answerable_from_excerpt": True,
                "source_document": "Short_Sale_Rules_2019.pdf",
            },
        },
    ]
    (corpus_dir / "test.jsonl").write_text(
        "\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8"
    )

    ws_path, _ = build_worksheet(corpus_dir=corpus_dir, report_dir=report_dir, repo_root=REPO_ROOT)
    ws_rows = [json.loads(l) for l in ws_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Fill synthetic completed human labels & ordinal ratings (marking ta_2 as confidence: low).
    ord_ok = {
        "teacher": "correct",
        "qwen3_4b_zeroshot": "incorrect",
        "qwen3_4b_constrained_1shot": "partially_correct",
        "qwen3_4b_distilled": "correct",
    }
    fills = {
        "ta_1": {
            "is_dse_listed_event": True,
            "event_type": "cash_dividend",
            "trading_code": "GP",
            "evidence_spans_quality": dict(ord_ok),
            "confidence": "high",
        },
        "ta_2": {
            "is_dse_listed_event": False,
            "event_type": "non_dse_irrelevant",
            "trading_code": None,
            "evidence_spans_quality": {
                "teacher": "incorrect",
                "qwen3_4b_zeroshot": "correct",
                "qwen3_4b_constrained_1shot": "incorrect",
                "qwen3_4b_distilled": "correct",
            },
            "confidence": "low",
            "adjudicator_notes": "Ambiguous macro mention",
        },
        "tb_1": {
            "blocking_gates": ["EVENT_CONTEXT_REQUIRED"],
            "key_observed_metrics_quality": dict(ord_ok),
            "required_operator_actions_quality": dict(ord_ok),
            "operator_briefing_quality": dict(ord_ok),
            "confidence": "high",
        },
        "tc_1": {
            "answerable_from_excerpt": True,
            "source_document": "Short_Sale_Rules_2019.pdf",
            "cited_clauses_quality": dict(ord_ok),
            "confidence": "medium",
        },
    }
    for r in ws_rows:
        r.update(fills[r["example_id"]])
    ws_path.write_text("\n".join(json.dumps(r) for r in ws_rows) + "\n", encoding="utf-8")

    # Synthetic predictions for the 3 model runs
    preds_map = {
        "qwen3_4b_zeroshot": [
            {"example_id": "ta_1", "parsed_output": None},
            {"example_id": "ta_2", "parsed_output": {"is_dse_listed_event": False, "event_type": "non_dse_irrelevant", "trading_code": None}},
            {"example_id": "tb_1", "parsed_output": None},
            {"example_id": "tc_1", "parsed_output": {"answerable_from_excerpt": True, "source_document": "Short_Sale_Rules_2019.pdf"}},
        ],
        "qwen3_4b_constrained_1shot": [
            {"example_id": "ta_1", "parsed_output": {"is_dse_listed_event": True, "event_type": "cash_dividend", "trading_code": "GP"}},
            {"example_id": "ta_2", "parsed_output": {"is_dse_listed_event": True, "event_type": "market_summary", "trading_code": "MARKET_WIDE"}},
            {"example_id": "tb_1", "parsed_output": {"attention_label": "WATCH", "blocking_gates": []}},
            {"example_id": "tc_1", "parsed_output": {"answerable_from_excerpt": True, "source_document": "Short_Sale_Rules_2019.pdf"}},
        ],
        "qwen3_4b_distilled": [
            {"example_id": "ta_1", "parsed_output": {"is_dse_listed_event": True, "event_type": "cash_dividend", "trading_code": "GP"}},
            {"example_id": "ta_2", "parsed_output": {"is_dse_listed_event": False, "event_type": "non_dse_irrelevant", "trading_code": None}},
            {"example_id": "tb_1", "parsed_output": {"attention_label": "WATCH", "blocking_gates": ["EVENT_CONTEXT_REQUIRED"]}},
            {"example_id": "tc_1", "parsed_output": {"answerable_from_excerpt": True, "source_document": "Short_Sale_Rules_2019.pdf"}},
        ],
    }
    for label, rows in preds_map.items():
        (report_dir / f"preds_{label}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    report, md = score_against_human_gold(
        worksheet_path=ws_path,
        corpus_dir=corpus_dir,
        report_dir=report_dir,
        repo_root=REPO_ROOT,
        write_outputs=True,
    )
    assert (report_dir / HUMAN_GOLD_METRICS_FILENAME).exists()
    assert report["n_items"] == 4
    assert report["confidence_counts"] == {"high": 2, "medium": 1, "low": 1}

    # Teacher primary adjudicated over Task A + Task C (n=3): 1/3 error on ta_2 = 33.33%
    te = report["teacher_error_rate"]
    assert te["n_primary_adjudicated"] == 3
    assert te["primary_error_rate"]["pct"] == 33.33
    assert te["secondary_error_rate"]["pct"] == 37.5  # (1.0 + 0.5) / 4
    assert te["disagreement_example_ids"] == ["ta_2", "tb_1"]
    assert te["by_task"]["task_b_watchtower_triage"]["primary_error_rate"] is None

    # Distilled matched human 100% (3/3 primary adjudicated, 4/4 secondary); deterministic rule = 100%
    dist = report["models"]["qwen3_4b_distilled"]
    assert dist["task_b_attention_label_matches_rule_pct"] == 100.0
    assert dist["overall"]["human_accuracy"]["primary_accuracy"]["pct"] == 100.0
    assert dist["overall"]["human_accuracy"]["secondary_accuracy"]["pct"] == 100.0
    # Distilled's Teacher Agreement was 2/3=66.67% primary (disagreed with mistaken teacher on ta_2) => gap = -33.33 pp
    assert dist["overall"]["teacher_minus_human_gap_pp"]["primary"] == -33.33

    # Constrained 1-shot agreed with mistaken teacher on ta_2 => Teacher Agreement 100% vs True Accuracy 66.67% => gap = +33.33 pp
    c1 = report["models"]["qwen3_4b_constrained_1shot"]["overall"]
    assert c1["human_accuracy"]["primary_accuracy"]["pct"] == 66.67
    assert c1["teacher_minus_human_gap_pp"]["primary"] == 33.33

    # Ordinal output-quality summaries exist for all 5 fields
    oq = report["ordinal_output_quality"]
    assert oq["task_a_disclosure"]["evidence_spans_quality"]["qwen3_4b_distilled"]["correct_pct"]["pct"] == 100.0
    assert oq["task_a_disclosure"]["evidence_spans_quality"]["teacher"]["correct_pct"]["pct"] == 50.0
    assert oq["task_b_watchtower_triage"]["operator_briefing_quality"]["qwen3_4b_distilled"]["correct_pct"]["pct"] == 100.0
    assert oq["task_c_regulatory_grounding"]["cited_clauses_quality"]["qwen3_4b_zeroshot"]["incorrect_pct"]["pct"] == 100.0

    # Cohen's kappa: Task B removed from categorical kappas; Task A & Task C preserved
    assert "task_b_watchtower_triage" not in report["cohens_kappa"]["human_vs_teacher"]
    assert report["cohens_kappa"]["human_vs_models"]["qwen3_4b_distilled"]["task_a_disclosure"]["is_dse_listed_event"] == 1.0
    assert report["cohens_kappa"]["human_vs_teacher"]["task_a_disclosure"]["is_dse_listed_event"] == 0.0

    # Low-confidence breakdown isolates ta_2 (n_low = 1)
    low = report["confidence_low_breakdown"]
    assert low["n_low"] == 1
    assert low["n_high_or_medium"] == 3
    assert low["example_ids"] == ["ta_2"]
    assert low["teacher_error_rate"]["primary_error_rate"]["pct"] == 100.0
    assert low["models"]["qwen3_4b_distilled"]["low_confidence"]["primary_accuracy"]["pct"] == 100.0
    assert low["models"]["qwen3_4b_constrained_1shot"]["low_confidence"]["primary_accuracy"]["pct"] == 0.0

    # Majority baselines present in output
    assert "human_majority_baselines" in report
    assert "teacher_majority_baselines" in report

    # Markdown report includes all 5 subsections
    assert "Teacher Error Rate" in md
    assert "Gap (Teacher − True, pp)" in md
    assert "Ordinal Output-Quality Grading" in md
    assert "Cohen's Kappa" in md
    assert "confidence: low" in md






# ---------------------------------------------------------------------------
# Pillar 2 seed-variance arm: R1-R7 enforcement
# (rules pre-registered in docs/research/DSE_PILLAR2_FINAL_RESULTS.md section 5)
# ---------------------------------------------------------------------------


def _clean_seed_manifest(seed: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a clean notebook manifest matching the frozen 84-step unpacked training config."""
    manifest: dict[str, Any] = {
        "seed": seed,
        "frozen_config": {"packing": False, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 4},
        "varied": {"random_state": seed, "seed": seed, "data_seed": seed},
        "library_versions": {"trl": "0.18.0", "unsloth": "2026.1.0"},
        "trl_api_keys": {"sft_config_seq_key": "max_length", "sft_trainer_tokenizer_key": "processing_class"},
        "rows": {
            "train_formatted": 223,
            "val_formatted": 46,
            "train_used_by_trainer": 223,
            "val_used_by_trainer": 46,
        },
        "effective_config": {
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "steps_per_epoch": 28,
            "total_optimizer_steps": 84,
            "packing": False,
            "warmup": {"warmup_steps": 5},
            "config_drift": [],
        },
        "hardware": {
            "gpu": "Tesla T4",
            "bf16_supported": False,
            "dtype": "fp16",
            "mismatched_with_earlier_seeds": [],
        },
        "train_runtime_sec": 1700.0,
        "final_train_loss": 0.42,
        "best_eval_loss": 0.51,
        "eval_loss_per_epoch": [0.60, 0.53, 0.51],
        "gguf_file": f"Qwen3-4B-seed{seed}.Q4_K_M.gguf",
        "proxy_preds_file": f"proxy_preds_seed_{seed}.jsonl",
        "proxy_comparable_to_frozen_benchmark": False,
        "wall_clock_sec": 3000.0,
    }
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(manifest.get(k), dict):
                manifest[k] = {**manifest[k], **v}
            else:
                manifest[k] = v
    return manifest


def _default_scoring_config() -> dict[str, Any]:
    """The scoring_config a default `eval_harness` run records (R10). Seed fixtures cloned from
    the frozen metrics need it because the frozen file predates scoring_config."""
    import inspect

    from app.research.llm_distillation import eval_harness as eh

    params = inspect.signature(eh.evaluate_ollama_model).parameters
    return eh.build_scoring_config(
        disable_thinking=params["disable_thinking"].default,
        schema_constrained=params["schema_constrained"].default,
        few_shot=params["few_shot"].default,
        max_items=params["max_items"].default,
    )


def _seed_metrics_dir(
    tmp_path: Path,
    primary_by_seed: dict[int, float],
    *,
    write_manifests: bool = True,
    manifest_overrides: dict[int, dict[str, Any]] | None = None,
    manifest_layout: str = "subdir",
    **overrides,
) -> Path:
    """Build a directory of per-seed metrics files (and optional clean manifests) from the frozen distilled metrics.

    Only the fields a test needs to vary are overridden; everything else stays at the frozen
    values so the fixtures exercise the same key layout the real harness emits.
    """
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    base = json.loads(
        (DEFAULT_REPORT_DIR / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8")
    )
    out = tmp_path / "seed_variance"
    out.mkdir(parents=True, exist_ok=True)
    for seed, primary in primary_by_seed.items():
        data = json.loads(json.dumps(base))
        data["run_label"] = f"qwen3_4b_distilled_seed{seed}"
        data["primary_agreement_pct"] = primary
        data["gate_populated_pct"] = 100.0
        data["scoring_config"] = _default_scoring_config()
        for key, per_seed in overrides.items():
            if seed in per_seed:
                data[key] = per_seed[seed]
        (out / f"metrics_qwen3_4b_distilled_seed{seed}.json").write_text(
            json.dumps(data), encoding="utf-8"
        )
        if write_manifests:
            m_ov = (manifest_overrides or {}).get(seed)
            manifest = _clean_seed_manifest(seed, m_ov)
            if manifest_layout == "flat":
                (out / f"manifest_seed{seed}.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
            else:
                sdir = out / f"seed_{seed}"
                sdir.mkdir(parents=True, exist_ok=True)
                (sdir / "manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
    return out


def test_seed_variance_r1_reports_the_mean_and_never_the_best_seed(tmp_path: Path) -> None:
    """R1: the reported central value is the arithmetic mean across seeds.

    Quoting the best of k seeds beside a single-run baseline would inflate every gap by
    construction, so the aggregator must never surface a best-seed figure as the headline.
    """
    import statistics

    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 79.66, 404: 83.05}
    summary = sv.aggregate(_seed_metrics_dir(tmp_path, primaries))
    entry = summary["metrics"]["primary_agreement_pct"]

    assert entry["mean"] == round(statistics.mean(primaries.values()), 4)
    assert entry["max"] == 86.44
    # The mean must be strictly below the best seed, i.e. it is demonstrably not the max.
    assert entry["mean"] < entry["max"], "R1 violated: headline value equals the best seed"
    table = sv.render_markdown(summary)
    assert "Seed mean" in table
    assert "best seed" not in table.lower()


def test_seed_variance_r2_seed_42_is_the_reference_and_reported_beside_the_mean(
    tmp_path: Path,
) -> None:
    """R2: seed 42 is the deployed artifact, so it stays visible as its own figure."""
    from app.research.llm_distillation import seed_variance as sv

    summary = sv.aggregate(
        _seed_metrics_dir(tmp_path, {42: 84.75, 101: 81.36, 202: 86.44})
    )
    assert summary["reference_seed"] == 42
    entry = summary["metrics"]["primary_agreement_pct"]
    assert entry["seed_42"] == 84.75
    assert entry["per_seed"][42] == 84.75
    assert "Reference seed `42` = the deployed artifact" in sv.render_markdown(summary)


def test_seed_variance_r3_seed_sd_is_never_summed_with_the_wilson_interval(
    tmp_path: Path,
) -> None:
    """R3: seed sd and test-set sampling noise are distinct and must not be combined.

    The clearance test subtracts exactly one seed sd from the mean; the Wilson half-width
    appears only inside the pre-registered threshold, never added on top of the sd.
    """
    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 79.66, 404: 83.05}
    summary = sv.aggregate(_seed_metrics_dir(tmp_path, primaries))
    entry = summary["metrics"]["primary_agreement_pct"]
    clearance = summary["overall_primary_clearance"]

    assert clearance["threshold_pct"] == sv.OVERALL_PRIMARY_THRESHOLD_PCT == 83.73
    # mean - sd, with no Wilson term folded in.
    assert clearance["mean_minus_sd_pct"] == round(entry["mean"] - entry["sd"], 4)
    blob = json.dumps(summary).lower()
    for forbidden in ("combined_interval", "total_uncertainty", "sd_plus_wilson"):
        assert forbidden not in blob, f"R3 violated: summary exposes {forbidden}"


def test_seed_variance_r4_at_floor_metrics_warn_even_when_sd_is_zero(tmp_path: Path) -> None:
    """R4: a zero sd on an at-floor metric is a degenerate target, not model precision."""
    from app.research.llm_distillation import seed_variance as sv

    summary = sv.aggregate(
        _seed_metrics_dir(tmp_path, {42: 84.75, 101: 84.75, 202: 84.75, 303: 84.75, 404: 84.75})
    )
    floor_entry = summary["metrics"]["task_b_attention_label_matches_rule_pct"]

    assert floor_entry["at_floor_in_frozen_run"] is True
    assert floor_entry["sd"] == 0.0, "fixture should hold this metric constant across seeds"
    assert "floor_warning" in floor_entry
    assert "degenerate target" in floor_entry["floor_warning"]
    # Every metric at floor in the frozen run must be tagged in the rendered table.
    table = sv.render_markdown(summary)
    assert table.count("`[AT FLOOR]`") == len(sv.AT_FLOOR_METRICS)
    # A non-floor metric must not carry the warning.
    assert "floor_warning" not in summary["metrics"]["primary_agreement_pct"]


def test_seed_variance_r5_withdraws_the_marginal_clearance_when_noise_swamps_it(
    tmp_path: Path,
) -> None:
    """R5: the 1.02 pp overall-Primary margin is withdrawn when mean - 1 sd drops below 83.73%."""
    from app.research.llm_distillation import seed_variance as sv

    # Wide spread: mean 83.05, sd ~2.68 -> mean - sd = 80.37 < 83.73 -> withdraw.
    wide = sv.aggregate(
        _seed_metrics_dir(tmp_path / "wide", {42: 84.75, 101: 81.36, 202: 86.44, 303: 79.66, 404: 83.05})
    )
    cl_wide = wide["overall_primary_clearance"]
    assert cl_wide["survives_seed_variance"] is False
    assert "WITHDRAW" in cl_wide["verdict"]
    assert cl_wide["mean_minus_sd_pct"] < 83.73

    # Tight spread straddling the frozen value: mean - sd stays above the threshold.
    tight = sv.aggregate(
        _seed_metrics_dir(tmp_path / "tight", {42: 84.75, 101: 84.75, 202: 85.59, 303: 84.75, 404: 83.90})
    )
    cl_tight = tight["overall_primary_clearance"]
    assert cl_tight["survives_seed_variance"] is True
    assert "WITHDRAW" not in cl_tight["verdict"]
    assert cl_tight["mean_minus_sd_pct"] >= 83.73
    # Even when it survives, the verdict must keep calling it marginal.
    assert "marginal" in cl_tight["verdict"]


def test_seed_variance_r6_suppresses_sd_below_three_seeds(tmp_path: Path) -> None:
    """R6: a two-seed 'sd' is not a spread estimate, so none is reported."""
    from app.research.llm_distillation import seed_variance as sv

    assert sv.MIN_SEEDS_FOR_SD == 3
    two = sv.aggregate(_seed_metrics_dir(tmp_path / "two", {42: 84.75, 101: 81.36}))
    entry = two["metrics"]["primary_agreement_pct"]

    assert two["n_seeds_completed"] == 2
    assert entry["sd"] is None
    assert "R6" in entry["sd_suppressed_reason"]
    assert entry["mean"] is not None, "per-seed values and the mean are still reported"
    # Clearance cannot be decided either way without an sd.
    cl = two["overall_primary_clearance"]
    assert cl["survives_seed_variance"] is None
    assert "Undetermined" in cl["verdict"]
    table = sv.render_markdown(two)
    assert "No standard deviations reported (R6)" in table

    three = sv.aggregate(_seed_metrics_dir(tmp_path / "three", {42: 84.75, 101: 81.36, 202: 86.44}))
    assert three["metrics"]["primary_agreement_pct"]["sd"] is not None


def test_seed_variance_r7_reproduction_check_flags_drift_and_ignores_latency(
    tmp_path: Path,
) -> None:
    """R7: seed 42 is checked against the frozen run, with latency excluded from drift.

    Latency tracks host thermal and load state rather than the seed, so a large latency delta
    must not be read as library drift, while a small conformity delta must be.
    """
    from app.research.llm_distillation import seed_variance as sv

    drifted = sv.aggregate(
        _seed_metrics_dir(
            tmp_path / "drift",
            {42: 84.75, 101: 84.75, 202: 84.75},
            overall_verifier_pass_pct={42: 88.14},   # 3.39 pp below frozen 91.53
            mean_latency_ms={42: 90000.0},           # ~78 s above frozen, must be ignored
        )
    )
    repro = drifted["reproduction_check"]
    assert repro["seed_42_present"] is True
    assert repro["deltas"]["overall_verifier_pass_pct"] == round(88.14 - 91.53, 4)
    assert repro["deltas"]["mean_latency_ms"] == round(90000.0 - 11858.3, 4)
    # The headline drift figure reflects the conformity delta, not the latency blow-out.
    assert repro["max_abs_pct_delta_pp"] == 3.39
    assert "Latency is" in repro["note"]

    missing = sv.aggregate(_seed_metrics_dir(tmp_path / "no42", {101: 84.75, 202: 84.75, 303: 84.75}))
    assert missing["reproduction_check"]["seed_42_present"] is False
    assert "Reproduction check not available" in sv.render_markdown(missing)


def test_seed_variance_sd_interval_matches_chi_square_quantiles() -> None:
    """The sd of a handful of seeds is itself imprecise; the reported interval must say so."""
    import math

    from app.research.llm_distillation import seed_variance as sv

    lo5, hi5 = sv.sd_interval(1.0, 5)
    assert math.isclose(lo5, 0.5991, abs_tol=5e-4), lo5
    assert math.isclose(hi5, 2.8736, abs_tol=5e-4), hi5

    lo3, hi3 = sv.sd_interval(1.0, 3)
    assert math.isclose(lo3, 0.5207, abs_tol=5e-4), lo3
    assert math.isclose(hi3, 6.2847, abs_tol=5e-4), hi3

    # Scales linearly in the point estimate, and is undefined past the tabulated df.
    scaled = sv.sd_interval(0.6, 5)
    assert math.isclose(scaled[0], 0.6 * lo5) and math.isclose(scaled[1], 0.6 * hi5)
    assert sv.sd_interval(1.0, 2) is not None
    assert sv.sd_interval(1.0, 1) is None, "df=0 has no interval"
    assert sv.sd_interval(1.0, 50) is None, "df beyond the table must not be guessed"


def test_seed_variance_collect_quarantines_seeds_and_never_touches_frozen_artifacts(
    tmp_path: Path,
) -> None:
    """Regression guard for the clobbering path that made `--collect` mandatory.

    `eval_harness` writes every run into `reports/llm_distillation`, and
    `backfill_additive_metrics` globs `metrics_*.json`, recomputes majority baselines across
    every match and writes the result back. A seed metrics file left in that directory would
    therefore rewrite `best_model_run` / `best_model_pct` inside the frozen metrics on the next
    `--render-only`. `collect_seed_outputs` must move the seed files out and leave every frozen
    artifact byte-identical.
    """
    import hashlib

    import pytest

    from app.research.llm_distillation import seed_variance as sv

    frozen_dir = tmp_path / "llm_distillation"
    frozen_dir.mkdir(parents=True)
    frozen_names = [
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
        "preds_qwen3_4b_distilled.jsonl",
        "benchmark_summary.md",
    ]
    for name in frozen_names:
        (frozen_dir / name).write_text(f"frozen contents of {name}\n", encoding="utf-8")
    digests = {
        n: hashlib.sha256((frozen_dir / n).read_bytes()).hexdigest() for n in frozen_names
    }

    for seed in (42, 101):
        (frozen_dir / f"metrics_qwen3_4b_distilled_seed{seed}.json").write_text("{}", encoding="utf-8")
        (frozen_dir / f"preds_qwen3_4b_distilled_seed{seed}.jsonl").write_text("", encoding="utf-8")
    assert len(list(frozen_dir.glob("metrics_*.json"))) == 5, "seeds pollute the glob before collect"

    seed_dir = tmp_path / "llm_distillation" / "seed_variance"
    moved = sv.collect_seed_outputs(frozen_dir=frozen_dir, seed_dir=seed_dir)

    assert len(moved) == 4, [p.name for _, p in moved]
    # Frozen artifacts: all present, all byte-identical.
    for name in frozen_names:
        path = frozen_dir / name
        assert path.exists(), f"collect removed frozen artifact {name}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digests[name], (
            f"collect modified frozen artifact {name}"
        )
    # The glob the backfill uses now sees only the three frozen runs.
    assert sorted(p.name for p in frozen_dir.glob("metrics_*.json")) == sorted(
        n for n in frozen_names if n.startswith("metrics_")
    )
    assert sorted(p.name for p in seed_dir.glob("*")) == [
        "metrics_qwen3_4b_distilled_seed101.json",
        "metrics_qwen3_4b_distilled_seed42.json",
        "preds_qwen3_4b_distilled_seed101.jsonl",
        "preds_qwen3_4b_distilled_seed42.jsonl",
    ]
    # Idempotent: a second collect finds nothing left to move.
    assert sv.collect_seed_outputs(frozen_dir=frozen_dir, seed_dir=seed_dir) == []

    # Every frozen basename is refused as a write target.
    for name in sv.FROZEN_BASENAMES:
        with pytest.raises(ValueError, match="frozen"):
            sv._assert_not_frozen(frozen_dir / name)
    sv._assert_not_frozen(seed_dir / "seed_variance_table.md")


def test_seed_variance_gate_populated_derivation_reproduces_published_values() -> None:
    """The Gate Populated % derivation must reproduce the three published figures exactly.

    `gates_populated` is absent from all three frozen metrics files and null in all three
    frozen preds files (those preds predate the additive verifier check), so the published
    8.7 / 0.0 / 100.0 come from `parsed_output.blocking_gates` being non-empty. The seed
    aggregator must use that same derivation or per-seed gate figures would not be comparable.
    """
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR
    from app.research.llm_distillation.seed_variance import derive_gate_populated_pct

    published = {
        "qwen3_4b_zeroshot": 8.7,
        "qwen3_4b_constrained_1shot": 0.0,
        "qwen3_4b_distilled": 100.0,
    }
    for label, expected in published.items():
        got = derive_gate_populated_pct(DEFAULT_REPORT_DIR, label)
        assert got == expected, f"{label}: derived {got}, published {expected}"

    assert derive_gate_populated_pct(DEFAULT_REPORT_DIR, "no_such_run") is None


def test_seed_variance_r8_excludes_packed_seed_and_averages_admitted_only(tmp_path: Path) -> None:
    """R8: a packed seed (packing=True, 90 steps, 119 rows) is excluded with reasons and
    never enters mean, sd, sd interval, min, max, range, or the R5 clearance test.
    Also verifies fallback `manifest_seed<n>.json` loading in `load_seed_manifests`.
    """
    import statistics

    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 50.00}
    packed_manifest = {
        "rows": {"train_used_by_trainer": 119},
        "effective_config": {
            "total_optimizer_steps": 90,
            "packing": True,
            "config_drift": [],
        },
    }
    seed_dir = _seed_metrics_dir(
        tmp_path,
        primaries,
        manifest_overrides={303: packed_manifest},
        manifest_layout="flat",
    )
    manifests = sv.load_seed_manifests(seed_dir)
    assert sorted(manifests) == [42, 101, 202, 303]

    summary = sv.aggregate(seed_dir)
    assert summary["admitted_seeds"] == [42, 101, 202]
    assert list(summary["excluded_seeds"].keys()) == [303]
    reasons_text = " | ".join(summary["excluded_seeds"][303])
    # 119 rows is not an accepted row count at all, so the reason names the row count and
    # the accepted set; the step count is not reported because the pair never gets that far.
    assert "119" in reasons_text
    assert "213" in reasons_text and "223" in reasons_text
    assert "packing" in reasons_text

    admitted_vals = [84.75, 81.36, 86.44]
    entry = summary["metrics"]["primary_agreement_pct"]
    expected_mean = round(statistics.mean(admitted_vals), 4)
    expected_sd = round(statistics.stdev(admitted_vals), 4)
    assert entry["n_seeds"] == 3
    assert set(entry["per_seed"].keys()) == {42, 101, 202}
    assert entry["mean"] == expected_mean
    assert entry["sd"] == expected_sd
    assert entry["min"] == 81.36
    assert entry["max"] == 86.44
    assert entry["range_pp"] == round(86.44 - 81.36, 4)
    assert summary["overall_primary_clearance"]["seed_mean_pct"] == expected_mean

    md = sv.render_markdown(summary)
    assert "Excluded seeds (R8" in md
    assert "Seed `303`" in md
    assert "packing" in md


def test_seed_variance_r8_excludes_seed_with_non_empty_config_drift(tmp_path: Path) -> None:
    """R8: non-empty `effective_config.config_drift` excludes a seed even if steps/rows/packing look clean."""
    import statistics

    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 83.05, 202: 40.00, 303: 86.44}
    drifted = {
        "effective_config": {
            "config_drift": ["gradient_accumulation_steps 2 != 4"],
        }
    }
    summary = sv.aggregate(
        _seed_metrics_dir(tmp_path, primaries, manifest_overrides={202: drifted})
    )
    assert summary["admitted_seeds"] == [42, 101, 303]
    assert list(summary["excluded_seeds"].keys()) == [202]
    assert any("gradient_accumulation_steps 2 != 4" in r for r in summary["excluded_seeds"][202])

    entry = summary["metrics"]["primary_agreement_pct"]
    assert entry["mean"] == round(statistics.mean([84.75, 83.05, 86.44]), 4)
    assert 202 not in entry["per_seed"]


def test_seed_variance_r8_admits_seed_with_packing_unsupported(tmp_path: Path) -> None:
    """R8: older TRL versions that lack a `packing` option record `packing: 'unsupported'` and are admitted."""
    import statistics

    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 83.05, 202: 86.44}
    summary = sv.aggregate(
        _seed_metrics_dir(
            tmp_path,
            primaries,
            manifest_overrides={101: {"effective_config": {"packing": "unsupported"}}},
        )
    )
    assert summary["admitted_seeds"] == [42, 101, 202]
    assert summary["excluded_seeds"] == {}
    entry = summary["metrics"]["primary_agreement_pct"]
    assert entry["n_seeds"] == 3
    assert entry["mean"] == round(statistics.mean(primaries.values()), 4)
    assert entry["sd"] is not None


def test_seed_variance_r9_flags_hardware_confounded_sd_across_mixed_gpus(tmp_path: Path) -> None:
    """R9: mixing (Tesla T4, fp16) and (NVIDIA L4, bf16) among admitted seeds marks sd as hardware-confounded."""
    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 83.05, 202: 86.44, 303: 84.75}
    mixed_hw = {
        202: {"hardware": {"gpu": "NVIDIA L4", "bf16_supported": True, "dtype": "bf16"}},
        303: {"hardware": {"gpu": "NVIDIA L4", "bf16_supported": True, "dtype": "bf16"}},
    }
    mixed_summary = sv.aggregate(
        _seed_metrics_dir(tmp_path / "mixed", primaries, manifest_overrides=mixed_hw)
    )
    hw = mixed_summary["hardware"]
    assert hw["confounded"] is True
    assert hw["pairs"] == [
        {"gpu": "NVIDIA L4", "dtype": "bf16"},
        {"gpu": "Tesla T4", "dtype": "fp16"},
    ]
    assert "hardware-confounded" in hw["warning"]
    md_mixed = sv.render_markdown(mixed_summary)
    assert "hardware-confounded" in md_mixed.lower()
    assert "NVIDIA L4 / bf16" in md_mixed and "Tesla T4 / fp16" in md_mixed

    # Homogeneous hardware must NOT trip R9.
    same_summary = sv.aggregate(_seed_metrics_dir(tmp_path / "same", primaries))
    assert same_summary["hardware"]["confounded"] is False
    assert same_summary["hardware"]["pairs"] == [{"gpu": "Tesla T4", "dtype": "fp16"}]
    assert "hardware-confounded" not in sv.render_markdown(same_summary).lower()


def test_seed_variance_require_manifests_raises_and_override_works(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """REQUIRE_MANIFESTS=True raises when any metrics file lacks a manifest; both overrides work."""
    import pytest

    from app.research.llm_distillation import seed_variance as sv

    assert sv.REQUIRE_MANIFESTS is True
    seed_dir = _seed_metrics_dir(tmp_path, {42: 84.75, 101: 83.05, 202: 86.44}, write_manifests=False)

    with pytest.raises(FileNotFoundError, match=r"Drive"):
        sv.aggregate(seed_dir)

    # Keyword override succeeds.
    overridden = sv.aggregate(seed_dir, require_manifests=False)
    assert overridden["admitted_seeds"] == [42, 101, 202]
    assert overridden["excluded_seeds"] == {}

    # Module-constant override also succeeds.
    monkeypatch.setattr(sv, "REQUIRE_MANIFESTS", False)
    via_const = sv.aggregate(seed_dir)
    assert via_const["admitted_seeds"] == [42, 101, 202]


def test_seed_variance_r8_all_excluded_produces_no_statistics_and_clear_message(
    tmp_path: Path,
) -> None:
    """When every scored seed fails R8, no statistics are computed and markdown prints no empty table."""
    from app.research.llm_distillation import seed_variance as sv

    packed = {
        "rows": {"train_used_by_trainer": 119},
        "effective_config": {"total_optimizer_steps": 90, "packing": True, "config_drift": ["packed"]},
    }
    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 81.36},
        manifest_overrides={42: packed, 101: packed},
    )
    summary = sv.aggregate(seed_dir)

    assert summary["admitted_seeds"] == []
    assert summary["n_seeds_admitted"] == 0
    assert sorted(summary["excluded_seeds"]) == [42, 101]
    assert summary["reproduction_check"]["seed_42_present"] is False
    assert summary["overall_primary_clearance"]["survives_seed_variance"] is None
    assert "No admitted seeds" in summary["overall_primary_clearance"]["verdict"]

    for entry in summary["metrics"].values():
        assert entry["n_seeds"] == 0
        assert entry["per_seed"] == {}
        for stat_key in ("mean", "sd", "sd_95ci", "min", "max", "range_pp"):
            assert stat_key not in entry

    md = sv.render_markdown(summary)
    assert "| Metric |" not in md, "all-excluded case must not print an empty metric table"
    assert "No seeds admitted" in md
    assert "Seed `42`" in md and "Seed `101`" in md


def test_seed_variance_r8_admits_the_real_213_row_81_step_run(tmp_path: Path) -> None:
    """R8: 213 rows / 81 steps is the frozen procedure, not drift, and is admitted.

    10 of the 223 train rows exceed max_seq_length=3072, so truncation leaves them with all
    labels -100 and recent Unsloth filters them out before training. They carry no gradient
    either way, so 213 rows is the same procedure as 223; the step count is then arithmetic:
    ceil(213 / 8) * 3 = 81. Rejecting this pair would exclude every real seed and leave the
    arm with no statistics at all.
    """
    from app.research.llm_distillation import seed_variance as sv

    real = {
        "rows": {"train_used_by_trainer": 213},
        "effective_config": {
            "total_optimizer_steps": 81,
            "packing": False,
            "config_drift": [],
        },
    }
    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 81.36, 202: 86.44},
        manifest_overrides={s: real for s in (42, 101, 202)},
    )
    summary = sv.aggregate(seed_dir)
    assert summary["admitted_seeds"] == [42, 101, 202]
    assert summary["excluded_seeds"] == {}
    assert summary["procedure"]["mixed"] is False
    assert summary["procedure"]["pairs"] == [
        {"train_rows": 213, "total_optimizer_steps": 81}
    ]
    assert sv.ACCEPTED_ROWS_TO_STEPS == {223: 84, 213: 81}


def test_seed_variance_r8_excludes_rows_and_steps_that_disagree(tmp_path: Path) -> None:
    """R8: an accepted row count with the wrong step count is still excluded.

    213 rows at the frozen 2 x 4 batch implies 81 steps. A manifest claiming 213 rows but 84
    steps is internally inconsistent -- something changed the batching -- so accepting the
    row count alone is not enough.
    """
    import statistics

    from app.research.llm_distillation import seed_variance as sv

    inconsistent = {
        "rows": {"train_used_by_trainer": 213},
        "effective_config": {
            "total_optimizer_steps": 84,
            "packing": False,
            "config_drift": [],
        },
    }
    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 81.36, 202: 86.44, 303: 50.00},
        manifest_overrides={303: inconsistent},
    )
    summary = sv.aggregate(seed_dir)
    assert summary["admitted_seeds"] == [42, 101, 202]
    reasons = " | ".join(summary["excluded_seeds"][303])
    assert "84" in reasons and "81" in reasons
    entry = summary["metrics"]["primary_agreement_pct"]
    assert entry["n_seeds"] == 3
    assert set(entry["per_seed"].keys()) == {42, 101, 202}
    assert entry["mean"] == round(statistics.mean([84.75, 81.36, 86.44]), 4)


def test_seed_variance_r8_flags_procedurally_mixed_seeds(tmp_path: Path) -> None:
    """R8 across seeds: 213/81 and 223/84 are each valid but must not be silently averaged.

    Both are the frozen procedure on identical gradient content, so neither seed is excluded,
    but they differ by three optimizer updates. That is a training-length difference, so it
    is surfaced the way R9 surfaces a hardware difference rather than folded into the sd.
    """
    from app.research.llm_distillation import seed_variance as sv

    filtered = {
        "rows": {"train_used_by_trainer": 213},
        "effective_config": {
            "total_optimizer_steps": 81,
            "packing": False,
            "config_drift": [],
        },
    }
    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 81.36, 202: 86.44},
        manifest_overrides={42: filtered},  # 101 and 202 keep the 223/84 default
    )
    summary = sv.aggregate(seed_dir)
    assert summary["admitted_seeds"] == [42, 101, 202]
    assert summary["excluded_seeds"] == {}
    proc = summary["procedure"]
    assert proc["mixed"] is True
    assert proc["pairs"] == [
        {"train_rows": 213, "total_optimizer_steps": 81},
        {"train_rows": 223, "total_optimizer_steps": 84},
    ]
    assert "procedurally mixed" in proc["warning"]
    md = sv.render_markdown(summary)
    assert "procedurally mixed" in md
    assert "213 rows / 81 steps" in md and "223 rows / 84 steps" in md


def _make_cli_fixture(
    tmp_path: Path,
    primaries: dict[int, float],
    *,
    manifest_seeds: set[int] | None = None,
    manifest_overrides: dict[int, dict[str, Any]] | None = None,
) -> tuple[Path, Path, dict[str, str]]:
    """Build a throwaway frozen report_dir (with copies of the 3 frozen metrics_*.json plus
    uncollected seed metrics/preds) and a Drive-style manifests source dir."""
    import hashlib
    import shutil

    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    frozen_dir = tmp_path / "reports_copy"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    frozen_names = (
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
    )
    frozen_digests: dict[str, str] = {}
    for name in frozen_names:
        src = DEFAULT_REPORT_DIR / name
        dst = frozen_dir / name
        shutil.copy2(src, dst)
        frozen_digests[name] = hashlib.sha256(dst.read_bytes()).hexdigest()

    base = json.loads((DEFAULT_REPORT_DIR / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8"))
    for seed, primary in primaries.items():
        data = json.loads(json.dumps(base))
        data["run_label"] = f"qwen3_4b_distilled_seed{seed}"
        data["primary_agreement_pct"] = primary
        data["gate_populated_pct"] = 100.0
        data["scoring_config"] = _default_scoring_config()
        (frozen_dir / f"metrics_qwen3_4b_distilled_seed{seed}.json").write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
        (frozen_dir / f"preds_qwen3_4b_distilled_seed{seed}.jsonl").write_text(
            json.dumps(
                {
                    "example_id": "task_b_0017",
                    "task_type": "task_b_watchtower_triage",
                    "parsed_output": {"blocking_gates": ["IDENTITY_VERIFICATION_REQUIRED"]},
                }
            )
            + "\n",
            encoding="utf-8",
        )

    drive_dir = tmp_path / "drive_seed_variance"
    drive_dir.mkdir(parents=True, exist_ok=True)
    to_write = set(primaries) if manifest_seeds is None else manifest_seeds
    default_real_proc = {
        "rows": {"train_used_by_trainer": 213},
        "effective_config": {"total_optimizer_steps": 81, "packing": False, "config_drift": []},
    }
    for seed in sorted(to_write):
        ov = json.loads(json.dumps(default_real_proc))
        if manifest_overrides and seed in manifest_overrides:
            for k, v in manifest_overrides[seed].items():
                if isinstance(v, dict) and isinstance(ov.get(k), dict):
                    ov[k].update(v)
                else:
                    ov[k] = v
        m = _clean_seed_manifest(seed, ov)
        sdir = drive_dir / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    return frozen_dir, drive_dir, frozen_digests


def test_seed_variance_main_happy_path_five_seeds_and_manifest_copy_semantics(
    tmp_path: Path,
) -> None:
    """Task 2.1 & 2.2: CLI happy path across 5 seeds collects metrics/preds, copies manifests
    from Drive without moving them, refuses silent overwrite on drift, and writes JSON/markdown
    identical to direct `aggregate()` / `render_markdown()` calls."""
    import hashlib

    import pytest

    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 83.05, 404: 84.75}
    frozen_dir, drive_dir, frozen_digests = _make_cli_fixture(tmp_path, primaries)

    rc = sv.main(
        [
            "--collect",
            "--manifests-from",
            str(drive_dir),
            "--report-dir",
            str(frozen_dir),
            "--summary-out",
            "cli_summary.json",
            "--table-out",
            "cli_table.md",
        ]
    )
    assert rc == 0

    seed_dir = frozen_dir / "seed_variance"
    summary_path = seed_dir / "cli_summary.json"
    table_path = seed_dir / "cli_table.md"
    assert summary_path.is_file()
    assert table_path.is_file()

    # Original Drive manifests remain intact (copied, never moved) and match destinations byte-for-byte.
    for seed in primaries:
        src_m = drive_dir / f"seed_{seed}" / "manifest.json"
        dst_m = seed_dir / f"seed_{seed}" / "manifest.json"
        assert src_m.is_file(), "collect_seed_manifests must copy, never move, the Drive original"
        assert dst_m.is_file(), "collect_seed_manifests must copy manifest into seed_dir"
        assert src_m.read_bytes() == dst_m.read_bytes()

    # Identical content re-copy is a no-op; differing content raises with both paths named.
    assert sv.collect_seed_manifests(drive_dir, seed_dir=seed_dir) == []
    drifted_src = drive_dir / "seed_101" / "manifest.json"
    orig_src_bytes = drifted_src.read_bytes()
    drifted_src.write_text('{"seed": 101, "tampered": true}\n', encoding="utf-8")
    with pytest.raises(FileExistsError) as exc_info:
        sv.collect_seed_manifests(drive_dir, seed_dir=seed_dir)
    err_msg = str(exc_info.value)
    assert str(drifted_src) in err_msg
    assert str(seed_dir / "seed_101" / "manifest.json") in err_msg
    drifted_src.write_bytes(orig_src_bytes)

    # Written JSON matches direct aggregate() on admitted_seeds and metrics; markdown is byte-identical.
    direct = sv.aggregate(seed_dir)
    direct_roundtrip = json.loads(json.dumps(direct))
    written = json.loads(summary_path.read_text(encoding="utf-8"))
    assert written["admitted_seeds"] == direct_roundtrip["admitted_seeds"] == [42, 101, 202, 303, 404]
    assert written["metrics"] == direct_roundtrip["metrics"]
    assert written["manifest_override_used"] is False
    assert table_path.read_bytes() == sv.render_markdown(direct).encode("utf-8")

    # All three frozen metrics_*.json in the temp fixture are untouched.
    for name, digest in frozen_digests.items():
        assert hashlib.sha256((frozen_dir / name).read_bytes()).hexdigest() == digest


def test_seed_variance_main_missing_manifest_exits_nonzero_and_override_records_flag(
    tmp_path: Path, capsys: Any
) -> None:
    """Task 2.3: missing manifest causes non-zero exit naming `--manifests-from` and Drive path;
    `--allow-missing-manifests` succeeds and records `manifest_override_used: True`."""
    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 83.05, 404: 84.75}
    frozen_dir, drive_dir, _ = _make_cli_fixture(
        tmp_path, primaries, manifest_seeds={42, 101, 202, 404}  # seed 303 manifest absent
    )

    rc_fail = sv.main(
        [
            "--collect",
            "--manifests-from",
            str(drive_dir),
            "--report-dir",
            str(frozen_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc_fail != 0
    assert "--manifests-from" in captured.err
    assert sv.DRIVE_SEED_VARIANCE_PATH in captured.err
    assert "303" in captured.err
    assert not (frozen_dir / "seed_variance" / "seed_variance_summary.json").exists()

    rc_ok = sv.main(
        [
            "--report-dir",
            str(frozen_dir),
            "--allow-missing-manifests",
        ]
    )
    assert rc_ok == 0
    written = json.loads(
        (frozen_dir / "seed_variance" / "seed_variance_summary.json").read_text(encoding="utf-8")
    )
    assert written["manifest_override_used"] is True
    assert written["require_manifests"] is False
    assert written["missing_manifests"] == [303]
    assert written["admitted_seeds"] == [42, 101, 202, 303, 404]


def test_seed_variance_main_all_excluded_by_r8_exits_nonzero_and_writes_no_table(
    tmp_path: Path,
) -> None:
    """Task 2.4: when every seed fails R8, `main()` exits non-zero, writes the exclusion audit
    summary and markdown, and prints no metric table."""
    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 83.05, 404: 84.75}
    packed = {
        "rows": {"train_used_by_trainer": 119},
        "effective_config": {"total_optimizer_steps": 90, "packing": True, "config_drift": ["packed"]},
    }
    frozen_dir, drive_dir, _ = _make_cli_fixture(
        tmp_path, primaries, manifest_overrides={s: packed for s in primaries}
    )

    rc = sv.main(
        [
            "--collect",
            "--manifests-from",
            str(drive_dir),
            "--report-dir",
            str(frozen_dir),
        ]
    )
    assert rc == 2

    seed_dir = frozen_dir / "seed_variance"
    summary = json.loads((seed_dir / "seed_variance_summary.json").read_text(encoding="utf-8"))
    table = (seed_dir / "seed_variance_table.md").read_text(encoding="utf-8")
    assert summary["admitted_seeds"] == []
    assert summary["n_seeds_admitted"] == 0
    assert sorted(int(k) for k in summary["excluded_seeds"]) == [42, 101, 202, 303, 404]
    assert "| Metric |" not in table
    assert "No seeds admitted" in table


def test_seed_variance_main_and_collect_refuse_frozen_basenames(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Task 2.5: `--collect`, `collect_seed_manifests`, and `main()` refuse frozen basenames
    and leave all three frozen `metrics_*.json` in the temp fixture byte-identical."""
    import hashlib

    import pytest

    from app.research.llm_distillation import seed_variance as sv

    primaries = {42: 84.75, 101: 81.36, 202: 86.44, 303: 83.05, 404: 84.75}
    frozen_dir, drive_dir, frozen_digests = _make_cli_fixture(tmp_path, primaries)

    with pytest.raises(ValueError, match="frozen"):
        sv.main(
            [
                "--collect",
                "--manifests-from",
                str(drive_dir),
                "--report-dir",
                str(frozen_dir),
                "--summary-out",
                "metrics_qwen3_4b_distilled.json",
            ]
        )

    with pytest.raises(ValueError, match="frozen"):
        sv.main(
            [
                "--report-dir",
                str(frozen_dir),
                "--table-out",
                "benchmark_summary.md",
            ]
        )

    # Hard refusal on collect_seed_manifests when a source filename is a frozen basename.
    monkeypatch.setattr(sv, "FROZEN_BASENAMES", sv.FROZEN_BASENAMES | {"manifest.json"})
    with pytest.raises(ValueError, match="frozen"):
        sv.collect_seed_manifests(drive_dir, seed_dir=tmp_path / "alt_seed_dir")

    # All three frozen metrics_*.json in frozen_dir remain byte-identical.
    for name, digest in frozen_digests.items():
        assert hashlib.sha256((frozen_dir / name).read_bytes()).hexdigest() == digest


def test_seed_variance_clobbering_hazard_demonstrated_and_prevented_by_collect(
    tmp_path: Path,
) -> None:
    """Task 3: proves in throwaway copies (never touching real reports/llm_distillation/) that
    an uncollected seed metrics file causes `eval_harness.append_additive_diagnostics_to_metrics`
    to overwrite `majority_baselines.*.best_model_run` / `best_model_pct` inside the frozen
    metrics JSONs, and that running `collect_seed_outputs` first prevents the clobbering."""
    import hashlib
    import shutil

    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation import seed_variance as sv
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    frozen_metric_names = (
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
    )

    def _setup_copy(subdir: str) -> tuple[Path, dict[str, str]]:
        d = tmp_path / subdir
        d.mkdir(parents=True, exist_ok=True)
        digests: dict[str, str] = {}
        for item in DEFAULT_REPORT_DIR.iterdir():
            if item.is_file():
                dst = d / item.name
                shutil.copy2(item, dst)
                if item.name in frozen_metric_names:
                    digests[item.name] = hashlib.sha256(dst.read_bytes()).hexdigest()
        # Plant a synthetic seed999 metrics file with an implausibly high score.
        seed999 = json.loads((d / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8"))
        seed999["run_label"] = "qwen3_4b_distilled_seed999"
        seed999["primary_agreement_pct"] = 98.31
        seed999["by_task"]["task_a_disclosure"]["primary_agreement_pct"] = 100.0
        (d / "metrics_qwen3_4b_distilled_seed999.json").write_text(
            json.dumps(seed999, indent=2), encoding="utf-8"
        )
        return d, digests

    # 1. Without --collect: append_additive_diagnostics_to_metrics clobbers the frozen copies.
    unquarantined, before_digests = _setup_copy("unquarantined")
    before_dist = json.loads((unquarantined / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8"))
    assert before_dist["majority_baselines"]["overall"]["primary"]["best_model_run"] == "qwen3_4b_distilled"
    assert before_dist["majority_baselines"]["overall"]["primary"]["best_model_pct"] == 84.75

    eh.append_additive_diagnostics_to_metrics(unquarantined)

    after_dist = json.loads((unquarantined / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8"))
    assert after_dist["majority_baselines"]["overall"]["primary"]["best_model_run"] == "qwen3_4b_distilled_seed999"
    assert after_dist["majority_baselines"]["overall"]["primary"]["best_model_pct"] == 98.31
    assert (
        hashlib.sha256((unquarantined / "metrics_qwen3_4b_distilled.json").read_bytes()).hexdigest()
        != before_digests["metrics_qwen3_4b_distilled.json"]
    )

    # 2. With collect_seed_outputs first: all three frozen copies remain byte-identical.
    quarantined, q_digests = _setup_copy("quarantined")
    moved = sv.collect_seed_outputs(frozen_dir=quarantined, seed_dir=quarantined / "seed_variance")
    assert len(moved) == 1
    eh.append_additive_diagnostics_to_metrics(quarantined)
    for name, expected_sha in q_digests.items():
        assert hashlib.sha256((quarantined / name).read_bytes()).hexdigest() == expected_sha
    clean_dist = json.loads((quarantined / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8"))
    assert clean_dist["majority_baselines"]["overall"]["primary"]["best_model_run"] == "qwen3_4b_distilled"
    assert clean_dist["majority_baselines"]["overall"]["primary"]["best_model_pct"] == 84.75


def _setup_fake_repo_with_frozen_copy(
    tmp_path: Path,
    *,
    copy_frozen_reports: bool = True,
) -> tuple[Path, Path, dict[str, str]]:
    """Build an isolated fake repo_root in tmp_path so eval_harness tests (and mutants)
    cannot read or write the real reports/llm_distillation/ directory."""
    import hashlib
    import shutil

    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR
    from app.research.llm_distillation.corpus_builder import REPO_ROOT as REAL_REPO_ROOT

    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REAL_REPO_ROOT / "config" / "watchtower_instrument_master.csv",
        fake_repo / "config" / "watchtower_instrument_master.csv",
    )
    frozen_copy = fake_repo / "reports" / "llm_distillation"
    frozen_copy.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    if copy_frozen_reports:
        for item in DEFAULT_REPORT_DIR.iterdir():
            if item.is_file():
                dst = frozen_copy / item.name
                shutil.copy2(item, dst)
                digests[item.name] = hashlib.sha256(dst.read_bytes()).hexdigest()
    return fake_repo, frozen_copy, digests


def _make_fake_ollama_query() -> Any:
    """Return a deterministic drop-in replacement for eval_harness._query_ollama that
    echoes each test item's gold_output JSON without touching the network."""
    from app.research.llm_distillation.corpus_builder import DEFAULT_OUTPUT_DIR

    test_rows = [
        json.loads(line)
        for line in (DEFAULT_OUTPUT_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_prompt = {
        row["messages"][1]["content"]: json.dumps(row["gold_output"], ensure_ascii=False)
        for row in test_rows
    }

    def _fake_query(
        client: Any,
        *,
        model: str,
        messages: list[dict[str, str]],
        disable_thinking: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, float]:
        return by_prompt[messages[-1]["content"]], 12.5

    return _fake_query


def _offline_served_model_identity(client: Any, model_name: str) -> dict[str, Any]:
    """Network-free stand-in for eval_harness.fetch_served_model_identity: the identity a run
    records when Ollama reports nothing. The real lookup's failure path is covered, without a
    daemon, by test_fetch_served_model_identity_reads_blob_and_digest_and_never_raises."""
    return {
        "model_name": model_name,
        "gguf_blob_sha256": None,
        "ollama_manifest_digest": None,
        "details": None,
        "source": "test double (offline)",
        "lookup_errors": ["offline test double"],
    }


def test_eval_harness_report_dir_isolates_frozen_baselines_during_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.1: scoring via `main(--report-dir <quarantine>)` runs the full pipeline
    (monkeypatching only `_query_ollama` and `REPO_ROOT`), leaves all three copied frozen
    `metrics_*.json` byte-identical, and keeps `collect_seed_outputs` ignoring the
    quarantine `benchmark_summary.md`."""
    import hashlib

    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation import seed_variance as sv
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    frozen_metric_names = (
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
    )
    real_digests = {
        name: hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest()
        for name in (*frozen_metric_names, "benchmark_summary.md")
    }

    fake_repo, frozen_copy, frozen_digests = _setup_fake_repo_with_frozen_copy(tmp_path)
    quarantine_dir = tmp_path / "quarantine_seed_variance"

    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "fetch_served_model_identity", _offline_served_model_identity)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())

    eh.main(
        [
            "--model",
            "fake-seed-model",
            "--label",
            "qwen3_4b_distilled_seed101",
            "--report-dir",
            str(quarantine_dir),
            "--no-think-flag",
        ]
    )

    # Seed outputs + quarantine benchmark_summary.md land inside quarantine_dir.
    assert (quarantine_dir / "metrics_qwen3_4b_distilled_seed101.json").is_file()
    assert (quarantine_dir / "preds_qwen3_4b_distilled_seed101.jsonl").is_file()
    assert (quarantine_dir / "benchmark_summary.md").is_file()

    # Frozen copy received no seed files and all three metrics_*.json + summary stay byte-identical.
    assert not (frozen_copy / "metrics_qwen3_4b_distilled_seed101.json").exists()
    assert not (frozen_copy / "preds_qwen3_4b_distilled_seed101.jsonl").exists()
    for name in (*frozen_metric_names, "benchmark_summary.md"):
        assert hashlib.sha256((frozen_copy / name).read_bytes()).hexdigest() == frozen_digests[name]

    # Real reports/llm_distillation/ is also untouched.
    for name, expected_sha in real_digests.items():
        assert hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest() == expected_sha

    # Expected consequence: collect_seed_outputs moves only _seed<n> files and leaves
    # quarantine benchmark_summary.md / task_b_attention_divergence_breakdown.json alone.
    moved_dest = tmp_path / "collected_dest"
    moved = sv.collect_seed_outputs(frozen_dir=quarantine_dir, seed_dir=moved_dest)
    assert sorted(dest.name for _, dest in moved) == [
        "metrics_qwen3_4b_distilled_seed101.json",
        "preds_qwen3_4b_distilled_seed101.jsonl",
    ]
    assert (quarantine_dir / "benchmark_summary.md").is_file()
    assert not (moved_dest / "benchmark_summary.md").exists()


def test_eval_harness_report_dir_runs_additive_diagnostics_for_seed_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.2 (regression test for the --no-render trap): a seed scored into a quarantine
    `report_dir` still runs the additive pass inside that directory, populating numeric
    `task_b_attention_label_matches_rule_pct` and `majority_baselines` so R4/R7 remain intact."""
    import pytest
    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation import seed_variance as sv

    fake_repo, _, _ = _setup_fake_repo_with_frozen_copy(tmp_path)
    quarantine_dir = tmp_path / "seed_quarantine"

    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "fetch_served_model_identity", _offline_served_model_identity)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())

    eh.main(
        [
            "--model",
            "fake-seed-model",
            "--label",
            "qwen3_4b_distilled_seed202",
            "--report-dir",
            str(quarantine_dir),
        ]
    )

    metrics_path = quarantine_dir / "metrics_qwen3_4b_distilled_seed202.json"
    assert metrics_path.is_file()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Must be present and numeric (18/23 = 78.26% when echoing gold_output on Task B).
    assert "task_b_attention_label_matches_rule_pct" in data
    rule_pct = data["task_b_attention_label_matches_rule_pct"]
    assert isinstance(rule_pct, (int, float)) and not isinstance(rule_pct, bool)
    assert rule_pct == pytest.approx(78.26, abs=0.01)

    # Additive majority_baselines is populated over the quarantine directory's seed runs only.
    assert isinstance(data.get("majority_baselines"), dict)
    assert (
        data["majority_baselines"]["overall"]["primary"]["best_model_run"]
        == "qwen3_4b_distilled_seed202"
    )
    assert data.get("task_b_attention_label_matches_rule_semantics")

    # seed_variance reads the seed metrics cleanly and extracts the numeric rule conformity.
    loaded = sv.load_seed_metrics(quarantine_dir)
    assert list(loaded.keys()) == [202]
    assert sv._dig(loaded[202], "task_b_attention_label_matches_rule_pct") == pytest.approx(
        78.26, abs=0.01
    )


def test_eval_harness_report_dir_none_preserves_default_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.3: `report_dir=None` (both directly and when `--report-dir` is omitted from CLI)
    resolves to `repo_root / 'reports' / 'llm_distillation'`, preserving default behaviour."""
    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    fake_repo, default_dir, _ = _setup_fake_repo_with_frozen_copy(
        tmp_path, copy_frozen_reports=False
    )
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "fetch_served_model_identity", _offline_served_model_identity)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())

    # Direct API call with report_dir=None.
    eh.evaluate_ollama_model(
        model_name="fake-default",
        run_label="default_direct_check",
        repo_root=fake_repo,
        report_dir=None,
        max_items=3,
    )
    assert (default_dir / "metrics_default_direct_check.json").is_file()
    assert (default_dir / "preds_default_direct_check.jsonl").is_file()
    assert (default_dir / "benchmark_summary.md").is_file()
    assert not (DEFAULT_REPORT_DIR / "metrics_default_direct_check.json").exists()

    # CLI call omitting --report-dir.
    eh.main(
        [
            "--model",
            "fake-default",
            "--label",
            "default_cli_check",
            "--max-items",
            "3",
        ]
    )
    assert (default_dir / "metrics_default_cli_check.json").is_file()
    assert (default_dir / "preds_default_cli_check.jsonl").is_file()
    assert not (DEFAULT_REPORT_DIR / "metrics_default_cli_check.json").exists()


def test_eval_harness_render_only_report_dir_isolated_from_real_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 2.4: `--render-only --report-dir <tmp>` runs the real renderer and additive
    diagnostics strictly inside `<tmp>`, without reading from or writing to the frozen/real
    directory, while bare `--render-only` still resolves to `REPO_ROOT/reports/llm_distillation`."""
    import hashlib
    import shutil

    import pytest
    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    frozen_metric_names = (
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
    )
    real_digests = {
        name: hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest()
        for name in (*frozen_metric_names, "benchmark_summary.md")
    }

    fake_repo, frozen_copy, frozen_digests = _setup_fake_repo_with_frozen_copy(tmp_path)

    # Build an isolated temp report dir with a single seed303 run missing additive fields.
    tmp_render_dir = tmp_path / "render_only_target"
    tmp_render_dir.mkdir(parents=True, exist_ok=True)
    seed_metrics = json.loads(
        (DEFAULT_REPORT_DIR / "metrics_qwen3_4b_distilled.json").read_text(encoding="utf-8")
    )
    seed_metrics["run_label"] = "qwen3_4b_distilled_seed303"
    seed_metrics.pop("task_b_attention_label_matches_rule_pct", None)
    seed_metrics.pop("task_b_attention_label_matches_rule_semantics", None)
    seed_metrics.pop("majority_baselines", None)
    (tmp_render_dir / "metrics_qwen3_4b_distilled_seed303.json").write_text(
        json.dumps(seed_metrics, indent=2), encoding="utf-8"
    )
    shutil.copy2(
        DEFAULT_REPORT_DIR / "preds_qwen3_4b_distilled.jsonl",
        tmp_render_dir / "preds_qwen3_4b_distilled_seed303.jsonl",
    )

    # Monkeypatch ONLY REPO_ROOT for sandbox isolation; render_comparison_markdown and
    # append_additive_diagnostics_to_metrics run completely unmodified.
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "fetch_served_model_identity", _offline_served_model_identity)

    eh.main(["--render-only", "--report-dir", str(tmp_render_dir)])

    rendered_md_path = tmp_render_dir / "benchmark_summary.md"
    assert rendered_md_path.is_file()
    rendered_md = rendered_md_path.read_text(encoding="utf-8")
    assert "| `qwen3_4b_distilled_seed303`" in rendered_md
    # Proves it did not read the frozen runs from the real/default directory.
    assert "| `qwen3_4b_zeroshot`" not in rendered_md
    assert "| `qwen3_4b_constrained_1shot`" not in rendered_md
    assert "| `qwen3_4b_distilled` (`" not in rendered_md

    updated_seed = json.loads(
        (tmp_render_dir / "metrics_qwen3_4b_distilled_seed303.json").read_text(encoding="utf-8")
    )
    assert updated_seed["task_b_attention_label_matches_rule_pct"] == pytest.approx(86.96, abs=0.01)
    assert (
        updated_seed["majority_baselines"]["overall"]["primary"]["best_model_run"]
        == "qwen3_4b_distilled_seed303"
    )

    # Frozen copy and real reports/llm_distillation/ both stay byte-identical.
    for name, expected_sha in frozen_digests.items():
        assert hashlib.sha256((frozen_copy / name).read_bytes()).hexdigest() == expected_sha
    for name, expected_sha in real_digests.items():
        assert hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest() == expected_sha

    # Default --render-only (without --report-dir) still targets REPO_ROOT/reports/llm_distillation.
    (frozen_copy / "benchmark_summary.md").unlink()
    eh.main(["--render-only"])
    assert (frozen_copy / "benchmark_summary.md").is_file()
    for name, expected_sha in real_digests.items():
        assert hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest() == expected_sha


def test_notebook_refuses_to_train_a_seed_on_mismatched_hardware() -> None:
    """The notebook must STOP before training a seed whose GPU class differs from the seeds
    already finished, not warn and spend the hour anyway.

    R9 is an all-or-nothing label: `hw_confounded = len(sorted_pairs) > 1` marks the sd of the
    whole aggregate, not merely the odd seed out. So one seed landing on a different GPU class
    costs an hour of training AND the clean label on every seed already completed. Colab
    allocates whatever GPU is free, which makes that the likely case rather than the unlikely
    one, so the decision has to be taken before the hour is spent. Checked statically by AST;
    nothing here imports torch or unsloth.
    """
    import ast

    from app.research.llm_distillation.corpus_builder import REPO_ROOT as REAL_REPO_ROOT

    nb_path = (
        REAL_REPO_ROOT / "notebooks" / "DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb"
    )
    assert nb_path.is_file(), f"Missing notebook at {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    trees: list[ast.Module] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        try:
            trees.append(ast.parse("".join(cell.get("source", []))))
        except SyntaxError:
            continue

    # 1. The opt-out flag exists and defaults to False, so the guard is on unless asked otherwise.
    flag_values = [
        ast.literal_eval(node.value)
        for tree in trees
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "ALLOW_HARDWARE_MIXING"
    ]
    assert flag_values == [False], (
        f"expected exactly one ALLOW_HARDWARE_MIXING = False in the notebook, got {flag_values}"
    )

    # 2. train_one_seed raises on a hardware mismatch, and only when mixing is not allowed.
    train_fn = next(
        (
            node
            for tree in trees
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "train_one_seed"
        ),
        None,
    )
    assert train_fn is not None, "Could not locate train_one_seed() in the notebook"

    mismatch_branches = [
        node
        for node in ast.walk(train_fn)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "hw_mismatch"
    ]
    assert len(mismatch_branches) == 1, (
        f"expected one `if hw_mismatch:` branch, found {len(mismatch_branches)}"
    )
    branch = mismatch_branches[0]

    raises = [n for n in ast.walk(branch) if isinstance(n, ast.Raise)]
    assert raises, (
        "`if hw_mismatch:` does not raise. A warning lets the seed train for an hour and then "
        "lose the clean R9 label for the whole aggregate."
    )
    raised_types = {
        n.exc.func.id
        for n in raises
        if isinstance(n.exc, ast.Call) and isinstance(n.exc.func, ast.Name)
    }
    assert "RuntimeError" in raised_types, f"expected a RuntimeError, got {raised_types}"

    # The raise must sit under `if not ALLOW_HARDWARE_MIXING:` so the flag genuinely opts out.
    guarded = [
        node
        for node in ast.walk(branch)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.UnaryOp)
        and isinstance(node.test.op, ast.Not)
        and isinstance(node.test.operand, ast.Name)
        and node.test.operand.id == "ALLOW_HARDWARE_MIXING"
        and any(isinstance(n, ast.Raise) for n in ast.walk(node))
    ]
    assert guarded, (
        "the raise is not guarded by `if not ALLOW_HARDWARE_MIXING:`, so the documented opt-out "
        "either does not work or is not what stops the run"
    )

    # 3. The operator is told which rule bites and how to proceed.
    branch_src = ast.dump(branch)
    assert "R9" in branch_src, "the message does not name R9"
    assert "ALLOW_HARDWARE_MIXING" in branch_src, "the message does not name the opt-out flag"


def test_notebook_aggregator_manifest_contract_and_step_arithmetic() -> None:
    """Task 1: statically parse the Colab seed-variance notebook (.ipynb) via AST (no exec of
    unsloth/torch cells) and verify:
      1. Every manifest key path read by `seed_variance` R8/R9 is written in the notebook's
         `manifest = {...}` dict literal inside `train_one_seed`.
      2. The notebook's `FROZEN` config and `_expected_steps(rows)` step arithmetic agree with
         `seed_variance.ACCEPTED_ROWS_TO_STEPS` ({213: 81, 223: 84} at 2 x 4 x 3).
    """
    import ast

    from app.research.llm_distillation import seed_variance as sv
    from app.research.llm_distillation.corpus_builder import REPO_ROOT as REAL_REPO_ROOT

    nb_path = (
        REAL_REPO_ROOT / "notebooks" / "DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb"
    )
    assert nb_path.is_file(), f"Missing notebook at {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    # Parse all pure-Python code cells via AST (skip Colab magic cells such as %pip).
    parsed_cells: list[tuple[int, ast.Module]] = []
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        parsed_cells.append((idx, tree))

    # 1. Locate FROZEN config, EXPECTED_SPLIT_ROWS, EXPECTED_DROPPED_TRAIN, and _expected_steps.
    frozen_cfg: dict[str, Any] | None = None
    expected_split_rows: dict[str, int] | None = None
    expected_dropped_train: int | None = None
    expected_steps_fn_node: ast.FunctionDef | None = None

    for _, tree in parsed_cells:
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name == "FROZEN" and isinstance(node.value, ast.Call):
                    assert isinstance(node.value.func, ast.Name) and node.value.func.id == "dict"
                    frozen_cfg = {
                        kw.arg: ast.literal_eval(kw.value)
                        for kw in node.value.keywords
                        if kw.arg is not None
                    }
                elif name == "EXPECTED_SPLIT_ROWS":
                    expected_split_rows = ast.literal_eval(node.value)
                elif name == "EXPECTED_DROPPED_TRAIN":
                    expected_dropped_train = ast.literal_eval(node.value)
            elif isinstance(node, ast.FunctionDef) and node.name == "_expected_steps":
                expected_steps_fn_node = node

    assert frozen_cfg is not None, "Could not locate FROZEN dict in notebook"
    assert expected_split_rows is not None, "Could not locate EXPECTED_SPLIT_ROWS in notebook"
    assert expected_dropped_train is not None, "Could not locate EXPECTED_DROPPED_TRAIN in notebook"
    assert expected_steps_fn_node is not None, "Could not locate _expected_steps() in notebook"

    assert frozen_cfg["per_device_train_batch_size"] == 2
    assert frozen_cfg["gradient_accumulation_steps"] == 4
    assert frozen_cfg["num_train_epochs"] == 3
    assert frozen_cfg["packing"] is False
    assert expected_split_rows["train.jsonl"] == 223
    assert expected_dropped_train == 10

    # Verify _expected_steps AST structure uses ceil and frozen batch/grad-accum/epochs, then
    # evaluate ONLY that pure-math function AST (zero unsloth/torch imports).
    step_fn_calls = [
        n.func.attr
        for n in ast.walk(expected_steps_fn_node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert "ceil" in step_fn_calls
    fn_mod = ast.Module(body=[expected_steps_fn_node], type_ignores=[])
    ast.fix_missing_locations(fn_mod)
    ns: dict[str, Any] = {"FROZEN": frozen_cfg}
    exec(compile(fn_mod, "<notebook:_expected_steps>", "exec"), ns)
    nb_expected_steps = ns["_expected_steps"]

    n_train = expected_split_rows["train.jsonl"]
    nb_rows_to_steps = {
        n_train: nb_expected_steps(n_train),
        n_train - expected_dropped_train: nb_expected_steps(n_train - expected_dropped_train),
    }
    assert nb_rows_to_steps == {223: 84, 213: 81}
    assert nb_rows_to_steps == sv.ACCEPTED_ROWS_TO_STEPS

    # 2. Locate `manifest = { ... }` inside `train_one_seed` and extract all nested string key paths.
    manifest_dict_node: ast.Dict | None = None
    train_fn_node: ast.FunctionDef | None = None
    for _, tree in parsed_cells:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "train_one_seed":
                train_fn_node = node
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id == "manifest"
                        and isinstance(sub.value, ast.Dict)
                    ):
                        manifest_dict_node = sub.value

    assert train_fn_node is not None, "Could not locate train_one_seed() in notebook"
    assert manifest_dict_node is not None, "Could not locate `manifest = {...}` dict literal in train_one_seed()"

    def _collect_dict_paths(dnode: ast.Dict, prefix: str = "") -> set[str]:
        paths: set[str] = set()
        for k_node, v_node in zip(dnode.keys, dnode.values):
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                full = f"{prefix}.{k_node.value}" if prefix else k_node.value
                paths.add(full)
                if isinstance(v_node, ast.Dict):
                    paths.update(_collect_dict_paths(v_node, full))
        return paths

    written_paths = _collect_dict_paths(manifest_dict_node)
    required_by_aggregator = {
        "effective_config.config_drift",
        "effective_config.total_optimizer_steps",
        "effective_config.packing",
        "rows.train_used_by_trainer",
        "hardware.gpu",
        "hardware.dtype",
    }
    missing = required_by_aggregator - written_paths
    assert not missing, f"Notebook manifest dict is missing key path(s) read by seed_variance: {sorted(missing)}"

    # Confirm train_one_seed also writes to `seed_{seed}/manifest.json` (matching MANIFEST_DIR_RE).
    str_constants = {
        n.value
        for n in ast.walk(train_fn_node)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert "manifest.json" in str_constants
    assert "seed_" in str_constants


def test_seed_variance_e2e_workflow_chain_and_failure_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Task 2: end-to-end integration test of the documented §5.3 workflow:
      1. Score 5 synthetically perturbed seeds through real `eval_harness.main(--report-dir ...)`
         into a quarantine directory (monkeypatching only `_query_ollama` and `REPO_ROOT`,
         reusing `_setup_fake_repo_with_frozen_copy` and `_make_fake_ollama_query`).
      2. Write 5 notebook-exact `seed_<n>/manifest.json` files.
      3. Run `seed_variance.main(--collect --manifests-from ...)` and verify happy-path output,
         frozen-baseline isolation, and `--collect` sweep behaviour.
      4. Exercise the three real failure variants on the exact same scored seed outputs:
         procedurally mixed (213/81 + 223/84), hardware-confounded (L4/bf16 + T4/fp16),
         and fail-closed missing manifest.
      5. R10: seeds are scored as §5.3 now documents (no `--no-think-flag`), so all five are
         admitted; a seed re-scored with `--no-think-flag`, and one whose metrics file records
         no scoring_config, are excluded with reasons.
    """
    import hashlib
    import shutil

    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation import seed_variance as sv
    from app.research.llm_distillation.adjudication import DEFAULT_REPORT_DIR

    seeds = [42, 101, 202, 303, 404]
    frozen_metric_names = (
        "metrics_qwen3_4b_distilled.json",
        "metrics_qwen3_4b_zeroshot.json",
        "metrics_qwen3_4b_constrained_1shot.json",
    )
    real_digests = {
        name: hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest()
        for name in (*frozen_metric_names, "benchmark_summary.md")
    }

    fake_repo, frozen_copy, frozen_digests = _setup_fake_repo_with_frozen_copy(tmp_path)
    quarantine_dir = fake_repo / "reports" / "llm_distillation" / "seed_variance"
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(
        eh,
        "fetch_served_model_identity",
        lambda client, model_name: {"model_name": model_name, "gguf_blob_sha256": None},
    )

    # Reuse _make_fake_ollama_query() and apply a deterministic per-seed synthetic perturbation:
    # for seed index k (0..4), flip the first k Task A `is_dse_listed_event=True` responses to
    # False (with matching NON_DSE_IRRELEVANT / trading_code=None) so primary_agreement_pct
    # varies across seeds (100.00%, 98.31%, 96.61%, 94.92%, 93.22%) with a real non-zero sd.
    base_query = _make_fake_ollama_query()
    for seed_idx, seed in enumerate(seeds):
        flipped_count = 0

        def _perturbed_query(
            client: Any,
            *,
            model: str,
            messages: list[dict[str, str]],
            disable_thinking: bool = True,
            json_schema: dict[str, Any] | None = None,
            _limit: int = seed_idx,
        ) -> tuple[str, float]:
            nonlocal flipped_count
            raw, lat = base_query(
                client,
                model=model,
                messages=messages,
                disable_thinking=disable_thinking,
                json_schema=json_schema,
            )
            obj = json.loads(raw)
            if (
                flipped_count < _limit
                and "is_dse_listed_event" in obj
                and obj["is_dse_listed_event"] is True
            ):
                flipped_count += 1
                obj["is_dse_listed_event"] = False
                obj["event_type"] = "NON_DSE_IRRELEVANT"
                obj["trading_code"] = None
                return json.dumps(obj, ensure_ascii=False), lat + float(_limit)
            return raw, lat

        monkeypatch.setattr(eh, "_query_ollama", _perturbed_query)
        eh.main(
            [
                "--model",
                f"fake-seed-{seed}",
                "--label",
                f"qwen3_4b_distilled_seed{seed}",
                "--report-dir",
                str(quarantine_dir),
            ]
        )

    # Frozen copies and real reports/llm_distillation/ must be untouched after all 5 scoring runs.
    for name in (*frozen_metric_names, "benchmark_summary.md"):
        assert hashlib.sha256((frozen_copy / name).read_bytes()).hexdigest() == frozen_digests[name]
    for name, expected_sha in real_digests.items():
        assert hashlib.sha256((DEFAULT_REPORT_DIR / name).read_bytes()).hexdigest() == expected_sha

    def _write_notebook_manifest(
        drive_root: Path,
        seed: int,
        *,
        train_rows: int = 213,
        total_steps: int = 81,
        gpu: str = "NVIDIA L4",
        dtype: str = "bf16",
    ) -> None:
        m = {
            "seed": seed,
            "frozen_config": {
                "model_name": "unsloth/Qwen3-4B-unsloth-bnb-4bit",
                "max_seq_length": 3072,
                "lora_r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.0,
                "use_rslora": True,
                "target_modules": [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                "per_device_train_batch_size": 2,
                "per_device_eval_batch_size": 2,
                "gradient_accumulation_steps": 4,
                "num_train_epochs": 3,
                "learning_rate": 2e-4,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.06,
                "weight_decay": 0.01,
                "optim": "adamw_8bit",
                "packing": False,
            },
            "varied": {"random_state": seed, "seed": seed, "data_seed": seed},
            "library_versions": {"unsloth": "2026.1", "trl": "0.15.0"},
            "trl_api_keys": {
                "sft_config_seq_key": "max_seq_length",
                "sft_trainer_tokenizer_key": "processing_class",
            },
            "rows": {
                "train_formatted": 223,
                "val_formatted": 46,
                "train_used_by_trainer": train_rows,
                "val_used_by_trainer": 45 if train_rows == 213 else 46,
            },
            "effective_config": {
                "per_device_train_batch_size": 2,
                "gradient_accumulation_steps": 4,
                "steps_per_epoch": total_steps // 3,
                "total_optimizer_steps": total_steps,
                "packing": False,
                "padding_free": False,
                "warmup": {"warmup_steps": 5},
                "dropped_over_length_rows": {
                    "train": 223 - train_rows,
                    "val": 1 if train_rows == 213 else 0,
                },
                "config_drift": [],
            },
            "hardware": {
                "gpu": gpu,
                "bf16_supported": dtype == "bf16",
                "dtype": dtype,
                "mismatched_with_earlier_seeds": [],
            },
            "train_runtime_sec": 1700.0,
            "final_train_loss": 0.42,
            "best_eval_loss": 0.51,
            "eval_loss_per_epoch": [0.62, 0.54, 0.51],
            "gguf_file": f"qwen3-4b-seed{seed}.Q4_K_M.gguf",
            "proxy_preds_file": f"proxy_preds_seed_{seed}.jsonl",
            "proxy_comparable_to_frozen_benchmark": False,
            "wall_clock_sec": 3000.0,
        }
        sdir = drive_root / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    # 2. Build Drive manifest tree (all 5 seeds: 213 rows / 81 steps, NVIDIA L4 / bf16).
    drive_happy = tmp_path / "drive_happy"
    for s in seeds:
        _write_notebook_manifest(drive_happy, s)

    # 3. Run documented step 3 (`seed_variance --collect --manifests-from`) on the quarantine dir.
    rc = sv.main(
        [
            "--report-dir",
            str(frozen_copy),
            "--seed-dir",
            str(quarantine_dir),
            "--collect",
            "--manifests-from",
            str(drive_happy),
        ]
    )
    assert rc == 0

    summary = json.loads(
        (quarantine_dir / "seed_variance_summary.json").read_text(encoding="utf-8")
    )
    table_md = (quarantine_dir / "seed_variance_table.md").read_text(encoding="utf-8")

    assert summary["n_seeds_completed"] == 5
    assert summary["n_seeds_admitted"] == 5
    assert summary["admitted_seeds"] == seeds
    assert summary["procedure"]["mixed"] is False
    assert summary["hardware"]["confounded"] is False
    assert summary["excluded_seeds"] == {}
    assert summary["scoring"]["mixed"] is False
    for s in seeds:
        scored = json.loads(
            (quarantine_dir / f"metrics_qwen3_4b_distilled_seed{s}.json").read_text(encoding="utf-8")
        )
        assert scored["scoring_config"] == sv.PREREGISTERED_SCORING_CONFIG

    prim = summary["metrics"]["primary_agreement_pct"]
    assert prim["n_seeds"] == 5
    assert prim["sd"] is not None and prim["sd"] > 0
    assert isinstance(prim.get("sd_95ci"), list) and len(prim["sd_95ci"]) == 2
    assert prim["sd_95ci"][0] < prim["sd"] < prim["sd_95ci"][1]
    assert summary["metrics"]["task_b_attention_label_matches_rule_pct"]["n_seeds"] == 5

    for s in seeds:
        assert str(s) in table_md
    assert "Teacher Agreement (Primary) %" in table_md
    assert "procedurally mixed" not in table_md.lower()
    assert "hardware-confounded" not in table_md.lower()

    # Safety-net --collect sweep check: verify `--collect` actually sweeps stray seed outputs
    # from --report-dir into --seed-dir when they land outside quarantine.
    stray_dir = tmp_path / "stray_report_dir"
    stray_dir.mkdir(parents=True, exist_ok=True)
    swept_seed_dir = tmp_path / "swept_seed_dir"
    for s in seeds:
        shutil.copy2(
            quarantine_dir / f"metrics_qwen3_4b_distilled_seed{s}.json",
            stray_dir / f"metrics_qwen3_4b_distilled_seed{s}.json",
        )
        shutil.copy2(
            quarantine_dir / f"preds_qwen3_4b_distilled_seed{s}.jsonl",
            stray_dir / f"preds_qwen3_4b_distilled_seed{s}.jsonl",
        )
    rc_sweep = sv.main(
        [
            "--report-dir",
            str(stray_dir),
            "--seed-dir",
            str(swept_seed_dir),
            "--collect",
            "--manifests-from",
            str(drive_happy),
        ]
    )
    assert rc_sweep == 0
    for s in seeds:
        assert (swept_seed_dir / f"metrics_qwen3_4b_distilled_seed{s}.json").is_file()
        assert not (stray_dir / f"metrics_qwen3_4b_distilled_seed{s}.json").exists()
    swept_summary = json.loads(
        (swept_seed_dir / "seed_variance_summary.json").read_text(encoding="utf-8")
    )
    assert swept_summary["n_seeds_admitted"] == 5

    def _clone_scored_seeds(dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for s in seeds:
            shutil.copy2(
                quarantine_dir / f"metrics_qwen3_4b_distilled_seed{s}.json",
                dest_dir / f"metrics_qwen3_4b_distilled_seed{s}.json",
            )
            shutil.copy2(
                quarantine_dir / f"preds_qwen3_4b_distilled_seed{s}.jsonl",
                dest_dir / f"preds_qwen3_4b_distilled_seed{s}.jsonl",
            )

    # Variant A — Procedurally mixed: seed 404 uses 223 rows -> 84 steps while others use 213 -> 81.
    mixed_seed_dir = tmp_path / "variant_mixed_seeds"
    _clone_scored_seeds(mixed_seed_dir)
    drive_mixed = tmp_path / "drive_mixed"
    for s in seeds:
        _write_notebook_manifest(
            drive_mixed,
            s,
            train_rows=(223 if s == 404 else 213),
            total_steps=(84 if s == 404 else 81),
        )
    rc_mixed = sv.main(
        [
            "--report-dir",
            str(frozen_copy),
            "--seed-dir",
            str(mixed_seed_dir),
            "--collect",
            "--manifests-from",
            str(drive_mixed),
        ]
    )
    assert rc_mixed == 0
    mixed_summary = json.loads(
        (mixed_seed_dir / "seed_variance_summary.json").read_text(encoding="utf-8")
    )
    mixed_md = (mixed_seed_dir / "seed_variance_table.md").read_text(encoding="utf-8")
    assert mixed_summary["n_seeds_admitted"] == 5
    assert mixed_summary["procedure"]["mixed"] is True
    assert "procedurally mixed" in mixed_md.lower()
    assert "213 rows / 81 steps" in mixed_md
    assert "223 rows / 84 steps" in mixed_md

    # Variant B — Hardware-confounded: seed 404 ran on Tesla T4 / fp16 vs NVIDIA L4 / bf16.
    hw_seed_dir = tmp_path / "variant_hw_seeds"
    _clone_scored_seeds(hw_seed_dir)
    drive_hw = tmp_path / "drive_hw"
    for s in seeds:
        _write_notebook_manifest(
            drive_hw,
            s,
            gpu=("Tesla T4" if s == 404 else "NVIDIA L4"),
            dtype=("fp16" if s == 404 else "bf16"),
        )
    rc_hw = sv.main(
        [
            "--report-dir",
            str(frozen_copy),
            "--seed-dir",
            str(hw_seed_dir),
            "--collect",
            "--manifests-from",
            str(drive_hw),
        ]
    )
    assert rc_hw == 0
    hw_summary = json.loads(
        (hw_seed_dir / "seed_variance_summary.json").read_text(encoding="utf-8")
    )
    hw_md = (hw_seed_dir / "seed_variance_table.md").read_text(encoding="utf-8")
    assert hw_summary["n_seeds_admitted"] == 5
    assert hw_summary["hardware"]["confounded"] is True
    assert "hardware-confounded" in hw_md.lower()
    assert "Seed sd [95% CI on sd] (hardware-confounded)" in hw_md

    # Variant C — Fail-closed: one manifest (seed 404) absent.
    missing_seed_dir = tmp_path / "variant_missing_seeds"
    _clone_scored_seeds(missing_seed_dir)
    drive_missing = tmp_path / "drive_missing"
    for s in seeds:
        if s != 404:
            _write_notebook_manifest(drive_missing, s)
    capsys.readouterr()
    rc_missing = sv.main(
        [
            "--report-dir",
            str(frozen_copy),
            "--seed-dir",
            str(missing_seed_dir),
            "--collect",
            "--manifests-from",
            str(drive_missing),
        ]
    )
    err_out = capsys.readouterr().err
    assert rc_missing != 0
    assert "--manifests-from" in err_out
    assert sv.DRIVE_SEED_VARIANCE_PATH in err_out
    assert "404" in err_out

    # Variant D — R10 scoring parity on real eval_harness output: seed 404 is re-scored with
    # `--no-think-flag` (the configuration §5.3 forbids) and seed 303's metrics file is stripped
    # of scoring_config (as a pre-R10 harness would have written it). Both are excluded with
    # reasons; the three seeds scored the documented way are still admitted.
    r10_seed_dir = tmp_path / "variant_r10_seeds"
    r10_seed_dir.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        if s == 404:
            continue
        for name in (
            f"metrics_qwen3_4b_distilled_seed{s}.json",
            f"preds_qwen3_4b_distilled_seed{s}.jsonl",
        ):
            shutil.copy2(quarantine_dir / name, r10_seed_dir / name)
    monkeypatch.setattr(eh, "_query_ollama", base_query)
    eh.main(
        [
            "--model",
            "fake-seed-404",
            "--label",
            "qwen3_4b_distilled_seed404",
            "--no-think-flag",
            "--report-dir",
            str(r10_seed_dir),
        ]
    )
    stripped_path = r10_seed_dir / "metrics_qwen3_4b_distilled_seed303.json"
    stripped = json.loads(stripped_path.read_text(encoding="utf-8"))
    del stripped["scoring_config"]
    stripped_path.write_text(json.dumps(stripped, indent=2), encoding="utf-8")
    rc_r10 = sv.main(
        [
            "--report-dir",
            str(frozen_copy),
            "--seed-dir",
            str(r10_seed_dir),
            "--collect",
            "--manifests-from",
            str(drive_happy),
        ]
    )
    assert rc_r10 == 0
    r10_summary = json.loads(
        (r10_seed_dir / "seed_variance_summary.json").read_text(encoding="utf-8")
    )
    r10_md = (r10_seed_dir / "seed_variance_table.md").read_text(encoding="utf-8")
    assert r10_summary["admitted_seeds"] == [42, 101, 202]
    # JSON object keys: the summary file stores seed numbers as strings.
    assert sorted(r10_summary["excluded_seeds"]) == ["303", "404"]
    excluded_404 = " ".join(r10_summary["excluded_seeds"]["404"])
    excluded_303 = " ".join(r10_summary["excluded_seeds"]["303"])
    assert "disable_thinking" in excluded_404 and "--no-think-flag" in excluded_404
    assert "records no scoring_config" in excluded_303
    assert "--label qwen3_4b_distilled_seed303" in excluded_303
    assert "R10" in r10_md and "--no-think-flag" in r10_md


def test_seed_variance_table_is_printable_on_a_windows_console(tmp_path: Path) -> None:
    """The rendered table reaches the operator through `print(table)` in `main()`, and a stock
    Windows console encodes stdout as cp1252. A typographic character with no cp1252 mapping
    (U+2212 MINUS SIGN once sat in the `mean - 1 sd` clause) raised UnicodeEncodeError *after*
    the summary and table had already been written, so a finished aggregate surfaced to the
    operator as a traceback and a non-zero exit. Keep the table encodable, and keep the module
    free of characters cp1252 cannot represent."""
    from app.research.llm_distillation import seed_variance as sv

    summary = sv.aggregate(
        _seed_metrics_dir(tmp_path, {42: 84.75, 101: 81.36, 202: 86.44, 303: 79.66, 404: 83.05})
    )
    table = sv.render_markdown(summary)

    # The clause that carried the offending character must still be rendered, so this test
    # cannot pass merely because the sd clause stopped being emitted.
    assert "mean - 1 sd" in table
    table.encode("cp1252")

    source = Path(sv.__file__).read_text(encoding="utf-8")
    unencodable = sorted(
        {f"U+{ord(ch):04X}" for ch in source if ord(ch) > 127 and not _encodable_cp1252(ch)}
    )
    assert not unencodable, f"seed_variance.py holds characters cp1252 cannot encode: {unencodable}"


def _encodable_cp1252(ch: str) -> bool:
    try:
        ch.encode("cp1252")
    except UnicodeEncodeError:
        return False
    return True


# ---------------------------------------------------------------------------
# Scoring provenance (scoring_config / served_model) and seed_variance R10
# ---------------------------------------------------------------------------

_FAKE_BLOB = "ab" * 32
_FAKE_MANIFEST_DIGEST = "cd" * 32


def _fake_served_model_identity(client: Any, model_name: str) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "gguf_blob_sha256": _FAKE_BLOB,
        "ollama_manifest_digest": _FAKE_MANIFEST_DIGEST,
        "details": {"format": "gguf", "quantization_level": "Q4_K_M"},
        "source": "test double",
        "lookup_errors": [],
    }


def test_eval_harness_records_scoring_config_with_preregistered_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real `evaluate_ollama_model` run (only `_query_ollama`, `REPO_ROOT` and the Ollama
    identity lookup replaced) writes a `scoring_config` equal to the R10 pre-registered value,
    records the served artifact, and leaves every pre-existing metrics key and value exactly
    what `summarize_eval_records` produces from the same preds."""
    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation import seed_variance as sv

    fake_repo, _, _ = _setup_fake_repo_with_frozen_copy(tmp_path)
    quarantine_dir = tmp_path / "seed_quarantine"
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())
    monkeypatch.setattr(eh, "fetch_served_model_identity", _fake_served_model_identity)

    label = "qwen3_4b_distilled_seed101"
    eh.main(["--model", "fake-seed-101", "--label", label, "--report-dir", str(quarantine_dir)])
    data = json.loads((quarantine_dir / f"metrics_{label}.json").read_text(encoding="utf-8"))

    assert data["scoring_config"] == {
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
    assert sv._canonical(data["scoring_config"]) == sv._canonical(sv.PREREGISTERED_SCORING_CONFIG)
    assert data["scoring_config"]["generation_options"] == eh.OLLAMA_GENERATION_OPTIONS
    assert sv._check_r10_scoring_parity(data) == []
    assert data["served_model"]["gguf_blob_sha256"] == _FAKE_BLOB
    assert data["served_model"]["ollama_manifest_digest"] == _FAKE_MANIFEST_DIGEST

    # Additive only: every key summarize_eval_records emits is present with the identical value.
    records = [
        json.loads(line)
        for line in (quarantine_dir / f"preds_{label}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = eh.summarize_eval_records(records, run_label=label, model_name="fake-seed-101")
    assert "scoring_config" not in expected and "served_model" not in expected
    for key, value in expected.items():
        assert data[key] == value, key

    # Non-default flags are recorded as given, so a deviating run cannot pass for a default one.
    other_dir = tmp_path / "other_quarantine"
    eh.main(
        [
            "--model", "fake-seed-101", "--label", "qwen3_4b_distilled_seed909",
            "--report-dir", str(other_dir), "--no-think-flag", "--max-items", "3",
        ]
    )
    other = json.loads(
        (other_dir / "metrics_qwen3_4b_distilled_seed909.json").read_text(encoding="utf-8")
    )
    assert other["scoring_config"]["disable_thinking"] is False
    assert other["scoring_config"]["max_items"] == 3
    assert other["n"] == 3


def test_eval_harness_scoring_config_survives_the_additive_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`append_additive_diagnostics_to_metrics` loads each metrics file, sets its additive keys
    and writes it back. Force a real rewrite (by removing one additive key first) through both
    the direct call and `--render-only`, and prove scoring_config and served_model survive."""
    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation.corpus_builder import DEFAULT_OUTPUT_DIR

    fake_repo, _, _ = _setup_fake_repo_with_frozen_copy(tmp_path)
    quarantine_dir = tmp_path / "seed_quarantine"
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())
    monkeypatch.setattr(eh, "fetch_served_model_identity", _fake_served_model_identity)

    label = "qwen3_4b_distilled_seed202"
    eh.main(["--model", "fake-seed-202", "--label", label, "--report-dir", str(quarantine_dir)])
    path = quarantine_dir / f"metrics_{label}.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    assert "scoring_config" in before and "served_model" in before

    for rerun in (
        lambda: eh.append_additive_diagnostics_to_metrics(quarantine_dir, corpus_dir=DEFAULT_OUTPUT_DIR),
        lambda: eh.main(["--render-only", "--report-dir", str(quarantine_dir)]),
    ):
        stale = json.loads(path.read_text(encoding="utf-8"))
        del stale["task_b_attention_label_matches_rule_semantics"]
        path.write_text(json.dumps(stale, indent=2, ensure_ascii=False), encoding="utf-8")
        rerun()
        after = json.loads(path.read_text(encoding="utf-8"))
        # The pass really rewrote the file ...
        assert after["task_b_attention_label_matches_rule_semantics"]
        # ... and the provenance came through the round trip unchanged.
        assert after["scoring_config"] == before["scoring_config"]
        assert after["served_model"] == before["served_model"]


def test_fetch_served_model_identity_reads_blob_and_digest_and_never_raises() -> None:
    """The identity lookup records only identifiers Ollama actually returned, records None
    otherwise, and never raises (a scoring run must not fail over provenance metadata)."""
    import httpx

    from app.research.llm_distillation import eval_harness as eh

    blob = "0123456789abcdef" * 4
    digest = "fedcba9876543210" * 4

    def _client(show: Any, tags: Any) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            route = show if request.url.path == "/api/show" else tags
            if isinstance(route, Exception):
                raise route
            return route

        return httpx.Client(transport=httpx.MockTransport(handler))

    good_show = httpx.Response(
        200,
        json={
            "modelfile": (
                '# Modelfile generated by "ollama show"\n'
                f"FROM C:\\Users\\op\\.ollama\\models\\blobs\\sha256-{blob}\n"
                'TEMPLATE """{{ .Prompt }}"""\n'
            ),
            "details": {"format": "gguf", "family": "qwen3", "quantization_level": "Q4_K_M"},
        },
    )
    good_tags = httpx.Response(
        200, json={"models": [{"name": "dse-seed101:latest", "digest": digest}]}
    )

    ok = eh.fetch_served_model_identity(_client(good_show, good_tags), "dse-seed101")
    assert ok["gguf_blob_sha256"] == blob
    assert ok["ollama_manifest_digest"] == digest
    assert ok["details"]["quantization_level"] == "Q4_K_M"
    assert ok["lookup_errors"] == []

    # Ollama not running: both identifiers None, no exception, and /api/tags is not awaited.
    tags_called: list[bool] = []

    def _down(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            raise httpx.ConnectError("refused")
        tags_called.append(True)
        return good_tags

    down = httpx.Client(transport=httpx.MockTransport(_down))
    dead = eh.fetch_served_model_identity(down, "dse-seed101")
    assert dead["gguf_blob_sha256"] is None and dead["ollama_manifest_digest"] is None
    assert dead["lookup_errors"] and not tags_called

    # Unknown model, unusable bodies, and ambiguous answers are all recorded as None.
    for show, tags in (
        (httpx.Response(404, json={"error": "model not found"}), httpx.Response(200, json={"models": []})),
        (httpx.Response(200, text="not json"), httpx.Response(200, json={"models": [{"name": "dse-seed101:latest", "digest": "nothex"}]})),
        (
            httpx.Response(200, json={"modelfile": f"FROM /b/sha256-{blob}\nFROM /b/sha256-{digest}\n"}),
            httpx.Response(200, json={"models": [{"name": "other:latest", "digest": digest}]}),
        ),
        (httpx.Response(200, json={"modelfile": "FROM ./local.gguf\n"}), httpx.Response(500)),
    ):
        got = eh.fetch_served_model_identity(_client(show, tags), "dse-seed101")
        assert got["gguf_blob_sha256"] is None, got
        assert got["ollama_manifest_digest"] is None, got
        assert got["lookup_errors"], got


def test_seed_variance_r10_admits_matching_config_and_excludes_no_think_flag(
    tmp_path: Path,
) -> None:
    """R10: a seed whose recorded scoring_config matches the pre-registered one is admitted;
    one scored with `--no-think-flag` (disable_thinking False) is excluded with a reason, and
    so is one whose value only matches under loose equality (1 for True)."""
    import statistics

    from app.research.llm_distillation import seed_variance as sv

    no_think = {**_default_scoring_config(), "disable_thinking": False}
    truthy_int = {**_default_scoring_config(), "disable_thinking": 1}
    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 81.36, 202: 86.44, 303: 79.66},
        scoring_config={101: no_think, 303: truthy_int},
    )
    summary = sv.aggregate(seed_dir)

    assert summary["admitted_seeds"] == [42, 202]
    assert sorted(summary["excluded_seeds"]) == [101, 303]
    reasons_101 = " ".join(summary["excluded_seeds"][101])
    assert "R10" in reasons_101
    assert "scoring_config.disable_thinking=False" in reasons_101
    assert "--no-think-flag" in reasons_101
    assert "scoring_config.disable_thinking=1" in " ".join(summary["excluded_seeds"][303])
    entry = summary["metrics"]["primary_agreement_pct"]
    assert set(entry["per_seed"]) == {42, 202}
    assert entry["mean"] == round(statistics.mean([84.75, 86.44]), 4)
    assert summary["scoring"]["mixed"] is False
    last_rule = int(summary["rules"].split(",")[0].split("-R")[1])
    assert last_rule >= 10, summary["rules"]

    md = sv.render_markdown(summary)
    assert "R10" in md and "Seed `101`" in md and "--no-think-flag" in md


def test_seed_variance_r10_fails_closed_without_scoring_config_and_names_the_invocation(
    tmp_path: Path,
) -> None:
    """R10 fails closed: a seed metrics file with no scoring_config is excluded, not admitted
    with a warning, and the reason names the eval_harness invocation that fixes it. This holds
    on the require_manifests=False path too, where R8 has no manifest to read."""
    from app.research.llm_distillation import seed_variance as sv

    seed_dir = _seed_metrics_dir(tmp_path, {42: 84.75, 101: 81.36, 202: 86.44})
    path = seed_dir / "metrics_qwen3_4b_distilled_seed202.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["scoring_config"]
    path.write_text(json.dumps(data), encoding="utf-8")

    for summary in (sv.aggregate(seed_dir), sv.aggregate(seed_dir, require_manifests=False)):
        assert summary["admitted_seeds"] == [42, 101]
        reason = " ".join(summary["excluded_seeds"][202])
        assert "records no scoring_config" in reason
        assert "python -m app.research.llm_distillation.eval_harness" in reason
        assert "--label qwen3_4b_distilled_seed202" in reason
        assert "--report-dir ..\\reports\\llm_distillation\\seed_variance" in reason
        assert "no --no-think-flag" in reason

    # Every seed lacking it: nothing is admitted, so no statistic is produced at all.
    for seed in (42, 101):
        p = seed_dir / f"metrics_qwen3_4b_distilled_seed{seed}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        del d["scoring_config"]
        p.write_text(json.dumps(d), encoding="utf-8")
    none_admitted = sv.aggregate(seed_dir)
    assert none_admitted["n_seeds_admitted"] == 0
    assert "mean" not in none_admitted["metrics"]["primary_agreement_pct"]
    assert "R10" in none_admitted["overall_primary_clearance"]["verdict"]


def test_seed_variance_r10_flags_admitted_seeds_spanning_two_scoring_configs(
    tmp_path: Path,
) -> None:
    """R10 across seeds, following R8's procedurally-mixed precedent ({..., "mixed", "warning"}
    in the summary, a blockquote in the table). Under the exact-equality per-seed check two
    admitted seeds cannot differ, so this is exercised on the helper directly; through
    aggregate() it reports unmixed."""
    from app.research.llm_distillation import seed_variance as sv

    seed_dir = _seed_metrics_dir(tmp_path, {42: 84.75, 101: 81.36, 202: 86.44})
    summary = sv.aggregate(seed_dir)
    assert summary["scoring"]["mixed"] is False
    assert summary["scoring"]["configs"] == [
        {"scoring_config": sv.PREREGISTERED_SCORING_CONFIG, "seeds": [42, 101, 202]}
    ]

    per_seed = sv.load_seed_metrics(seed_dir)
    per_seed[202]["scoring_config"] = {**per_seed[202]["scoring_config"], "few_shot": True}
    mixed = sv._check_r10_scoring_uniformity(per_seed, [42, 101, 202])
    assert mixed["mixed"] is True
    assert [c["seeds"] for c in mixed["configs"]] == [[42, 101], [202]]
    assert "scoring-mixed" in mixed["warning"]

    md = sv.render_markdown({**summary, "scoring": mixed})
    assert "R10" in md and "scoring-mixed" in md
    assert "`42, 101` / `202`" in md
    md.encode("cp1252")
    assert "scoring-mixed" not in sv.render_markdown(summary)


def test_eval_harness_refuses_to_resume_preds_generated_under_another_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R10 trusts the scoring_config a run records, and a resumed run reuses cached
    predictions. A run interrupted under `--no-think-flag` and resumed without it must not
    pass its cached generations off as `disable_thinking: true`: the harness refuses before
    scoring anything, while a resume under the same configuration still works."""
    import hashlib

    import pytest

    from app.research.llm_distillation import eval_harness as eh

    fake_repo, _, _ = _setup_fake_repo_with_frozen_copy(tmp_path)
    quarantine_dir = tmp_path / "seed_quarantine"
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())
    monkeypatch.setattr(eh, "fetch_served_model_identity", _fake_served_model_identity)

    label = "qwen3_4b_distilled_seed303"
    preds = quarantine_dir / f"preds_{label}.jsonl"
    base = ["--model", "fake-seed-303", "--label", label, "--report-dir", str(quarantine_dir)]
    eh.main([*base, "--no-think-flag", "--max-items", "3"])  # the interrupted run
    cached = [json.loads(line) for line in preds.read_text(encoding="utf-8").splitlines()]
    assert len(cached) == 3
    assert all(r["disable_thinking"] is False for r in cached)
    assert all(r["generation_options"] == eh.OLLAMA_GENERATION_OPTIONS for r in cached)
    digest = hashlib.sha256(preds.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="Refusing to resume") as err:
        eh.main(base)
    assert "disable_thinking" in str(err.value)
    assert hashlib.sha256(preds.read_bytes()).hexdigest() == digest

    eh.main([*base, "--no-think-flag"])  # same configuration: resumes and completes
    done = json.loads((quarantine_dir / f"metrics_{label}.json").read_text(encoding="utf-8"))
    assert done["scoring_config"]["disable_thinking"] is False
    from app.research.llm_distillation.corpus_builder import DEFAULT_OUTPUT_DIR

    n_test = sum(
        1 for line in (DEFAULT_OUTPUT_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    )
    assert done["n"] == n_test
    assert len(preds.read_text(encoding="utf-8").splitlines()) == n_test


# ---------------------------------------------------------------------------
# seed_variance R11: artifact distinctness (served GGUF blob SHA-256)
# ---------------------------------------------------------------------------


def _served(blob: str | None) -> dict[str, Any]:
    return {"model_name": "fake", "gguf_blob_sha256": blob, "ollama_manifest_digest": None}


def test_seed_variance_r11_excludes_every_seed_served_from_one_gguf(tmp_path: Path) -> None:
    """R11: two training runs cannot yield byte-identical GGUFs, so seeds recording the same
    served blob were scored from one artifact. Every seed in the group is excluded, including
    a seed whose duplicate was itself excluded on other grounds."""
    from app.research.llm_distillation import seed_variance as sv

    a, b, c = "a" * 64, "b" * 64, "c" * 64
    no_think = {**_default_scoring_config(), "disable_thinking": False}
    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 84.75, 202: 86.44, 303: 79.66, 404: 83.05},
        served_model={42: _served(a), 101: _served(a), 202: _served(b), 303: _served(c), 404: _served(c)},
        scoring_config={404: no_think},
    )
    summary = sv.aggregate(seed_dir)

    assert summary["admitted_seeds"] == [202]
    assert sorted(summary["excluded_seeds"]) == [42, 101, 303, 404]
    r42 = " ".join(summary["excluded_seeds"][42])
    assert "R11" in r42 and "seed(s) 101" in r42 and a[:12] in r42
    assert "seed(s) 404" in " ".join(summary["excluded_seeds"][303])
    r404 = " ".join(summary["excluded_seeds"][404])
    assert "R10" in r404 and "R11" in r404
    assert summary["artifacts"]["duplicates"] == [
        {"gguf_blob_sha256": a, "seeds": [42, 101]},
        {"gguf_blob_sha256": c, "seeds": [303, 404]},
    ]
    assert summary["artifacts"]["per_seed"][202]["gguf_blob_sha256"] == b
    assert summary["reproduction_check"]["seed_42_present"] is False
    assert summary["rules"].startswith("R1-R11")
    md = sv.render_markdown(summary)
    assert "R11" in md and "Seed `101`" in md
    md.encode("cp1252")


def test_seed_variance_r11_admits_seeds_without_a_blob_but_lists_them_as_unverified(
    tmp_path: Path,
) -> None:
    """A missing or malformed blob cannot be checked. It must not cost the seed (a failed
    Ollama identity lookup never fails a scoring run), but the table must say R11 did not
    cover it. With every blob present and distinct, nothing is flagged."""
    from app.research.llm_distillation import seed_variance as sv

    seed_dir = _seed_metrics_dir(
        tmp_path,
        {42: 84.75, 101: 81.36, 202: 86.44, 303: 79.66},
        served_model={42: _served("a" * 64), 202: _served(None), 303: _served("ABC")},
    )  # 101 records no served_model at all
    summary = sv.aggregate(seed_dir)
    assert summary["admitted_seeds"] == [42, 101, 202, 303]
    assert summary["artifacts"]["duplicates"] == []
    assert summary["artifacts"]["unverified_admitted_seeds"] == [101, 202, 303]
    md = sv.render_markdown(summary)
    assert "Artifact distinctness unverified (R11)" in md and "`101, 202, 303`" in md

    clean_dir = _seed_metrics_dir(
        tmp_path / "clean",
        {42: 84.75, 101: 81.36, 202: 86.44},
        served_model={s: _served(ch * 64) for s, ch in ((42, "a"), (101, "b"), (202, "c"))},
    )
    clean = sv.aggregate(clean_dir)
    assert clean["artifacts"]["unverified_admitted_seeds"] == []
    assert "Artifact distinctness unverified" not in sv.render_markdown(clean)


def test_seed_variance_r11_acts_on_the_blob_eval_harness_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: the served_model blob eval_harness writes is what R11 reads. Seeds 42 and
    101 are registered from one GGUF (same blob), seed 202 from its own."""
    from app.research.llm_distillation import eval_harness as eh
    from app.research.llm_distillation import seed_variance as sv

    fake_repo, _, _ = _setup_fake_repo_with_frozen_copy(tmp_path)
    seed_dir = tmp_path / "seed_quarantine"
    monkeypatch.setattr(eh, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(eh, "_query_ollama", _make_fake_ollama_query())
    blobs = {"fake-seed-42": "1" * 64, "fake-seed-101": "1" * 64, "fake-seed-202": "2" * 64}
    monkeypatch.setattr(
        eh,
        "fetch_served_model_identity",
        lambda client, model_name: {**_served(blobs[model_name]), "model_name": model_name},
    )
    for seed in (42, 101, 202):
        eh.main(
            [
                "--model", f"fake-seed-{seed}", "--label", f"qwen3_4b_distilled_seed{seed}",
                "--report-dir", str(seed_dir),
            ]
        )
    summary = sv.aggregate(seed_dir, require_manifests=False)
    assert summary["admitted_seeds"] == [202]
    assert sorted(summary["excluded_seeds"]) == [42, 101]
    assert all(
        r.startswith("R11") for s in (42, 101) for r in summary["excluded_seeds"][s]
    )
    assert summary["artifacts"]["per_seed"][42]["model_name"] == "fake-seed-42"
