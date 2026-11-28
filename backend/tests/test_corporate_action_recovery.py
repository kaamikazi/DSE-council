from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from app.services.corporate_action_recovery import (
    ADJUSTED_DIR,
    MINIMUM_OVERLAPPING_SESSIONS,
    SUSPECTED_EVENT_TYPE,
    UNADJUSTED_DIR,
    RatioStep,
    StepClassification,
    SymbolStatus,
    calendar_rows,
    recover_from_archive,
    recover_symbol,
    write_reports,
)

START = date(2013, 1, 1)


def _unadjusted(sessions: int) -> dict[date, Decimal]:
    # Deterministic, strictly positive, and not monotonic, so steps cannot be an
    # artifact of a trending price.
    return {
        START + timedelta(days=index): Decimal(100 + index % 23) for index in range(sessions)
    }


def _with_actions(
    sessions: int, actions: dict[int, Decimal]
) -> tuple[dict[date, Decimal], dict[date, Decimal]]:
    """Build a series pair whose cumulative ratio steps by `factor` at each index."""
    unadjusted = _unadjusted(sessions)
    days = sorted(unadjusted)
    # Cumulative factor applied to every session at or after each action.
    adjusted: dict[date, Decimal] = {}
    for index, day in enumerate(days):
        divisor = Decimal(1)
        for action_index, factor in actions.items():
            if index < action_index:
                divisor *= factor
        adjusted[day] = unadjusted[day] / divisor
    return adjusted, unadjusted


def test_single_declared_action_is_recovered_with_its_factor() -> None:
    adjusted, unadjusted = _with_actions(400, {200: Decimal("1.15")})
    result = recover_symbol("TESTCO", adjusted, unadjusted)
    assert result.status is SymbolStatus.CANDIDATES_RECOVERED
    candidates = result.candidates
    assert len(candidates) == 1
    step = candidates[0]
    assert step.effective_date == sorted(unadjusted)[200]
    assert step.factor == Decimal("1.15000000")
    assert step.classification is StepClassification.DECLARED_RATIO_MATCH
    assert step.matched_declared_ratio == Decimal("1.15")


def test_multiple_actions_recover_in_chronological_order() -> None:
    adjusted, unadjusted = _with_actions(
        900, {150: Decimal("1.30"), 400: Decimal("1.10"), 700: Decimal("1.05")}
    )
    result = recover_symbol("LADDER", adjusted, unadjusted)
    assert result.status is SymbolStatus.CANDIDATES_RECOVERED
    recovered = [step.matched_declared_ratio for step in result.candidates]
    assert recovered == [Decimal("1.30"), Decimal("1.10"), Decimal("1.05")]
    dates = [step.effective_date for step in result.candidates]
    assert dates == sorted(dates)


def test_reciprocal_adjacent_pair_is_an_artifact_not_two_actions() -> None:
    # A one-session misalignment shows up as f then 1/f on consecutive sessions.
    unadjusted = _unadjusted(400)
    days = sorted(unadjusted)
    adjusted = dict(unadjusted)
    adjusted[days[200]] = unadjusted[days[200]] * Decimal("1.20")
    result = recover_symbol("WOBBLE", adjusted, unadjusted)
    assert [step.classification for step in result.candidates] == []
    artifacts = [
        step
        for step in result.steps
        if step.classification is StepClassification.RECIPROCAL_PAIR_ARTIFACT
    ]
    assert len(artifacts) == 2
    assert result.status is SymbolStatus.NO_DIVERGENCE_OBSERVED


def test_sub_one_percent_divergence_is_below_the_noise_floor() -> None:
    adjusted, unadjusted = _with_actions(400, {200: Decimal("1.004")})
    result = recover_symbol("ROUNDING", adjusted, unadjusted)
    assert result.candidates == ()
    assert result.status is SymbolStatus.NO_DIVERGENCE_OBSERVED
    assert any(
        step.classification is StepClassification.BELOW_NOISE_FLOOR for step in result.steps
    )


def test_unmatched_but_real_step_is_kept_as_a_candidate_for_review() -> None:
    adjusted, unadjusted = _with_actions(400, {200: Decimal("1.0637")})
    result = recover_symbol("ODDRATIO", adjusted, unadjusted)
    assert result.status is SymbolStatus.CANDIDATES_RECOVERED
    assert len(result.candidates) == 1
    step = result.candidates[0]
    assert step.classification is StepClassification.UNMATCHED_RATIO_STEP
    assert step.matched_declared_ratio is None


def test_excessive_step_density_suppresses_candidates_but_keeps_evidence() -> None:
    # 30 distinct actions across roughly 1.7 years is not a capital structure.
    actions = {index: Decimal("1.10") for index in range(10, 400, 13)}
    adjusted, unadjusted = _with_actions(400, actions)
    result = recover_symbol("NOISYCO", adjusted, unadjusted)
    assert result.status is SymbolStatus.EXCESSIVE_STEP_DENSITY
    assert result.candidates == ()
    kept = [step for step in result.steps if step.is_candidate]
    assert len(kept) > 10, "underlying steps must be preserved for investigation"


def test_short_series_fails_closed() -> None:
    adjusted, unadjusted = _with_actions(MINIMUM_OVERLAPPING_SESSIONS - 1, {40: Decimal("1.15")})
    result = recover_symbol("STUB", adjusted, unadjusted)
    assert result.status is SymbolStatus.SERIES_TOO_SHORT
    assert result.candidates == ()


def test_missing_series_are_reported_not_guessed() -> None:
    adjusted, unadjusted = _with_actions(400, {200: Decimal("1.15")})
    assert (
        recover_symbol("NOADJ", None, unadjusted).status is SymbolStatus.ADJUSTED_SERIES_MISSING
    )
    assert (
        recover_symbol("NOUNADJ", adjusted, None).status
        is SymbolStatus.UNADJUSTED_SERIES_MISSING
    )


def test_identical_series_yield_no_candidates() -> None:
    unadjusted = _unadjusted(400)
    result = recover_symbol("NEVERADJUSTED", dict(unadjusted), unadjusted)
    assert result.status is SymbolStatus.NO_DIVERGENCE_OBSERVED
    assert result.candidates == ()


def _write_archive(path: Path, series: dict[str, tuple[dict[date, Decimal], dict[date, Decimal]]]) -> None:
    def csv_bytes(rows: dict[date, Decimal]) -> bytes:
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        for day in sorted(rows):
            close = rows[day]
            writer.writerow([day.isoformat(), close, close, close, close, 1000])
        return buffer.getvalue().encode("utf-8")

    with zipfile.ZipFile(path, "w") as archive:
        for symbol, (adjusted, unadjusted) in series.items():
            archive.writestr(ADJUSTED_DIR + symbol + ".csv", csv_bytes(adjusted))
            archive.writestr(UNADJUSTED_DIR + symbol + ".csv", csv_bytes(unadjusted))


def test_archive_recovery_emits_only_suspected_events(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    _write_archive(
        archive,
        {
            "ALPHA": _with_actions(400, {200: Decimal("1.15")}),
            "BETA": _with_actions(400, {100: Decimal("1.50"), 300: Decimal("1.20")}),
        },
    )
    report = recover_from_archive(archive)
    assert report.candidate_total == 3
    assert report.summary()["inferred"] is True
    assert report.summary()["action_type_established"] is False
    rows = calendar_rows(report)
    assert len(rows) == 3
    # No row may ever name a concrete action type, or claim verification.
    assert {row["event_type"] for row in rows} == {SUSPECTED_EVENT_TYPE}
    assert {row["verification_status"] for row in rows} == {"pending"}
    assert {row["review_decision"] for row in rows} == {"review_required"}
    assert {row["inferred"] for row in rows} == {"true"}
    assert all(row["evidence_source_sha256"] == report.source_sha256 for row in rows)
    # Deterministic ordering by symbol then date.
    assert [row["symbol"] for row in rows] == ["ALPHA", "BETA", "BETA"]


def test_reports_are_deterministic_and_refuse_differing_overwrite(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    _write_archive(archive, {"ALPHA": _with_actions(400, {200: Decimal("1.15")})})
    report = recover_from_archive(archive)
    out = tmp_path / "out"
    first = write_reports(report, out)
    payload = first["json"].read_bytes()
    # Re-writing identical content is accepted.
    write_reports(report, out)
    assert first["json"].read_bytes() == payload
    loaded = json.loads(payload.decode("utf-8"))
    assert loaded["summary"]["schema"].startswith("dse_corporate_action_recovery@")
    # A differing artifact at the same path is a conflict, not an overwrite.
    first["csv"].write_bytes(b"symbol\nTAMPERED\n")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        write_reports(report, out)


def test_step_candidacy_is_limited_to_the_two_real_classifications() -> None:
    def step(classification: StepClassification) -> RatioStep:
        return RatioStep(
            effective_date=START,
            factor=Decimal("1.15"),
            step_percent=Decimal("15"),
            classification=classification,
            matched_declared_ratio=None,
        )

    assert step(StepClassification.DECLARED_RATIO_MATCH).is_candidate is True
    assert step(StepClassification.UNMATCHED_RATIO_STEP).is_candidate is True
    assert step(StepClassification.RECIPROCAL_PAIR_ARTIFACT).is_candidate is False
    assert step(StepClassification.BELOW_NOISE_FLOOR).is_candidate is False
