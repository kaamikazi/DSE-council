"""Recover a candidate DSE corporate-action calendar from adjustment divergence.

The Mendeley end-of-day archive ships an adjusted and an unadjusted close for the
same symbol and session. Their ratio is a cumulative adjustment factor: it is flat
while nothing happens, steps on the effective date of a corporate action by that
action's factor, and reaches 1.0 at the end of the series. The steps are therefore
observable evidence of corporate actions, and each step's size is the factor the
data provider applied.

What this module does NOT do, and must not be changed to do:

- It never names an action type. A ratio step of 1.15 is consistent with a declared
  15% bonus, a 15% stock dividend and several other events; the price series cannot
  distinguish them. Every record is emitted as `corporate_action_suspected`, which is
  the vocabulary `docs/CORPORATE_ACTIONS.md` already reserves for inferred events.
- It never approves or verifies anything. Records carry `inferred=True`,
  `verification_status="pending"` and `review_decision="review_required"`, and nothing
  here writes to the database.
- It never rewrites a source file, and it never treats its own output as evidence of
  an announcement, ex, or record date. A step's date is the effective date the
  provider's adjustment implies, nothing more.

A symbol whose step density exceeds `MAX_STEPS_PER_YEAR` is reported in full but
contributes no candidates: a listed company does not restructure its share capital
twenty times a year, so that pattern is a data defect to be investigated rather than
a calendar to be trusted.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Any

RECOVERY_SCHEMA = "dse_corporate_action_recovery@0.1.0"

ARCHIVE_ROOT = "Dhaka Stock Exchange End-of-Day Financial Dataset/"
ADJUSTED_DIR = ARCHIVE_ROOT + "Company Separated Adjusted Data/"
UNADJUSTED_DIR = ARCHIVE_ROOT + "Company Separated UnAdjusted Data/"

# A step smaller than this is provider rounding in the adjusted series, not a declared
# action. DSE actions are declared in whole or half percentages; nothing real lands at
# 0.6%.
NOISE_FLOOR = Decimal("0.01")

# `f` on one session followed by approximately `1/f` on the next is a one-session
# misalignment between the two series, not two opposite actions on consecutive days.
# Both sides of such a pair are artifacts.
RECIPROCAL_TOLERANCE = Decimal("0.005")

# Capital-structure events per year of observed coverage, above which the symbol's
# divergence is treated as unexplained rather than as a calendar.
MAX_STEPS_PER_YEAR = Decimal("2.0")

# Ratios DSE bonus and stock-dividend declarations actually cluster on. A match is
# corroborating evidence that a step is a real declared action; a non-match is not
# evidence against one, only an absence of corroboration.
DECLARED_RATIOS: tuple[Decimal, ...] = (
    Decimal("1.025"), Decimal("1.05"), Decimal("1.07"), Decimal("1.075"),
    Decimal("1.10"), Decimal("1.11"), Decimal("1.12"), Decimal("1.125"),
    Decimal("1.15"), Decimal("1.17"), Decimal("1.20"), Decimal("1.25"),
    Decimal("1.30"), Decimal("1.35"), Decimal("1.40"), Decimal("1.50"),
    Decimal("1.60"), Decimal("1.75"), Decimal("2.00"), Decimal("2.50"),
    Decimal("3.00"),
)
DECLARED_RATIO_TOLERANCE = Decimal("0.004")

MINIMUM_OVERLAPPING_SESSIONS = 100
SESSIONS_PER_YEAR = Decimal("240")

CALENDAR_COLUMNS = (
    "symbol",
    "event_type",
    "effective_date",
    "ratio_or_amount",
    "adjustment_factor",
    "matched_declared_ratio",
    "classification",
    "verification_status",
    "review_decision",
    "inferred",
    "evidence_source_sha256",
)

SUSPECTED_EVENT_TYPE = "corporate_action_suspected"


class StepClassification(StrEnum):
    """Why a ratio step is, or is not, a calendar candidate."""

    DECLARED_RATIO_MATCH = "DECLARED_RATIO_MATCH"
    UNMATCHED_RATIO_STEP = "UNMATCHED_RATIO_STEP"
    RECIPROCAL_PAIR_ARTIFACT = "RECIPROCAL_PAIR_ARTIFACT"
    BELOW_NOISE_FLOOR = "BELOW_NOISE_FLOOR"


CANDIDATE_CLASSIFICATIONS = frozenset(
    {StepClassification.DECLARED_RATIO_MATCH, StepClassification.UNMATCHED_RATIO_STEP}
)


class SymbolStatus(StrEnum):
    """Outcome of examining one symbol's two series."""

    CANDIDATES_RECOVERED = "CANDIDATES_RECOVERED"
    NO_DIVERGENCE_OBSERVED = "NO_DIVERGENCE_OBSERVED"
    SERIES_TOO_SHORT = "SERIES_TOO_SHORT"
    EXCESSIVE_STEP_DENSITY = "EXCESSIVE_STEP_DENSITY"
    ADJUSTED_SERIES_MISSING = "ADJUSTED_SERIES_MISSING"
    UNADJUSTED_SERIES_MISSING = "UNADJUSTED_SERIES_MISSING"


@dataclass(frozen=True)
class RatioStep:
    """One session-over-session change in the cumulative adjustment factor."""

    effective_date: date
    factor: Decimal
    step_percent: Decimal
    classification: StepClassification
    matched_declared_ratio: Decimal | None

    @property
    def is_candidate(self) -> bool:
        return self.classification in CANDIDATE_CLASSIFICATIONS

    def as_dict(self) -> dict[str, Any]:
        return {
            "effective_date": self.effective_date.isoformat(),
            "factor": str(self.factor),
            "step_percent": str(self.step_percent),
            "classification": str(self.classification),
            "matched_declared_ratio": (
                None if self.matched_declared_ratio is None else str(self.matched_declared_ratio)
            ),
            "is_candidate": self.is_candidate,
        }


@dataclass(frozen=True)
class SymbolRecovery:
    """Everything observed for one symbol, candidates and rejections alike."""

    symbol: str
    status: SymbolStatus
    overlapping_sessions: int
    first_session: date | None
    last_session: date | None
    coverage_years: Decimal
    steps: tuple[RatioStep, ...]

    @property
    def candidates(self) -> tuple[RatioStep, ...]:
        if self.status is not SymbolStatus.CANDIDATES_RECOVERED:
            return ()
        return tuple(step for step in self.steps if step.is_candidate)

    def as_dict(self) -> dict[str, Any]:
        """Serialise the forensically useful steps only.

        Almost every session sits below the noise floor, so enumerating all of them
        produces a report hundreds of megabytes long that nobody can read. Those are
        counted instead. Candidates and artifacts are listed in full, which is what a
        reviewer needs to see what was kept and what was discarded.
        """
        reportable = [
            step for step in self.steps if step.classification is not StepClassification.BELOW_NOISE_FLOOR
        ]
        return {
            "symbol": self.symbol,
            "status": str(self.status),
            "overlapping_sessions": self.overlapping_sessions,
            "first_session": None if self.first_session is None else self.first_session.isoformat(),
            "last_session": None if self.last_session is None else self.last_session.isoformat(),
            "coverage_years": str(self.coverage_years),
            "candidate_count": len(self.candidates),
            "noise_floor_steps_suppressed": len(self.steps) - len(reportable),
            "steps": [step.as_dict() for step in reportable],
        }


@dataclass(frozen=True)
class RecoveryReport:
    """Deterministic result of one recovery run over one archive."""

    schema: str
    source_name: str
    source_sha256: str
    symbols: tuple[SymbolRecovery, ...]

    @property
    def candidate_total(self) -> int:
        return sum(len(item.candidates) for item in self.symbols)

    def summary(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for item in self.symbols:
            key = str(item.status)
            by_status[key] = by_status.get(key, 0) + 1
        matched = sum(
            1
            for item in self.symbols
            for step in item.candidates
            if step.classification is StepClassification.DECLARED_RATIO_MATCH
        )
        return {
            "schema": self.schema,
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "symbols_examined": len(self.symbols),
            "candidate_actions": self.candidate_total,
            "candidates_matching_declared_ratio": matched,
            "symbols_by_status": dict(sorted(by_status.items())),
            "verification_status": "pending",
            "review_decision": "review_required",
            "inferred": True,
            "event_type_emitted": SUSPECTED_EVENT_TYPE,
            "action_type_established": False,
            "thresholds": {
                "noise_floor": str(NOISE_FLOOR),
                "reciprocal_tolerance": str(RECIPROCAL_TOLERANCE),
                "max_steps_per_year": str(MAX_STEPS_PER_YEAR),
                "declared_ratio_tolerance": str(DECLARED_RATIO_TOLERANCE),
                "minimum_overlapping_sessions": MINIMUM_OVERLAPPING_SESSIONS,
            },
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "symbols": [item.as_dict() for item in self.symbols],
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_close_series(raw: bytes) -> dict[date, Decimal]:
    """Date -> close, skipping rows that are not usable observations."""
    rows = csv.reader(io.StringIO(raw.decode("utf-8", "replace")))
    series: dict[date, Decimal] = {}
    for index, row in enumerate(rows):
        if index == 0 or len(row) < 5:
            continue
        try:
            day = date.fromisoformat(row[0].strip())
            close = Decimal(row[4].strip())
        except (ValueError, InvalidOperation):
            continue
        if close > 0:
            series[day] = close
    return series


def _snap_to_declared_ratio(factor: Decimal) -> Decimal | None:
    for declared in DECLARED_RATIOS:
        if abs(factor - declared) <= DECLARED_RATIO_TOLERANCE:
            return declared
    return None


def _classify(raw_steps: Sequence[tuple[date, Decimal]]) -> tuple[RatioStep, ...]:
    """Label every session's step. Reciprocal pairs are resolved before the floor."""
    artifact_positions: set[int] = set()
    for index in range(len(raw_steps) - 1):
        first, second = raw_steps[index][1], raw_steps[index + 1][1]
        if first <= 0 or abs(first - Decimal(1)) < RECIPROCAL_TOLERANCE:
            continue
        if abs(second - (Decimal(1) / first)) < RECIPROCAL_TOLERANCE:
            artifact_positions.add(index)
            artifact_positions.add(index + 1)

    classified: list[RatioStep] = []
    for index, (day, factor) in enumerate(raw_steps):
        deviation = abs(factor - Decimal(1))
        matched: Decimal | None = None
        if index in artifact_positions:
            classification = StepClassification.RECIPROCAL_PAIR_ARTIFACT
        elif deviation < NOISE_FLOOR:
            classification = StepClassification.BELOW_NOISE_FLOOR
        else:
            matched = _snap_to_declared_ratio(factor)
            classification = (
                StepClassification.DECLARED_RATIO_MATCH
                if matched is not None
                else StepClassification.UNMATCHED_RATIO_STEP
            )
        classified.append(
            RatioStep(
                effective_date=day,
                factor=factor.quantize(Decimal("0.00000001")),
                step_percent=((factor - Decimal(1)) * 100).quantize(Decimal("0.0001")),
                classification=classification,
                matched_declared_ratio=matched,
            )
        )
    return tuple(classified)


def recover_symbol(
    symbol: str,
    adjusted: Mapping[date, Decimal] | None,
    unadjusted: Mapping[date, Decimal] | None,
) -> SymbolRecovery:
    """Examine one symbol. Missing or short series fail closed, they do not guess."""
    if adjusted is None:
        return SymbolRecovery(
            symbol, SymbolStatus.ADJUSTED_SERIES_MISSING, 0, None, None, Decimal(0), ()
        )
    if unadjusted is None:
        return SymbolRecovery(
            symbol, SymbolStatus.UNADJUSTED_SERIES_MISSING, 0, None, None, Decimal(0), ()
        )

    common = sorted(day for day in adjusted if day in unadjusted)
    if len(common) < MINIMUM_OVERLAPPING_SESSIONS:
        return SymbolRecovery(
            symbol,
            SymbolStatus.SERIES_TOO_SHORT,
            len(common),
            common[0] if common else None,
            common[-1] if common else None,
            Decimal(0),
            (),
        )

    coverage_years = (Decimal(len(common)) / SESSIONS_PER_YEAR).quantize(Decimal("0.01"))
    raw_steps: list[tuple[date, Decimal]] = []
    previous = adjusted[common[0]] / unadjusted[common[0]]
    for day in common[1:]:
        current = adjusted[day] / unadjusted[day]
        if previous > 0:
            raw_steps.append((day, current / previous))
        previous = current

    steps = _classify(raw_steps)
    candidate_steps = [step for step in steps if step.is_candidate]
    if not candidate_steps:
        status = SymbolStatus.NO_DIVERGENCE_OBSERVED
    elif coverage_years > 0 and Decimal(len(candidate_steps)) / coverage_years > MAX_STEPS_PER_YEAR:
        status = SymbolStatus.EXCESSIVE_STEP_DENSITY
    else:
        status = SymbolStatus.CANDIDATES_RECOVERED

    return SymbolRecovery(
        symbol=symbol,
        status=status,
        overlapping_sessions=len(common),
        first_session=common[0],
        last_session=common[-1],
        coverage_years=coverage_years,
        steps=steps,
    )


def archive_symbols(archive: zipfile.ZipFile) -> tuple[str, ...]:
    return tuple(
        sorted(
            name[len(ADJUSTED_DIR) : -len(".csv")]
            for name in archive.namelist()
            if name.startswith(ADJUSTED_DIR) and name.endswith(".csv")
        )
    )


def recover_from_archive(archive_path: Path, symbols: Sequence[str] | None = None) -> RecoveryReport:
    """Run recovery over an archive without modifying it."""
    if not archive_path.is_file():
        raise ValueError(f"Archive not found: {archive_path}")
    digest = sha256_file(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        available = archive_symbols(archive)
        selected = tuple(symbols) if symbols is not None else available
        results: list[SymbolRecovery] = []
        for symbol in selected:
            adjusted = _read_optional(archive, ADJUSTED_DIR + symbol + ".csv")
            unadjusted = _read_optional(archive, UNADJUSTED_DIR + symbol + ".csv")
            results.append(recover_symbol(symbol, adjusted, unadjusted))
    return RecoveryReport(
        schema=RECOVERY_SCHEMA,
        source_name=archive_path.name,
        source_sha256=digest,
        symbols=tuple(results),
    )


def _read_optional(archive: zipfile.ZipFile, member: str) -> dict[date, Decimal] | None:
    try:
        raw = archive.read(member)
    except KeyError:
        return None
    return _parse_close_series(raw)


def calendar_rows(report: RecoveryReport) -> list[dict[str, str]]:
    """The candidate calendar, one row per suspected action, in deterministic order."""
    rows: list[dict[str, str]] = []
    for item in sorted(report.symbols, key=lambda entry: entry.symbol):
        for step in item.candidates:
            rows.append(
                {
                    "symbol": item.symbol,
                    "event_type": SUSPECTED_EVENT_TYPE,
                    "effective_date": step.effective_date.isoformat(),
                    "ratio_or_amount": (
                        "" if step.matched_declared_ratio is None
                        else f"{step.matched_declared_ratio}:1"
                    ),
                    "adjustment_factor": str(step.factor),
                    "matched_declared_ratio": (
                        "" if step.matched_declared_ratio is None
                        else str(step.matched_declared_ratio)
                    ),
                    "classification": str(step.classification),
                    "verification_status": "pending",
                    "review_decision": "review_required",
                    "inferred": "true",
                    "evidence_source_sha256": report.source_sha256,
                }
            )
    return rows


class ComparabilityStatus(StrEnum):
    """Whether the calendar can answer a cross-session price comparison."""

    NO_ACTION_ON_RECORD = "NO_ACTION_ON_RECORD"
    ACTION_ON_RECORD = "ACTION_ON_RECORD"
    OUTSIDE_CALENDAR_COVERAGE = "OUTSIDE_CALENDAR_COVERAGE"
    SYMBOL_NOT_IN_CALENDAR = "SYMBOL_NOT_IN_CALENDAR"


# Only these statuses carry usable coverage. A symbol whose divergence was never
# explained (EXCESSIVE_STEP_DENSITY) or never measurable (SERIES_TOO_SHORT, a missing
# series) must not be read as "nothing happened": it resolves to
# SYMBOL_NOT_IN_CALENDAR and the comparison stays unknown.
TRUSTED_COVERAGE_STATUSES = frozenset(
    {SymbolStatus.CANDIDATES_RECOVERED, SymbolStatus.NO_DIVERGENCE_OBSERVED}
)


@dataclass(frozen=True)
class CalendarAction:
    """One suspected action, as the calendar records it."""

    effective_date: date
    factor: Decimal
    classification: StepClassification

    def as_dict(self) -> dict[str, Any]:
        return {
            "effective_date": self.effective_date.isoformat(),
            "factor": str(self.factor),
            "classification": str(self.classification),
        }


@dataclass(frozen=True)
class ComparabilityVerdict:
    """The calendar's answer about one symbol over one comparison window."""

    status: ComparabilityStatus
    comparable: bool
    reason: str
    actions: tuple[CalendarAction, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": str(self.status),
            "comparable": self.comparable,
            "reason": self.reason,
            "suspected_actions": [action.as_dict() for action in self.actions],
        }


@dataclass(frozen=True)
class CorporateActionCalendar:
    """A loaded recovery report, queried for comparability.

    Coverage is per symbol and bounded by the sessions the archive actually held. A
    window that reaches outside those bounds cannot be answered, however many actions
    are on record, because an unrecorded action could sit in the uncovered part.
    """

    schema: str
    source_sha256: str
    coverage: Mapping[str, tuple[date, date]]
    actions: Mapping[str, tuple[CalendarAction, ...]]

    def resolve(
        self, trading_code: str, window_start: date, session: date
    ) -> ComparabilityVerdict:
        window = self.coverage.get(trading_code)
        if window is None:
            return ComparabilityVerdict(
                ComparabilityStatus.SYMBOL_NOT_IN_CALENDAR,
                False,
                "symbol_absent_from_corporate_action_calendar",
            )
        first, last = window
        if window_start < first or session > last:
            return ComparabilityVerdict(
                ComparabilityStatus.OUTSIDE_CALENDAR_COVERAGE,
                False,
                "comparison_window_outside_calendar_coverage;"
                f"coverage={first.isoformat()}..{last.isoformat()}",
            )
        inside = tuple(
            action
            for action in self.actions.get(trading_code, ())
            if window_start < action.effective_date <= session
        )
        if inside:
            return ComparabilityVerdict(
                ComparabilityStatus.ACTION_ON_RECORD,
                False,
                "suspected_action_in_comparison_window",
                inside,
            )
        return ComparabilityVerdict(
            ComparabilityStatus.NO_ACTION_ON_RECORD,
            True,
            "no_suspected_action_in_comparison_window",
        )

    def coverage_summary(self) -> dict[str, Any]:
        if not self.coverage:
            return {
                "schema": self.schema,
                "source_sha256": self.source_sha256,
                "symbols_with_coverage": 0,
                "coverage_first_session": None,
                "coverage_last_session": None,
                "suspected_actions": 0,
            }
        return {
            "schema": self.schema,
            "source_sha256": self.source_sha256,
            "symbols_with_coverage": len(self.coverage),
            "coverage_first_session": min(first for first, _ in self.coverage.values()).isoformat(),
            "coverage_last_session": max(last for _, last in self.coverage.values()).isoformat(),
            "suspected_actions": sum(len(items) for items in self.actions.values()),
        }


def calendar_from_report(report: RecoveryReport) -> CorporateActionCalendar:
    coverage: dict[str, tuple[date, date]] = {}
    actions: dict[str, tuple[CalendarAction, ...]] = {}
    for item in report.symbols:
        if item.status not in TRUSTED_COVERAGE_STATUSES:
            continue
        if item.first_session is None or item.last_session is None:
            continue
        coverage[item.symbol] = (item.first_session, item.last_session)
        if item.candidates:
            actions[item.symbol] = tuple(
                CalendarAction(step.effective_date, step.factor, step.classification)
                for step in item.candidates
            )
    return CorporateActionCalendar(
        schema=report.schema,
        source_sha256=report.source_sha256,
        coverage=coverage,
        actions=actions,
    )


def load_calendar(report_path: Path) -> CorporateActionCalendar:
    """Load a calendar from a previously written recovery report."""
    if not report_path.is_file():
        raise ValueError(f"Corporate-action recovery report not found: {report_path}")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    coverage: dict[str, tuple[date, date]] = {}
    actions: dict[str, tuple[CalendarAction, ...]] = {}
    for entry in payload.get("symbols", []):
        status = entry.get("status")
        if status not in {str(item) for item in TRUSTED_COVERAGE_STATUSES}:
            continue
        first, last = entry.get("first_session"), entry.get("last_session")
        if not isinstance(first, str) or not isinstance(last, str):
            continue
        symbol = str(entry["symbol"])
        coverage[symbol] = (date.fromisoformat(first), date.fromisoformat(last))
        recorded = tuple(
            CalendarAction(
                date.fromisoformat(str(step["effective_date"])),
                Decimal(str(step["factor"])),
                StepClassification(str(step["classification"])),
            )
            for step in entry.get("steps", [])
            if step.get("is_candidate") is True
        )
        if recorded:
            actions[symbol] = recorded
    return CorporateActionCalendar(
        schema=str(summary.get("schema", RECOVERY_SCHEMA)),
        source_sha256=str(summary.get("source_sha256", "")),
        coverage=coverage,
        actions=actions,
    )


def write_reports(report: RecoveryReport, output_directory: Path) -> dict[str, Path]:
    """Emit the JSON report and the candidate calendar CSV.

    An existing artifact is accepted only when byte-identical, matching the Watchtower
    rule: a differing same-path output is a conflict, not an overwrite.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    json_path = output_directory / "corporate_action_recovery.json"
    csv_path = output_directory / "corporate_action_candidates.csv"

    json_bytes = (
        json.dumps(report.as_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(CALENDAR_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(calendar_rows(report))
    csv_bytes = buffer.getvalue().encode("utf-8")

    for path, payload in ((json_path, json_bytes), (csv_path, csv_bytes)):
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(
                f"Refusing to overwrite differing artifact at {path}; "
                "move or remove the existing output first"
            )
        path.write_bytes(payload)
    return {"json": json_path, "csv": csv_path}
