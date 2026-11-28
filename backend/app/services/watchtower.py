from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.services.corporate_action_recovery import (
    ComparabilityVerdict,
    CorporateActionCalendar,
    load_calendar,
)
from app.services.forward_paper_validation import (
    MULTI_DATE_SOURCE_CONTAINER,
    _candidate_tables,
    _parse_dse_logical_source_container,
)
from app.services.watchtower_instrument_master import (
    load_instrument_provenance,
    parse_company_listing_html,
    parse_company_profile_html,
    parse_industry_listing_html,
)

WATCHTOWER_SCHEMA = "dse_watchtower@0.4.0"
REPORT_LABELS = {
    "NORMAL",
    "WATCH",
    "HIGH_ATTENTION",
    "DATA_ISSUE",
    "INSUFFICIENT_HISTORY",
}
INSTRUMENT_MASTER_COLUMNS = (
    "trading_code",
    "company_name",
    "sector",
    "instrument_type",
    "market_category",
    "listing_status",
    "observed_at",
    "source_reference",
    "verification_status",
)
EVENT_FIELDS = (
    "trading_code",
    "event_type",
    "event_time",
    "publication_time",
    "observed_at",
    "source_tier",
    "source_reference",
    "short_factual_summary",
    "contradiction_flag",
)
DAY_END_COLUMNS = {
    "date": "DATE",
    "trading_code": "TRADING CODE",
    "ltp": "LTP*",
    "high": "HIGH",
    "low": "LOW",
    "open": "OPENP*",
    "close": "CLOSEP*",
    "ycp": "YCP",
    "trade_count": "TRADE",
    "traded_value_mn": "VALUE (mn)",
    "volume": "VOLUME",
}
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9().&_-]{1,32}$")
TRAILING_WINDOW = 60
MINIMUM_HISTORY = 40
FEATURE_NAMES = (
    "daily_return_pct",
    "opening_gap_pct",
    "intraday_range_pct",
    "volume_multiple",
    "trade_count_multiple",
    "traded_value_multiple",
    "robust_return_z",
    "robust_volume_z",
    "trailing_realized_volatility_pct",
    "volatility_expansion",
    "high_20_observation",
    "low_20_observation",
    "high_60_observation",
    "low_60_observation",
    "source_presence_frequency",
    "traded_session_frequency",
)
DHaka = ZoneInfo("Asia/Dhaka")


class WatchtowerError(RuntimeError):
    """A fail-closed local Watchtower input or output error."""


class VerificationStatus(StrEnum):
    VERIFIED_EQUITY = "VERIFIED_EQUITY"
    UNVERIFIED_INSTRUMENT = "UNVERIFIED_INSTRUMENT"
    NON_EQUITY = "NON_EQUITY"


class DataStatus(StrEnum):
    USABLE = "USABLE"
    ZERO_ACTIVITY = "ZERO_ACTIVITY"
    DATA_ISSUE = "DATA_ISSUE"


class FeatureStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"


class FeatureReadiness(StrEnum):
    READY = "READY"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    DATA_QUALITY_BLOCKED = "DATA_QUALITY_BLOCKED"
    COMPARABILITY_UNKNOWN = "COMPARABILITY_UNKNOWN"


FeatureScalar = Decimal | str


@dataclass(frozen=True)
class Feature:
    status: FeatureStatus
    value: FeatureScalar | None = None
    unit: str | None = None
    reason: str | None = None
    readiness: FeatureReadiness = FeatureReadiness.READY

    def payload(self) -> dict[str, str | None]:
        value = _decimal_text(self.value) if isinstance(self.value, Decimal) else self.value
        return {
            "status": self.status.value,
            "value": value,
            "unit": self.unit,
            "reason": self.reason,
            "readiness": self.readiness.value,
        }


@dataclass(frozen=True)
class MarketObservation:
    market_date: date
    trading_code: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    ltp: Decimal
    ycp: Decimal
    volume: int
    trade_count: int
    traded_value_mn: Decimal
    data_status: DataStatus
    unavailable_reason: str | None


@dataclass(frozen=True)
class DayEndSession:
    market_date: date
    source_path: Path
    source_sha256: str
    observations: tuple[MarketObservation, ...]
    source_container_kind: str = "SINGLE_DATE_SOURCE"
    logical_container_sha256: str | None = None
    normalized_date_slice_sha256: str | None = None


@dataclass(frozen=True)
class InstrumentMetadata:
    trading_code: str
    company_name: str
    sector: str
    instrument_type: str
    market_category: str
    listing_status: str
    observed_at: str
    source_reference: str
    verification_status: VerificationStatus


@dataclass(frozen=True)
class EventEvidence:
    trading_code: str
    event_type: str
    event_time: datetime
    publication_time: datetime
    observed_at: datetime
    source_tier: str
    source_reference: str
    short_factual_summary: str
    contradiction_flag: bool
    source_sha256: str | None = None
    effective_date: date | None = None
    ex_date: date | None = None
    record_date: date | None = None

    @property
    def available_at(self) -> datetime:
        return max(self.publication_time, self.observed_at)


@dataclass(frozen=True)
class DayEndFileInspection:
    source_path: Path
    source_sha256: str
    byte_size: int
    detected_market_dates: tuple[date, ...]
    detected_trading_codes: tuple[str, ...]
    candidate_tables: int
    parser_result: str
    validation_status: str
    conflicts: tuple[str, ...]
    session: DayEndSession | None
    sessions: tuple[DayEndSession, ...] = ()
    source_container_kind: str = "SINGLE_DATE_SOURCE"
    logical_container_sha256: str | None = None
    normalized_date_slice_sha256es: tuple[tuple[date, str], ...] = ()


@dataclass(frozen=True)
class LocalHistory:
    sessions: tuple[DayEndSession, ...]
    inspections: tuple[DayEndFileInspection, ...]
    conflicting_dates: tuple[date, ...]


@dataclass(frozen=True)
class EvidenceVault:
    history: LocalHistory
    payload: dict[str, Any]
    source_hashes: dict[Path, str]


def _decimal_text(value: Decimal, *, places: int = 6) -> str:
    quantum = Decimal(1).scaleb(-places)
    rounded = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
    text = format(rounded, "f").rstrip("0").rstrip(".")
    return text or "0"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_local_file(path: Path, *, suffixes: set[str]) -> Path:
    text = str(path)
    if "://" in text or text.startswith(("\\\\", "//")) or path.is_symlink():
        raise WatchtowerError("Watchtower accepts regular local files only")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise WatchtowerError(f"Local input does not exist: {path}") from exc
    if not resolved.is_file() or resolved.suffix.lower() not in suffixes:
        raise WatchtowerError(f"Unsupported local input: {path}")
    return resolved


def _parse_decimal(value: str, *, field: str, row_number: int) -> Decimal:
    try:
        parsed = Decimal(value.replace(",", "").strip())
    except InvalidOperation as exc:
        raise WatchtowerError(f"Invalid {field} on DSE row {row_number}") from exc
    if not parsed.is_finite() or parsed < 0:
        raise WatchtowerError(f"Invalid {field} on DSE row {row_number}")
    return parsed


def _parse_nonnegative_int(value: str, *, field: str, row_number: int) -> int:
    try:
        parsed = int(value.replace(",", "").strip())
    except ValueError as exc:
        raise WatchtowerError(f"Invalid {field} on DSE row {row_number}") from exc
    if parsed < 0:
        raise WatchtowerError(f"Invalid {field} on DSE row {row_number}")
    return parsed


def _observation_status(
    *,
    open_price: Decimal,
    high: Decimal,
    low: Decimal,
    close: Decimal,
    ltp: Decimal,
    ycp: Decimal,
    volume: int,
    trade_count: int,
    traded_value_mn: Decimal,
) -> tuple[DataStatus, str | None]:
    activity_zero = (volume == 0, trade_count == 0, traded_value_mn == 0)
    if all(activity_zero):
        return DataStatus.ZERO_ACTIVITY, "source_reports_zero_activity"
    if any(activity_zero):
        return DataStatus.DATA_ISSUE, "inconsistent_activity_fields"
    if min(open_price, high, low, close, ltp, ycp) <= 0:
        return DataStatus.DATA_ISSUE, "nonpositive_price_on_active_row"
    if not low <= min(open_price, close, ltp) <= max(open_price, close, ltp) <= high:
        return DataStatus.DATA_ISSUE, "malformed_ohlc_or_ltp"
    return DataStatus.USABLE, None


def _parse_day_end_table(
    rows: list[list[str]],
) -> tuple[date, tuple[MarketObservation, ...]] | None:
    required = set(DAY_END_COLUMNS.values())
    header_index = next((index for index, row in enumerate(rows) if required.issubset(row)), None)
    if header_index is None:
        raise WatchtowerError("Official DSE Day End columns are missing")
    header = rows[header_index]
    if len(header) != len(set(header)):
        raise WatchtowerError("Official DSE Day End header contains duplicate columns")
    positions = {key: header.index(value) for key, value in DAY_END_COLUMNS.items()}
    observations: list[MarketObservation] = []
    observation_keys: set[tuple[date, str]] = set()
    dates: set[date] = set()
    for row_number, row in enumerate(rows[header_index + 1 :], header_index + 2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) < len(header):
            raise WatchtowerError(f"Malformed DSE row {row_number}")
        try:
            market_date = date.fromisoformat(row[positions["date"]].strip())
        except ValueError as exc:
            raise WatchtowerError(f"Invalid market date on DSE row {row_number}") from exc
        trading_code = row[positions["trading_code"]].strip().upper()
        if not SYMBOL_PATTERN.fullmatch(trading_code):
            raise WatchtowerError(f"Invalid trading code on DSE row {row_number}")
        observation_key = (market_date, trading_code)
        if observation_key in observation_keys:
            raise WatchtowerError(
                f"Duplicate DSE trading code for {market_date.isoformat()}: {trading_code}"
            )
        observation_keys.add(observation_key)
        dates.add(market_date)
        open_price = _parse_decimal(row[positions["open"]], field="open", row_number=row_number)
        high = _parse_decimal(row[positions["high"]], field="high", row_number=row_number)
        low = _parse_decimal(row[positions["low"]], field="low", row_number=row_number)
        close = _parse_decimal(row[positions["close"]], field="close", row_number=row_number)
        ltp = _parse_decimal(row[positions["ltp"]], field="LTP", row_number=row_number)
        ycp = _parse_decimal(row[positions["ycp"]], field="YCP", row_number=row_number)
        volume = _parse_nonnegative_int(
            row[positions["volume"]], field="volume", row_number=row_number
        )
        trade_count = _parse_nonnegative_int(
            row[positions["trade_count"]], field="trade count", row_number=row_number
        )
        traded_value_mn = _parse_decimal(
            row[positions["traded_value_mn"]], field="traded value", row_number=row_number
        )
        status, reason = _observation_status(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            ltp=ltp,
            ycp=ycp,
            volume=volume,
            trade_count=trade_count,
            traded_value_mn=traded_value_mn,
        )
        observations.append(
            MarketObservation(
                market_date=market_date,
                trading_code=trading_code,
                open=open_price,
                high=high,
                low=low,
                close=close,
                ltp=ltp,
                ycp=ycp,
                volume=volume,
                trade_count=trade_count,
                traded_value_mn=traded_value_mn,
                data_status=status,
                unavailable_reason=reason,
            )
        )
    if not observations:
        return None
    if len(dates) != 1:
        raise WatchtowerError("A Watchtower Day End file must contain exactly one market date")
    return next(iter(dates)), tuple(sorted(observations, key=lambda item: item.trading_code))


def parse_day_end_file(path: Path) -> DayEndSession:
    inspection = inspect_day_end_file(path)
    if inspection.session is None:
        details = "; ".join(inspection.conflicts) or inspection.parser_result
        raise WatchtowerError(f"Rejected local Day End source: {details}")
    return inspection.session


def _detected_day_end_identity(rows: list[list[str]]) -> tuple[set[date], set[str]]:
    required = set(DAY_END_COLUMNS.values())
    header_index = next((index for index, row in enumerate(rows) if required.issubset(row)), None)
    if header_index is None:
        return set(), set()
    header = rows[header_index]
    date_position = header.index(DAY_END_COLUMNS["date"])
    code_position = header.index(DAY_END_COLUMNS["trading_code"])
    dates: set[date] = set()
    codes: set[str] = set()
    for row in rows[header_index + 1 :]:
        if len(row) <= max(date_position, code_position):
            continue
        with suppress(ValueError):
            dates.add(date.fromisoformat(row[date_position].strip()))
        code = row[code_position].strip().upper()
        if SYMBOL_PATTERN.fullmatch(code):
            codes.add(code)
    return dates, codes


def _inspection_conflict(error: WatchtowerError) -> str:
    message = str(error)
    if "exactly one market date" in message:
        return "MULTIPLE_MARKET_DATES"
    if "Duplicate DSE trading code" in message or "Duplicate DSE date/code pair" in message:
        return "DUPLICATE_MARKET_DATE_CODE"
    if "ambiguous populated tables" in message:
        return "AMBIGUOUS_POPULATED_TABLES"
    return f"PARSER_REJECTION:{message}"


def inspect_day_end_file(path: Path) -> DayEndFileInspection:
    resolved = _resolve_local_file(path, suffixes={".csv", ".htm", ".html"})
    raw = resolved.read_bytes()
    try:
        tables = _candidate_tables(raw, resolved.suffix.lower())
    except RuntimeError as exc:
        return DayEndFileInspection(
            source_path=resolved,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            byte_size=len(raw),
            detected_market_dates=(),
            detected_trading_codes=(),
            candidate_tables=0,
            parser_result="TABLE_EXTRACTION_FAILED",
            validation_status="INVALID",
            conflicts=(f"PARSER_REJECTION:{exc}",),
            session=None,
        )
    required = set(DAY_END_COLUMNS.values())
    candidates = [rows for rows in tables if any(required.issubset(row) for row in rows)]
    dates: set[date] = set()
    codes: set[str] = set()
    for rows in candidates:
        found_dates, found_codes = _detected_day_end_identity(rows)
        dates.update(found_dates)
        codes.update(found_codes)
    digest = hashlib.sha256(raw).hexdigest()
    try:
        container = _parse_dse_logical_source_container(raw, resolved.suffix.lower())
    except RuntimeError as exc:
        conflict = _inspection_conflict(WatchtowerError(str(exc)))
        if not candidates:
            result = "DAY_END_TABLE_NOT_FOUND"
            conflicts = ("DAY_END_TABLE_NOT_FOUND",)
        else:
            result = "NO_VALID_POPULATED_TABLE"
            conflicts = (conflict,)
        return DayEndFileInspection(
            source_path=resolved,
            source_sha256=digest,
            byte_size=len(raw),
            detected_market_dates=tuple(sorted(dates)),
            detected_trading_codes=tuple(sorted(codes)),
            candidate_tables=len(candidates),
            parser_result=result,
            validation_status="INVALID",
            conflicts=conflicts,
            session=None,
        )
    source_container_kind = (
        MULTI_DATE_SOURCE_CONTAINER
        if len(container["contained_market_dates"]) > 1
        else "SINGLE_DATE_SOURCE"
    )
    sessions: list[DayEndSession] = []
    slice_hashes: list[tuple[date, str]] = []
    for date_text in container["contained_market_dates"]:
        market_date = date.fromisoformat(date_text)
        slice_payload = container["date_slices"][date_text]
        try:
            parsed = _parse_day_end_table(slice_payload["table_rows"])
        except WatchtowerError as exc:
            return DayEndFileInspection(
                source_path=resolved,
                source_sha256=digest,
                byte_size=len(raw),
                detected_market_dates=tuple(sorted(dates)),
                detected_trading_codes=tuple(sorted(codes)),
                candidate_tables=len(candidates),
                parser_result="NO_VALID_POPULATED_TABLE",
                validation_status="INVALID",
                conflicts=(_inspection_conflict(exc),),
                session=None,
            )
        if parsed is None or parsed[0] != market_date:
            raise WatchtowerError("Validated DSE date slice could not be isolated")
        observations = parsed[1]
        slice_sha256 = str(slice_payload["normalized_date_slice_sha256"])
        sessions.append(
            DayEndSession(
                market_date=market_date,
                source_path=resolved,
                source_sha256=digest,
                observations=observations,
                source_container_kind=source_container_kind,
                logical_container_sha256=str(container["logical_container_sha256"]),
                normalized_date_slice_sha256=slice_sha256,
            )
        )
        slice_hashes.append((market_date, slice_sha256))
    if not sessions:
        return DayEndFileInspection(
            source_path=resolved,
            source_sha256=digest,
            byte_size=len(raw),
            detected_market_dates=tuple(sorted(dates)),
            detected_trading_codes=tuple(sorted(codes)),
            candidate_tables=len(candidates),
            parser_result="NO_VALID_POPULATED_TABLE",
            validation_status="INVALID",
            conflicts=("NO_VALID_POPULATED_TABLE",),
            session=None,
        )
    ordered_sessions = tuple(sorted(sessions, key=lambda item: item.market_date))
    single_session = ordered_sessions[0] if len(ordered_sessions) == 1 else None
    return DayEndFileInspection(
        source_path=resolved,
        source_sha256=digest,
        byte_size=len(raw),
        detected_market_dates=tuple(session.market_date for session in ordered_sessions),
        detected_trading_codes=tuple(
            sorted({item.trading_code for session in ordered_sessions for item in session.observations})
        ),
        candidate_tables=len(candidates),
        parser_result=(
            "PARSED_MULTI_DATE_SOURCE_CONTAINER"
            if len(ordered_sessions) > 1
            else "PARSED_SINGLE_MARKET_DATE"
        ),
        validation_status="VALID",
        conflicts=(),
        session=single_session,
        sessions=ordered_sessions,
        source_container_kind=source_container_kind,
        logical_container_sha256=str(container["logical_container_sha256"]),
        normalized_date_slice_sha256es=tuple(slice_hashes),
    )


def _session_content_sha256(session: DayEndSession) -> str:
    rows = [
        (
            item.market_date.isoformat(),
            item.trading_code,
            str(item.open),
            str(item.high),
            str(item.low),
            str(item.close),
            str(item.ltp),
            str(item.ycp),
            item.volume,
            item.trade_count,
            str(item.traded_value_mn),
            item.data_status.value,
            item.unavailable_reason,
        )
        for item in session.observations
    ]
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _research_slice_identity(session: DayEndSession) -> str:
    return session.normalized_date_slice_sha256 or _session_content_sha256(session)


def load_local_day_end_history(paths: Sequence[Path]) -> LocalHistory:
    inspections = [inspect_day_end_file(path) for path in sorted(paths)]
    by_date: defaultdict[date, list[tuple[int, DayEndSession]]] = defaultdict(list)
    for index, inspection in enumerate(inspections):
        for session in inspection.sessions:
            by_date[session.market_date].append((index, session))
    sessions: list[DayEndSession] = []
    conflicting_dates: list[date] = []
    retained: dict[int, list[DayEndSession]] = {
        index: list(inspection.sessions) for index, inspection in enumerate(inspections)
    }
    duplicate_indexes: set[int] = set()
    conflict_indexes: set[int] = set()
    for market_date, candidates in sorted(by_date.items()):
        content_hashes = {_research_slice_identity(session) for _, session in candidates}
        if len(content_hashes) > 1:
            conflicting_dates.append(market_date)
            for index, session in candidates:
                conflict_indexes.add(index)
                retained[index].remove(session)
            continue
        primary_index, primary = min(
            candidates,
            key=lambda item: (item[1].source_sha256, str(item[1].source_path)),
        )
        sessions.append(primary)
        for index, session in candidates:
            if index != primary_index:
                duplicate_indexes.add(index)
                retained[index].remove(session)
    for index, inspection in enumerate(inspections):
        retained_sessions = tuple(sorted(retained[index], key=lambda item: item.market_date))
        retained_single = retained_sessions[0] if len(retained_sessions) == 1 else None
        if index in conflict_indexes:
            inspections[index] = replace(
                inspection,
                parser_result="MARKET_DATE_SOURCE_CONFLICT",
                validation_status="CONFLICT",
                conflicts=("MARKET_DATE_SOURCE_CONFLICT",),
                session=retained_single,
                sessions=retained_sessions,
            )
        elif index in duplicate_indexes and not retained_sessions:
            inspections[index] = replace(
                inspection,
                parser_result="PARSED_EQUIVALENT_DUPLICATE",
                session=None,
                sessions=(),
            )
        else:
            inspections[index] = replace(
                inspection,
                session=retained_single,
                sessions=retained_sessions,
            )
    return LocalHistory(
        sessions=tuple(sorted(sessions, key=lambda item: item.market_date)),
        inspections=tuple(inspections),
        conflicting_dates=tuple(conflicting_dates),
    )


def load_day_end_sessions(day_end_directory: Path) -> tuple[DayEndSession, ...]:
    try:
        directory = day_end_directory.resolve(strict=True)
    except OSError as exc:
        raise WatchtowerError("Day End directory does not exist") from exc
    if not directory.is_dir() or directory.is_symlink():
        raise WatchtowerError("Day End input must be a regular local directory")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".htm", ".html"}
    )
    if not paths:
        raise WatchtowerError("No local DSE Day End files were found")
    history = load_local_day_end_history(paths)
    rejected = [
        item for item in history.inspections if item.validation_status in {"INVALID", "CONFLICT"}
    ]
    if rejected:
        reasons = sorted({reason for item in rejected for reason in item.conflicts})
        raise WatchtowerError(f"Local Day End evidence is not fully valid: {', '.join(reasons)}")
    return history.sessions


def _portable_evidence_path(path: Path, repository_root: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _regular_files(root: Path | None) -> list[Path]:
    if root is None or not root.exists():
        return []
    resolved = root.resolve(strict=True)
    if not resolved.is_dir() or resolved.is_symlink():
        raise WatchtowerError(f"Local evidence root is not a regular directory: {root}")
    return sorted(
        path.resolve() for path in resolved.rglob("*") if path.is_file() and not path.is_symlink()
    )


def build_local_evidence_vault(
    *,
    day_end_directory: Path,
    market_evidence_directory: Path | None,
    event_evidence_path: Path | None,
    repository_root: Path,
) -> EvidenceVault:
    day_end_files = _regular_files(day_end_directory)
    market_files = _regular_files(market_evidence_directory)
    event_files = (
        [event_evidence_path.resolve()]
        if event_evidence_path is not None
        and event_evidence_path.is_file()
        and event_evidence_path.resolve() not in market_files
        else []
    )
    all_files = sorted(set([*day_end_files, *market_files, *event_files]))
    market_root = market_evidence_directory.resolve() if market_evidence_directory else None
    day_end_candidates = [
        path for path in day_end_files if path.suffix.lower() in {".csv", ".htm", ".html"}
    ]
    if market_root is not None:
        day_end_candidates.extend(
            path
            for path in market_files
            if path.suffix.lower() in {".csv", ".htm", ".html"}
            and "history" in {part.casefold() for part in path.relative_to(market_root).parts}
        )
    history = load_local_day_end_history(sorted(set(day_end_candidates)))
    inspection_by_path = {item.source_path: item for item in history.inspections}
    source_hashes = {path: _sha256_file(path) for path in all_files}
    entries: list[dict[str, Any]] = []
    for path in all_files:
        relative = _portable_evidence_path(path, repository_root)
        inspection = inspection_by_path.get(path)
        if inspection is not None:
            provenance_class = (
                "HISTORICAL_RESEARCH_EVIDENCE"
                if market_root is not None and path.is_relative_to(market_root)
                else "LOCAL_OFFICIAL_DSE_EVIDENCE"
            )
            entries.append(
                {
                    "source_type": "OFFICIAL_DSE_DAY_END",
                    "path": relative,
                    "sha256": inspection.source_sha256,
                    "byte_size": inspection.byte_size,
                    "detected_market_dates": [
                        value.isoformat() for value in inspection.detected_market_dates
                    ],
                    "detected_trading_codes": list(inspection.detected_trading_codes),
                    "source_provenance_class": provenance_class,
                    "source_container_kind": inspection.source_container_kind,
                    "logical_container_sha256": inspection.logical_container_sha256,
                    "normalized_date_slices": [
                        {
                            "market_date": market_date.isoformat(),
                            "normalized_date_slice_sha256": slice_sha256,
                        }
                        for market_date, slice_sha256 in (
                            inspection.normalized_date_slice_sha256es
                        )
                    ],
                    "parser_result": inspection.parser_result,
                    "validation_status": inspection.validation_status,
                    "conflicts": list(inspection.conflicts),
                    "first_system_observed_at": None,
                    "semantic_observed_at": None,
                    "establishes_forward_availability": False,
                    "usable_for_research": bool(inspection.sessions),
                }
            )
            continue
        source_type = "SAVED_PAGE_SUPPORT_ASSET"
        provenance_class = "SAVED_PAGE_SUPPORT_ASSET"
        parser_result = "NOT_APPLICABLE"
        validation_status = "NOT_APPLICABLE"
        detected_codes: list[str] = []
        usable = False
        if path == (event_evidence_path.resolve() if event_evidence_path else None):
            source_type = "MANUAL_EVENT_EVIDENCE"
            provenance_class = "OPERATOR_MANUAL_EVENT_EVIDENCE"
            parser_result = "EVENT_FILE_DISCOVERED"
            validation_status = "VALIDATED_DURING_EVENT_LOAD"
            usable = True
        elif path.suffix.lower() in {".html", ".htm"}:
            try:
                text = path.read_text(encoding="utf-8-sig", errors="strict")
            except UnicodeError:
                parser_result = "TEXT_DECODE_FAILED"
                validation_status = "INVALID"
            else:
                company = parse_company_listing_html(text)
                industry = parse_industry_listing_html(text)
                profile = parse_company_profile_html(text)
                if company.records and "Company Listing" in company.title:
                    source_type = "OFFICIAL_DSE_COMPANY_LISTING"
                    provenance_class = "LOCAL_OFFICIAL_DSE_EVIDENCE"
                    parser_result = "PARSED_COMPANY_LISTING"
                    validation_status = "VALID"
                    detected_codes = [item.trading_code for item in company.records]
                    usable = True
                elif industry.records and "Sector wise Company List" in industry.title:
                    source_type = "OFFICIAL_DSE_INDUSTRY_SUMMARY"
                    provenance_class = "LOCAL_OFFICIAL_DSE_EVIDENCE"
                    parser_result = "PARSED_INDUSTRY_SUMMARY"
                    validation_status = "VALID"
                    usable = True
                elif profile.trading_code is not None:
                    source_type = "OFFICIAL_DSE_COMPANY_PROFILE"
                    provenance_class = "LOCAL_OFFICIAL_DSE_EVIDENCE"
                    parser_result = "PARSED_COMPANY_PROFILE"
                    validation_status = "VALID"
                    detected_codes = [profile.trading_code]
                    usable = True
                else:
                    source_type = "UNRECOGNIZED_HTML_EVIDENCE"
                    provenance_class = "LOCAL_UNCLASSIFIED_EVIDENCE"
                    parser_result = "NO_SUPPORTED_EVIDENCE_CONTRACT"
                    validation_status = "UNSUPPORTED"
        entries.append(
            {
                "source_type": source_type,
                "path": relative,
                "sha256": source_hashes[path],
                "byte_size": path.stat().st_size,
                "detected_market_dates": [],
                "detected_trading_codes": detected_codes,
                "source_provenance_class": provenance_class,
                "parser_result": parser_result,
                "validation_status": validation_status,
                "conflicts": [],
                "first_system_observed_at": None,
                "semantic_observed_at": None,
                "usable_for_research": usable,
            }
        )
    payload = {
        "schema": "dse_watchtower_evidence_vault@0.3.1",
        "policy": {
            "network_used": False,
            "filesystem_mtime_used_as_publication_time": False,
            "historical_research_is_forward_evidence": False,
            "raw_sources_rewritten": False,
        },
        "summary": {
            "files_discovered": len(entries),
            "research_usable_files": sum(bool(item["usable_for_research"]) for item in entries),
            "valid_day_end_sources": sum(
                item["source_type"] == "OFFICIAL_DSE_DAY_END"
                and item["validation_status"] == "VALID"
                for item in entries
            ),
            "invalid_day_end_sources": sum(
                item["source_type"] == "OFFICIAL_DSE_DAY_END"
                and item["validation_status"] == "INVALID"
                for item in entries
            ),
            "conflicting_market_dates": [value.isoformat() for value in history.conflicting_dates],
        },
        "files": sorted(entries, key=lambda item: str(item["path"])),
    }
    return EvidenceVault(history=history, payload=payload, source_hashes=source_hashes)


def _parse_aware_datetime(value: str, *, field: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise WatchtowerError(f"Invalid {field}: {value}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise WatchtowerError(f"{field} must include a UTC offset")
    return parsed


def load_instrument_master(path: Path | None) -> dict[str, InstrumentMetadata]:
    if path is None or not path.exists():
        return {}
    resolved = _resolve_local_file(path, suffixes={".csv"})
    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or tuple(reader.fieldnames) != INSTRUMENT_MASTER_COLUMNS:
            raise WatchtowerError("Instrument master columns do not match the Watchtower contract")
        records: dict[str, InstrumentMetadata] = {}
        for row_number, row in enumerate(reader, 2):
            code = row["trading_code"].strip().upper()
            if not SYMBOL_PATTERN.fullmatch(code):
                raise WatchtowerError(f"Invalid instrument-master code on row {row_number}")
            if code in records:
                raise WatchtowerError(f"Duplicate instrument-master code: {code}")
            try:
                status = VerificationStatus(row["verification_status"].strip().upper())
            except ValueError as exc:
                raise WatchtowerError(
                    f"Invalid verification_status on instrument-master row {row_number}"
                ) from exc
            company_name = row["company_name"].strip()
            sector = row["sector"].strip()
            instrument_type = row["instrument_type"].strip().upper()
            market_category = row["market_category"].strip().upper()
            listing_status = row["listing_status"].strip().upper()
            observed_at = row["observed_at"].strip()
            source_reference = row["source_reference"].strip()
            if status is VerificationStatus.VERIFIED_EQUITY:
                required = (
                    company_name,
                    sector,
                    market_category,
                    listing_status,
                    observed_at,
                    source_reference,
                )
                if instrument_type not in {"EQUITY", "ORDINARY_EQUITY"} or not all(required):
                    raise WatchtowerError(
                        f"VERIFIED_EQUITY row {row_number} lacks required official metadata"
                    )
                _parse_aware_datetime(observed_at, field="instrument observed_at")
            elif status is VerificationStatus.NON_EQUITY:
                if not instrument_type or instrument_type in {"EQUITY", "ORDINARY_EQUITY"}:
                    raise WatchtowerError(
                        f"NON_EQUITY row {row_number} has an invalid instrument_type"
                    )
                if not observed_at or not source_reference:
                    raise WatchtowerError(
                        f"NON_EQUITY row {row_number} lacks verification provenance"
                    )
                _parse_aware_datetime(observed_at, field="instrument observed_at")
            records[code] = InstrumentMetadata(
                trading_code=code,
                company_name=company_name,
                sector=sector,
                instrument_type=instrument_type,
                market_category=market_category,
                listing_status=listing_status,
                observed_at=observed_at,
                source_reference=source_reference,
                verification_status=status,
            )
    return records


def _optional_event_date(item: Mapping[str, Any], field: str, index: int) -> date | None:
    value = str(item.get(field, "")).strip()
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise WatchtowerError(f"Manual event record {index} has invalid {field}") from exc


def load_event_evidence(path: Path | None) -> tuple[EventEvidence, ...]:
    if path is None or not path.exists():
        return ()
    resolved = _resolve_local_file(path, suffixes={".json"})
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise WatchtowerError("Manual event evidence is not valid JSON") from exc
    if not isinstance(raw, list):
        raise WatchtowerError("Manual event evidence must be a JSON array")
    events: list[EventEvidence] = []
    for index, item in enumerate(raw, 1):
        if not isinstance(item, dict) or not set(EVENT_FIELDS).issubset(item):
            raise WatchtowerError(f"Manual event record {index} is incomplete")
        code = str(item["trading_code"]).strip().upper()
        tier = str(item["source_tier"]).strip().upper().removeprefix("TIER ")
        if not SYMBOL_PATTERN.fullmatch(code) or tier not in {"A", "B", "C", "D", "E"}:
            raise WatchtowerError(f"Manual event record {index} has invalid code or tier")
        contradiction = item["contradiction_flag"]
        if not isinstance(contradiction, bool):
            raise WatchtowerError(f"Manual event record {index} contradiction_flag must be boolean")
        summary = str(item["short_factual_summary"]).strip()
        source_reference = str(item["source_reference"]).strip()
        event_type = str(item["event_type"]).strip()
        if not summary or not source_reference or not event_type:
            raise WatchtowerError(f"Manual event record {index} lacks factual provenance")
        source_sha256 = str(item.get("source_sha256", "")).strip().lower() or None
        if source_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise WatchtowerError(f"Manual event record {index} has invalid source_sha256")
        event_time = _parse_aware_datetime(str(item["event_time"]), field="event_time")
        publication_time = _parse_aware_datetime(
            str(item["publication_time"]), field="publication_time"
        )
        observed_at = _parse_aware_datetime(str(item["observed_at"]), field="event observed_at")
        available_at = max(publication_time, observed_at)
        declared_available_at = str(item.get("available_at", "")).strip()
        if (
            declared_available_at
            and _parse_aware_datetime(declared_available_at, field="available_at") != available_at
        ):
            raise WatchtowerError(
                f"Manual event record {index} available_at must equal "
                "max(publication_time, observed_at)"
            )
        events.append(
            EventEvidence(
                trading_code=code,
                event_type=event_type,
                event_time=event_time,
                publication_time=publication_time,
                observed_at=observed_at,
                source_tier=tier,
                source_reference=source_reference,
                short_factual_summary=summary,
                contradiction_flag=contradiction,
                source_sha256=source_sha256,
                effective_date=_optional_event_date(item, "effective_date", index),
                ex_date=_optional_event_date(item, "ex_date", index),
                record_date=_optional_event_date(item, "record_date", index),
            )
        )
    return tuple(
        sorted(events, key=lambda item: (item.trading_code, item.available_at, item.event_type))
    )


def decimal_median(values: Sequence[Decimal]) -> Decimal:
    if not values:
        raise ValueError("median requires at least one value")
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / Decimal(2)


def median_and_mad(values: Sequence[Decimal]) -> tuple[Decimal, Decimal]:
    median = decimal_median(values)
    mad = decimal_median([abs(value - median) for value in values])
    return median, mad


def _available(
    value: FeatureScalar,
    unit: str,
    *,
    readiness: FeatureReadiness = FeatureReadiness.READY,
    reason: str | None = None,
) -> Feature:
    return Feature(
        FeatureStatus.AVAILABLE,
        value=value,
        unit=unit,
        reason=reason,
        readiness=readiness,
    )


def _unavailable(reason: str) -> Feature:
    return Feature(
        FeatureStatus.UNAVAILABLE,
        reason=reason,
        readiness=FeatureReadiness.DATA_QUALITY_BLOCKED,
    )


def _insufficient(actual: int) -> Feature:
    return Feature(
        FeatureStatus.INSUFFICIENT_HISTORY,
        reason=f"requires_{MINIMUM_HISTORY}_valid_prior_sessions;found_{actual}",
        readiness=FeatureReadiness.INSUFFICIENT_HISTORY,
    )


def _window_insufficient(required: int, actual: int) -> Feature:
    return Feature(
        FeatureStatus.INSUFFICIENT_HISTORY,
        reason=f"requires_{required}_valid_prior_sessions;found_{actual}",
        readiness=FeatureReadiness.INSUFFICIENT_HISTORY,
    )


def _price_comparison(
    value: FeatureScalar, unit: str, verdict: ComparabilityVerdict | None = None
) -> Feature:
    """A feature that compares raw prices across sessions.

    With no calendar supplied, readiness is unchanged from v0.3.x: the comparison is
    simply unknown, because a raw price gap never proves an action. With a calendar,
    the calendar decides — and only a window it genuinely covers, with no suspected
    action inside it, promotes the feature to READY. Everything else keeps
    COMPARABILITY_UNKNOWN and carries the calendar's own reason, so the report says
    which of "an action happened", "the window is outside coverage" and "this symbol
    has no trustworthy coverage" applies.
    """
    if verdict is None:
        return _available(
            value,
            unit,
            readiness=FeatureReadiness.COMPARABILITY_UNKNOWN,
            reason="no_local_corporate_action_comparability_evidence",
        )
    if verdict.comparable:
        return _available(value, unit)
    return _available(
        value, unit, readiness=FeatureReadiness.COMPARABILITY_UNKNOWN, reason=verdict.reason
    )


def safe_multiple(current: Decimal, history: Sequence[Decimal]) -> Feature:
    if len(history) < MINIMUM_HISTORY:
        return _insufficient(len(history))
    baseline = decimal_median(history[-TRAILING_WINDOW:])
    if baseline == 0:
        return _unavailable("trailing_median_is_zero")
    return _available(current / baseline, "multiple")


def robust_zscore(current: Decimal, history: Sequence[Decimal]) -> Feature:
    if len(history) < MINIMUM_HISTORY:
        return _insufficient(len(history))
    median, mad = median_and_mad(history[-TRAILING_WINDOW:])
    if mad == 0:
        if current == median:
            return _available(Decimal(0), "robust_z")
        return _unavailable("trailing_mad_is_zero")
    return _available(Decimal("0.6745") * (current - median) / mad, "robust_z")


def trailing_realized_volatility(history: Sequence[Decimal]) -> Feature:
    window = list(history[-TRAILING_WINDOW:])
    if len(window) < MINIMUM_HISTORY:
        return _insufficient(len(window))
    mean = sum(window, Decimal(0)) / Decimal(len(window))
    variance = sum(((value - mean) ** 2 for value in window), Decimal(0)) / Decimal(len(window))
    return _available(variance.sqrt(), "percent")


def volatility_expansion(current_return: Decimal, history: Sequence[Decimal]) -> Feature:
    volatility = trailing_realized_volatility(history)
    if volatility.status is not FeatureStatus.AVAILABLE:
        return volatility
    assert isinstance(volatility.value, Decimal)
    if volatility.value == 0:
        if current_return == 0:
            return _available(Decimal(0), "multiple")
        return _unavailable("trailing_realized_volatility_is_zero")
    return _available(abs(current_return) / volatility.value, "multiple")


def _percentage(numerator: Decimal, denominator: Decimal) -> Decimal:
    return numerator / denominator * Decimal(100)


def trailing_comparability(
    current: MarketObservation,
    prior: Sequence[MarketObservation],
    calendar: CorporateActionCalendar | None,
) -> ComparabilityVerdict | None:
    """Comparability over the full trailing window, resolved in exactly one place.

    Both the trailing features and the per-instrument report block need this answer.
    Computing the window twice invites the two from drifting apart, so they share it.
    """
    if calendar is None:
        return None
    eligible = [item for item in prior if item.data_status is DataStatus.USABLE][
        -TRAILING_WINDOW:
    ]
    start = eligible[0].market_date if eligible else current.market_date
    return calendar.resolve(current.trading_code, start, current.market_date)


def calculate_features(
    current: MarketObservation,
    prior: Sequence[MarketObservation],
    *,
    source_present_sessions: int | None = None,
    total_market_sessions: int | None = None,
    traded_sessions: int | None = None,
    calendar: CorporateActionCalendar | None = None,
) -> dict[str, Feature]:
    market_names = FEATURE_NAMES[:14]
    present_count = (
        source_present_sessions if source_present_sessions is not None else len(prior) + 1
    )
    session_count = total_market_sessions if total_market_sessions is not None else len(prior) + 1
    traded_count = (
        traded_sessions
        if traded_sessions is not None
        else sum(item.data_status is DataStatus.USABLE for item in [*prior, current])
    )
    frequency_features = {
        "source_presence_frequency": (
            _available(
                Decimal(present_count) / Decimal(session_count) * Decimal(100),
                "percent",
            )
            if session_count > 0
            else _unavailable("no_usable_market_sessions")
        ),
        "traded_session_frequency": (
            _available(
                Decimal(traded_count) / Decimal(present_count) * Decimal(100),
                "percent",
            )
            if present_count > 0
            else _unavailable("instrument_never_source_present")
        ),
    }
    if current.data_status is not DataStatus.USABLE:
        return {
            **{
                name: _unavailable(current.unavailable_reason or "current_row_unusable")
                for name in market_names
            },
            **frequency_features,
        }
    daily_return = _percentage(current.close - current.ycp, current.ycp)
    opening_gap = _percentage(current.open - current.ycp, current.ycp)
    intraday_range = _percentage(current.high - current.low, current.ycp)
    eligible = [item for item in prior if item.data_status is DataStatus.USABLE]
    eligible = eligible[-TRAILING_WINDOW:]
    def price_verdict(lookback: int) -> ComparabilityVerdict | None:
        """Resolve comparability over exactly the window a feature reads.

        Each cross-session feature looks back a different distance, so each gets its
        own verdict. Using one wide window for all of them would mark a 20-session
        high unknown because of an action 55 sessions ago, which is needlessly
        pessimistic; using one narrow window would claim comparability the longer
        features do not have.
        """
        if calendar is None:
            return None
        window = eligible[-lookback:] if lookback > 0 else []
        start = window[0].market_date if window else current.market_date
        return calendar.resolve(current.trading_code, start, current.market_date)

    # Same-session and previous-close comparisons read one session back.
    verdict_1 = price_verdict(1)
    return_history = [_percentage(item.close - item.ycp, item.ycp) for item in eligible]
    volume_history = [Decimal(item.volume) for item in eligible]
    trade_history = [Decimal(item.trade_count) for item in eligible]
    value_history = [item.traded_value_mn for item in eligible]
    realized_volatility = trailing_realized_volatility(return_history)
    verdict_20 = price_verdict(20)
    verdict_60 = price_verdict(60)
    high_20 = (
        _price_comparison(
            "YES" if current.close > max(item.high for item in eligible[-20:]) else "NO",
            "observation",
            verdict_20,
        )
        if len(eligible) >= 20
        else _window_insufficient(20, len(eligible))
    )
    low_20 = (
        _price_comparison(
            "YES" if current.close < min(item.low for item in eligible[-20:]) else "NO",
            "observation",
            verdict_20,
        )
        if len(eligible) >= 20
        else _window_insufficient(20, len(eligible))
    )
    high_60 = (
        _price_comparison(
            "YES" if current.close > max(item.high for item in eligible[-60:]) else "NO",
            "observation",
            verdict_60,
        )
        if len(eligible) >= 60
        else _window_insufficient(60, len(eligible))
    )
    low_60 = (
        _price_comparison(
            "YES" if current.close < min(item.low for item in eligible[-60:]) else "NO",
            "observation",
            verdict_60,
        )
        if len(eligible) >= 60
        else _window_insufficient(60, len(eligible))
    )
    features = {
        "daily_return_pct": _price_comparison(daily_return, "percent", verdict_1),
        "opening_gap_pct": _price_comparison(opening_gap, "percent", verdict_1),
        "intraday_range_pct": _available(intraday_range, "percent"),
        "volume_multiple": safe_multiple(Decimal(current.volume), volume_history),
        "trade_count_multiple": safe_multiple(Decimal(current.trade_count), trade_history),
        "traded_value_multiple": safe_multiple(current.traded_value_mn, value_history),
        "robust_return_z": robust_zscore(daily_return, return_history),
        "robust_volume_z": robust_zscore(Decimal(current.volume), volume_history),
        "trailing_realized_volatility_pct": realized_volatility,
        "volatility_expansion": volatility_expansion(daily_return, return_history),
        "high_20_observation": high_20,
        "low_20_observation": low_20,
        "high_60_observation": high_60,
        "low_60_observation": low_60,
        **frequency_features,
    }
    verdict_trailing = trailing_comparability(current, prior, calendar)
    for name in (
        "robust_return_z",
        "trailing_realized_volatility_pct",
        "volatility_expansion",
    ):
        feature = features[name]
        if feature.status is not FeatureStatus.AVAILABLE:
            continue
        if verdict_trailing is None:
            features[name] = replace(
                feature,
                readiness=FeatureReadiness.COMPARABILITY_UNKNOWN,
                reason="no_local_corporate_action_comparability_evidence",
            )
        elif not verdict_trailing.comparable:
            features[name] = replace(
                feature,
                readiness=FeatureReadiness.COMPARABILITY_UNKNOWN,
                reason=verdict_trailing.reason,
            )
    return features


def _severity(value: Decimal, thresholds: Sequence[tuple[Decimal, int]]) -> int:
    return max((points for threshold, points in thresholds if value >= threshold), default=0)


def attention_score(features: Mapping[str, Feature]) -> tuple[int, dict[str, int]]:
    components: dict[str, int] = {}

    def numeric(
        name: str, thresholds: Sequence[tuple[Decimal, int]], *, absolute: bool = False
    ) -> None:
        feature = features[name]
        if feature.status is FeatureStatus.AVAILABLE and isinstance(feature.value, Decimal):
            value = abs(feature.value) if absolute else feature.value
            components[name] = _severity(value, thresholds)
        else:
            components[name] = 0

    numeric(
        "daily_return_pct",
        ((Decimal("5"), 1), (Decimal("7.5"), 2), (Decimal("10"), 3)),
        absolute=True,
    )
    numeric(
        "opening_gap_pct",
        ((Decimal("3"), 1), (Decimal("5"), 2)),
        absolute=True,
    )
    numeric(
        "intraday_range_pct",
        ((Decimal("5"), 1), (Decimal("8"), 2)),
    )
    multiples = ((Decimal("2"), 1), (Decimal("5"), 2), (Decimal("10"), 3))
    numeric("volume_multiple", multiples)
    numeric("trade_count_multiple", multiples)
    numeric("traded_value_multiple", multiples)
    z_thresholds = ((Decimal("3"), 1), (Decimal("4"), 2), (Decimal("5"), 3))
    numeric("robust_return_z", z_thresholds, absolute=True)
    numeric("robust_volume_z", z_thresholds, absolute=True)
    numeric(
        "volatility_expansion",
        ((Decimal("2"), 1), (Decimal("3"), 2), (Decimal("5"), 3)),
    )
    high_20 = features["high_20_observation"]
    low_20 = features["low_20_observation"]
    components["20_session_high_or_low"] = (
        1
        if (
            high_20.status is FeatureStatus.AVAILABLE
            and low_20.status is FeatureStatus.AVAILABLE
            and (high_20.value == "YES" or low_20.value == "YES")
        )
        else 0
    )
    return sum(components.values()), components


def _default_instrument(code: str) -> InstrumentMetadata:
    return InstrumentMetadata(
        trading_code=code,
        company_name="",
        sector="",
        instrument_type="",
        market_category="",
        listing_status="",
        observed_at="",
        source_reference="",
        verification_status=VerificationStatus.UNVERIFIED_INSTRUMENT,
    )


def _event_context(
    code: str,
    events: Sequence[EventEvidence],
    as_of: datetime,
) -> dict[str, Any]:
    matched = [
        event for event in events if event.trading_code == code and event.available_at <= as_of
    ]
    tiers = {event.source_tier for event in matched}
    contradictory = any(event.contradiction_flag for event in matched)
    if contradictory:
        status = "CONTRADICTORY_EVIDENCE"
    elif tiers & {"A", "B"}:
        status = "OFFICIAL_EVENT_PRESENT"
    elif tiers & {"C", "D"}:
        status = "NEWS_CONTEXT_PRESENT"
    elif "E" in tiers:
        status = "RUMOUR_ONLY"
    else:
        status = "NO_EVENT_EVIDENCE"
    return {
        "status": status,
        "causality_inferred": False,
        "contradictory_evidence_present": contradictory,
        "records": [
            {
                "event_type": event.event_type,
                "event_time": event.event_time.isoformat(),
                "publication_time": event.publication_time.isoformat(),
                "observed_at": event.observed_at.isoformat(),
                "available_at": event.available_at.isoformat(),
                "source_tier": event.source_tier,
                "source_reference": event.source_reference,
                "source_sha256": event.source_sha256,
                "effective_date": (
                    event.effective_date.isoformat() if event.effective_date else None
                ),
                "ex_date": event.ex_date.isoformat() if event.ex_date else None,
                "record_date": event.record_date.isoformat() if event.record_date else None,
                "short_factual_summary": event.short_factual_summary,
                "contradiction_flag": event.contradiction_flag,
            }
            for event in matched
        ],
    }


def _feature_value(features: Mapping[str, Feature], name: str) -> Decimal | None:
    feature = features[name]
    return (
        feature.value
        if feature.status is FeatureStatus.AVAILABLE and isinstance(feature.value, Decimal)
        else None
    )


def _classify(
    metadata: InstrumentMetadata,
    current: MarketObservation,
    features: Mapping[str, Feature],
    score: int,
) -> tuple[str, bool, list[str]]:
    reasons: list[str] = []
    if metadata.verification_status is VerificationStatus.UNVERIFIED_INSTRUMENT:
        return "DATA_ISSUE", False, ["ordinary_equity_status_not_verified"]
    if metadata.verification_status is VerificationStatus.NON_EQUITY:
        return "NORMAL", False, ["verified_non_equity_not_watchlist_eligible"]
    if metadata.listing_status != "ACTIVE":
        return "DATA_ISSUE", False, ["verified_equity_listing_status_not_active"]
    if current.data_status is not DataStatus.USABLE:
        return "DATA_ISSUE", False, [current.unavailable_reason or "current_row_unusable"]
    classification_features = (
        "volume_multiple",
        "trade_count_multiple",
        "traded_value_multiple",
        "robust_return_z",
        "robust_volume_z",
        "trailing_realized_volatility_pct",
        "volatility_expansion",
    )
    if any(
        features[name].status is FeatureStatus.INSUFFICIENT_HISTORY
        for name in classification_features
    ):
        return "INSUFFICIENT_HISTORY", False, ["trailing_feature_history_below_minimum"]
    label = "HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL"
    reasons.extend(
        f"{name}={_decimal_text(feature.value) if isinstance(feature.value, Decimal) else feature.value}"
        for name, feature in features.items()
        if feature.status is FeatureStatus.AVAILABLE and feature.value is not None
    )
    return label, True, reasons or ["no_predeclared_anomaly_threshold_crossed"]


def _instrument_payload(metadata: InstrumentMetadata) -> dict[str, str]:
    return {
        "trading_code": metadata.trading_code,
        "company_name": metadata.company_name,
        "sector": metadata.sector,
        "instrument_type": metadata.instrument_type,
        "market_category": metadata.market_category,
        "listing_status": metadata.listing_status,
        "observed_at": metadata.observed_at,
        "source_reference": metadata.source_reference,
        "verification_status": metadata.verification_status.value,
    }


def _observation_payload(observation: MarketObservation) -> dict[str, Any]:
    return {
        "market_date": observation.market_date.isoformat(),
        "source_present": True,
        "usable": observation.data_status is DataStatus.USABLE,
        "open": _decimal_text(observation.open),
        "high": _decimal_text(observation.high),
        "low": _decimal_text(observation.low),
        "close": _decimal_text(observation.close),
        "ltp": _decimal_text(observation.ltp),
        "ycp": _decimal_text(observation.ycp),
        "volume": observation.volume,
        "trade_count": observation.trade_count,
        "traded_value_mn": _decimal_text(observation.traded_value_mn),
        "data_status": observation.data_status.value,
        "unavailable_reason": observation.unavailable_reason,
        "quality_reason": observation.unavailable_reason,
    }


def _sector_breadth(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        instrument = record["instrument"]
        if instrument["verification_status"] != VerificationStatus.VERIFIED_EQUITY.value:
            continue
        sector = str(instrument["sector"])
        if sector:
            grouped[sector].append(record)
    results: list[dict[str, Any]] = []
    for sector, sector_records in sorted(grouped.items()):
        returns = [
            value
            for record in sector_records
            if (value := _feature_value_from_payload(record, "daily_return_pct")) is not None
        ]
        advancing = sum(value > 0 for value in returns)
        declining = sum(value < 0 for value in returns)
        unchanged = sum(value == 0 for value in returns)
        breadth = Decimal(advancing) / Decimal(len(returns)) if returns else None
        median_return = decimal_median(returns) if returns else None
        direction = (
            "BROAD_STRENGTH"
            if breadth is not None
            and median_return is not None
            and breadth >= Decimal("0.75")
            and median_return > 0
            else "BROAD_WEAKNESS"
            if breadth is not None
            and median_return is not None
            and breadth <= Decimal("0.25")
            and median_return < 0
            else "MIXED"
            if returns
            else "UNAVAILABLE"
        )
        results.append(
            {
                "sector": sector,
                "observed_count": len(sector_records),
                "usable_return_count": len(returns),
                "advancing": advancing,
                "declining": declining,
                "unchanged": unchanged,
                "advancing_share": _decimal_text(breadth) if breadth is not None else None,
                "median_return_pct": (
                    _decimal_text(median_return) if median_return is not None else None
                ),
                "anomaly_count": sum(
                    record["raw_attention_label"] in {"WATCH", "HIGH_ATTENTION"}
                    for record in sector_records
                ),
                "breadth_label": direction,
            }
        )
    return results


def _universe_history(
    sessions: Sequence[DayEndSession],
) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    ordered = sorted(sessions, key=lambda item: item.market_date)
    membership_by_date = {
        session.market_date: {item.trading_code for item in session.observations}
        for session in ordered
    }
    all_codes = sorted(set().union(*membership_by_date.values()))
    records: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    for code in all_codes:
        present_dates = [
            session.market_date
            for session in ordered
            if code in membership_by_date[session.market_date]
        ]
        first_index = next(
            index
            for index, session in enumerate(ordered)
            if code in membership_by_date[session.market_date]
        )
        latest_index = max(
            index
            for index, session in enumerate(ordered)
            if code in membership_by_date[session.market_date]
        )
        temporary_absences = [
            ordered[index].market_date.isoformat()
            for index in range(first_index, latest_index + 1)
            if code not in membership_by_date[ordered[index].market_date]
        ]
        returned_dates = [
            ordered[index].market_date.isoformat()
            for index in range(first_index + 1, len(ordered))
            if code in membership_by_date[ordered[index].market_date]
            and code not in membership_by_date[ordered[index - 1].market_date]
        ]
        observations = [
            item
            for session in ordered
            for item in session.observations
            if item.trading_code == code
        ]
        traded_count = sum(item.data_status is DataStatus.USABLE for item in observations)
        counts[code] = {
            "source_present_sessions": len(present_dates),
            "traded_sessions": traded_count,
        }
        records.append(
            {
                "trading_code": code,
                "first_observed": present_dates[0].isoformat(),
                "latest_observed": present_dates[-1].isoformat(),
                "source_present_sessions": len(present_dates),
                "temporary_absence_count": len(temporary_absences),
                "temporary_absence_dates": temporary_absences,
                "returned_to_source_count": len(returned_dates),
                "returned_to_source_dates": returned_dates,
            }
        )
    latest_codes = membership_by_date[ordered[-1].market_date]
    previous_codes = membership_by_date[ordered[-2].market_date] if len(ordered) > 1 else set()
    previously_seen = (
        set().union(*(membership_by_date[session.market_date] for session in ordered[:-1]))
        if len(ordered) > 1
        else set()
    )
    first_observed = sorted(latest_codes - previously_seen)
    returned = sorted((latest_codes - previous_codes) & previously_seen)
    not_source_present = sorted(previous_codes - latest_codes)
    return (
        {
            "membership_labels_are_neutral": True,
            "latest_changes": {
                "FIRST_OBSERVED": first_observed,
                "NOT_SOURCE_PRESENT": not_source_present,
                "RETURNED_TO_SOURCE": returned,
            },
            "records": records,
        },
        counts,
    )


def _history_coverage(
    sessions: Sequence[DayEndSession],
    vault: EvidenceVault | None,
) -> dict[str, Any]:
    usable_dates = sorted(session.market_date for session in sessions)
    inspections = vault.history.inspections if vault is not None else ()
    source_dates = sorted(
        {value for inspection in inspections for value in inspection.detected_market_dates}
        or set(usable_dates)
    )
    usable_set = set(usable_dates)
    longest = 0
    current = 0
    for market_date in source_dates:
        if market_date in usable_set:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    valid_counts = Counter(
        observation.trading_code
        for session in sessions
        for observation in session.observations
        if observation.data_status is DataStatus.USABLE
    )
    invalid_sources = [
        {
            "path": inspection.source_path.name,
            "detected_market_dates": [
                value.isoformat() for value in inspection.detected_market_dates
            ],
            "validation_status": inspection.validation_status,
            "conflicts": list(inspection.conflicts),
        }
        for inspection in inspections
        if inspection.validation_status in {"INVALID", "CONFLICT"}
    ]
    return {
        "local_source_dates_found": [value.isoformat() for value in source_dates],
        "usable_market_dates": [value.isoformat() for value in usable_dates],
        "conflicting_dates": (
            [value.isoformat() for value in vault.history.conflicting_dates]
            if vault is not None
            else []
        ),
        "oldest_usable_date": usable_dates[0].isoformat() if usable_dates else None,
        "newest_usable_date": usable_dates[-1].isoformat() if usable_dates else None,
        "longest_chronological_stretch": longest,
        "longest_stretch_definition": (
            "consecutive discovered source dates with usable date-scoped research sessions; "
            "no exchange-calendar completeness inferred"
        ),
        "total_observations": sum(len(session.observations) for session in sessions),
        "symbols_with_at_least_20_valid_sessions": sum(
            count >= 20 for count in valid_counts.values()
        ),
        "symbols_with_at_least_40_valid_sessions": sum(
            count >= 40 for count in valid_counts.values()
        ),
        "symbols_with_at_least_60_valid_sessions": sum(
            count >= 60 for count in valid_counts.values()
        ),
        "invalid_or_conflicting_sources": invalid_sources,
    }


def _investigation_queue(
    records: Sequence[dict[str, Any]],
    coverage: Mapping[str, Any],
) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []

    def add(
        queue_type: str,
        record: Mapping[str, Any] | None,
        reason: str,
        available: Sequence[str],
        missing: Sequence[str],
    ) -> None:
        instrument = record["instrument"] if record is not None else {}
        verification = record["verification_evidence"] if record is not None else {}
        references = [
            value
            for value in (
                instrument.get("source_reference"),
                verification.get("official_profile_reference"),
            )
            if value
        ]
        queue.append(
            {
                "queue_type": queue_type,
                "trading_code": record["trading_code"] if record is not None else None,
                "company_name": instrument.get("company_name") or None,
                "reason": reason,
                "evidence_available": list(available),
                "evidence_missing": list(missing),
                "local_source_references": sorted(set(references)),
                "trade_queue": False,
            }
        )

    for record in records:
        score = int(record["attention_score"]["total"])
        verified = (
            record["instrument"]["verification_status"] == VerificationStatus.VERIFIED_EQUITY.value
        )
        if verified and record["report_label"] == "HIGH_ATTENTION":
            add(
                "HIGH_ATTENTION_VERIFIED",
                record,
                "verified equity crossed the predeclared raw anomaly threshold",
                ["verified identity", "latest Day End observation", "visible score components"],
                ["human interpretation"],
            )
        if not verified and score >= 8:
            add(
                "HIGH_RAW_ANOMALY_METADATA_BLOCKED",
                record,
                "raw anomaly is high but ordinary-equity identity is not verified",
                ["latest Day End observation", "visible score components"],
                record["verification_evidence"]["missing_fields"] or ["verified identity"],
            )
        elif not verified and score >= 4:
            add(
                "IDENTITY_VERIFICATION_REQUIRED",
                record,
                "raw anomaly is watch-level and metadata blocks verified classification",
                ["latest Day End observation", "saved listing identity when available"],
                record["verification_evidence"]["missing_fields"] or ["verified identity"],
            )
        if score >= 4 and record["event_evidence"]["status"] == "NO_EVENT_EVIDENCE":
            add(
                "EVENT_CONTEXT_REQUIRED",
                record,
                "observable anomaly has no time-valid local event context",
                ["statistical anomaly"],
                ["manually preserved event evidence, if any exists"],
            )
        if score >= 4 and any(
            feature["readiness"] == FeatureReadiness.COMPARABILITY_UNKNOWN.value
            for feature in record["features"].values()
        ):
            add(
                "CORPORATE_ACTION_CHECK_REQUIRED",
                record,
                "raw-price comparison lacks local corporate-action comparability evidence",
                ["raw unadjusted Day End observations"],
                ["official corporate-action evidence or explicit no-action evidence"],
            )
    for source in coverage["invalid_or_conflicting_sources"]:
        add(
            "SOURCE_CONFLICT_REVIEW",
            None,
            "; ".join(source["conflicts"]) or source["validation_status"],
            [str(source["path"])],
            ["one unambiguous official single-market-date Day End source"],
        )
    return sorted(
        queue,
        key=lambda item: (
            str(item["queue_type"]),
            str(item["trading_code"] or ""),
            str(item["reason"]),
        ),
    )


def build_watchtower_report(
    sessions: Sequence[DayEndSession],
    instrument_master: Mapping[str, InstrumentMetadata],
    events: Sequence[EventEvidence],
    *,
    protected_database_sha256: str | None = None,
    instrument_provenance: Mapping[str, Any] | None = None,
    evidence_vault: EvidenceVault | None = None,
    calendar: CorporateActionCalendar | None = None,
) -> dict[str, Any]:
    if not sessions:
        raise WatchtowerError("Watchtower requires at least one Day End session")
    ordered_sessions = sorted(sessions, key=lambda item: item.market_date)
    latest = ordered_sessions[-1]
    as_of = datetime.combine(latest.market_date, time.max, tzinfo=DHaka)
    by_symbol: defaultdict[str, list[MarketObservation]] = defaultdict(list)
    for session in ordered_sessions:
        for observation in session.observations:
            by_symbol[observation.trading_code].append(observation)
    universe_history, universe_counts = _universe_history(ordered_sessions)
    provenance = instrument_provenance or {}
    provenance_records = provenance.get("records", {})
    if not isinstance(provenance_records, dict):
        raise WatchtowerError("Instrument provenance records must be an object")
    records: list[dict[str, Any]] = []
    for current in latest.observations:
        history = [
            item
            for item in by_symbol[current.trading_code]
            if item.market_date < latest.market_date
        ]
        membership = universe_counts[current.trading_code]
        comparability = trailing_comparability(current, history, calendar)
        features = calculate_features(
            current,
            history,
            source_present_sessions=membership["source_present_sessions"],
            total_market_sessions=len(ordered_sessions),
            traded_sessions=membership["traded_sessions"],
            calendar=calendar,
        )
        score, components = attention_score(features)
        metadata = instrument_master.get(
            current.trading_code, _default_instrument(current.trading_code)
        )
        raw_provenance = provenance_records.get(current.trading_code, {})
        evidence = raw_provenance if isinstance(raw_provenance, dict) else {}
        missing_fields = evidence.get("missing_fields", [])
        if not isinstance(missing_fields, list) or not all(
            isinstance(item, str) for item in missing_fields
        ):
            missing_fields = []
        profile_reference = evidence.get("official_profile_reference")
        if not isinstance(profile_reference, str) or not profile_reference:
            profile_reference = None
        resolution_status = evidence.get("resolution_status", "NO_LOCAL_IDENTITY_EVIDENCE")
        if not isinstance(resolution_status, str):
            resolution_status = "NO_LOCAL_IDENTITY_EVIDENCE"
        label, candidate_eligible, reasons = _classify(metadata, current, features, score)
        if label not in REPORT_LABELS:
            raise AssertionError(f"Unsupported Watchtower label: {label}")
        scored_reasons = [
            f"{name}:{points}_point{'s' if points != 1 else ''}"
            for name, points in components.items()
            if points
        ]
        records.append(
            {
                "trading_code": current.trading_code,
                "instrument": _instrument_payload(metadata),
                "market_observation": _observation_payload(current),
                "features": {name: feature.payload() for name, feature in features.items()},
                "attention_score": {
                    "total": score,
                    "components": components,
                    "meaning": "observable_anomaly_attention_only",
                },
                "raw_attention_label": (
                    "HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL"
                ),
                "report_label": label,
                "watchlist_candidate_eligible": candidate_eligible,
                "verification_evidence": {
                    "resolution_status": resolution_status,
                    "official_profile_reference": profile_reference,
                    "missing_fields": missing_fields,
                    "profile_fetched": False,
                },
                "why_flagged": [*reasons, *scored_reasons],
                "event_evidence": _event_context(current.trading_code, events, as_of),
                "universe_membership": {
                    "source_present_sessions": membership["source_present_sessions"],
                    "total_usable_market_sessions": len(ordered_sessions),
                    "traded_sessions": membership["traded_sessions"],
                },
                # `raw_prices_adjusted` is False in every branch and must stay that
                # way: a calendar tells Watchtower whether a comparison is safe, it
                # never licenses Watchtower to adjust an official raw observation.
                "corporate_action_comparability": (
                    {
                        "status": FeatureReadiness.COMPARABILITY_UNKNOWN.value,
                        "raw_prices_adjusted": False,
                        "reason": "no_complete_local_corporate_action_boundary_contract",
                        "calendar_supplied": False,
                    }
                    if comparability is None
                    else {
                        "status": (
                            FeatureReadiness.READY.value
                            if comparability.comparable
                            else FeatureReadiness.COMPARABILITY_UNKNOWN.value
                        ),
                        "raw_prices_adjusted": False,
                        "reason": comparability.reason,
                        "calendar_supplied": True,
                        "calendar_status": str(comparability.status),
                        "suspected_actions": [
                            action.as_dict() for action in comparability.actions
                        ],
                    }
                ),
            }
        )
    records.sort(key=lambda item: str(item["trading_code"]))
    classification_counts = Counter(
        record["instrument"]["verification_status"] for record in records
    )
    data_counts = Counter(record["market_observation"]["data_status"] for record in records)
    returns = [
        value
        for record in records
        if (value := _feature_value_from_payload(record, "daily_return_pct")) is not None
    ]
    volume_anomalies = [
        value
        for record in records
        if (value := _feature_value_from_payload(record, "volume_multiple")) is not None
    ]
    verified_records = [
        record
        for record in records
        if record["instrument"]["verification_status"] == VerificationStatus.VERIFIED_EQUITY.value
    ]
    verified_returns = [
        value
        for record in verified_records
        if (value := _feature_value_from_payload(record, "daily_return_pct")) is not None
    ]
    verified_data_counts = Counter(
        record["market_observation"]["data_status"] for record in verified_records
    )
    provenance_summary = provenance.get("summary", {})
    if not isinstance(provenance_summary, dict):
        provenance_summary = {}
    verification_conflicts = int(provenance_summary.get("record_conflicts", 0)) + int(
        provenance_summary.get("source_summary_conflicts", 0)
    )
    verified_high = sorted(
        (
            record
            for record in records
            if record["watchlist_candidate_eligible"] and record["report_label"] == "HIGH_ATTENTION"
        ),
        key=lambda item: (-int(item["attention_score"]["total"]), str(item["trading_code"])),
    )
    verified_watch = sorted(
        (
            record
            for record in records
            if record["watchlist_candidate_eligible"] and record["report_label"] == "WATCH"
        ),
        key=lambda item: (-int(item["attention_score"]["total"]), str(item["trading_code"])),
    )
    unverified_raw = sorted(
        (
            record
            for record in records
            if record["instrument"]["verification_status"]
            == VerificationStatus.UNVERIFIED_INSTRUMENT.value
            and int(record["attention_score"]["total"]) >= 4
        ),
        key=lambda item: (-int(item["attention_score"]["total"]), str(item["trading_code"])),
    )

    def ranking_payload(record: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "trading_code": record["trading_code"],
            "company_name": record["instrument"]["company_name"],
            "attention_score": record["attention_score"]["total"],
            "report_label": record["report_label"],
            "watchlist_candidate_eligible": record["watchlist_candidate_eligible"],
        }

    profile_requests = [
        {
            "status": "PROFILE_EVIDENCE_REQUIRED",
            "trading_code": record["trading_code"],
            "company_name": record["instrument"]["company_name"],
            "attention_score": record["attention_score"]["total"],
            "anomaly_facts": {
                "daily_return_pct": record["features"]["daily_return_pct"]["value"],
                "opening_gap_pct": record["features"]["opening_gap_pct"]["value"],
                "intraday_range_pct": record["features"]["intraday_range_pct"]["value"],
                "volume": record["market_observation"]["volume"],
                "trade_count": record["market_observation"]["trade_count"],
                "traded_value_mn": record["market_observation"]["traded_value_mn"],
                "data_status": record["market_observation"]["data_status"],
            },
            "official_profile_reference": record["verification_evidence"][
                "official_profile_reference"
            ],
            "profile_reference_source": (
                "saved_company_listing_link"
                if record["verification_evidence"]["official_profile_reference"]
                else None
            ),
            "missing_fields": record["verification_evidence"]["missing_fields"]
            or [
                "company_name",
                "sector",
                "instrument_type",
                "market_category",
                "listing_status",
                "observed_at",
            ],
            "network_fetch_performed": False,
        }
        for record in unverified_raw[:20]
        if int(record["attention_score"]["total"]) >= 4
    ]
    feature_status_counts: dict[str, dict[str, int]] = {}
    feature_readiness_counts: dict[str, dict[str, int]] = {}
    for feature_name in records[0]["features"] if records else ():
        counts = Counter(record["features"][feature_name]["status"] for record in records)
        feature_status_counts[feature_name] = {
            status.value: counts[status.value] for status in FeatureStatus
        }
        readiness = Counter(record["features"][feature_name]["readiness"] for record in records)
        feature_readiness_counts[feature_name] = {
            value.value: readiness[value.value] for value in FeatureReadiness
        }
    coverage = _history_coverage(ordered_sessions, evidence_vault)
    queue = _investigation_queue(records, coverage)
    absolute_returns = [abs(value) for value in returns]
    raw_counts = Counter(record["raw_attention_label"] for record in records)
    report_label_counts = Counter(record["report_label"] for record in records)
    market_overview = {
        "instruments_observed": len(records),
        "securities_observed": len(records),
        "verified_equities_observed": classification_counts[
            VerificationStatus.VERIFIED_EQUITY.value
        ],
        "unverified_instruments_observed": classification_counts[
            VerificationStatus.UNVERIFIED_INSTRUMENT.value
        ],
        "non_equities_observed": classification_counts[VerificationStatus.NON_EQUITY.value],
        "verification_conflicts": verification_conflicts,
        "usable": data_counts[DataStatus.USABLE.value],
        "traded_usable": data_counts[DataStatus.USABLE.value],
        "zero_or_no_trade": data_counts[DataStatus.ZERO_ACTIVITY.value],
        "zero_activity": data_counts[DataStatus.ZERO_ACTIVITY.value],
        "traded_verified_equities": verified_data_counts[DataStatus.USABLE.value],
        "zero_activity_verified_equities": verified_data_counts[DataStatus.ZERO_ACTIVITY.value],
        "advancing": sum(value > 0 for value in returns),
        "declining": sum(value < 0 for value in returns),
        "unchanged": sum(value == 0 for value in returns),
        "median_daily_return_pct": _decimal_text(decimal_median(returns)) if returns else None,
        "median_return_pct": _decimal_text(decimal_median(returns)) if returns else None,
        "median_absolute_return_pct": (
            _decimal_text(decimal_median(absolute_returns)) if absolute_returns else None
        ),
        "median_volume_anomaly": (
            _decimal_text(decimal_median(volume_anomalies)) if volume_anomalies else None
        ),
        "high_attention_count": raw_counts["HIGH_ATTENTION"],
        "watch_count": raw_counts["WATCH"],
        "data_issue_count": report_label_counts["DATA_ISSUE"],
        "data_issue_rows": data_counts[DataStatus.DATA_ISSUE.value],
        "verified_equity_advancing": sum(value > 0 for value in verified_returns),
        "verified_equity_declining": sum(value < 0 for value in verified_returns),
        "verified_equity_unchanged": sum(value == 0 for value in verified_returns),
        "sector_breadth": _sector_breadth(records),
    }
    report = {
        "schema": WATCHTOWER_SCHEMA,
        "title": f"DSE WATCHTOWER — {latest.market_date.isoformat()}",
        "market_date": latest.market_date.isoformat(),
        "as_of": as_of.isoformat(),
        "purpose": "Which DSE securities deserve human investigation today, and why?",
        "recommendations_generated": False,
        "source": {
            "latest_day_end_file": latest.source_path.name,
            "latest_day_end_sha256": latest.source_sha256,
            "sessions_loaded": len(ordered_sessions),
            "first_session": ordered_sessions[0].market_date.isoformat(),
            "latest_session": latest.market_date.isoformat(),
            "all_day_end_sources": [
                {
                    "market_date": session.market_date.isoformat(),
                    "path": session.source_path.name,
                    "sha256": session.source_sha256,
                }
                for session in ordered_sessions
            ],
        },
        "market_overview": market_overview,
        "broad_market_summary": market_overview,
        "evidence_vault": evidence_vault.payload if evidence_vault is not None else None,
        "history_coverage": coverage,
        "universe_history": universe_history,
        "feature_policy": {
            "trailing_window": TRAILING_WINDOW,
            "minimum_valid_prior_sessions": MINIMUM_HISTORY,
            "baseline": "median_and_mad",
            "profit_optimized_thresholds": False,
            "status_counts": feature_status_counts,
            "readiness_counts": feature_readiness_counts,
            "realized_volatility_contract": "population standard deviation of up to 60 prior usable raw daily returns; minimum 40",
            "mad_zero_contract": "zero when current equals median; otherwise FEATURE_UNAVAILABLE",
            "current_session_in_baseline": False,
            "raw_prices_adjusted": False,
        },
        "attention_score_policy": {
            "deterministic": True,
            "event_evidence_changes_score": False,
            "tier_e_changes_score_or_label": False,
            "watch_threshold": 4,
            "high_attention_threshold": 8,
            "unverified_instruments_can_be_watchlist_candidates": False,
        },
        "rankings": {
            "verified_high_attention": [ranking_payload(record) for record in verified_high],
            "verified_watch": [ranking_payload(record) for record in verified_watch],
            "verified_watchlist": [
                ranking_payload(record) for record in [*verified_high, *verified_watch]
            ],
            "unverified_raw_anomalies": [ranking_payload(record) for record in unverified_raw[:20]],
        },
        "profile_evidence_required": profile_requests,
        "investigation_queue": queue,
        "event_context": [
            {
                "trading_code": record["trading_code"],
                **record["event_evidence"],
            }
            for record in records
            if record["event_evidence"]["status"] != "NO_EVENT_EVIDENCE"
        ],
        "corporate_action_limitations": {
            "default_status": FeatureReadiness.COMPARABILITY_UNKNOWN.value,
            "raw_unadjusted_prices": True,
            "adjustment_factors_created": False,
            "gap_used_to_infer_action": False,
            "statement": (
                "Cross-session raw-price comparisons remain limited until time-valid"
                " official local corporate-action evidence establishes comparability."
            ),
            # A supplied calendar resolves comparability only inside the sessions it
            # actually covers. Its coverage window is reported so a reader can see
            # which observations it could not reach, rather than assuming it reached
            # all of them.
            "calendar_supplied": calendar is not None,
            "calendar_coverage": (
                None if calendar is None else calendar.coverage_summary()
            ),
            "calendar_candidates_are_suspected_only": calendar is not None,
        },
        "instrument_master_provenance": {
            "schema": provenance.get("schema"),
            "summary": provenance_summary,
            "sources": provenance.get("sources", []),
            "policy": provenance.get("policy", {}),
        },
        "manual_evidence_needed": {
            "instrument_master": [
                "Manually save https://www.dsebd.org/company_listing.php",
                "Manually save https://www.dsebd.org/by_industrylisting.php",
                "Manually save official DSE company profile pages needed to verify instrument type, category and listing status",
            ],
            "events": [
                "Manually save relevant DSE company/news disclosures",
                "Manually save relevant BSEC orders or issuer-filed releases",
                "Record publication_time, observed_at, source tier and source reference without inferring causality",
            ],
        },
        "safety": {
            "TRADING_MODE": "paper",
            "LIVE_TRADING_ENABLED": False,
            "BROKER_ADAPTER": "disabled",
            "database_used": False,
            "orders_created": 0,
            "fills_created": 0,
            "transactions_created": 0,
            "network_used": False,
            "broker_dependency_used": False,
            "recommendations_generated": False,
            "buy_sell_output_generated": False,
        },
        "isolation_proof": {
            "protected_database_sha256_before": protected_database_sha256,
            "protected_database_sha256_after_scan": protected_database_sha256,
            "forward_evidence_modified": False,
        },
        "records": records,
    }
    return report


def _feature_value_from_payload(record: Mapping[str, Any], name: str) -> Decimal | None:
    feature = record["features"][name]
    if feature["status"] != FeatureStatus.AVAILABLE.value or feature["value"] is None:
        return None
    try:
        return Decimal(str(feature["value"]))
    except InvalidOperation:
        return None


def _ranked(records: Sequence[dict[str, Any]], labels: set[str]) -> list[dict[str, Any]]:
    return sorted(
        (record for record in records if record["report_label"] in labels),
        key=lambda item: (-int(item["attention_score"]["total"]), str(item["trading_code"])),
    )


def render_watchtower_csv(report: Mapping[str, Any]) -> bytes:
    columns = (
        "market_date",
        "trading_code",
        "company_name",
        "sector",
        "verification_status",
        "instrument_type",
        "market_category",
        "listing_status",
        "source_present",
        "usable",
        "data_status",
        "quality_reason",
        "open",
        "high",
        "low",
        "close",
        "ltp",
        "ycp",
        "volume",
        "trade_count",
        "traded_value_mn",
        *FEATURE_NAMES,
        *(f"{name}_readiness" for name in FEATURE_NAMES),
        "attention_score",
        "attention_components",
        "raw_attention_label",
        "report_label",
        "watchlist_candidate_eligible",
        "source_present_sessions",
        "total_usable_market_sessions",
        "traded_sessions",
        "corporate_action_comparability",
        "event_evidence_status",
        "causality_inferred",
        "contradictory_evidence_present",
        "why_flagged",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for record in report["records"]:
        features = record["features"]
        instrument = record["instrument"]
        market = record["market_observation"]
        writer.writerow(
            {
                "market_date": market["market_date"],
                "trading_code": record["trading_code"],
                "company_name": instrument["company_name"],
                "sector": instrument["sector"],
                "verification_status": instrument["verification_status"],
                "instrument_type": instrument["instrument_type"],
                "market_category": instrument["market_category"],
                "listing_status": instrument["listing_status"],
                "source_present": str(market["source_present"]).lower(),
                "usable": str(market["usable"]).lower(),
                "data_status": market["data_status"],
                "quality_reason": market["quality_reason"],
                "open": market["open"],
                "high": market["high"],
                "low": market["low"],
                "close": market["close"],
                "ltp": market["ltp"],
                "ycp": market["ycp"],
                "volume": market["volume"],
                "trade_count": market["trade_count"],
                "traded_value_mn": market["traded_value_mn"],
                **{name: features[name]["value"] for name in FEATURE_NAMES},
                **{f"{name}_readiness": features[name]["readiness"] for name in FEATURE_NAMES},
                "attention_score": record["attention_score"]["total"],
                "attention_components": json.dumps(
                    record["attention_score"]["components"], sort_keys=True, separators=(",", ":")
                ),
                "raw_attention_label": record["raw_attention_label"],
                "report_label": record["report_label"],
                "watchlist_candidate_eligible": str(record["watchlist_candidate_eligible"]).lower(),
                "source_present_sessions": record["universe_membership"]["source_present_sessions"],
                "total_usable_market_sessions": record["universe_membership"][
                    "total_usable_market_sessions"
                ],
                "traded_sessions": record["universe_membership"]["traded_sessions"],
                "corporate_action_comparability": record["corporate_action_comparability"][
                    "status"
                ],
                "event_evidence_status": record["event_evidence"]["status"],
                "causality_inferred": "false",
                "contradictory_evidence_present": str(
                    record["event_evidence"]["contradictory_evidence_present"]
                ).lower(),
                "why_flagged": "; ".join(record["why_flagged"]),
            }
        )
    return stream.getvalue().encode("utf-8")


def render_watchtower_markdown(report: Mapping[str, Any]) -> bytes:
    summary = report["market_overview"]
    records = report["records"]
    lines = [
        f"# {report['title']}",
        "",
        "Local, research-only human-investigation scanner. Raw prices are unadjusted.",
        "",
        "## MARKET OVERVIEW",
        "",
        f"- Instruments observed: {summary['instruments_observed']}",
        f"- Usable / zero-no-trade: {summary['usable']} / {summary['zero_or_no_trade']}",
        f"- Verified equities: {summary['verified_equities_observed']}",
        f"- Unverified instruments: {summary['unverified_instruments_observed']}",
        f"- Non-equities: {summary['non_equities_observed']}",
        f"- Advancing / declining / unchanged: {summary['advancing']} / {summary['declining']} / {summary['unchanged']}",
        f"- Median daily / absolute return: {summary['median_daily_return_pct'] or 'unavailable'}% / {summary['median_absolute_return_pct'] or 'unavailable'}%",
        f"- Raw HIGH_ATTENTION / WATCH / data issues: {summary['high_attention_count']} / {summary['watch_count']} / {summary['data_issue_count']}",
        "",
    ]

    lines.extend(["## VERIFIED HIGH ATTENTION", ""])
    verified_high = report["rankings"]["verified_high_attention"]
    if verified_high:
        for index, item in enumerate(verified_high, 1):
            lines.append(
                f"{index}. **{item['trading_code']}** — attention score {item['attention_score']}"
            )
    else:
        lines.append("None.")
    lines.extend(["", "## VERIFIED WATCH", ""])
    verified_watch = report["rankings"]["verified_watch"]
    if verified_watch:
        for index, item in enumerate(verified_watch, 1):
            lines.append(
                f"{index}. **{item['trading_code']}** — attention score {item['attention_score']}"
            )
    else:
        lines.append("None.")
    lines.extend(["", "## UNVERIFIED RAW ANOMALIES", ""])
    raw_anomalies = report["rankings"]["unverified_raw_anomalies"]
    if raw_anomalies:
        for index, item in enumerate(raw_anomalies, 1):
            lines.append(
                f"{index}. **{item['trading_code']}** — raw attention score "
                f"{item['attention_score']}; not watchlist eligible"
            )
    else:
        lines.append("None.")
    lines.extend(["", "## EVENT CONTEXT", ""])
    if report["event_context"]:
        for item in report["event_context"]:
            lines.append(
                f"- **{item['trading_code']}** — {item['status']}; causality inferred: false"
            )
    else:
        lines.append("No time-valid local event records for the latest observed instruments.")
    lines.extend(["", "## DATA ISSUES", ""])
    issues = _ranked(records, {"DATA_ISSUE"})
    lines.append(f"{len(issues)} observations are blocked from watchlist candidacy.")
    invalid_sources = report["history_coverage"]["invalid_or_conflicting_sources"]
    lines.append(f"{len(invalid_sources)} local Day End sources are invalid or conflicting.")
    lines.extend(["", "## INVESTIGATION QUEUE", ""])
    if report["investigation_queue"]:
        for index, item in enumerate(report["investigation_queue"], 1):
            code = item["trading_code"] or "SOURCE"
            lines.append(f"{index}. **{code}** — {item['queue_type']}: {item['reason']}")
    else:
        lines.append("Empty — no current item crossed an investigation rule.")
    lines.extend(["", "## FEATURE COVERAGE", ""])
    for name, counts in report["feature_policy"]["readiness_counts"].items():
        lines.append(
            f"- {name}: READY {counts['READY']}; INSUFFICIENT_HISTORY "
            f"{counts['INSUFFICIENT_HISTORY']}; DATA_QUALITY_BLOCKED "
            f"{counts['DATA_QUALITY_BLOCKED']}; COMPARABILITY_UNKNOWN "
            f"{counts['COMPARABILITY_UNKNOWN']}"
        )
    coverage = report["history_coverage"]
    lines.extend(
        [
            "",
            "## HISTORY DEPTH",
            "",
            f"- Local source dates found: {', '.join(coverage['local_source_dates_found'])}",
            f"- Usable market dates: {', '.join(coverage['usable_market_dates'])}",
            f"- Conflicting dates: {', '.join(coverage['conflicting_dates']) or 'none'}",
            f"- Oldest / newest usable: {coverage['oldest_usable_date']} / {coverage['newest_usable_date']}",
            f"- Longest observed-source stretch: {coverage['longest_chronological_stretch']}",
            f"- Total observations: {coverage['total_observations']}",
            f"- Symbols with >=20 / >=40 / >=60 valid sessions: {coverage['symbols_with_at_least_20_valid_sessions']} / {coverage['symbols_with_at_least_40_valid_sessions']} / {coverage['symbols_with_at_least_60_valid_sessions']}",
            "",
            "## CORPORATE-ACTION LIMITATIONS",
            "",
            report["corporate_action_limitations"]["statement"],
            "",
            "**NO BUY/SELL RECOMMENDATIONS.**",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _canonical_json_bytes(report: Mapping[str, Any]) -> bytes:
    return (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _write_same_or_new(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise WatchtowerError(f"Refusing to overwrite a different Watchtower artifact: {path}")
        return
    path.write_bytes(payload)


def run_watchtower(
    *,
    day_end_directory: Path,
    instrument_master_path: Path | None,
    event_evidence_path: Path | None,
    output_root: Path,
    protected_database_path: Path | None = None,
    instrument_provenance_path: Path | None = None,
    market_evidence_directory: Path | None = None,
    repository_root: Path | None = None,
    corporate_action_calendar_path: Path | None = None,
) -> dict[str, Any]:
    # Opt-in. With no calendar path, every comparability answer is exactly what
    # v0.3.x produced, so supplying one is the only way behaviour changes.
    calendar = (
        None if corporate_action_calendar_path is None else load_calendar(corporate_action_calendar_path)
    )
    database_hash_before = (
        _sha256_file(protected_database_path)
        if protected_database_path is not None and protected_database_path.is_file()
        else None
    )
    root = repository_root or day_end_directory.resolve().parent
    vault = build_local_evidence_vault(
        day_end_directory=day_end_directory,
        market_evidence_directory=market_evidence_directory,
        event_evidence_path=event_evidence_path,
        repository_root=root,
    )
    sessions = vault.history.sessions
    if not sessions:
        raise WatchtowerError("No unambiguous local DSE Day End sessions are usable")
    source_hashes_before = vault.source_hashes
    master = load_instrument_master(instrument_master_path)
    try:
        instrument_provenance = load_instrument_provenance(instrument_provenance_path)
    except RuntimeError as exc:
        raise WatchtowerError(str(exc)) from exc
    if instrument_provenance and instrument_master_path is not None:
        master_provenance = instrument_provenance.get("master", {})
        expected_master_hash = (
            master_provenance.get("sha256") if isinstance(master_provenance, dict) else None
        )
        if not isinstance(expected_master_hash, str) or not instrument_master_path.is_file():
            raise WatchtowerError("Instrument provenance lacks a usable master hash")
        if _sha256_file(instrument_master_path) != expected_master_hash:
            raise WatchtowerError("Instrument master does not match its provenance hash")
    events = load_event_evidence(event_evidence_path)
    report = build_watchtower_report(
        sessions,
        master,
        events,
        protected_database_sha256=database_hash_before,
        instrument_provenance=instrument_provenance,
        evidence_vault=vault,
        calendar=calendar,
    )
    database_hash_after_scan = (
        _sha256_file(protected_database_path)
        if protected_database_path is not None and protected_database_path.is_file()
        else None
    )
    if database_hash_after_scan != database_hash_before:
        raise WatchtowerError("Protected operational database changed during Watchtower scan")
    for path, expected_hash in source_hashes_before.items():
        if _sha256_file(path) != expected_hash:
            raise WatchtowerError(f"Operator-owned local evidence changed during scan: {path}")
    report["isolation_proof"]["protected_database_sha256_after_scan"] = database_hash_after_scan
    market_date = str(report["market_date"])
    output_directory = output_root / market_date
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_directory / f"watchtower_{market_date}.json",
        "csv": output_directory / f"watchtower_{market_date}.csv",
        "markdown": output_directory / f"watchtower_{market_date}.md",
    }
    _write_same_or_new(paths["json"], _canonical_json_bytes(report))
    _write_same_or_new(paths["csv"], render_watchtower_csv(report))
    _write_same_or_new(paths["markdown"], render_watchtower_markdown(report))
    final_database_hash = (
        _sha256_file(protected_database_path)
        if protected_database_path is not None and protected_database_path.is_file()
        else None
    )
    if final_database_hash != database_hash_before:
        raise WatchtowerError("Protected operational database changed while writing reports")
    return {
        "market_date": market_date,
        "summary": report["broad_market_summary"],
        "artifacts": {name: str(path.resolve()) for name, path in paths.items()},
        "protected_database_sha256_before": database_hash_before,
        "protected_database_sha256_after": final_database_hash,
    }
