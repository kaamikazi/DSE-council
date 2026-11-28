from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from app.services.corporate_action_recovery import (
    CalendarAction,
    CorporateActionCalendar,
    StepClassification,
)
from app.services.watchtower import (
    DataStatus,
    DayEndSession,
    EventEvidence,
    Feature,
    FeatureReadiness,
    FeatureStatus,
    InstrumentMetadata,
    MarketObservation,
    VerificationStatus,
    attention_score,
    build_local_evidence_vault,
    build_watchtower_report,
    calculate_features,
    inspect_day_end_file,
    load_day_end_sessions,
    load_local_day_end_history,
    median_and_mad,
    parse_day_end_file,
    render_watchtower_csv,
    render_watchtower_markdown,
    robust_zscore,
    run_watchtower,
    safe_multiple,
)

HEADER = "DATE,TRADING CODE,LTP*,HIGH,LOW,OPENP*,CLOSEP*,YCP,TRADE,VALUE (mn),VOLUME\n"


def _row(
    day: date,
    code: str,
    *,
    close: str = "100",
    ycp: str = "100",
    open_price: str = "100",
    high: str = "101",
    low: str = "99",
    ltp: str = "100",
    trades: int = 10,
    value: str = "1",
    volume: int = 1000,
) -> str:
    return (
        f"{day.isoformat()},{code},{ltp},{high},{low},{open_price},{close},{ycp},"
        f"{trades},{value},{volume}\n"
    )


def _write_csv(directory: Path, day: date, rows: list[str]) -> Path:
    path = directory / f"{day.isoformat()}.csv"
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path


def _verified(code: str = "ABC") -> InstrumentMetadata:
    return InstrumentMetadata(
        trading_code=code,
        company_name=f"{code} Limited",
        sector="Engineering",
        instrument_type="EQUITY",
        market_category="A",
        listing_status="ACTIVE",
        observed_at="2026-08-13T15:00:00+06:00",
        source_reference="local-official-profile.html",
        verification_status=VerificationStatus.VERIFIED_EQUITY,
    )


def _history(directory: Path, count: int, *, current_anomaly: bool = False) -> None:
    first = date(2026, 1, 1)
    for offset in range(count):
        day = first + timedelta(days=offset)
        latest = offset == count - 1 and current_anomaly
        rows = [
            _row(
                day,
                "ABC",
                close="110" if latest else "100",
                ycp="100",
                open_price="105" if latest else "100",
                high="110" if latest else "101",
                low="104" if latest else "99",
                ltp="110" if latest else "100",
                trades=100 if latest else 10,
                value="10" if latest else "1",
                volume=10000 if latest else 1000,
            ),
            _row(
                day,
                "XYZ",
                close="110" if latest else "100",
                ycp="100",
                open_price="105" if latest else "100",
                high="110" if latest else "101",
                low="104" if latest else "99",
                ltp="110" if latest else "100",
                trades=100 if latest else 10,
                value="10" if latest else "1",
                volume=10000 if latest else 1000,
            ),
        ]
        _write_csv(directory, day, rows)


def test_dse_html_parsing_reuses_forward_table_extractor_and_preserves_zero_activity(
    tmp_path: Path,
) -> None:
    day = date(2026, 8, 13)
    populated = (
        HEADER
        + _row(day, "ABC")
        + _row(
            day,
            "ZERO",
            close="0",
            ycp="50",
            open_price="0",
            high="0",
            low="0",
            ltp="0",
            trades=0,
            value="0",
            volume=0,
        )
    )
    header_cells = "".join(f"<th>{cell}</th>" for cell in HEADER.strip().split(","))
    data_rows = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row.split(",")) + "</tr>"
        for row in populated.strip().splitlines()[1:]
    )
    source = tmp_path / "day-end.html"
    source.write_text(
        f"<html><table><tr>{header_cells}</tr>{data_rows}</table></html>",
        encoding="utf-8",
    )

    session = parse_day_end_file(source)

    assert session.market_date == day
    assert len(session.observations) == 2
    by_code = {item.trading_code: item for item in session.observations}
    assert by_code["ABC"].data_status is DataStatus.USABLE
    assert by_code["ZERO"].data_status is DataStatus.ZERO_ACTIVITY
    assert by_code["ZERO"].close == 0
    assert by_code["ZERO"].unavailable_reason == "source_reports_zero_activity"


def test_verified_and_unverified_handling_blocks_unverified_watchlist_candidate(
    tmp_path: Path,
) -> None:
    _history(tmp_path, 41, current_anomaly=True)
    report = build_watchtower_report(load_day_end_sessions(tmp_path), {"ABC": _verified()}, ())
    records = {item["trading_code"]: item for item in report["records"]}

    assert records["ABC"]["report_label"] == "HIGH_ATTENTION"
    assert records["ABC"]["watchlist_candidate_eligible"] is True
    assert records["ABC"]["attention_score"]["total"] >= 8
    assert records["XYZ"]["instrument"]["verification_status"] == "UNVERIFIED_INSTRUMENT"
    assert records["XYZ"]["report_label"] == "DATA_ISSUE"
    assert records["XYZ"]["watchlist_candidate_eligible"] is False
    assert records["XYZ"]["attention_score"]["total"] >= 8


def test_insufficient_history_is_explicit_for_verified_equity(tmp_path: Path) -> None:
    _history(tmp_path, 3)
    report = build_watchtower_report(load_day_end_sessions(tmp_path), {"ABC": _verified()}, ())
    record = next(item for item in report["records"] if item["trading_code"] == "ABC")

    assert record["report_label"] == "INSUFFICIENT_HISTORY"
    assert record["watchlist_candidate_eligible"] is False
    assert record["features"]["daily_return_pct"]["status"] == "AVAILABLE"
    assert record["features"]["volume_multiple"]["status"] == "INSUFFICIENT_HISTORY"


def test_median_mad_and_zero_median_are_safe() -> None:
    median, mad = median_and_mad(
        [Decimal("1"), Decimal("2"), Decimal("2"), Decimal("3"), Decimal("100")]
    )
    assert median == Decimal("2")
    assert mad == Decimal("1")

    zero_baseline = safe_multiple(Decimal("5"), [Decimal(0)] * 40)
    assert zero_baseline.status is FeatureStatus.UNAVAILABLE
    assert zero_baseline.reason == "trailing_median_is_zero"


def test_attention_score_is_deterministic_and_explainable() -> None:
    unavailable = Feature(FeatureStatus.UNAVAILABLE, reason="test")
    features = {
        "daily_return_pct": Feature(FeatureStatus.AVAILABLE, Decimal("10"), "percent"),
        "opening_gap_pct": Feature(FeatureStatus.AVAILABLE, Decimal("5"), "percent"),
        "intraday_range_pct": Feature(FeatureStatus.AVAILABLE, Decimal("8"), "percent"),
        "volume_multiple": Feature(FeatureStatus.AVAILABLE, Decimal("10"), "multiple"),
        "trade_count_multiple": unavailable,
        "traded_value_multiple": unavailable,
        "robust_return_z": Feature(FeatureStatus.AVAILABLE, Decimal("5"), "robust_z"),
        "robust_volume_z": unavailable,
        "volatility_expansion": unavailable,
        "high_20_observation": Feature(FeatureStatus.AVAILABLE, "YES", "observation"),
        "low_20_observation": Feature(FeatureStatus.AVAILABLE, "NO", "observation"),
    }

    first = attention_score(features)
    second = attention_score(features)

    assert first == second
    assert first[0] == 14
    assert sum(first[1].values()) == first[0]


def test_event_evidence_never_proves_causality_or_changes_score_and_tier_e_cannot_escalate(
    tmp_path: Path,
) -> None:
    _history(tmp_path, 41)
    sessions = load_day_end_sessions(tmp_path)
    base = build_watchtower_report(sessions, {"ABC": _verified()}, ())
    event = EventEvidence(
        trading_code="ABC",
        event_type="rumour",
        event_time=datetime(2026, 2, 10, tzinfo=ZoneInfo("Asia/Dhaka")),
        publication_time=datetime(2026, 2, 10, tzinfo=ZoneInfo("Asia/Dhaka")),
        observed_at=datetime(2026, 2, 10, tzinfo=ZoneInfo("Asia/Dhaka")),
        source_tier="E",
        source_reference="manual-rumour-note",
        short_factual_summary="Unverified claim requiring investigation.",
        contradiction_flag=False,
    )
    with_event = build_watchtower_report(sessions, {"ABC": _verified()}, (event,))
    base_record = next(item for item in base["records"] if item["trading_code"] == "ABC")
    event_record = next(item for item in with_event["records"] if item["trading_code"] == "ABC")

    assert event_record["attention_score"] == base_record["attention_score"]
    assert event_record["report_label"] == base_record["report_label"] == "NORMAL"
    assert event_record["event_evidence"]["status"] == "RUMOUR_ONLY"
    assert event_record["event_evidence"]["causality_inferred"] is False


def test_run_is_deterministic_and_does_not_mutate_sources_or_database(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    day = date(2026, 8, 13)
    source = _write_csv(inputs, day, [_row(day, "ABC")])
    master = tmp_path / "master.csv"
    master.write_text(
        "trading_code,company_name,sector,instrument_type,market_category,listing_status,observed_at,source_reference,verification_status\n",
        encoding="utf-8",
    )
    events = tmp_path / "events.json"
    events.write_text("[]\n", encoding="utf-8")
    database = tmp_path / "operational.db"
    database.write_bytes(b"protected-operational-database")
    source_before = hashlib.sha256(source.read_bytes()).hexdigest()
    database_before = hashlib.sha256(database.read_bytes()).hexdigest()
    output = tmp_path / "reports"

    first = run_watchtower(
        day_end_directory=inputs,
        instrument_master_path=master,
        event_evidence_path=events,
        output_root=output,
        protected_database_path=database,
    )
    first_bytes = {name: Path(path).read_bytes() for name, path in first["artifacts"].items()}
    second = run_watchtower(
        day_end_directory=inputs,
        instrument_master_path=master,
        event_evidence_path=events,
        output_root=output,
        protected_database_path=database,
    )

    assert first == second
    assert first_bytes == {
        name: Path(path).read_bytes() for name, path in second["artifacts"].items()
    }
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_before
    assert hashlib.sha256(database.read_bytes()).hexdigest() == database_before
    payload = json.loads(Path(first["artifacts"]["json"]).read_text(encoding="utf-8"))
    labels = {record["report_label"] for record in payload["records"]}
    assert labels <= {"NORMAL", "WATCH", "HIGH_ATTENTION", "DATA_ISSUE", "INSUFFICIENT_HISTORY"}
    assert payload["safety"]["orders_created"] == 0
    assert payload["safety"]["fills_created"] == 0
    assert payload["safety"]["transactions_created"] == 0
    assert payload["safety"]["network_used"] is False


def test_multi_date_run_is_deterministic_research_only_and_operationally_isolated(
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    first_day = date(2026, 8, 18)
    second_day = date(2026, 8, 19)
    rows = HEADER + _row(first_day, "ABC") + _row(second_day, "XYZ")
    header_cells = "".join(f"<th>{cell}</th>" for cell in HEADER.strip().split(","))
    data_rows = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row.split(",")) + "</tr>"
        for row in rows.strip().splitlines()[1:]
    )
    source = inputs / "multi.html"
    source.write_text(
        f"<html><table><tr>{header_cells}</tr>{data_rows}</table></html>", encoding="utf-8"
    )
    master = tmp_path / "master.csv"
    master.write_text(
        "trading_code,company_name,sector,instrument_type,market_category,listing_status,observed_at,source_reference,verification_status\n",
        encoding="utf-8",
    )
    events = tmp_path / "events.json"
    events.write_text("[]\n", encoding="utf-8")
    database = tmp_path / "operational.db"
    database.write_bytes(b"protected-operational-database")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    database_hash = hashlib.sha256(database.read_bytes()).hexdigest()
    output = tmp_path / "reports"

    first = run_watchtower(
        day_end_directory=inputs,
        instrument_master_path=master,
        event_evidence_path=events,
        output_root=output,
        protected_database_path=database,
    )
    first_artifacts = {name: Path(path).read_bytes() for name, path in first["artifacts"].items()}
    second = run_watchtower(
        day_end_directory=inputs,
        instrument_master_path=master,
        event_evidence_path=events,
        output_root=output,
        protected_database_path=database,
    )
    payload = json.loads(Path(first["artifacts"]["json"]).read_text(encoding="utf-8"))

    assert first == second
    assert first_artifacts == {
        name: Path(path).read_bytes() for name, path in second["artifacts"].items()
    }
    assert first["market_date"] == second_day.isoformat()
    assert payload["schema"] == "dse_watchtower@0.4.0"
    assert payload["history_coverage"]["usable_market_dates"] == [
        first_day.isoformat(),
        second_day.isoformat(),
    ]
    assert payload["evidence_vault"]["policy"]["historical_research_is_forward_evidence"] is False
    assert payload["safety"]["network_used"] is False
    assert payload["safety"]["orders_created"] == 0
    assert payload["safety"]["fills_created"] == 0
    assert payload["safety"]["transactions_created"] == 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    assert hashlib.sha256(database.read_bytes()).hexdigest() == database_hash


def _observation(
    day: date,
    code: str = "ABC",
    *,
    return_pct: str = "0",
    volume: int = 100,
    trades: int = 10,
    value: str = "1",
    status: DataStatus = DataStatus.USABLE,
) -> MarketObservation:
    close = Decimal("100") + Decimal(return_pct)
    return MarketObservation(
        market_date=day,
        trading_code=code,
        open=close,
        high=max(close, Decimal("100")) + Decimal("1"),
        low=min(close, Decimal("100")) - Decimal("1"),
        close=close,
        ltp=close,
        ycp=Decimal("100"),
        volume=volume,
        trade_count=trades,
        traded_value_mn=Decimal(value),
        data_status=status,
        unavailable_reason=(
            "source_reports_zero_activity" if status is DataStatus.ZERO_ACTIVITY else None
        ),
    )


def test_evidence_vault_derives_complete_multi_date_research_slices(
    tmp_path: Path,
) -> None:
    day_end = tmp_path / "End of day"
    day_end.mkdir()
    first = date(2026, 8, 11)
    valid = _write_csv(day_end, first, [_row(first, "ABC")])
    mixed = day_end / "opaque.html"
    second = date(2026, 8, 18)
    third = date(2026, 8, 19)
    rows = (
        HEADER
        + _row(second, "ABC")
        + _row(
            second,
            "ZERO",
            close="0",
            ycp="50",
            open_price="0",
            high="0",
            low="0",
            ltp="0",
            trades=0,
            value="0",
            volume=0,
        )
        + _row(third, "XYZ")
    )
    header_cells = "".join(f"<th>{cell}</th>" for cell in HEADER.strip().split(","))
    data_rows = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row.split(",")) + "</tr>"
        for row in rows.strip().splitlines()[1:]
    )
    mixed.write_text(
        f"<html><table><tr>{header_cells}</tr>{data_rows}</table></html>",
        encoding="utf-8",
    )
    market = tmp_path / "Market evidence"
    market.mkdir()
    support = market / "operator-note.txt"
    support.write_text("immutable local note", encoding="utf-8")
    events = tmp_path / "events.json"
    events.write_text("[]\n", encoding="utf-8")

    vault = build_local_evidence_vault(
        day_end_directory=day_end,
        market_evidence_directory=market,
        event_evidence_path=events,
        repository_root=tmp_path,
    )
    mixed_inspection = inspect_day_end_file(mixed)

    assert [session.market_date for session in vault.history.sessions] == [first, second, third]
    assert mixed_inspection.parser_result == "PARSED_MULTI_DATE_SOURCE_CONTAINER"
    assert mixed_inspection.validation_status == "VALID"
    assert mixed_inspection.detected_market_dates == (second, third)
    assert [len(session.observations) for session in mixed_inspection.sessions] == [2, 1]
    assert [{item.trading_code for item in session.observations} for session in mixed_inspection.sessions] == [
        {"ABC", "ZERO"},
        {"XYZ"},
    ]
    zero = next(
        item for item in mixed_inspection.sessions[0].observations if item.trading_code == "ZERO"
    )
    assert zero.data_status is DataStatus.ZERO_ACTIVITY
    assert zero.close == 0
    assert inspect_day_end_file(mixed).normalized_date_slice_sha256es == (
        mixed_inspection.normalized_date_slice_sha256es
    )
    by_path = {item["path"]: item for item in vault.payload["files"]}
    assert (
        by_path["End of day/2026-08-11.csv"]["sha256"]
        == hashlib.sha256(valid.read_bytes()).hexdigest()
    )
    assert by_path["End of day/opaque.html"]["source_container_kind"] == (
        "MULTI_DATE_SOURCE_CONTAINER"
    )
    assert by_path["End of day/opaque.html"]["usable_for_research"] is True
    assert by_path["End of day/opaque.html"]["establishes_forward_availability"] is False
    assert len(by_path["End of day/opaque.html"]["normalized_date_slices"]) == 2
    assert vault.payload["policy"]["historical_research_is_forward_evidence"] is False
    assert by_path["Market evidence/operator-note.txt"]["usable_for_research"] is False
    assert all(item["first_system_observed_at"] is None for item in by_path.values())


def test_duplicate_multi_date_containers_deduplicate_by_logical_slice(tmp_path: Path) -> None:
    first_day = date(2026, 8, 18)
    second_day = date(2026, 8, 19)
    rows = HEADER + _row(first_day, "ABC") + _row(second_day, "XYZ")
    header_cells = "".join(f"<th>{cell}</th>" for cell in HEADER.strip().split(","))
    data_rows = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row.split(",")) + "</tr>"
        for row in rows.strip().splitlines()[1:]
    )
    first = tmp_path / "first.html"
    second = tmp_path / "second.html"
    first.write_text(
        f"<html><table><tr>{header_cells}</tr>{data_rows}</table></html>", encoding="utf-8"
    )
    second.write_text(
        f"<html><p>different raw wrapper</p><table><tr>{header_cells}</tr>"
        f"{data_rows}</table></html>",
        encoding="utf-8",
    )

    history = load_local_day_end_history((first, second))

    assert [session.market_date for session in history.sessions] == [first_day, second_day]
    assert first.read_bytes() != second.read_bytes()
    assert {
        inspection.logical_container_sha256 for inspection in history.inspections
    } == {history.inspections[0].logical_container_sha256}
    assert {
        inspection.normalized_date_slice_sha256es for inspection in history.inspections
    } == {history.inspections[0].normalized_date_slice_sha256es}
    assert {inspection.parser_result for inspection in history.inspections} == {
        "PARSED_MULTI_DATE_SOURCE_CONTAINER",
        "PARSED_EQUIVALENT_DUPLICATE",
    }


def test_same_date_conflicting_multi_date_slices_fail_closed_per_date(tmp_path: Path) -> None:
    first_day = date(2026, 8, 18)
    second_day = date(2026, 8, 19)
    header_cells = "".join(f"<th>{cell}</th>" for cell in HEADER.strip().split(","))

    def write_container(path: Path, first_close: str) -> None:
        rows = HEADER + _row(first_day, "ABC", close=first_close) + _row(second_day, "XYZ")
        data_rows = "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row.split(",")) + "</tr>"
            for row in rows.strip().splitlines()[1:]
        )
        path.write_text(
            f"<html><table><tr>{header_cells}</tr>{data_rows}</table></html>",
            encoding="utf-8",
        )

    first = tmp_path / "first.html"
    second = tmp_path / "second.html"
    write_container(first, "100")
    write_container(second, "101")

    history = load_local_day_end_history((first, second))

    assert history.conflicting_dates == (first_day,)
    assert [session.market_date for session in history.sessions] == [second_day]
    assert all(
        inspection.conflicts == ("MARKET_DATE_SOURCE_CONFLICT",)
        for inspection in history.inspections
    )
    assert sum(len(inspection.sessions) for inspection in history.inspections) == 1


def test_same_date_different_content_is_conflict_and_date_is_unavailable(
    tmp_path: Path,
) -> None:
    day = date(2026, 8, 11)
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text(HEADER + _row(day, "ABC", close="100"), encoding="utf-8")
    second.write_text(HEADER + _row(day, "ABC", close="101"), encoding="utf-8")

    history = load_local_day_end_history((first, second))

    assert history.sessions == ()
    assert history.conflicting_dates == (day,)
    assert {item.validation_status for item in history.inspections} == {"CONFLICT"}
    assert all(item.conflicts == ("MARKET_DATE_SOURCE_CONFLICT",) for item in history.inspections)


def test_dynamic_universe_tracks_absence_return_and_never_forward_fills(tmp_path: Path) -> None:
    first = date(2026, 8, 11)
    _write_csv(tmp_path, first, [_row(first, "ABC")])
    _write_csv(tmp_path, first + timedelta(days=1), [_row(first + timedelta(days=1), "XYZ")])
    _write_csv(tmp_path, first + timedelta(days=2), [_row(first + timedelta(days=2), "ABC")])

    report = build_watchtower_report(load_day_end_sessions(tmp_path), {}, ())
    universe = {item["trading_code"]: item for item in report["universe_history"]["records"]}

    assert [record["trading_code"] for record in report["records"]] == ["ABC"]
    assert universe["ABC"]["temporary_absence_dates"] == ["2026-08-12"]
    assert universe["ABC"]["returned_to_source_dates"] == ["2026-08-13"]
    assert report["universe_history"]["latest_changes"] == {
        "FIRST_OBSERVED": [],
        "NOT_SOURCE_PRESENT": ["XYZ"],
        "RETURNED_TO_SOURCE": ["ABC"],
    }


def test_feature_windows_readiness_zero_activity_and_current_exclusion() -> None:
    first = date(2026, 1, 1)
    prior_39 = tuple(_observation(first + timedelta(days=index)) for index in range(39))
    current = _observation(first + timedelta(days=40), return_pct="4", volume=100)
    insufficient = calculate_features(current, prior_39)
    assert insufficient["volume_multiple"].readiness is FeatureReadiness.INSUFFICIENT_HISTORY

    prior_40 = tuple(
        _observation(
            first + timedelta(days=index),
            return_pct="1" if index % 2 else "-1",
            volume=1 if index < 20 else 100,
            trades=1 if index < 20 else 100,
            value="1" if index < 20 else "100",
        )
        for index in range(40)
    )
    features = calculate_features(
        current,
        prior_40,
        source_present_sessions=40,
        total_market_sessions=41,
        traded_sessions=39,
    )
    assert features["volume_multiple"].value == Decimal(100) / Decimal("50.5")
    assert features["trade_count_multiple"].value == Decimal(10) / Decimal("50.5")
    assert features["traded_value_multiple"].value == Decimal(1) / Decimal("50.5")
    assert features["volatility_expansion"].value == Decimal(4)
    assert features["high_20_observation"].value == "YES"
    assert features["high_60_observation"].readiness is FeatureReadiness.INSUFFICIENT_HISTORY
    assert features["daily_return_pct"].readiness is FeatureReadiness.COMPARABILITY_UNKNOWN
    assert features["intraday_range_pct"].readiness is FeatureReadiness.READY
    assert features["source_presence_frequency"].value == Decimal(40) / Decimal(41) * 100
    assert features["traded_session_frequency"].value == Decimal(39) / Decimal(40) * 100

    prior_61 = tuple(
        _observation(first + timedelta(days=index), volume=999 if index == 0 else 10)
        for index in range(61)
    )
    trailing = calculate_features(current, prior_61)
    assert trailing["volume_multiple"].value == Decimal(10)
    assert trailing["high_60_observation"].value == "YES"
    assert trailing["low_60_observation"].value == "NO"

    zero = _observation(
        first + timedelta(days=62),
        volume=0,
        trades=0,
        value="0",
        status=DataStatus.ZERO_ACTIVITY,
    )
    zero_features = calculate_features(
        zero,
        prior_40,
        source_present_sessions=41,
        total_market_sessions=41,
        traded_sessions=40,
    )
    assert zero_features["daily_return_pct"].readiness is FeatureReadiness.DATA_QUALITY_BLOCKED
    assert zero_features["source_presence_frequency"].readiness is FeatureReadiness.READY


def test_mad_zero_and_investigation_queue_contract() -> None:
    same = robust_zscore(Decimal(0), [Decimal(0)] * 40)
    different = robust_zscore(Decimal(1), [Decimal(0)] * 40)
    assert same.value == 0
    assert different.status is FeatureStatus.UNAVAILABLE
    assert different.reason == "trailing_mad_is_zero"

    first = date(2026, 1, 1)
    sessions = tuple(
        DayEndSession(
            market_date=first + timedelta(days=index),
            source_path=Path(f"day-{index}.csv"),
            source_sha256=f"hash-{index}",
            observations=(
                _observation(
                    first + timedelta(days=index),
                    return_pct="10" if index == 40 else "0",
                    volume=10_000 if index == 40 else 100,
                    trades=1_000 if index == 40 else 10,
                    value="100" if index == 40 else "1",
                ),
            ),
        )
        for index in range(41)
    )
    report = build_watchtower_report(sessions, {}, ())
    queue_types = {item["queue_type"] for item in report["investigation_queue"]}
    assert {
        "HIGH_RAW_ANOMALY_METADATA_BLOCKED",
        "EVENT_CONTEXT_REQUIRED",
        "CORPORATE_ACTION_CHECK_REQUIRED",
    } <= queue_types
    assert all(item["trade_queue"] is False for item in report["investigation_queue"])


def test_machine_and_markdown_outputs_are_deterministic_and_research_only(tmp_path: Path) -> None:
    day = date(2026, 8, 13)
    source = _write_csv(tmp_path, day, [_row(day, "ABC")])
    report = build_watchtower_report((parse_day_end_file(source),), {}, ())

    assert render_watchtower_csv(report) == render_watchtower_csv(report)
    markdown = render_watchtower_markdown(report)
    assert markdown == render_watchtower_markdown(report)
    text = markdown.decode("utf-8")
    for heading in (
        "MARKET OVERVIEW",
        "VERIFIED HIGH ATTENTION",
        "VERIFIED WATCH",
        "UNVERIFIED RAW ANOMALIES",
        "EVENT CONTEXT",
        "DATA ISSUES",
        "INVESTIGATION QUEUE",
        "FEATURE COVERAGE",
        "HISTORY DEPTH",
        "CORPORATE-ACTION LIMITATIONS",
    ):
        assert f"## {heading}" in text
    assert text.count("BUY") == 1
    assert text.count("SELL") == 1
    assert "NO BUY/SELL RECOMMENDATIONS" in text
    assert report["safety"]["broker_dependency_used"] is False


def _calendar(
    *,
    code: str = "ABC",
    coverage: tuple[date, date],
    actions: tuple[tuple[date, str], ...] = (),
    statuses: tuple[str, ...] = ("CANDIDATES_RECOVERED",),
) -> CorporateActionCalendar:
    return CorporateActionCalendar(
        schema="dse_corporate_action_recovery@0.1.0",
        source_sha256="0" * 64,
        coverage={code: coverage} if statuses else {},
        actions={
            code: tuple(
                CalendarAction(
                    effective_date=day,
                    factor=Decimal(factor),
                    classification=StepClassification.DECLARED_RATIO_MATCH,
                )
                for day, factor in actions
            )
        }
        if actions
        else {},
    )


def _series(first: date, sessions: int = 61) -> tuple[MarketObservation, ...]:
    return tuple(_observation(first + timedelta(days=index)) for index in range(sessions))


def test_without_a_calendar_price_comparability_is_unchanged() -> None:
    first = date(2024, 1, 1)
    prior = _series(first)
    current = _observation(first + timedelta(days=61), return_pct="6")
    features = calculate_features(current, prior)
    for name in ("daily_return_pct", "opening_gap_pct", "high_20_observation"):
        assert features[name].readiness is FeatureReadiness.COMPARABILITY_UNKNOWN
        assert features[name].reason == "no_local_corporate_action_comparability_evidence"


def test_calendar_with_no_action_in_window_resolves_comparability() -> None:
    first = date(2024, 1, 1)
    prior = _series(first)
    current = _observation(first + timedelta(days=61), return_pct="6")
    calendar = _calendar(coverage=(date(2020, 1, 1), date(2026, 12, 31)))
    features = calculate_features(current, prior, calendar=calendar)
    for name in ("daily_return_pct", "opening_gap_pct", "high_20_observation"):
        assert features[name].readiness is FeatureReadiness.READY
        assert features[name].reason is None


def test_suspected_action_inside_the_window_keeps_the_comparison_unknown() -> None:
    first = date(2024, 1, 1)
    prior = _series(first)
    current = _observation(first + timedelta(days=61), return_pct="6")
    calendar = _calendar(
        coverage=(date(2020, 1, 1), date(2026, 12, 31)),
        actions=((first + timedelta(days=55), "1.15"),),
    )
    features = calculate_features(current, prior, calendar=calendar)
    assert features["daily_return_pct"].readiness is FeatureReadiness.READY
    for name in ("high_20_observation", "high_60_observation"):
        assert features[name].readiness is FeatureReadiness.COMPARABILITY_UNKNOWN
        assert features[name].reason == "suspected_action_in_comparison_window"


def test_window_outside_calendar_coverage_names_the_gap() -> None:
    # The real case: Day End evidence from August 2026 against a calendar whose
    # archive ended in January 2026.
    first = date(2026, 8, 1)
    prior = _series(first, sessions=20)
    current = _observation(first + timedelta(days=20), return_pct="6")
    calendar = _calendar(coverage=(date(2012, 10, 1), date(2026, 1, 22)))
    features = calculate_features(current, prior, calendar=calendar)
    reason = features["daily_return_pct"].reason
    assert features["daily_return_pct"].readiness is FeatureReadiness.COMPARABILITY_UNKNOWN
    assert reason is not None
    assert reason.startswith("comparison_window_outside_calendar_coverage")
    assert "2026-01-22" in reason


def test_symbol_absent_from_the_calendar_is_not_read_as_no_action() -> None:
    first = date(2024, 1, 1)
    prior = _series(first)
    current = _observation(first + timedelta(days=61), return_pct="6", code="ZZZ")
    calendar = _calendar(coverage=(date(2020, 1, 1), date(2026, 12, 31)))
    features = calculate_features(current, prior, calendar=calendar)
    assert features["daily_return_pct"].readiness is FeatureReadiness.COMPARABILITY_UNKNOWN
    assert (
        features["daily_return_pct"].reason == "symbol_absent_from_corporate_action_calendar"
    )


def test_trailing_features_follow_the_full_window_verdict() -> None:
    first = date(2024, 1, 1)
    prior = tuple(
        _observation(first + timedelta(days=index), return_pct="1" if index % 2 else "-1")
        for index in range(61)
    )
    current = _observation(first + timedelta(days=61), return_pct="9")
    resolved = calculate_features(
        current, prior, calendar=_calendar(coverage=(date(2020, 1, 1), date(2026, 12, 31)))
    )
    assert resolved["trailing_realized_volatility_pct"].readiness is FeatureReadiness.READY
    blocked = calculate_features(
        current,
        prior,
        calendar=_calendar(
            coverage=(date(2020, 1, 1), date(2026, 12, 31)),
            actions=((first + timedelta(days=5), "1.50"),),
        ),
    )
    assert (
        blocked["trailing_realized_volatility_pct"].readiness
        is FeatureReadiness.COMPARABILITY_UNKNOWN
    )
    assert (
        blocked["trailing_realized_volatility_pct"].reason
        == "suspected_action_in_comparison_window"
    )
