"""Unit tests for Pillar 1 thesis extensions: Bangladesh risk-free rates and Phase 3 LUPI firewall."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.research.distillation import features, risk_free


def test_verified_bangladesh_rates_exclude_unverified_and_match_holdout_tbill() -> None:
    tables = risk_free.load_verified_rates()
    # 2021 unverified CEIC T-bill row must NOT enter deposit_annual or tbill_monthly
    assert "2021-06" not in tables.tbill_monthly
    assert tables.deposit_annual[2021] == pytest.approx(5.04, abs=0.01)
    # Verified holdout T-bill window (2024-02 -> 2026-01) averages ~11.26% per BANGLADESH_RISK_FREE_RATE.md
    holdout_months = [
        f"{y:04d}-{m:02d}"
        for y in (2024, 2025, 2026)
        for m in range(1, 13)
        if ("2024-02" <= f"{y:04d}-{m:02d}" <= "2026-01")
    ]
    vals = [tables.tbill_monthly[ym] for ym in holdout_months]
    assert len(vals) == 24
    assert 11.15 <= float(np.mean(vals)) <= 11.40


def _phase3_lupi():  # type: ignore[no-untyped-def]
    """Import the Phase 3 module only when its research-only ML dependencies exist.

    ``phase3_lupi`` imports lightgbm, scipy and scikit-learn at module level. Those come
    from ``requirements/research.in`` and are not in the default test lock, so importing it
    at collection time used to break every test in this file on a plain install.
    """
    for dependency in ("lightgbm", "scipy", "sklearn"):
        pytest.importorskip(dependency, reason="install the research ML dependencies")
    from app.research.distillation import phase3_lupi

    return phase3_lupi


def test_phase3_firewall_rejects_privileged_column_in_student_features() -> None:
    phase3_lupi = _phase3_lupi()
    with pytest.raises(phase3_lupi.PrivilegedFirewallViolation):
        phase3_lupi.assert_student_features_clean(features.ranked_names() + ["z_post_release_ret"])


def test_phase3_firewall_rule2_rejects_lookahead_crossing_purge_boundary() -> None:
    phase3_lupi = _phase3_lupi()
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=5),
            "Ticker": ["GP"] * 5,
            "ord": [10, 11, 12, 13, 14],
            "Close": [100.0, 101.0, 102.0, 103.0, 104.0],
            "valid_20": [True] * 5,
            "fwd_20": [0.01] * 5,
            "censored": [False] * 5,
            "c_zero": [False] * 5,
            "c_lock": [False] * 5,
            "c_band": [False] * 5,
        }
    )
    # validate_start_ord = 30, h = 20 -> train_end_ord must be < 10; 14 breaches Rule 2!
    with pytest.raises(phase3_lupi.PrivilegedFirewallViolation):
        phase3_lupi.build_privileged_train_frame(
            df, horizon=20, train_end_ord=14, validate_start_ord=30
        )


def test_portfolio_simulate_fills_short_periods_and_annualizes_over_compounded_span() -> None:
    """Fix 1 regression test: short rebalance dates (< top_k) are NOT silently skipped,
    and any legitimately skipped gap period does not inflate `sessions_covered` or leak `held`.
    """
    from app.research.distillation import portfolio

    # Build 200 synthetic sessions (ord 0..199) with rebalance=50 -> 3 rebalance windows:
    #   window 0 (signal ord 0, entry 1 -> exit 51): 5 tickers available (< top_k=10 -> short period, must be filled!)
    #   window 1 (signal ord 50, entry 51 -> exit 101): only MISSING_SYM scored with NaN open (legitimate skip -> resets held)
    #   window 2 (signal ord 100, entry 101 -> exit 151): 10 tickers available (full period)
    dates = pd.date_range("2020-01-01", periods=200, freq="B")
    tickers = [f"T{i:02d}" for i in range(10)]
    panel_rows = []
    scored_rows = []
    for ord_idx, d in enumerate(dates):
        for t in tickers:
            panel_rows.append({"Date": d, "Ticker": t, "ord": ord_idx, "Open": 100.0 * (1.001 ** ord_idx)})
        panel_rows.append({"Date": d, "Ticker": "MISSING_SYM", "ord": ord_idx, "Open": np.nan})

        if ord_idx == 50:
            scored_rows.append({"Date": d, "Ticker": "MISSING_SYM", "ord": ord_idx, "score": 1.0})
        else:
            active = tickers[:5] if ord_idx < 50 else tickers
            for rank_i, t in enumerate(active):
                scored_rows.append({"Date": d, "Ticker": t, "ord": ord_idx, "score": float(10 - rank_i)})

    panel_df = pd.DataFrame(panel_rows)
    scored_df = pd.DataFrame(scored_rows)

    res = portfolio.simulate(scored_df, panel_df, top_k=10, rebalance=50, fee_percent=0.0, slippage_percent=0.0)
    assert res.metrics["rebalances"] == 2
    assert res.metrics["short_periods"] == 1
    assert res.metrics["skipped_periods"] == 1
    # Compounded windows are (1->51) = 50 sessions and (101->151) = 50 sessions -> total 100, NOT 150!
    assert res.metrics["sessions_covered"] == 100
    assert int((res.periods["exit_ord"] - res.periods["entry_ord"]).sum()) == 100
    # After the skipped gap at window 1, held must have been reset so window 2 buys all 10 names fresh (turnover=1.0).
    assert res.periods["turnover"].iloc[1] == pytest.approx(1.0)


def test_simulate_equal_weight_universe_uses_all_eligible_names_without_top_k_truncation() -> None:
    """Fix 1 regression test: equal-weight universe holds ALL eligible names on every rebalance date."""
    from app.research.distillation import portfolio

    dates = pd.date_range("2020-01-01", periods=160, freq="B")
    panel_rows = []
    univ_rows = []
    for ord_idx, d in enumerate(dates):
        # All 12 symbols trade in the panel; eligibility varies across rebalance dates (6 / 12 / 9)
        for i in range(12):
            t = f"SYM{i:02d}"
            px = 50.0 + 0.1 * ord_idx + i
            panel_rows.append({"Date": d, "Ticker": t, "ord": ord_idx, "Open": px})
        n_elig = 6 if ord_idx < 50 else (12 if ord_idx < 100 else 9)
        for i in range(n_elig):
            univ_rows.append({"Date": d, "Ticker": f"SYM{i:02d}", "ord": ord_idx})

    panel_df = pd.DataFrame(panel_rows)
    univ_df = pd.DataFrame(univ_rows)

    res = portfolio.simulate_equal_weight_universe(univ_df, panel_df, rebalance=50)
    assert res.metrics["rebalances"] == 3
    assert res.metrics["skipped_periods"] == 0
    assert res.metrics["min_names_held"] == 6
    assert res.metrics["max_names_held"] == 12
    assert res.metrics["sessions_covered"] == 150

