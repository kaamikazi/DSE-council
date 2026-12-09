"""Verified time-varying Bangladesh risk-free rate series for excess-return evaluation.

Reads directly from the verified reference tables documented in
`docs/research/BANGLADESH_RISK_FREE_RATE.md`:
  - `data/reference/bangladesh_tbill_364d_monthly.csv` (Bangladesh Bank MEI, Jun 2023 - Jun 2026)
  - `data/reference/bangladesh_risk_free_rates.csv` (World Bank WDI `deposit_rate_wdi`, 2012 - 2025)

Strictly excludes any row with provenance `from_search_summary_UNVERIFIED`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C
from app.research.distillation.portfolio import SESSIONS_PER_YEAR

RiskFreeMode = Literal["hybrid_tbill_then_deposit", "deposit_wdi_only", "flat_8"]

ANNUAL_CSV = C.REPO_ROOT / "data" / "reference" / "bangladesh_risk_free_rates.csv"
MONTHLY_TBILL_CSV = C.REPO_ROOT / "data" / "reference" / "bangladesh_tbill_364d_monthly.csv"


@dataclass(frozen=True)
class RiskFreeTables:
    tbill_monthly: dict[str, float]  # "YYYY-MM" -> annual percent
    deposit_annual: dict[int, float]  # YYYY -> annual percent


def load_verified_rates(
    annual_csv: Path = ANNUAL_CSV,
    monthly_tbill_csv: Path = MONTHLY_TBILL_CSV,
) -> RiskFreeTables:
    ann = pd.read_csv(annual_csv)
    ann = ann[
        (ann["series"] == "deposit_rate_wdi")
        & (ann["provenance"] != "from_search_summary_UNVERIFIED")
    ]
    deposit_annual = {int(r.year): float(r.value_percent) for r in ann.itertuples(index=False)}

    mon = pd.read_csv(monthly_tbill_csv)
    mon = mon[mon["provenance"] != "from_search_summary_UNVERIFIED"]
    tbill_monthly = {
        str(r.month).strip(): float(r.tbill_364d_weighted_avg_percent)
        for r in mon.itertuples(index=False)
    }
    return RiskFreeTables(tbill_monthly=tbill_monthly, deposit_annual=deposit_annual)


def lookup_annual_rate_percent(
    date: pd.Timestamp,
    tables: RiskFreeTables,
    *,
    mode: RiskFreeMode = "hybrid_tbill_then_deposit",
) -> float:
    if mode == "flat_8":
        return 8.0
    ym = f"{date.year:04d}-{date.month:02d}"
    if mode == "hybrid_tbill_then_deposit" and ym in tables.tbill_monthly:
        return tables.tbill_monthly[ym]
    if date.year in tables.deposit_annual:
        return tables.deposit_annual[date.year]
    # Forward-carry most recent verified annual rate only for Jan 2026 if deposit_wdi_only is requested.
    latest_year = max(tables.deposit_annual.keys())
    return tables.deposit_annual[latest_year]


def evaluate_time_varying_excess(
    periods: pd.DataFrame,
    *,
    rebalance: int,
    tables: RiskFreeTables | None = None,
    mode: RiskFreeMode = "hybrid_tbill_then_deposit",
) -> dict[str, float | int | str | None]:
    """Compute contemporaneous excess return, Sharpe, and Sortino on simulated periods."""
    if periods.empty:
        return {}
    tbl = tables or load_verified_rates()
    periods_per_year = SESSIONS_PER_YEAR / float(rebalance)

    dates = pd.to_datetime(periods["signal_date"])
    rf_annual_pct = np.array(
        [lookup_annual_rate_percent(pd.Timestamp(d), tbl, mode=mode) for d in dates],
        dtype=float,
    )
    rf_period = (1.0 + rf_annual_pct / 100.0) ** (1.0 / periods_per_year) - 1.0
    net = periods["net_return"].to_numpy(dtype=float)
    excess = net - rf_period

    mean_excess_ann = float(np.mean(excess) * periods_per_year)
    vol_excess_ann = float(np.std(excess, ddof=1) * np.sqrt(periods_per_year)) if len(excess) > 1 else np.nan
    downside_excess = excess[excess < 0.0]
    downside_vol_ann = (
        float(np.std(downside_excess, ddof=1) * np.sqrt(periods_per_year))
        if len(downside_excess) > 1
        else np.nan
    )

    sharpe_tv = (
        round(mean_excess_ann / vol_excess_ann, 4)
        if np.isfinite(vol_excess_ann) and vol_excess_ann > 0
        else None
    )
    sortino_tv = (
        round(mean_excess_ann / downside_vol_ann, 4)
        if np.isfinite(downside_vol_ann) and downside_vol_ann > 0
        else None
    )
    return {
        "risk_free_mode": mode,
        "mean_rf_annual_percent": round(float(np.mean(rf_annual_pct)), 3),
        "min_rf_annual_percent": round(float(np.min(rf_annual_pct)), 3),
        "max_rf_annual_percent": round(float(np.max(rf_annual_pct)), 3),
        "annualised_excess_mean_percent": round(100.0 * mean_excess_ann, 3),
        "time_varying_sharpe": sharpe_tv,
        "time_varying_sortino": sortino_tv,
        "share_periods_beating_rf": round(float(np.mean(excess > 0.0)), 4),
        "n_periods": int(len(periods)),
    }
