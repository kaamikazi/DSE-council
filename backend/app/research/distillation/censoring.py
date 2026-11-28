"""Censoring indicators and the known-date administrative state.

Roughly a quarter of this panel's dependent variable is set by market rules rather
than by the asset: 17.7% of stock-days have exactly zero return, and in 2023 49.7%
had no intraday range at all. Those observations are censored, not noisy, and they
are flagged here so that nothing downstream can mistake them for information.

The administrative state is read from a table of published regulatory dates. It is
never estimated. Research report 3.3 shows why: realised volatility FELL during the
floor period (DSEX annualised vol 3.2% in 2023 against 22.6% in 2020), so any
variance-based state estimator assigns the most distressed period in the sample to
its calmest state. Sikder (2026) documents exactly that failure with an HMM.
"""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C


def band_limit(prior_close: pd.Series) -> pd.Series:
    """DSE's tiered daily price limit as a function of the prior close.

    Tiers were measured from the 99.5th percentile of |daily return| by prior-close
    bucket over the development era and recover the published table to within 0.05pp:
    <200 -> 10%, 200-500 -> 8.75%, 500-1000 -> 7.50%, 1000-2000 -> 6.25%.
    """
    out = pd.Series(np.nan, index=prior_close.index, dtype="float64")
    lower = 0.0
    for upper, limit in C.BAND_TIERS:
        mask = (prior_close >= lower) & (prior_close < upper)
        out[mask] = limit
        lower = upper
    return out


def add_censoring(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach c_zero, c_lock, c_band and the combined censored flag.

    Expects the equity frame from dataset.equities(), sorted by (Ticker, Date).
    """
    out = frame.copy()
    grouped = out.groupby("Ticker", sort=False)
    out["prior_close"] = grouped.Close.shift(1)
    out["ret_1"] = out.Close / out.prior_close - 1.0

    out["band_limit"] = band_limit(out.prior_close)
    out["c_zero"] = (out.ret_1.abs() < 1e-9).fillna(False)
    out["c_lock"] = (out.High == out.Low).fillna(False)
    out["c_band"] = (out.ret_1.abs() >= (out.band_limit - C.BAND_TOLERANCE)).fillna(False)
    out["censored"] = out.c_zero | out.c_lock | out.c_band
    return out


def admin_state(dates: pd.Series) -> pd.Series:
    """Known-date administrative state: normal / closure / floor / unwind."""
    state = pd.Series("normal", index=dates.index, dtype="object")
    for start, end in C.CLOSURE_SPANS:
        state[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))] = "closure"
    floor = (dates >= pd.Timestamp(C.ADMIN_FLOOR_START)) & (dates < pd.Timestamp(C.ADMIN_FLOOR_UNWIND_START))
    state[floor] = "floor"
    unwind = (dates >= pd.Timestamp(C.ADMIN_FLOOR_UNWIND_START)) & (dates <= pd.Timestamp(C.ADMIN_FLOOR_END))
    state[unwind] = "floor_unwind"
    return state


def era(dates: pd.Series) -> pd.Series:
    """Era label, for the stratified reporting the protocol requires."""
    out = pd.Series("unknown", index=dates.index, dtype="object")
    for name, start, end in C.ERA_BOUNDARIES:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        out[mask] = name
    return out
