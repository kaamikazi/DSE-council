"""Point-in-time features in the three measured families, plus censoring context.

The audit found about three orthogonal predictive axes on this panel, not six, so the
feature set is organised by family and kept to ~16 columns. More features is more
trials, and the trial budget is 24 for the whole of Phase 1.

Two invariants hold for every column here and are test-enforced:

  1. No value at session t uses any bar after t. `test_feature_lookahead_zero`
     perturbs future bars and asserts the features are bit-identical.
  2. Any rolling window whose observed rows span more than `SLACK` times the window
     length in SESSIONS is set to NaN. 239 of 482 tickers have more than 60 missing
     sessions inside their own first-to-last span, so a 20-row window can silently
     straddle a multi-year suspension. The guard refuses those windows rather than
     pretending they are contiguous.
"""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

SLACK = 1.5

TREND = ["mom_20", "mom_60", "mom_120", "ma50_dist"]
RISK = ["vol_20", "vol_60", "range_20", "downside_dev_20"]
REVERSAL = ["ret_5", "zero_ret_share_20", "amihud_20", "turnover_20"]
# `mkt_vol_20`, `mkt_mom_60` and `mkt_dd` were declared here and removed on
# 2026-12-05. They are market-level series, so they take one value per date; their
# within-date rank is therefore every row tied, which `rank_within_date` maps to
# 0.5 for every row of every date. A constant column's contribution is absorbable
# by the unpenalised intercept at zero penalty cost, so ridge sets its coefficient
# to exactly zero — which is what the Phase 1 run observed. Dropping them cannot
# change a prediction, which is why this removal is a bookkeeping correction and
# not a trial. `test_constant_rank_column_cannot_affect_a_ridge_prediction` pins it.
#
# A market-state feature can only enter a cross-sectional model through an
# interaction with a name-level feature, never on its own. The raw `mkt_*` columns
# are still built in `dataset.py` and remain in the panel for diagnostics; they are
# no longer model inputs.
CONTEXT = ["c_zero_share_20", "c_lock_share_20"]

FEATURES = TREND + RISK + REVERSAL + CONTEXT
FAMILIES = {"trend": TREND, "risk": RISK, "reversal": REVERSAL, "context": CONTEXT}


def _contiguous(ords: pd.Series, window: int) -> pd.Series:
    """True where the last `window` observed rows span <= SLACK * window sessions."""
    span = ords - ords.shift(window - 1) + 1
    return span <= SLACK * window


def _lagged_change(close: pd.Series, ords: pd.Series, window: int) -> pd.Series:
    out = close / close.shift(window) - 1.0
    return out.where(_contiguous(ords, window + 1))


def _rolling(series: pd.Series, ords: pd.Series, window: int, how: str, min_periods: int | None = None) -> pd.Series:
    roll = series.rolling(window, min_periods=min_periods or max(2, int(window * 0.75)))
    out = getattr(roll, how)()
    return out.where(_contiguous(ords, window))


def _per_ticker(group: pd.DataFrame) -> pd.DataFrame:
    close, ords = group.Close, group["ord"]
    ret1 = group.ret_1
    out = pd.DataFrame(index=group.index)

    out["mom_20"] = _lagged_change(close, ords, 20)
    out["mom_60"] = _lagged_change(close, ords, 60)
    out["mom_120"] = _lagged_change(close, ords, 120)
    ma50 = _rolling(close, ords, 50, "mean", min_periods=40)
    out["ma50_dist"] = close / ma50 - 1.0

    out["vol_20"] = _rolling(ret1, ords, 20, "std", min_periods=15)
    out["vol_60"] = _rolling(ret1, ords, 60, "std", min_periods=45)
    out["range_20"] = _rolling((group.High - group.Low) / close, ords, 20, "mean", min_periods=15)
    out["downside_dev_20"] = _rolling(ret1.clip(upper=0.0), ords, 20, "std", min_periods=15)

    out["ret_5"] = _lagged_change(close, ords, 5)
    out["zero_ret_share_20"] = _rolling(
        (ret1.abs() < 1e-9).astype("float64"), ords, 20, "mean", min_periods=15
    )
    illiquidity = (ret1.abs() / group.taka.replace(0.0, np.nan)) * 1e9
    out["amihud_20"] = _rolling(illiquidity, ords, 20, "mean", min_periods=15)
    out["turnover_20"] = group.adv20

    out["c_zero_share_20"] = _rolling(group.c_zero.astype("float64"), ords, 20, "mean", min_periods=15)
    out["c_lock_share_20"] = _rolling(group.c_lock.astype("float64"), ords, 20, "mean", min_periods=15)
    return out


def build(frame: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Compute raw features. Input must carry ret_1, taka, adv20, c_zero, c_lock."""
    parts = [_per_ticker(group) for _, group in frame.groupby("Ticker", sort=False)]
    computed = pd.concat(parts).sort_index()
    out = pd.concat([frame, computed], axis=1)
    return out.merge(market, on="Date", how="left")


def rank_within_date(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Cross-sectional percentile rank in [0, 1], computed over ELIGIBLE rows only.

    Ranking within date is what removes the need for any global scaler, and with it an
    entire class of normalisation leakage. It also makes every feature invariant to the
    market-wide volatility collapse of 2023, when DSEX annualised volatility fell to
    3.2% and a fitted z-score would have been meaningless.
    """
    cols = columns or FEATURES
    out = frame.copy()
    eligible = out.eligible.to_numpy()
    for column in cols:
        ranked = pd.Series(np.nan, index=out.index, dtype="float64")
        subset = out.loc[eligible, ["Date", column]]
        grouped = subset.groupby("Date")[column]
        ranked.loc[eligible] = (grouped.rank(method="average") - 1.0) / (grouped.transform("count") - 1.0)
        out[f"r_{column}"] = ranked
    return out


def ranked_names(columns: list[str] | None = None) -> list[str]:
    return [f"r_{c}" for c in (columns or FEATURES)]
