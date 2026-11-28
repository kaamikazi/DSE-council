"""Forward returns, cross-sectional rank labels and label validity.

Horizons are counted in GLOBAL SESSIONS, not in observed rows for a ticker. A label at
session t requires that same ticker to have a bar at session t+h. If it was suspended,
the label is invalid and is dropped rather than imputed: 239 of 482 tickers have more
than 60 missing sessions inside their own span, so row-counting would quietly compare
prices months apart.

No label may span the 2020-03-25 -> 2020-05-31 market closure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C


def add_forward(frame: pd.DataFrame, horizons: tuple[int, ...], closure_ords: list[int]) -> pd.DataFrame:
    """Attach fwd_{h}, y_rank_{h}, grade_{h}, valid_{h} and fwd_vol_20."""
    out = frame.copy()
    closes = out[["Ticker", "ord", "Close"]].rename(columns={"ord": "target_ord", "Close": "target_close"})

    for h in horizons:
        probe = out[["Ticker", "ord"]].copy()
        probe["target_ord"] = probe["ord"] + h
        merged = probe.merge(closes, on=["Ticker", "target_ord"], how="left")
        forward = (merged.target_close.to_numpy() / out.Close.to_numpy()) - 1.0
        out[f"fwd_{h}"] = forward

        spans_closure = np.zeros(len(out), dtype=bool)
        start = out["ord"].to_numpy()
        for boundary in closure_ords:
            spans_closure |= (start <= boundary) & (start + h > boundary)

        valid = np.isfinite(forward) & ~spans_closure & out.eligible.to_numpy()
        out[f"valid_{h}"] = valid
        out[f"spans_closure_{h}"] = spans_closure

        ranked = pd.Series(np.nan, index=out.index, dtype="float64")
        subset = out.loc[valid, ["Date", f"fwd_{h}"]]
        grouped = subset.groupby("Date")[f"fwd_{h}"]
        ranked.loc[valid] = (grouped.rank(method="average") - 1.0) / (grouped.transform("count") - 1.0)
        out[f"y_rank_{h}"] = ranked
        out[f"grade_{h}"] = np.floor(ranked * C.RANK_GRADES).clip(0, C.RANK_GRADES - 1)

    grouped_ticker = out.groupby("Ticker", sort=False)
    out["fwd_vol_20"] = grouped_ticker.ret_1.transform(
        lambda s: s.shift(-20).rolling(20, min_periods=15).std()
    )
    return out


def label_report(frame: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Coverage and censoring diagnostics per horizon and era."""
    rows = []
    for h in horizons:
        eligible = frame[frame.eligible]
        valid = frame[frame[f"valid_{h}"]]
        rows.append(
            {
                "horizon": h,
                "eligible_rows": len(eligible),
                "valid_labels": len(valid),
                "lost_to_missing_bar": int((eligible[f"fwd_{h}"].isna()).sum()),
                "lost_to_closure": int(eligible[f"spans_closure_{h}"].sum()),
                "censored_share_of_valid": round(float(valid.censored.mean()), 4),
                "dates": int(valid.Date.nunique()),
                "tickers": int(valid.Ticker.nunique()),
                "independent_periods": int(valid.Date.nunique() // h),
            }
        )
    return pd.DataFrame(rows)
