"""Point-in-time universe eligibility.

Every gate is evaluated from information available at the close of session t, with
one deliberate exception that is a forward-looking *tradability* check rather than a
predictive one: require_next_bar. A name with no bar at t+1 cannot be bought at the
next open, so including it would overstate executability. It is applied identically
to every model, so it cannot advantage one over another.
"""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C


def add_liquidity(frame: pd.DataFrame) -> pd.DataFrame:
    """Taka turnover and its 20-session trailing mean."""
    out = frame.copy()
    out["taka"] = out.Close * out.Volume
    grouped = out.groupby("Ticker", sort=False)
    out["adv20"] = grouped.taka.transform(lambda s: s.rolling(20, min_periods=15).mean())
    out["history"] = grouped.cumcount() + 1
    out["next_ord"] = grouped["ord"].shift(-1)
    return out


def add_eligibility(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach `eligible` plus a human-readable rejection reason.

    Storing the reason is what makes the universe auditable: a later question about
    why a name was absent on a date has an answer in the artefact rather than in a
    re-derivation.
    """
    out = frame.copy()
    reasons: list[tuple[str, pd.Series]] = [
        ("adv20_below_threshold", ~(out.adv20 >= C.ADV20_MIN_BDT)),
        ("close_below_minimum", ~(out.Close >= C.MIN_CLOSE_BDT)),
        ("insufficient_history", ~(out.history >= C.MIN_HISTORY_SESSIONS)),
        ("no_next_session_bar", out.next_ord.isna()),
        ("band_locked_entry", out.c_band.fillna(False) | out.c_lock.fillna(False)),
    ]
    reason = pd.Series(None, index=out.index, dtype="object")
    for label, failing in reasons:
        reason = reason.where(reason.notna() | ~failing, label)
    out["reject_reason"] = reason
    out["eligible"] = reason.isna()

    counts = out.groupby("Date").eligible.transform("sum")
    thin = counts < C.MIN_NAMES_PER_DATE
    out.loc[thin & out.eligible, "reject_reason"] = "date_too_thin"
    out.loc[thin, "eligible"] = False
    return out


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-year eligible-name counts and rejection breakdown, for the audit trail."""
    year = frame.Date.dt.year
    per_date = frame[frame.eligible].groupby("Date").size()
    by_year = per_date.groupby(per_date.index.year).agg(["median", "min", "max"]).astype(int)
    rejects = (
        frame[~frame.eligible]
        .groupby([year, "reject_reason"])
        .size()
        .unstack(fill_value=0)
    )
    return by_year.join(rejects, how="left").fillna(0).astype(int, errors="ignore")
