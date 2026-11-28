"""Purged expanding walk-forward splits.

Purge removes training labels whose forward window overlaps the validation period.
Embargo adds a further gap before validation begins. Both are counted in sessions.

The repository's existing PURGE_SESSIONS = 75 in historical_strategy_research.py is
derived from the longest moving-average lookback in its parameter grid, which is a
different quantity. Here the binding overlap is the LABEL HORIZON, so purge = h. If a
feature with a lookback longer than h is ever added to the selection path, purge must
become max(h, longest_lookback).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C


class HoldoutBreach(RuntimeError):
    """Raised when a fold would touch the holdout. Never catch this."""


@dataclass(frozen=True)
class Fold:
    fold_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    purge_end: pd.Timestamp
    validate_start: pd.Timestamp
    validate_end: pd.Timestamp

    def as_dict(self) -> dict[str, str]:
        return {
            "fold_id": self.fold_id,
            "train_start": str(self.train_start.date()),
            "train_end": str(self.train_end.date()),
            "purge_end": str(self.purge_end.date()),
            "validate_start": str(self.validate_start.date()),
            "validate_end": str(self.validate_end.date()),
        }


def _sessions(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(frame.Date.unique()))


def walk_forward(
    frame: pd.DataFrame,
    horizon: int,
    *,
    first_validate_year: int = 2017,
    purge: int | None = None,
    embargo: int = C.EMBARGO_SESSIONS,
    expanding: bool = True,
    rolling_sessions: int = 1250,
) -> list[Fold]:
    """One validation fold per calendar year from `first_validate_year` onward.

    `expanding=False` gives the rolling-window variant, which is ablation A4 — tested
    once rather than assumed.
    """
    sessions = _sessions(frame)
    holdout_start = pd.Timestamp(C.HOLDOUT_START)
    gap = (purge if purge is not None else horizon) + embargo

    folds: list[Fold] = []
    years = sorted({d.year for d in sessions if d.year >= first_validate_year})
    for year in years:
        year_sessions = sessions[(sessions.year == year)]
        if len(year_sessions) < 60:
            continue

        # Training ends at the last session of the previous year.
        train_end_candidates = sessions[sessions < pd.Timestamp(year=year, month=1, day=1)]
        if len(train_end_candidates) < C.MIN_TRAIN_SESSIONS:
            continue
        train_end = train_end_candidates[-1]
        train_end_pos = sessions.get_loc(train_end)

        validate_start_pos = train_end_pos + gap + 1
        if validate_start_pos >= len(sessions):
            continue
        validate_start = sessions[validate_start_pos]
        if validate_start.year != year:
            continue

        validate_end = year_sessions[-1]
        train_start = (
            sessions[0]
            if expanding
            else sessions[max(0, train_end_pos - rolling_sessions + 1)]
        )

        if validate_end >= holdout_start or train_end >= holdout_start:
            raise HoldoutBreach(
                f"fold for {year} would reach {validate_end.date()}, at or beyond the "
                f"immutable holdout boundary {C.HOLDOUT_START}"
            )

        folds.append(
            Fold(
                fold_id=f"wf_{year}",
                train_start=train_start,
                train_end=train_end,
                purge_end=sessions[min(train_end_pos + gap, len(sessions) - 1)],
                validate_start=validate_start,
                validate_end=validate_end,
            )
        )
    return folds


def slice_fold(frame: pd.DataFrame, fold: Fold, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation rows for a fold, with purging applied.

    A training row at session t carries a label covering (t, t+h]. It is purged if
    t+h reaches into the validation period. Dropping the label, not the row, is what
    makes the purge exact rather than approximate.
    """
    validate_start_ord = int(frame.loc[frame.Date == fold.validate_start, "ord"].iloc[0])

    train = frame[(frame.Date >= fold.train_start) & (frame.Date <= fold.train_end)]
    train = train[(train["ord"] + horizon) < validate_start_ord].copy()

    validate = frame[(frame.Date >= fold.validate_start) & (frame.Date <= fold.validate_end)].copy()
    return train, validate


def cpcv_blocks(frame: pd.DataFrame, n_groups: int = 8, test_groups: int = 2) -> list[dict[str, object]]:
    """Contiguous date blocks for a combinatorial purged CV robustness check.

    Reported with an explicit caveat: recombination mixes the 2022-24 price-floor era
    into training sets that could not have existed, so the resulting distribution is
    over histories that are structurally impossible, not merely counterfactual.
    """
    from itertools import combinations

    sessions = _sessions(frame[frame.Date <= pd.Timestamp(C.DEVELOPMENT_END)])
    bounds = [sessions[i] for i in range(0, len(sessions), max(1, len(sessions) // n_groups))][:n_groups]
    groups = []
    for i, start in enumerate(bounds):
        end = bounds[i + 1] if i + 1 < len(bounds) else sessions[-1]
        groups.append((start, end))

    paths = []
    for combo in combinations(range(len(groups)), test_groups):
        paths.append(
            {
                "test_groups": list(combo),
                "test_spans": [(str(groups[i][0].date()), str(groups[i][1].date())) for i in combo],
                "train_groups": [i for i in range(len(groups)) if i not in combo],
            }
        )
    return paths
