"""Combinatorial purged cross-validation and the probability of backtest overfitting.

Discharges validation protocol §6.4 and the standing `KNOWN_LIMITATIONS.md` item. Two
distinct things live here, and conflating them is the mistake this module is written to
avoid:

**The CPCV robustness distribution** re-estimates ONE already-declared configuration
over `C(n_groups, test_groups)` recombinations of contiguous date blocks, and reports
the spread of out-of-sample IC. It answers: is the walk-forward IC an artefact of the
one path history happened to take? Protocol §6.4 fixes the geometry at 8 groups with
2-group test sets, so 28 paths.

**PBO** (Bailey, Borwein, Lopez de Prado & Zhu 2017) is a different estimator and needs
a different geometry. It ranks N *candidate configurations* within each split, so it
cannot be computed on one configuration at all, and the combinatorially symmetric
construction it comes from uses EQUAL halves — `C(8, 4) = 70` splits, not 28. Reporting
a "PBO" off the 28-path, one-configuration run would be a number with no estimand.
`probability_of_backtest_overfitting` therefore takes a matrix over configurations, and
`run_pbo` builds it with 4-group test halves.

Trial accounting: both routines refit a FIXED configuration set. They introduce no new
configuration, so they add no selection trial, and `metrics.deflated_sharpe` must not be
penalised for them — see `registry.selection_trial_count`. The runs are still recorded,
with a `robustness_` outcome, because an unrecorded fit is a protocol violation.

Interpretation is bounded, per §3.3 and §6.4: recombination mixes the 2022-24
administrative price-floor era into training sets that could not have existed. A path
that trains on data later than it tests is marked `structurally_impossible`, and the
summary reports the distribution with and without those paths. CPCV here estimates the
overfitting probability of the configuration, never the deployability of the strategy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Protocol

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C
from app.research.distillation import features
from app.research.distillation import metrics as M
from app.research.distillation.splits import HoldoutBreach

PROTOCOL_N_GROUPS = 8
PROTOCOL_TEST_GROUPS = 2
PBO_TEST_GROUPS = 4  # equal halves, as the CSCV construction requires


class Scorer(Protocol):
    """The subset of `models.Scorer` this module needs."""

    model_id: str

    def fit(self, train: pd.DataFrame, horizon: int) -> None: ...

    def score(self, frame: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class CpcvPath:
    path_id: str
    test_groups: tuple[int, ...]
    test_spans: tuple[tuple[pd.Timestamp, pd.Timestamp], ...]
    structurally_impossible: bool
    trains_on_floor_tests_earlier: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "test_groups": list(self.test_groups),
            "test_spans": [[str(a.date()), str(b.date())] for a, b in self.test_spans],
            "structurally_impossible": self.structurally_impossible,
            "trains_on_floor_tests_earlier": self.trains_on_floor_tests_earlier,
        }


def _development_sessions(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Sessions available for CPCV: development only, never the holdout."""
    end = pd.Timestamp(C.DEVELOPMENT_END)
    if (frame.Date >= pd.Timestamp(C.HOLDOUT_START)).any() and end >= pd.Timestamp(
        C.HOLDOUT_START
    ):
        raise HoldoutBreach("CPCV development window reaches the holdout boundary")
    return pd.DatetimeIndex(sorted(frame.loc[frame.Date <= end, "Date"].unique()))


def date_blocks(
    frame: pd.DataFrame, n_groups: int = PROTOCOL_N_GROUPS
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """`n_groups` contiguous, non-overlapping, exhaustive session blocks.

    Split by session position rather than calendar date so each block carries a similar
    number of observations; DSE session density is not uniform across the sample.
    """
    sessions = _development_sessions(frame)
    if len(sessions) < n_groups * 2:
        raise ValueError(f"{len(sessions)} sessions cannot form {n_groups} usable blocks")
    edges = np.linspace(0, len(sessions), n_groups + 1).astype(int)
    return [(sessions[edges[i]], sessions[edges[i + 1] - 1]) for i in range(n_groups)]


def cpcv_paths(
    frame: pd.DataFrame,
    *,
    n_groups: int = PROTOCOL_N_GROUPS,
    test_groups: int = PROTOCOL_TEST_GROUPS,
) -> list[CpcvPath]:
    blocks = date_blocks(frame, n_groups)
    floor_start = pd.Timestamp(C.ADMIN_FLOOR_START)
    paths: list[CpcvPath] = []
    for combo in combinations(range(n_groups), test_groups):
        test_spans = tuple(blocks[i] for i in combo)
        train_indices = [i for i in range(n_groups) if i not in combo]
        earliest_test = min(span[0] for span in test_spans)
        latest_train = max(blocks[i][1] for i in train_indices)
        trains_on_floor = any(blocks[i][1] >= floor_start for i in train_indices)
        paths.append(
            CpcvPath(
                path_id="cpcv_" + "_".join(str(i) for i in combo),
                test_groups=tuple(combo),
                test_spans=test_spans,
                structurally_impossible=bool(latest_train > earliest_test),
                trains_on_floor_tests_earlier=bool(trains_on_floor and earliest_test < floor_start),
            )
        )
    return paths


def slice_path(
    frame: pd.DataFrame,
    path: CpcvPath,
    horizon: int,
    *,
    embargo: int = C.EMBARGO_SESSIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test rows for a path, purged and embargoed around every test span.

    A training row at session ordinal t carries a label covering (t, t+h]. It is purged
    when that window reaches any test span, and embargoed when it sits within `embargo`
    sessions after one. Both are applied per span, because a path has several disjoint
    test blocks and contamination is local to each.
    """
    development = frame[frame.Date <= pd.Timestamp(C.DEVELOPMENT_END)]
    ords = development.set_index("Date")["ord"]

    test_mask = pd.Series(False, index=development.index)
    drop_mask = pd.Series(False, index=development.index)
    row_ord = development["ord"]

    for start, end in path.test_spans:
        start_ord = int(ords.loc[start].min() if hasattr(ords.loc[start], "min") else ords.loc[start])
        end_ord = int(ords.loc[end].max() if hasattr(ords.loc[end], "max") else ords.loc[end])
        test_mask |= (row_ord >= start_ord) & (row_ord <= end_ord)
        # Label of a pre-span row reaches into the span.
        drop_mask |= (row_ord < start_ord) & ((row_ord + horizon) >= start_ord)
        # Embargo immediately after the span.
        drop_mask |= (row_ord > end_ord) & (row_ord <= end_ord + embargo)

    train = development[~test_mask & ~drop_mask].copy()
    test = development[test_mask].copy()
    return train, test


def modelling_rows(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The same row filter the walk-forward path uses, for comparability.

    `runner._oos_scores` keeps `valid_{h} & ~censored`; using a looser filter here
    would make the CPCV distribution answer a different question from the walk-forward
    number it is meant to stress, and ridge rejects NaN features outright.
    """
    rows = frame[frame[f"valid_{horizon}"] & ~frame.censored]
    return rows.dropna(subset=[*features.ranked_names(), f"y_rank_{horizon}"])


def _path_ic(
    scorer: Scorer, train: pd.DataFrame, test: pd.DataFrame, horizon: int
) -> float | None:
    """Mean daily cross-sectional IC of one configuration on one path."""
    fit_rows = modelling_rows(train, horizon)
    test_rows = modelling_rows(test, horizon)
    if len(fit_rows) < 5000 or len(test_rows) < 500:
        return None
    scorer.fit(fit_rows, horizon)
    scored = test_rows.assign(_score=np.asarray(scorer.score(test_rows), dtype=float))
    ic = M.daily_ic(scored, "_score", f"y_rank_{horizon}")
    return float(ic.mean()) if len(ic) else None


def run_cpcv(
    frame: pd.DataFrame,
    scorer: Scorer,
    *,
    horizon: int,
    n_groups: int = PROTOCOL_N_GROUPS,
    test_groups: int = PROTOCOL_TEST_GROUPS,
    embargo: int = C.EMBARGO_SESSIONS,
) -> dict[str, Any]:
    """The §6.4 robustness distribution for ONE configuration."""
    paths = cpcv_paths(frame, n_groups=n_groups, test_groups=test_groups)
    rows: list[dict[str, Any]] = []
    for path in paths:
        train, test = slice_path(frame, path, horizon, embargo=embargo)
        ic = _path_ic(scorer, train, test, horizon)
        rows.append(
            {
                **path.as_dict(),
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "mean_ic": None if ic is None else round(ic, 6),
            }
        )
    scored = [r for r in rows if r["mean_ic"] is not None]
    values = np.array([r["mean_ic"] for r in scored], dtype=float)
    possible = np.array(
        [r["mean_ic"] for r in scored if not r["structurally_impossible"]], dtype=float
    )

    def summary(sample: np.ndarray) -> dict[str, Any]:
        if sample.size == 0:
            return {"paths": 0}
        return {
            "paths": int(sample.size),
            "mean_ic": round(float(sample.mean()), 6),
            "median_ic": round(float(np.median(sample)), 6),
            "sd_ic": round(float(sample.std(ddof=1)) if sample.size > 1 else 0.0, 6),
            "min_ic": round(float(sample.min()), 6),
            "max_ic": round(float(sample.max()), 6),
            "share_positive": round(float((sample > 0).mean()), 4),
        }

    return {
        "scheme": "cpcv_robustness_distribution",
        "model_id": scorer.model_id,
        "horizon": horizon,
        "n_groups": n_groups,
        "test_groups": test_groups,
        "embargo_sessions": embargo,
        "purge_sessions": horizon,
        "configurations": 1,
        "pbo": None,
        "pbo_unavailable_reason": (
            "PBO ranks candidate configurations within a split; it is undefined for a "
            "single configuration. Use run_pbo with a configuration set."
        ),
        "all_paths": summary(values),
        "structurally_possible_paths": summary(possible),
        "paths_detail": rows,
        "interpretation_limit": (
            "Estimates the overfitting probability of this configuration, not the "
            "deployability of the strategy. Recombination mixes the administrative "
            "price-floor era into training sets that could not have existed."
        ),
    }


def probability_of_backtest_overfitting(
    is_matrix: np.ndarray, oos_matrix: np.ndarray
) -> dict[str, Any]:
    """PBO from paired in-sample / out-of-sample performance over configurations.

    `is_matrix` and `oos_matrix` are (splits x configurations). For each split the
    in-sample best configuration is selected, its out-of-sample relative rank omega is
    taken among that split's configurations, and PBO is the share of splits whose
    logit(omega) is below zero -- that is, where the selected configuration lands below
    the out-of-sample median. A PBO near 0.5 means selection carries no information.
    """
    if is_matrix.shape != oos_matrix.shape:
        raise ValueError("in-sample and out-of-sample matrices must have the same shape")
    splits, configs = is_matrix.shape
    if configs < 2:
        raise ValueError("PBO requires at least two configurations to rank")

    logits: list[float] = []
    selected_ranks: list[float] = []
    for s in range(splits):
        is_row, oos_row = is_matrix[s], oos_matrix[s]
        if np.isnan(is_row).all() or np.isnan(oos_row).all():
            continue
        best = int(np.nanargmax(is_row))
        valid = ~np.isnan(oos_row)
        if valid.sum() < 2 or np.isnan(oos_row[best]):
            continue
        # Relative rank in (0, 1); 1 is best out of sample.
        rank = float((oos_row[valid] < oos_row[best]).sum()) / float(valid.sum() - 1)
        omega = min(max(rank, 1.0 / (2.0 * valid.sum())), 1.0 - 1.0 / (2.0 * valid.sum()))
        logits.append(math.log(omega / (1.0 - omega)))
        selected_ranks.append(rank)

    if not logits:
        return {"pbo": None, "reason": "no split produced comparable performance"}
    array = np.array(logits, dtype=float)
    return {
        "pbo": round(float((array < 0).mean()), 4),
        "splits_used": int(array.size),
        "configurations": int(configs),
        "median_logit": round(float(np.median(array)), 4),
        "mean_selected_oos_rank": round(float(np.mean(selected_ranks)), 4),
    }


def run_pbo(
    frame: pd.DataFrame,
    scorers: Sequence[Scorer],
    *,
    horizon: int,
    n_groups: int = PROTOCOL_N_GROUPS,
    test_groups: int = PBO_TEST_GROUPS,
    embargo: int = C.EMBARGO_SESSIONS,
) -> dict[str, Any]:
    """CSCV over equal halves, scoring every configuration on both sides of each split.

    In-sample performance is measured on the training half the configuration was fitted
    on, which is what makes the selection step in PBO the same selection a researcher
    would actually have made.
    """
    if len(scorers) < 2:
        raise ValueError("PBO requires at least two configurations")
    paths = cpcv_paths(frame, n_groups=n_groups, test_groups=test_groups)
    is_rows: list[list[float]] = []
    oos_rows: list[list[float]] = []
    for path in paths:
        train, test = slice_path(frame, path, horizon, embargo=embargo)
        is_row: list[float] = []
        oos_row: list[float] = []
        for scorer in scorers:
            oos = _path_ic(scorer, train, test, horizon)
            # Scorer is now fitted on `train`; score it there for the in-sample leg.
            fit_rows = modelling_rows(train, horizon)
            try:
                scored = fit_rows.assign(_score=np.asarray(scorer.score(fit_rows), dtype=float))
                ic_is = M.daily_ic(scored, "_score", f"y_rank_{horizon}")
                in_sample = float(ic_is.mean()) if len(ic_is) else math.nan
            except Exception:  # noqa: BLE001 - an unfittable split is NaN, not a crash
                in_sample = math.nan
            is_row.append(in_sample if oos is not None else math.nan)
            oos_row.append(math.nan if oos is None else oos)
        is_rows.append(is_row)
        oos_rows.append(oos_row)

    result = probability_of_backtest_overfitting(
        np.array(is_rows, dtype=float), np.array(oos_rows, dtype=float)
    )
    return {
        "scheme": "cscv_probability_of_backtest_overfitting",
        "horizon": horizon,
        "n_groups": n_groups,
        "test_groups": test_groups,
        "embargo_sessions": embargo,
        "purge_sessions": horizon,
        "model_ids": [s.model_id for s in scorers],
        "splits": len(paths),
        **result,
    }
