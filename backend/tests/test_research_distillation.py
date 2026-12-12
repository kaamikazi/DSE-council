"""Leakage and correctness tests for the cross-sectional research pipeline.

The leakage tests matter more than the model tests. A model that is wrong is visible
in its metrics; a model that leaks looks excellent. Phase 1 produced a mean IC of
+0.117 with t = 5.7, which is strong enough that it must be shown NOT to be leakage
before it is reported.

These use a deterministic synthetic panel where the truth is known, plus a small set
of checks against the real panel that are skipped when the dataset is absent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.research.distillation import (
    censoring,
    cpcv,
    dataset,
    features,
    labels,
    models,
    registry,
    splits,
)
from app.research.distillation import (
    config as C,
)
from app.research.distillation import (
    metrics as M,
)
from app.research.distillation import (
    panel as P,
)

REAL_PANEL = C.PANEL_CSV.exists()
requires_panel = pytest.mark.skipif(not REAL_PANEL, reason="research panel CSV not available")


# --------------------------------------------------------------------------------
# Synthetic panel: 60 tickers, 900 sessions, a known injected signal.
# --------------------------------------------------------------------------------
def _synthetic(
    n_tickers: int = 60, n_sessions: int = 1800, seed: int = 7, start: str = "2012-01-03"
) -> pd.DataFrame:
    """Synthetic panel long enough to generate walk-forward folds.

    `splits.walk_forward` requires MIN_TRAIN_SESSIONS = 750 sessions before the first
    validation year. An earlier version of this fixture started in 2015 with 900
    sessions, which left ~520 training sessions and produced ZERO folds -- so the
    shuffle-null test below passed vacuously while testing nothing. Any test that
    needs folds must therefore assert that it got some.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_sessions)
    rows = []
    for t in range(n_tickers):
        vol = 0.01 + 0.03 * rng.random()
        price = 50.0 + 100.0 * rng.random()
        for i, date in enumerate(dates):
            step = rng.normal(0.0, vol)
            price = max(1.0, price * (1.0 + step))
            rows.append(
                {
                    "Date": date,
                    "Ticker": f"T{t:03d}",
                    "Open": price * (1.0 + rng.normal(0, vol / 4)),
                    "High": price * (1.0 + abs(rng.normal(0, vol / 2))),
                    "Low": price * (1.0 - abs(rng.normal(0, vol / 2))),
                    "Close": price,
                    "Volume": 1e6 + 1e6 * rng.random(),
                    "ord": i,
                }
            )
    frame = pd.DataFrame(rows).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    frame = censoring.add_censoring(frame)
    frame["taka"] = frame.Close * frame.Volume
    frame["adv20"] = frame.groupby("Ticker", sort=False).taka.transform(
        lambda s: s.rolling(20, min_periods=15).mean()
    )
    frame["eligible"] = frame.groupby("Ticker", sort=False).cumcount() >= 130
    market = pd.DataFrame(
        {"Date": dates, "mkt_ret": 0.0, "mkt_vol_20": 0.01, "mkt_mom_60": 0.0, "mkt_dd": 0.0}
    )
    frame = features.build(frame, market)
    frame = features.rank_within_date(frame)
    frame = labels.add_forward(frame, (5, 20), closure_ords=[])
    frame["era"] = "E_synthetic"
    frame["year"] = frame.Date.dt.year
    frame["features_complete"] = frame[features.ranked_names()].notna().all(axis=1)
    return frame


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    return _synthetic()


# --------------------------------------------------------------------------------
# 1. Feature look-ahead
# --------------------------------------------------------------------------------
def test_feature_lookahead_zero() -> None:
    """The single most important test: perturbing the future must not move the past.

    Rebuild the panel with every bar after a cut session multiplied by 3 and assert
    that features at or before the cut are bit-identical.
    """
    base = _synthetic(n_tickers=20, n_sessions=400, seed=11)

    raw = base[["Date", "Ticker", "ord", "Open", "High", "Low", "Close", "Volume"]].copy()
    cut = int(raw["ord"].max()) - 50
    future = raw["ord"] > cut
    for column in ("Open", "High", "Low", "Close"):
        raw.loc[future, column] = raw.loc[future, column] * 3.0
    raw.loc[future, "Volume"] = raw.loc[future, "Volume"] * 7.0

    perturbed = censoring.add_censoring(raw.sort_values(["Ticker", "Date"]).reset_index(drop=True))
    perturbed["taka"] = perturbed.Close * perturbed.Volume
    perturbed["adv20"] = perturbed.groupby("Ticker", sort=False).taka.transform(
        lambda s: s.rolling(20, min_periods=15).mean()
    )
    perturbed["eligible"] = perturbed.groupby("Ticker", sort=False).cumcount() >= 130
    dates = pd.DatetimeIndex(sorted(raw.Date.unique()))
    market = pd.DataFrame(
        {"Date": dates, "mkt_ret": 0.0, "mkt_vol_20": 0.01, "mkt_mom_60": 0.0, "mkt_dd": 0.0}
    )
    perturbed = features.build(perturbed, market)

    key = ["Ticker", "ord"]
    left = base[base["ord"] <= cut].set_index(key)[features.FEATURES].sort_index()
    right = perturbed[perturbed["ord"] <= cut].set_index(key)[features.FEATURES].sort_index()
    assert left.shape == right.shape
    for column in features.FEATURES:
        a, b = left[column].to_numpy(), right[column].to_numpy()
        both_nan = np.isnan(a) & np.isnan(b)
        assert np.array_equal(both_nan, np.isnan(a) | np.isnan(b)), f"{column}: NaN pattern changed"
        assert np.allclose(a[~both_nan], b[~both_nan], rtol=0, atol=0), f"{column}: future leaked into past"


def test_rank_invariance_to_monotone_transform(synthetic: pd.DataFrame) -> None:
    """A monotone transform of a raw feature must leave its ranked version unchanged."""
    frame = synthetic.copy()
    frame["vol_20"] = np.expm1(frame.vol_20 * 3.0)  # strictly increasing
    reranked = features.rank_within_date(frame, ["vol_20"])
    original = synthetic.loc[synthetic.eligible, "r_vol_20"].to_numpy()
    new = reranked.loc[reranked.eligible, "r_vol_20"].to_numpy()
    mask = ~np.isnan(original) & ~np.isnan(new)
    assert np.allclose(original[mask], new[mask])


# --------------------------------------------------------------------------------
# 2. Labels
# --------------------------------------------------------------------------------
def test_forward_label_uses_sessions_not_rows() -> None:
    """A ticker suspended over the horizon must get no label, never a stale one."""
    dates = pd.bdate_range("2020-01-01", periods=40)
    rows = []
    for i, date in enumerate(dates):
        # T001 is absent for sessions 10..29: a 20-session suspension.
        for ticker in ("T000", "T001"):
            if ticker == "T001" and 10 <= i < 30:
                continue
            rows.append(
                {
                    "Date": date, "Ticker": ticker, "ord": i,
                    "Open": 100.0, "High": 101.0, "Low": 99.0,
                    "Close": 100.0 + i, "Volume": 1e6,
                    "ret_1": 0.01, "eligible": True,
                }
            )
    frame = pd.DataFrame(rows).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    out = labels.add_forward(frame, (20,), closure_ords=[])

    suspended = out[(out.Ticker == "T001") & (out["ord"] == 5)]
    assert not bool(suspended.valid_20.iloc[0]), "label survived a 20-session suspension"
    healthy = out[(out.Ticker == "T000") & (out["ord"] == 5)]
    assert bool(healthy.valid_20.iloc[0])
    assert np.isclose(float(healthy.fwd_20.iloc[0]), (100.0 + 25) / (100.0 + 5) - 1.0)


def test_label_refuses_to_span_closure() -> None:
    """No label may cross the 2020 market closure boundary."""
    dates = pd.bdate_range("2020-01-01", periods=60)
    rows = [
        {
            "Date": date, "Ticker": "T000", "ord": i,
            "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0 + i,
            "Volume": 1e6, "ret_1": 0.0, "eligible": True,
        }
        for i, date in enumerate(dates)
    ]
    frame = pd.DataFrame(rows)
    out = labels.add_forward(frame, (20,), closure_ords=[30])
    assert not out[out["ord"] == 20].valid_20.iloc[0]  # 20 -> 40 crosses 30
    assert out[out["ord"] == 35].valid_20.iloc[0]  # entirely after the boundary
    assert bool(out[out["ord"] == 20].spans_closure_20.iloc[0])


# --------------------------------------------------------------------------------
# 3. Splits, purge, embargo, holdout
# --------------------------------------------------------------------------------
@requires_panel
def test_holdout_boundary_is_immutable() -> None:
    assert C.HOLDOUT_START == "2024-02-01"
    assert C.DEVELOPMENT_END == "2023-12-31"


def test_walk_forward_raises_on_holdout_breach() -> None:
    """A fold that would reach the holdout must raise, not be silently trimmed."""
    dates = pd.bdate_range("2012-10-01", "2025-06-30")
    frame = pd.DataFrame({"Date": dates, "ord": np.arange(len(dates))})
    frame["Ticker"] = "T000"
    with pytest.raises(splits.HoldoutBreach):
        splits.walk_forward(frame, horizon=20)


def test_purge_removes_overlapping_training_labels() -> None:
    """No surviving training label may reach into the validation period."""
    dates = pd.bdate_range("2012-10-01", "2023-12-29")
    frame = pd.DataFrame({"Date": dates, "ord": np.arange(len(dates))})
    frame["Ticker"] = "T000"
    folds = splits.walk_forward(frame, horizon=20)
    assert folds, "no folds generated"
    for fold in folds:
        train, validate = splits.slice_fold(frame, fold, horizon=20)
        if train.empty or validate.empty:
            continue
        validate_start_ord = int(validate["ord"].min())
        assert int((train["ord"] + 20).max()) < validate_start_ord
        gap = validate_start_ord - int(train["ord"].max())
        assert gap >= C.EMBARGO_SESSIONS, f"{fold.fold_id}: embargo gap only {gap} sessions"


def test_splits_are_by_date_not_observation() -> None:
    """All names on a date fall on one side of the split."""
    base = _synthetic(n_tickers=30, n_sessions=1500, seed=5)
    rows = base[base.eligible & base.features_complete & base.valid_20]
    folds = splits.walk_forward(rows, horizon=20, first_validate_year=2017)
    assert folds, "no folds generated; the fixture is too short to test anything"
    for fold in folds:
        train, validate = splits.slice_fold(rows, fold, horizon=20)
        overlap = set(train.Date.unique()) & set(validate.Date.unique())
        assert not overlap, f"{fold.fold_id}: {len(overlap)} dates on both sides"


# --------------------------------------------------------------------------------
# 4. The shuffle null: catches leakage no structural test can see
# --------------------------------------------------------------------------------
def test_shuffle_null_destroys_ridge_edge(synthetic: pd.DataFrame) -> None:
    """Permuting labels within date must drive out-of-sample IC to zero.

    If an edge survives this, the pipeline is reading the label through some channel
    other than the features, and every reported number is void.
    """
    pytest.importorskip("sklearn", reason="install the research ML dependencies")
    rows = synthetic[synthetic.eligible & synthetic.features_complete & synthetic.valid_20].copy()
    folds = splits.walk_forward(rows, horizon=20, first_validate_year=2017)
    assert folds

    rng = np.random.default_rng(3)
    shuffled = rows.copy()
    for column in ("fwd_20", "y_rank_20", "grade_20"):
        shuffled[column] = shuffled.groupby("Date", sort=False)[column].transform(
            lambda s: s.to_numpy()[rng.permutation(len(s))]
        )

    scorer = models.Ridge()
    pieces = []
    for fold in folds:
        train, validate = splits.slice_fold(shuffled, fold, horizon=20)
        if len(train) < 2000 or len(validate) < 200:
            continue
        scorer.fit(train, 20)
        part = validate[["Date", "fwd_20"]].copy()
        part["score"] = scorer.score(validate)
        pieces.append(part)
    assert pieces, "shuffle test produced no folds"

    scored = pd.concat(pieces, ignore_index=True)
    ic = M.daily_ic(scored, "score", "fwd_20")
    summary = M.ic_summary(ic, 20)
    assert abs(summary["t_stat"]) < 3.0, f"edge survived label shuffle: {summary}"


# --------------------------------------------------------------------------------
# 5. Metrics honesty
# --------------------------------------------------------------------------------
def test_t_stat_uses_independent_periods() -> None:
    """t must be computed on n_dates / h, not on the number of stock-days."""
    ic = pd.Series(np.full(400, 0.05))
    ic.index = pd.bdate_range("2015-01-01", periods=400)
    at_1 = M.ic_summary(ic, 1)
    at_20 = M.ic_summary(ic, 20)
    assert at_1["n_independent_periods"] == 400
    assert at_20["n_independent_periods"] == 20
    assert at_1["mean_ic"] == at_20["mean_ic"]


def test_zero_signal_has_no_information(synthetic: pd.DataFrame) -> None:
    rows = synthetic[synthetic.eligible & synthetic.valid_20].copy()
    rows["score"] = models.ZeroSignal().score(rows)
    ic = M.daily_ic(rows, "score", "fwd_20")
    assert abs(M.ic_summary(ic, 20)["t_stat"]) < 3.0


def test_deflated_sharpe_falls_as_trials_rise() -> None:
    """More trials must deflate a given Sharpe.

    Tested at Sharpe 0.3: at 1.0 both ends saturate at DSR 1.0 and the test is
    vacuous, which is how the first version of it failed.
    """
    few = M.deflated_sharpe(0.3, n_trials=2, n_periods=100)
    many = M.deflated_sharpe(0.3, n_trials=200, n_periods=100)
    assert few["dsr"] > many["dsr"]
    assert many["expected_max_sharpe_under_null"] > few["expected_max_sharpe_under_null"]


# --------------------------------------------------------------------------------
# 6. Censoring and bands
# --------------------------------------------------------------------------------
def test_band_limit_follows_measured_tiers() -> None:
    prices = pd.Series([50.0, 150.0, 300.0, 700.0, 1500.0])
    limits = censoring.band_limit(prices).to_numpy()
    assert np.allclose(limits, [0.10, 0.10, 0.0875, 0.075, 0.0625])


def test_censoring_flags_zero_and_lock() -> None:
    frame = pd.DataFrame(
        {
            "Date": pd.bdate_range("2020-01-01", periods=3).tolist() * 1,
            "Ticker": ["T000"] * 3,
            "ord": [0, 1, 2],
            "Open": [100.0, 100.0, 100.0],
            "High": [101.0, 100.0, 112.0],
            "Low": [99.0, 100.0, 99.0],
            "Close": [100.0, 100.0, 111.0],
            "Volume": [1e6] * 3,
        }
    )
    out = censoring.add_censoring(frame)
    assert bool(out.c_zero.iloc[1]) and bool(out.c_lock.iloc[1])
    assert bool(out.c_band.iloc[2]), "an 11% move on a 100 BDT stock must flag the 10% tier"


def test_admin_state_marks_floor_and_closure() -> None:
    dates = pd.Series(pd.to_datetime(["2019-06-01", "2020-04-15", "2023-03-01", "2023-12-15", "2025-01-02"]))
    states = censoring.admin_state(dates).tolist()
    assert states == ["normal", "closure", "floor", "floor_unwind", "normal"]


# --------------------------------------------------------------------------------
# 7. Real-panel invariants
# --------------------------------------------------------------------------------
@requires_panel
def test_real_panel_invariants() -> None:
    frame, manifest = dataset.load_panel()
    assert manifest.duplicate_keys == 0
    assert manifest.nulls == 0
    assert manifest.rows == C.EXPECTED_PANEL_ROWS
    assert manifest.sessions == C.EXPECTED_PANEL_SESSIONS
    assert manifest.first_date == "2012-10-01"


@requires_panel
def test_load_panel_rejects_the_duplicate_heavy_file(tmp_path) -> None:
    """The 1999-2025 file has 68,739 duplicate keys and must be refused."""
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "Date,Ticker,Open,High,Low,Close,Volume\n"
        "2020-01-01,AAA,1,1,1,1,1\n"
        "2020-01-01,AAA,1,1,1,2,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        dataset.load_panel(bad)


@requires_panel
def test_development_frame_excludes_holdout() -> None:
    frame, _ = P.build()
    dev = P.development(frame)
    assert dev.Date.max() <= pd.Timestamp(C.DEVELOPMENT_END)
    assert len(P.holdout(frame)) > 0  # the holdout exists, it is simply not used


@requires_panel
def test_real_panel_shuffle_null_destroys_the_edge() -> None:
    """The decisive leakage test. Takes about a minute; left unmarked deliberately,
    because a leakage check that only runs when someone opts in does not protect
    anything. (`--strict-markers` is on in pyproject.toml, so a new marker would have
    to be registered there, and this test is worth its minute on every run.)

    The synthetic shuffle test above proves the pipeline does not fabricate signal
    from random data. It CANNOT validate the real panel's measured IC, because the
    synthetic panel has no signal to destroy. This one can: it permutes the real
    panel's labels within each date and asserts that the walk-forward edge collapses.

    Measured 2026-11-29 at h=20 over 7 folds, 1,334 validation dates, 66 independent
    periods:
        ridge   real +0.1167 (t=5.70)  ->  shuffled -0.0036 (t=-0.33)
        low-vol real +0.0970 (t=4.15)  ->  shuffled +0.0014 (t=+0.12)
    """
    full, _ = P.build()
    rows = P.modelling_rows(P.development(full), 20)
    folds = splits.walk_forward(rows, 20)
    assert folds

    def oos(frame: pd.DataFrame, scorer: models.Scorer) -> dict:
        parts = []
        for fold in folds:
            train, validate = splits.slice_fold(frame, fold, 20)
            train = train[train.valid_20 & ~train.censored]
            validate = validate[validate.valid_20 & ~validate.censored]
            if len(train) < 5000 or len(validate) < 500:
                continue
            scorer.fit(train, 20)
            part = validate[["Date", "fwd_20"]].copy()
            part["score"] = scorer.score(validate)
            parts.append(part)
        scored = pd.concat(parts, ignore_index=True)
        return M.ic_summary(M.daily_ic(scored, "score", "fwd_20"), 20)

    real = oos(rows, models.Ridge())
    assert real["t_stat"] > 3.0, f"expected a real edge to shuffle away, got {real}"

    rng = np.random.default_rng(3)
    shuffled = rows.copy()
    for column in ("fwd_20", "y_rank_20", "grade_20"):
        shuffled[column] = shuffled.groupby("Date", sort=False)[column].transform(
            lambda s: s.to_numpy()[rng.permutation(len(s))]
        )
    permuted = oos(shuffled, models.Ridge())
    assert abs(permuted["t_stat"]) < 2.0, f"edge survived label shuffle on the real panel: {permuted}"
    assert abs(permuted["mean_ic"]) < 0.02


@requires_panel
def test_closure_boundary_detected_in_real_panel() -> None:
    raw, _ = dataset.load_panel()
    sessions = dataset.session_index(raw)
    boundaries = dataset.closure_boundary_ords(raw)
    assert len(boundaries) == 1
    # The last session before the shutdown, and the first session after it. The gap
    # between these two dates is the 66-day closure.
    assert str(sessions.index[boundaries[0]].date()) == "2020-03-25"
    assert str(sessions.index[boundaries[0] + 1].date()) == "2020-05-31"


def test_constant_rank_column_cannot_affect_a_ridge_prediction() -> None:
    """Why dropping the three market-state features was a correction, not a trial.

    A market-level series takes one value per date, so every name ties on it and
    `add_ranks` maps the whole column to exactly 0.5. Ridge penalises coefficients
    but not the intercept, so a constant column's contribution is absorbed by the
    intercept at zero penalty cost: its coefficient is exactly zero and predictions
    are identical with and without it. This is a property of the estimator, proved
    here on a synthetic design so it needs no fit on the research panel.
    """
    pytest.importorskip("sklearn", reason="install the research ML dependencies")
    from sklearn.linear_model import Ridge as SkRidge  # type: ignore[import-untyped]

    rng = np.random.default_rng(0)
    rows = 400
    live = rng.normal(size=(rows, 3))
    constant = np.full((rows, 1), 0.5)
    target = live @ np.array([1.5, -0.75, 0.25]) + rng.normal(scale=0.1, size=rows)

    with_constant = SkRidge(alpha=1.0, fit_intercept=True).fit(
        np.hstack([live, constant]), target
    )
    without = SkRidge(alpha=1.0, fit_intercept=True).fit(live, target)

    assert with_constant.coef_[-1] == pytest.approx(0.0, abs=1e-12)
    assert with_constant.coef_[:3] == pytest.approx(without.coef_, abs=1e-12)
    assert with_constant.predict(np.hstack([live, constant])) == pytest.approx(
        without.predict(live), abs=1e-12
    )


def test_market_state_features_are_no_longer_model_inputs() -> None:
    """The removal stays removed, and the live context features stay live."""
    for dead in ("mkt_vol_20", "mkt_mom_60", "mkt_dd"):
        assert dead not in features.FEATURES
        assert f"r_{dead}" not in features.ranked_names()
    assert features.CONTEXT == ["c_zero_share_20", "c_lock_share_20"]
    assert len(features.FEATURES) == 14
    assert sum(len(v) for v in features.FAMILIES.values()) == len(features.FEATURES)


def test_a_date_constant_column_ranks_to_exactly_one_half() -> None:
    """The mechanism behind the removal, on the real ranking helper."""
    dates = pd.to_datetime(["2020-01-01"] * 5 + ["2020-01-02"] * 5)
    frame = pd.DataFrame(
        {
            "Date": dates,
            "Ticker": [f"T{i}" for i in range(5)] * 2,
            "eligible": True,
            # Market-level: one value per date, so every name ties within the date.
            "flat": [7.0] * 5 + [9.0] * 5,
            "varying": [1.0, 2.0, 3.0, 4.0, 5.0] * 2,
        }
    )
    ranked = features.rank_within_date(frame, ["flat", "varying"])
    assert ranked["r_flat"].dropna().unique().tolist() == [0.5]
    assert sorted(ranked["r_varying"].dropna().unique().tolist()) == [0.0, 0.25, 0.5, 0.75, 1.0]


# --- CPCV and PBO (validation protocol section 6.4) -------------------------------


def test_date_blocks_are_contiguous_exhaustive_and_within_development(
    synthetic: pd.DataFrame,
) -> None:
    blocks = cpcv.date_blocks(synthetic, n_groups=8)
    assert len(blocks) == 8
    development_end = pd.Timestamp(C.DEVELOPMENT_END)
    for start, end in blocks:
        assert start <= end
        assert end <= development_end
    # Contiguous and ordered: each block starts after the previous one ends.
    for (_, prev_end), (next_start, _) in zip(blocks, blocks[1:], strict=False):
        assert next_start > prev_end


def test_cpcv_path_counts_follow_the_protocol_geometry(synthetic: pd.DataFrame) -> None:
    assert len(cpcv.cpcv_paths(synthetic, n_groups=8, test_groups=2)) == 28
    # PBO needs equal halves, which is a different and larger set.
    assert len(cpcv.cpcv_paths(synthetic, n_groups=8, test_groups=4)) == 70


def test_slice_path_purges_every_label_that_reaches_a_test_span(
    synthetic: pd.DataFrame,
) -> None:
    """The correctness core: no training label may overlap any test block."""
    horizon = 20
    paths = cpcv.cpcv_paths(synthetic, n_groups=8, test_groups=2)
    checked = 0
    for path in paths[:6]:
        train, test = cpcv.slice_path(synthetic, path, horizon, embargo=C.EMBARGO_SESSIONS)
        assert len(train) and len(test)
        test_ords = set(test["ord"].unique())
        train_ords = train["ord"].to_numpy()
        # No training row sits inside a test block.
        assert not (set(train_ords) & test_ords)
        for start, end in path.test_spans:
            span = synthetic.loc[synthetic.Date.between(start, end), "ord"]
            s_ord, e_ord = int(span.min()), int(span.max())
            # Purge: a label covering (t, t+h] must not reach the span.
            assert not ((train_ords < s_ord) & (train_ords + horizon >= s_ord)).any()
            # Embargo: nothing in the window just after the span.
            assert not ((train_ords > e_ord) & (train_ords <= e_ord + C.EMBARGO_SESSIONS)).any()
        checked += 1
    assert checked == 6


def test_cpcv_never_reaches_the_holdout(synthetic: pd.DataFrame) -> None:
    holdout = pd.Timestamp(C.HOLDOUT_START)
    for path in cpcv.cpcv_paths(synthetic, n_groups=8, test_groups=2):
        train, test = cpcv.slice_path(synthetic, path, 20)
        assert train.Date.max() < holdout
        assert test.Date.max() < holdout


def test_structurally_impossible_paths_are_flagged(synthetic: pd.DataFrame) -> None:
    paths = cpcv.cpcv_paths(synthetic, n_groups=8, test_groups=2)
    # Testing the first two blocks means every training block is later: impossible.
    earliest = next(p for p in paths if p.test_groups == (0, 1))
    assert earliest.structurally_impossible is True
    # Testing the last two blocks trains only on earlier data: a real history.
    latest = next(p for p in paths if p.test_groups == (6, 7))
    assert latest.structurally_impossible is False
    assert any(p.structurally_impossible for p in paths)
    assert any(not p.structurally_impossible for p in paths)


def test_pbo_is_undefined_for_a_single_configuration() -> None:
    with pytest.raises(ValueError, match="at least two configurations"):
        cpcv.probability_of_backtest_overfitting(
            np.zeros((5, 1)), np.zeros((5, 1))
        )


def test_pbo_is_near_one_half_when_selection_carries_no_information() -> None:
    rng = np.random.default_rng(11)
    in_sample = rng.normal(size=(200, 6))
    out_of_sample = rng.normal(size=(200, 6))  # independent of in-sample
    result = cpcv.probability_of_backtest_overfitting(in_sample, out_of_sample)
    assert result["splits_used"] == 200
    assert 0.35 <= float(result["pbo"]) <= 0.65


def test_pbo_is_low_when_one_configuration_is_genuinely_better() -> None:
    rng = np.random.default_rng(12)
    splits, configs = 200, 6
    edge = np.zeros(configs)
    edge[2] = 3.0  # configuration 2 is better both in and out of sample
    in_sample = rng.normal(size=(splits, configs)) + edge
    out_of_sample = rng.normal(size=(splits, configs)) + edge
    result = cpcv.probability_of_backtest_overfitting(in_sample, out_of_sample)
    assert float(result["pbo"]) < 0.15


def test_only_genuine_selections_deflate_the_sharpe_ratio() -> None:
    """Pins the trial basis the published DSR of 0.0063 was computed on.

    That figure used `n_trials: 36`, the ledger count when Phase 1b ran. Attribution
    regressions and robustness refits appended afterwards must not change it, or a rerun
    silently reports a worse DSR than the one in the write-up.
    """
    entries = registry.load()
    assert registry.selection_trial_count() == sum(
        1 for entry in entries if registry.is_selection_trial(entry)
    )
    selection_outcomes = {
        str(e.get("outcome", "")) for e in entries if registry.is_selection_trial(e)
    }
    assert selection_outcomes <= {"walk_forward_complete", "policy_sweep_cell", "phase3_walk_forward"}
    for excluded in (
        "attribution_analysis",
        "holdout_final_evaluation",
        "robustness_cpcv",
        "robustness_pbo",
        "robustness_paired_test",
    ):
        assert not registry.is_selection_trial({"outcome": excluded})
    # A robustness run appends entries without changing the selection basis.
    assert registry.trial_count() >= registry.selection_trial_count()


def test_paired_ic_test_separates_models_whose_marginal_intervals_overlap() -> None:
    """Why section 9 item 2 asks for a paired test rather than two marginal CIs.

    Both series share a large common market component, so their marginal spreads are
    wide and overlapping while the within-date difference is small, consistent and
    clearly non-zero. Differencing is what recovers the signal.
    """
    rng = np.random.default_rng(5)
    n = 400
    dates = pd.bdate_range("2015-01-01", periods=n)
    common = rng.normal(0.0, 0.20, size=n)  # market-wide, shared
    a = pd.Series(common + 0.02 + rng.normal(0.0, 0.01, size=n), index=dates)
    b = pd.Series(common + rng.normal(0.0, 0.01, size=n), index=dates)

    result = M.paired_ic_test(a, b, horizon=20, label_a="ridge", label_b="rule")
    assert result["n_dates"] == n
    assert result["mean_difference"] == pytest.approx(0.02, abs=0.004)
    # The paired comparison is decisive even though the marginals are not.
    assert abs(float(result["paired_t"])) > 10
    assert float(result["ic_correlation"]) > 0.9
    assert float(result["block_bootstrap"]["boot_lo"]) > 0.0
    marginal_sd = float(a.std(ddof=1))
    assert marginal_sd > 10 * float(result["sd_difference"])


def test_paired_ic_test_reports_insufficient_rather_than_guessing() -> None:
    short = pd.Series([0.1, 0.2, 0.3], index=pd.bdate_range("2015-01-01", periods=3))
    result = M.paired_ic_test(short, short, horizon=20)
    assert result["insufficient"] is True


def test_paired_ic_test_on_identical_series_shows_no_difference() -> None:
    """A model compared against itself must produce exactly zero, not noise."""
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2016-01-01", periods=300)
    series = pd.Series(rng.normal(0.05, 0.15, size=300), index=dates)
    result = M.paired_ic_test(series, series.copy(), horizon=20)
    assert result["mean_difference"] == pytest.approx(0.0, abs=1e-12)
    assert result["sd_difference"] == pytest.approx(0.0, abs=1e-12)
    assert result["paired_t"] == pytest.approx(0.0, abs=1e-12)
    assert float(result["ic_correlation"]) == pytest.approx(1.0, abs=1e-9)


def test_paired_ic_test_aligns_on_shared_dates_only() -> None:
    """Unequal date coverage must inner-join, never pad, or the pairing is fake."""
    a = pd.Series([0.1] * 200, index=pd.bdate_range("2016-01-01", periods=200))
    b = pd.Series([0.0] * 200, index=pd.bdate_range("2016-03-01", periods=200))
    shared = a.index.intersection(b.index)
    result = M.paired_ic_test(a, b, horizon=20)
    assert result["n_dates"] == len(shared)
    assert result["mean_difference"] == pytest.approx(0.1, abs=1e-12)
