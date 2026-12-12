"""Pillar 1 thesis extensions: Random Forest control, A20 dual-liquidity sensitivity,
SHAP interpretability, and the single pre-registered final holdout evaluation.

Strictly honors `docs/research/DSE_DISTILLATION_VALIDATION_PROTOCOL.md`:
  - Development ablations (RF, A20, SHAP) read `built.development()` ONLY.
  - Holdout evaluation (`run_final_holdout_once`) refuses to run more than once
    without explicit override and logs itself as `holdout_final_evaluation` in the ledger.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import shap
from sklearn.ensemble import RandomForestRegressor

from app.research.distillation import (
    config as C,
    features,
    metrics as M,
    models,
    panel as P,
    phase3_lupi,
    portfolio,
    registry,
    risk_free,
    splits,
)

POLITICAL_TRANSITION_DATE = "2024-08-11"  # Sarwar et al. (2026) D2a Chow-test date


@dataclass
class RandomForestRanker(models.Scorer):
    """E2c. Random Forest baseline bridging the thesis proposal (Krauss et al. 2017 / L10)."""

    n_estimators: int = 200
    max_depth: int = 8
    min_samples_leaf: int = 200
    max_features: str = "sqrt"
    feature_names: list[str] = field(default_factory=features.ranked_names)
    model_id: str = "E2c_random_forest"
    fits: bool = True
    _model: Any = None

    def fit(self, train: pd.DataFrame, horizon: int) -> None:
        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=C.SEED,
            n_jobs=1,
        )
        rf.fit(train[self.feature_names].to_numpy(), train[f"y_rank_{horizon}"].to_numpy())
        self._model = rf

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("RandomForestRanker.score called before fit")
        return np.asarray(self._model.predict(frame[self.feature_names].to_numpy()), dtype=float)


def _eval_scorer_walk_forward(
    dev: pd.DataFrame,
    full_panel: pd.DataFrame,
    scorer: models.Scorer,
    horizon: int,
    folds: list[splits.Fold],
) -> tuple[dict[str, Any], pd.DataFrame]:
    pieces: list[pd.DataFrame] = []
    for fold in folds:
        train, validate = splits.slice_fold(dev, fold, horizon)
        train = train[train["eligible"] & train["features_complete"] & train[f"valid_{horizon}"] & ~train["censored"]]
        validate = validate[validate["eligible"] & validate["features_complete"] & validate[f"valid_{horizon}"] & ~validate["censored"]]
        if len(train) < 5000 or len(validate) < 500:
            continue
        scorer.fit(train, horizon)
        scored = validate[["Date", "Ticker", "ord", "era", "year", f"fwd_{horizon}", f"y_rank_{horizon}"]].copy()
        scored["score"] = scorer.score(validate)
        scored["fold_id"] = fold.fold_id
        pieces.append(scored)

    scored_all = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    target = f"fwd_{horizon}"
    ic = M.daily_ic(scored_all, "score", target)
    pre = scored_all[scored_all["Date"] <= pd.Timestamp("2021-12-31")]
    ic_pre = M.daily_ic(pre, "score", target)

    port: dict[str, Any] = {}
    if horizon == C.HORIZON_EVALUATION and not scored_all.empty:
        sim_20 = portfolio.simulate(scored_all, full_panel)
        sim_60 = portfolio.simulate(scored_all, full_panel, rebalance=60, buffer_k=45)
        port = {
            "policy_20_15": sim_20.metrics,
            "policy_20_15_tv_rf": risk_free.evaluate_time_varying_excess(sim_20.periods, rebalance=20),
            "policy_60_45": sim_60.metrics,
            "policy_60_45_tv_rf": risk_free.evaluate_time_varying_excess(sim_60.periods, rebalance=60),
        }

    return {
        "model_id": scorer.model_id,
        "horizon": horizon,
        "ic_full": M.ic_summary(ic, horizon),
        "ic_pre_floor": M.ic_summary(ic_pre, horizon),
        "bootstrap_full": M.block_bootstrap_ci(ic, horizon),
        "by_era": M.stratify(scored_all, "score", target, horizon, "era").round(5).to_dict(orient="index"),
        "portfolio": port,
    }, scored_all


def run_development_extensions() -> dict[str, Any]:
    """Run Random Forest control, A20 dual-liquidity sensitivity, and SHAP attribution on development only."""
    full_frame, manifest = P.build()
    dev = P.development(full_frame)
    folds_h5 = splits.walk_forward(dev, C.HORIZON_SELECTION)
    folds_h20 = splits.walk_forward(dev, C.HORIZON_EVALUATION)

    # 1. Random Forest baseline (h=5 and h=20) — avoid duplicate ledger entries if already recorded
    existing_exps = {e.get("experiment_id") for e in registry.load()}
    rf_h5, _ = _eval_scorer_walk_forward(dev, full_frame, RandomForestRanker(), C.HORIZON_SELECTION, folds_h5)
    if "E2c_random_forest_h5" not in existing_exps:
        registry.record(
            experiment_id="E2c_random_forest_h5",
            model_id="E2c_random_forest",
            phase="phase4_extensions",
            horizon=C.HORIZON_SELECTION,
            config={"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 200},
            dataset_manifest=manifest,
            outcome="walk_forward_complete",
            metrics={"ic": rf_h5["ic_full"], "ic_pre_floor": rf_h5["ic_pre_floor"]},
            note="Proposal alignment control (Krauss et al. 2017 / L10)",
        )
    rf_h20, rf_scored_h20 = _eval_scorer_walk_forward(dev, full_frame, RandomForestRanker(), C.HORIZON_EVALUATION, folds_h20)
    if "E2c_random_forest_h20" not in existing_exps:
        registry.record(
            experiment_id="E2c_random_forest_h20",
            model_id="E2c_random_forest",
            phase="phase4_extensions",
            horizon=C.HORIZON_EVALUATION,
            config={"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 200},
            dataset_manifest=manifest,
            outcome="walk_forward_complete",
            metrics={"ic": rf_h20["ic_full"], "ic_pre_floor": rf_h20["ic_pre_floor"]},
            note="Proposal alignment control (Krauss et al. 2017 / L10)",
        )

    # Also evaluate time-varying Bangladesh risk-free rate on Phase 1's Ridge (20/15 and 60/45) for direct comparison.
    ridge_h20, ridge_scored_h20 = _eval_scorer_walk_forward(dev, full_frame, models.Ridge(), C.HORIZON_EVALUATION, folds_h20)
    lowvol_h20, _ = _eval_scorer_walk_forward(
        dev,
        full_frame,
        models.SingleFeatureRule(feature="r_vol_20", sign=-1.0, model_id="E1b_low_volatility"),
        C.HORIZON_EVALUATION,
        folds_h20,
    )

    # 2. A20 Dual Liquidity-Proxy Sensitivity (Lesmond L16, Bekaert L17, Ahn et al. L18)
    # Re-filter validation & simulation universe across liquidity definitions using the SAME fixed Ridge forecaster.
    a20_results: dict[str, Any] = {}
    scored_with_liq = ridge_scored_h20.merge(
        dev[["Date", "Ticker", "adv20", "zero_ret_share_20", "amihud_20", "r_amihud_20"]],
        on=["Date", "Ticker"],
        how="left",
    )
    liq_filters: dict[str, pd.Series] = {
        "adv_ge_5m_baseline": scored_with_liq["adv20"] >= 5_000_000.0,
        "adv_ge_10m_strict": scored_with_liq["adv20"] >= 10_000_000.0,
        "adv_ge_5m_and_zero_ret_le_15pct": (
            (scored_with_liq["adv20"] >= 5_000_000.0) & (scored_with_liq["zero_ret_share_20"] <= 0.15)
        ),
        "adv_ge_5m_and_amihud_bottom_75pct": (
            (scored_with_liq["adv20"] >= 5_000_000.0) & (scored_with_liq["r_amihud_20"] <= 0.75)
        ),
    }
    for fname, mask in liq_filters.items():
        sub = scored_with_liq[mask].copy()
        ic_sub = M.daily_ic(sub, "score", f"fwd_{C.HORIZON_EVALUATION}")
        ic_sub_pre = M.daily_ic(sub[sub["Date"] <= pd.Timestamp("2021-12-31")], "score", f"fwd_{C.HORIZON_EVALUATION}")
        sim_20 = portfolio.simulate(sub, full_frame)
        sim_60 = portfolio.simulate(sub, full_frame, rebalance=60, buffer_k=45)
        a20_results[fname] = {
            "median_names_per_date": int(sub.groupby("Date")["Ticker"].nunique().median()) if not sub.empty else 0,
            "ic_full": M.ic_summary(ic_sub, C.HORIZON_EVALUATION),
            "ic_pre_floor": M.ic_summary(ic_sub_pre, C.HORIZON_EVALUATION),
            "net_20_15_percent": sim_20.metrics.get("annualised_net_percent"),
            "net_60_45_percent": sim_60.metrics.get("annualised_net_percent"),
            "tv_rf_60_45": risk_free.evaluate_time_varying_excess(sim_60.periods, rebalance=60),
        }

    # Also test looser ADV >= 1M BDT by re-ranking raw features on the ADV >= 1M universe
    dev_adv1m = full_frame[
        (full_frame["Date"] <= pd.Timestamp(C.DEVELOPMENT_END))
        & (full_frame["adv20"] >= 1_000_000.0)
        & (full_frame["Close"] >= C.MIN_CLOSE_BDT)
        & (full_frame["history"] >= C.MIN_HISTORY_SESSIONS)
        & (~full_frame["c_band"])
    ].copy()
    dev_adv1m["eligible"] = True
    dev_adv1m = features.rank_within_date(dev_adv1m)
    ranked_cols = features.ranked_names()
    dev_adv1m = dev_adv1m.dropna(subset=ranked_cols + [f"fwd_{C.HORIZON_EVALUATION}"])
    # Recompute cross-sectional y_rank_20 on the looser ADV>=1M universe
    grp_1m = dev_adv1m.groupby("Date")[f"fwd_{C.HORIZON_EVALUATION}"]
    dev_adv1m[f"y_rank_{C.HORIZON_EVALUATION}"] = (grp_1m.rank(method="average") - 1.0) / np.maximum(
        1.0, grp_1m.transform("count") - 1.0
    )
    if not dev_adv1m.empty:
        pieces_1m: list[pd.DataFrame] = []
        for fold in folds_h20:
            if (dev_adv1m["Date"] == fold.validate_start).sum() == 0:
                continue
            tr, va = splits.slice_fold(dev_adv1m, fold, C.HORIZON_EVALUATION)
            tr = tr[~tr["censored"]]
            va = va[~va["censored"]]
            if len(tr) < 5000 or len(va) < 500:
                continue
            r_mod = models.Ridge()
            r_mod.fit(tr, C.HORIZON_EVALUATION)
            sc = va[["Date", "Ticker", "ord", "era", "year", f"fwd_{C.HORIZON_EVALUATION}"]].copy()
            sc["score"] = r_mod.score(va)
            pieces_1m.append(sc)
        if pieces_1m:
            sub1m = pd.concat(pieces_1m, ignore_index=True)
            ic_1m = M.daily_ic(sub1m, "score", f"fwd_{C.HORIZON_EVALUATION}")
            ic_1m_pre = M.daily_ic(sub1m[sub1m["Date"] <= pd.Timestamp("2021-12-31")], "score", f"fwd_{C.HORIZON_EVALUATION}")
            sim_20 = portfolio.simulate(sub1m, full_frame)
            sim_60 = portfolio.simulate(sub1m, full_frame, rebalance=60, buffer_k=45)
            a20_results["adv_ge_1m_loose"] = {
                "median_names_per_date": int(sub1m.groupby("Date")["Ticker"].nunique().median()),
                "ic_full": M.ic_summary(ic_1m, C.HORIZON_EVALUATION),
                "ic_pre_floor": M.ic_summary(ic_1m_pre, C.HORIZON_EVALUATION),
                "net_20_15_percent": sim_20.metrics.get("annualised_net_percent"),
                "net_60_45_percent": sim_60.metrics.get("annualised_net_percent"),
                "tv_rf_60_45": risk_free.evaluate_time_varying_excess(sim_60.periods, rebalance=60),
            }

    registry.record(
        experiment_id="A20_dual_liquidity_sensitivity",
        model_id="E2a_ridge",
        phase="phase4_extensions",
        horizon=C.HORIZON_EVALUATION,
        config={"filters": list(a20_results.keys())},
        dataset_manifest=manifest,
        outcome="robustness_a20_liquidity",
        metrics={k: v["ic_pre_floor"]["mean_ic"] for k, v in a20_results.items()},
    )

    # 3. SHAP Interpretability (Lundberg & Lee 2017 / L33) on the final development fold
    feat_names = features.ranked_names()
    last_fold = folds_h20[-1]
    tr_last, va_last = splits.slice_fold(dev, last_fold, C.HORIZON_EVALUATION)
    tr_last = tr_last[tr_last["eligible"] & tr_last["features_complete"] & tr_last[f"valid_{C.HORIZON_EVALUATION}"] & ~tr_last["censored"]]
    va_last = va_last[va_last["eligible"] & va_last["features_complete"] & va_last[f"valid_{C.HORIZON_EVALUATION}"] & ~va_last["censored"]]

    rng = np.random.default_rng(C.SEED)
    bg_idx = rng.choice(len(tr_last), size=min(1000, len(tr_last)), replace=False)
    ev_idx = rng.choice(len(va_last), size=min(2000, len(va_last)), replace=False)
    x_bg = tr_last[feat_names].to_numpy()[bg_idx]
    x_ev = va_last[feat_names].to_numpy()[ev_idx]

    # Ridge LinearExplainer SHAP
    ridge_m = models.Ridge()
    ridge_m.fit(tr_last, C.HORIZON_EVALUATION)
    lin_exp = shap.LinearExplainer(ridge_m._model, x_bg)
    shap_ridge = np.asarray(lin_exp.shap_values(x_ev), dtype=float)
    ridge_shap_summary = [
        {
            "feature": f,
            "mean_abs_shap": round(float(np.mean(np.abs(shap_ridge[:, i]))), 6),
            "coefficient": round(float(ridge_m._model.coef_[i]), 5),
        }
        for i, f in enumerate(feat_names)
    ]
    ridge_shap_summary.sort(key=lambda d: -cast(float, d["mean_abs_shap"]))

    # LightGBM TreeExplainer SHAP
    lgb_m = models.LgbmRank()
    lgb_m.fit(tr_last, C.HORIZON_EVALUATION)
    tree_exp = shap.TreeExplainer(lgb_m._model)
    shap_lgb = np.asarray(tree_exp.shap_values(x_ev), dtype=float)
    lgb_shap_summary = [
        {
            "feature": f,
            "mean_abs_shap": round(float(np.mean(np.abs(shap_lgb[:, i]))), 6),
        }
        for i, f in enumerate(feat_names)
    ]
    lgb_shap_summary.sort(key=lambda d: -cast(float, d["mean_abs_shap"]))

    out = {
        "random_forest_h5": rf_h5,
        "random_forest_h20": rf_h20,
        "ridge_h20_with_tv_rf": ridge_h20,
        "lowvol_h20_with_tv_rf": lowvol_h20,
        "a20_dual_liquidity_sensitivity": a20_results,
        "shap_attribution": {
            "fold_used": last_fold.fold_id,
            "n_eval_sample": len(x_ev),
            "ridge_linear_shap": ridge_shap_summary,
            "lgbm_tree_shap": lgb_shap_summary,
        },
        "selection_trial_count": registry.selection_trial_count(),
    }
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "phase4_extensions_report.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8"
    )
    return out


def run_final_holdout_once() -> dict[str, Any]:
    """Execute the SINGLE pre-registered final holdout evaluation (2024-02-01 -> 2026-01-22).

    Protocol section 7 permits at most 3 holdout evaluations across the whole programme;
    this function refuses to run if a holdout evaluation already exists in the ledger.
    """
    prior = registry.holdout_evaluations()
    if prior:
        raise RuntimeError(
            f"Holdout already evaluated ({len(prior)} entries in ledger). Refusing duplicate holdout touch."
        )

    full, manifest = P.build()
    horizon = C.HORIZON_EVALUATION
    holdout_start = pd.Timestamp(C.HOLDOUT_START)

    holdout_all = P.holdout(full)
    holdout_start_ord = int(holdout_all["ord"].min())

    # Strict purge + embargo before holdout_start (ord + horizon + embargo < holdout_start_ord)
    train_raw = P.development(full)
    safe_train = train_raw[(train_raw["ord"] + horizon) < holdout_start_ord].copy()
    train_end_ord = int(safe_train["ord"].max())
    assert train_end_ord < holdout_start_ord - horizon, "Holdout purge violated!"

    train_uncens = safe_train[
        safe_train["eligible"] & safe_train["features_complete"] & safe_train[f"valid_{horizon}"] & ~safe_train["censored"]
    ].copy()
    holdout_eval = holdout_all[
        holdout_all["eligible"] & holdout_all["features_complete"] & holdout_all[f"valid_{horizon}"] & ~holdout_all["censored"]
    ].copy()

    # Equal-weight investable universe buy-and-hold benchmark over the exact same holdout dates
    eval_scorers: list[models.Scorer] = [
        models.SingleFeatureRule(feature="r_vol_20", sign=-1.0, model_id="E1b_low_volatility"),
        models.Ridge(),
        models.LgbmRank(),
        RandomForestRanker(),
    ]

    n_sel_trials = registry.selection_trial_count()
    models_out: dict[str, Any] = {}
    scored_frames: dict[str, pd.DataFrame] = {}

    for sc in eval_scorers:
        sc.fit(train_uncens, horizon)
        scored = holdout_eval[["Date", "Ticker", "ord", "era", "year", f"fwd_{horizon}", f"y_rank_{horizon}"]].copy()
        scored["score"] = sc.score(holdout_eval)
        scored_frames[sc.model_id] = scored

    # Also evaluate Phase 3 E8 LUPI Ridge on the exact same holdout (fitting T* strictly inside safe_train!)
    student_feats = features.ranked_names()
    priv_tr = phase3_lupi.build_privileged_train_frame(
        safe_train,
        horizon=horizon,
        train_end_ord=train_end_ord,
        validate_start_ord=holdout_start_ord,
    )
    t_fit = phase3_lupi.fit_privileged_teacher(priv_tr, horizon=horizon, student_features=student_feats)
    cens_tr = priv_tr[
        priv_tr["eligible"]
        & priv_tr["features_complete"]
        & priv_tr[f"valid_{horizon}"]
        & priv_tr["censored"]
        & priv_tr["z_within_firewall"]
    ].copy()
    if t_fit.model is not None and not cens_tr.empty:
        teacher_cols = list(student_feats) + list(phase3_lupi.PRIVILEGED_COLS)
        y_imp = np.clip(t_fit.model.predict(cens_tr[teacher_cols].to_numpy()), 0.0, 1.0)
        tx = np.vstack([train_uncens[student_feats].to_numpy(), cens_tr[student_feats].to_numpy()])
        ty = np.concatenate([train_uncens[f"y_rank_{horizon}"].to_numpy(), y_imp])
        td = np.concatenate([train_uncens["Date"].to_numpy(), cens_tr["Date"].to_numpy()])
        tw = np.concatenate([np.ones(len(train_uncens)), np.full(len(cens_tr), 0.5)])
        lupi_scores = phase3_lupi._fit_and_score_student(
            tx, ty, td, holdout_eval[student_feats].to_numpy(),
            student_kind="ridge", feature_names=student_feats, sample_weight=tw,
        )
        scored_lupi = holdout_eval[["Date", "Ticker", "ord", "era", "year", f"fwd_{horizon}", f"y_rank_{horizon}"]].copy()
        scored_lupi["score"] = lupi_scores
        scored_frames["E8_lupi_ridge"] = scored_lupi

    trans_date = pd.Timestamp(POLITICAL_TRANSITION_DATE)
    for mid, scored in scored_frames.items():
        target = f"fwd_{horizon}"
        ic_all = M.daily_ic(scored, "score", target)
        ic_pre_trans = M.daily_ic(scored[scored["Date"] < trans_date], "score", target)
        ic_post_trans = M.daily_ic(scored[scored["Date"] >= trans_date], "score", target)

        sim_20 = portfolio.simulate(scored, full)
        sim_60 = portfolio.simulate(scored, full, rebalance=60, buffer_k=45)
        tv_20 = risk_free.evaluate_time_varying_excess(sim_20.periods, rebalance=20)
        tv_60 = risk_free.evaluate_time_varying_excess(sim_60.periods, rebalance=60)

        dsr_60: dict[str, float] = {}
        if not sim_60.periods.empty and tv_60.get("time_varying_sharpe") is not None:
            rets = sim_60.periods["net_return"].to_numpy(dtype=float)
            skew_val = float(pd.Series(rets).skew()) if len(rets) > 3 else 0.0
            kurt_val = float(pd.Series(rets).kurt() + 3.0) if len(rets) > 3 else 3.0
            dsr_60 = M.deflated_sharpe(
                float(cast(float, tv_60["time_varying_sharpe"])),
                n_trials=n_sel_trials,
                n_periods=len(rets),
                skew=skew_val if np.isfinite(skew_val) else 0.0,
                kurtosis=kurt_val if np.isfinite(kurt_val) else 3.0,
            )
        models_out[mid] = {
            "ic_holdout": M.ic_summary(ic_all, horizon),
            "bootstrap_holdout": M.block_bootstrap_ci(ic_all, horizon),
            "ic_pre_aug2024_transition": M.ic_summary(ic_pre_trans, horizon),
            "ic_post_aug2024_transition": M.ic_summary(ic_post_trans, horizon),
            "deciles": M.decile_spread(scored, "score", target),
            "policy_20_15": sim_20.metrics,
            "policy_20_15_tv_tbill_rf": tv_20,
            "policy_60_45": sim_60.metrics,
            "policy_60_45_tv_tbill_rf": tv_60,
            "dsr_60_45": dsr_60,
        }

    # True equal-weight investable universe buy-and-hold reference over ALL eligible names per date
    ew_sim = portfolio.simulate_equal_weight_universe(
        holdout_eval, full, rebalance=60, fee_percent=0.0, slippage_percent=0.0
    )
    ew_tv_rf = risk_free.evaluate_time_varying_excess(ew_sim.periods, rebalance=60)

    trial = registry.record(
        experiment_id="final_holdout_2024_2026",
        model_id="pre_declared_suite",
        phase="holdout",
        horizon=horizon,
        config={
            "holdout_start": C.HOLDOUT_START,
            "holdout_end": str(holdout_eval["Date"].max().date()),
            "train_end_date": str(safe_train["Date"].max().date()),
            "purge_sessions": horizon,
            "models": list(models_out.keys()),
            "selection_trials_basis": n_sel_trials,
        },
        dataset_manifest=manifest,
        outcome="holdout_final_evaluation",
        metrics={k: v["ic_holdout"]["mean_ic"] for k, v in models_out.items()},
        note="Single pre-registered final holdout evaluation (#1 of 3 permitted). Never refitted.",
    )

    report = {
        "holdout_evaluation_number": len(registry.holdout_evaluations()),
        "trial": trial,
        "holdout_window": {
            "start": str(holdout_eval["Date"].min().date()),
            "end": str(holdout_eval["Date"].max().date()),
            "n_dates": int(holdout_eval["Date"].nunique()),
            "n_rows": int(len(holdout_eval)),
            "political_transition_split": POLITICAL_TRANSITION_DATE,
        },
        "selection_trials_basis": n_sel_trials,
        "equal_weight_universe_zero_cost_ref": {
            "metrics": ew_sim.metrics,
            "tv_tbill_rf": ew_tv_rf,
        },
        "models": models_out,
    }
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "final_holdout_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report


def recompute_holdout_equal_weight_ref_in_place() -> dict[str, Any]:
    """Patch ONLY `equal_weight_universe_zero_cost_ref` in final_holdout_report.json.

    HARD CONSTRAINT: NEVER calls `registry.record()` and NEVER modifies `trial_ledger.jsonl`.
    Replaces the buggy top_k=146 reference (which dropped 3 of 7 rebalances) with the true
    all-eligible-names equal-weight universe proxy over all 7 rebalance periods.
    """
    report_path = C.RESULTS_DIR / "final_holdout_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing holdout report at {report_path}")

    ledger_before = registry.trial_count()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    full, _ = P.build()
    horizon = C.HORIZON_EVALUATION
    holdout_all = P.holdout(full)
    holdout_eval = holdout_all[
        holdout_all["eligible"]
        & holdout_all["features_complete"]
        & holdout_all[f"valid_{horizon}"]
        & ~holdout_all["censored"]
    ].copy()

    ew_sim_60 = portfolio.simulate_equal_weight_universe(
        holdout_eval, full, rebalance=60, fee_percent=0.0, slippage_percent=0.0
    )
    ew_tv_60 = risk_free.evaluate_time_varying_excess(ew_sim_60.periods, rebalance=60)

    ew_sim_20 = portfolio.simulate_equal_weight_universe(
        holdout_eval, full, rebalance=20, fee_percent=0.0, slippage_percent=0.0
    )
    ew_tv_20 = risk_free.evaluate_time_varying_excess(ew_sim_20.periods, rebalance=20)

    old_ref = report.get("equal_weight_universe_zero_cost_ref")
    if "superseded_top_k_146_equal_weight_ref" not in report and old_ref is not None:
        report["superseded_top_k_146_equal_weight_ref"] = old_ref

    report["equal_weight_universe_zero_cost_ref"] = {
        "method": "all_eligible_names_per_date_no_top_k_truncation",
        "rebalance_60": {
            "metrics": ew_sim_60.metrics,
            "tv_tbill_rf": ew_tv_60,
        },
        "rebalance_20": {
            "metrics": ew_sim_20.metrics,
            "tv_tbill_rf": ew_tv_20,
        },
        "metrics": ew_sim_60.metrics,
        "tv_tbill_rf": ew_tv_60,
        "correction_note": (
            "Recomputed in place without touching trial_ledger.jsonl: prior top_k=146 proxy "
            "silently skipped 3 of 7 rebalance periods while annualizing over 420 sessions."
        ),
    }

    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    assert registry.trial_count() == ledger_before, "HARD CONSTRAINT VIOLATION: ledger mutated!"
    return cast(dict[str, Any], report["equal_weight_universe_zero_cost_ref"])


if __name__ == "__main__":
    print("=== Running Phase 4 Extensions (RF + A20 Dual Liquidity + SHAP + Time-Varying Rf) ===")
    ext = run_development_extensions()
    print("RF h5 IC full/pre:", ext["random_forest_h5"]["ic_full"]["mean_ic"], ext["random_forest_h5"]["ic_pre_floor"]["mean_ic"])
    print("RF h20 IC full/pre:", ext["random_forest_h20"]["ic_full"]["mean_ic"], ext["random_forest_h20"]["ic_pre_floor"]["mean_ic"])
    print("A20 pre-floor IC:", {k: v["ic_pre_floor"]["mean_ic"] for k, v in ext["a20_dual_liquidity_sensitivity"].items()})
    print("SHAP top 5 Ridge:", ext["shap_attribution"]["ridge_linear_shap"][:5])
    print("SHAP top 5 LGBM:", ext["shap_attribution"]["lgbm_tree_shap"][:5])

    print("\n=== Running Single Pre-Registered Final Holdout (2024-02-01 -> 2026-01-22) ===")
    ho = run_final_holdout_once()
    print("HOLDOUT COMPLETE! Eval #:", ho["holdout_evaluation_number"])
    for mid, data in ho["models"].items():
        ic_h = data["ic_holdout"]["mean_ic"]
        t_h = data["ic_holdout"]["t_stat"]
        pre_t = data["ic_pre_aug2024_transition"]["mean_ic"]
        post_t = data["ic_post_aug2024_transition"]["mean_ic"]
        net60 = data["policy_60_45"].get("annualised_net_percent")
        tvs60 = data["policy_60_45_tv_tbill_rf"].get("time_varying_sharpe")
        print(f"  {mid}: IC={ic_h:.4f} (t={t_h:.2f}) | pre-Aug24={pre_t:.4f} | post-Aug24={post_t:.4f} | net60={net60}% | tvSharpe60={tvs60}")

