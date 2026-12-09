"""Phase 3: Censored-label distillation under privileged information (LUPI).

Implements Generalized Distillation (Lopez-Paz, Bottou, Scholkopf & Vapnik, ICLR 2016)
under the four non-negotiable firewall rules in
`docs/research/DSE_DISTILLATION_VALIDATION_PROTOCOL.md` section 5:

  Rule 1 (Target only, never a feature):
      Privileged columns `z` and teacher `T*` outputs never enter any student FeatureFrame.
  Rule 2 (Refit inside every training fold; look-ahead terminates strictly BEFORE purge):
      Every privileged look-ahead observation at `ord + h + L` satisfies
      `ord + h + L <= train_end_ord` (strictly inside TR_k, never touching purge or VA_k).
  Rule 3 (Never applied outside training):
      Validation (VA_k) and holdout scoring use ONLY realised labels on uncensored rows.
  Rule 4 (Trained on uncensored, applied to censored):
      `T*` fits `(x, z) -> y_rank_h` strictly on uncensored training rows, then imputes
      latent rank targets for censored training rows whose privileged window stays inside TR_k.

Mandatory controls:
  - E6-ctrl: student trained with censored rows dropped (hard negative).
  - A18 privileged shuffle null: shuffles `T*` imputed targets within each date to verify
    zero leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from scipy import stats  # type: ignore[import-untyped]
from sklearn.linear_model import Ridge as SkRidge  # type: ignore[import-untyped]

from app.research.distillation import config as C
from app.research.distillation import features, metrics as M, panel as P, portfolio, registry, risk_free, splits

PRIVILEGED_LOOKAHEAD_L = 10  # post-horizon sessions strictly capped inside TR_k
PRIVILEGED_COLS: tuple[str, ...] = (
    "z_post_release_ret",
    "z_uncensored_peer_ret",
    "z_c_zero",
    "z_c_lock",
    "z_c_band",
    "z_window_lock_frac",
)
TRIAL_BUDGET_PHASE3 = 12


class PrivilegedFirewallViolation(RuntimeError):
    """Raised if any of the four Phase 3 firewall rules is breached."""


def assert_student_features_clean(feature_names: list[str]) -> None:
    overlap = set(feature_names) & set(PRIVILEGED_COLS)
    if overlap or any(name.startswith("z_") for name in feature_names):
        raise PrivilegedFirewallViolation(f"Privileged column leaked into student features: {overlap}")


def build_privileged_train_frame(
    train: pd.DataFrame,
    *,
    horizon: int,
    train_end_ord: int,
    validate_start_ord: int,
    lookahead_l: int = PRIVILEGED_LOOKAHEAD_L,
) -> pd.DataFrame:
    """Construct privileged features `z` strictly inside `TR_k` with firewall assertions.

    Every observation whose privileged post-release window (`ord + horizon + lookahead_l`)
    exceeds `train_end_ord` receives NaN for `z_post_release_ret` and is NOT imputed beyond
    the fold's safe boundary — guaranteeing Rule 2 (look-ahead terminates strictly BEFORE
    the purge gap).
    """
    if train_end_ord >= validate_start_ord - horizon:
        raise PrivilegedFirewallViolation(
            f"Rule 2 breach: train_end_ord={train_end_ord} reaches purge/validation "
            f"(validate_start_ord={validate_start_ord}, h={horizon})"
        )

    out = train.copy()
    # Close lookup restricted strictly to `train` (ord <= train_end_ord) -> impossible to peek into purge/VA_k.
    if int(out["ord"].max()) > train_end_ord:
        raise PrivilegedFirewallViolation("Rule 2 breach: training frame exceeds train_end_ord")

    closes = out[["Ticker", "ord", "Close"]].rename(
        columns={"ord": "post_ord", "Close": "post_close"}
    )
    probe = out[["Ticker", "ord"]].copy()
    probe["post_ord"] = probe["ord"] + horizon + lookahead_l
    merged = probe.merge(closes, on=["Ticker", "post_ord"], how="left")
    post_ret = (merged["post_close"].to_numpy() / out["Close"].to_numpy()) - 1.0
    # Explicitly mask anything whose lookahead_ord > train_end_ord (redundant with restricted lookup, belt-and-suspenders).
    exceeds = (out["ord"].to_numpy() + horizon + lookahead_l) > train_end_ord
    post_ret = np.where(exceeds, np.nan, post_ret)

    # Cross-sectional rank of post-release return within each date (for rows that have it).
    out["_raw_post_ret"] = post_ret
    out["z_post_release_ret"] = (
        out.groupby("Date")["_raw_post_ret"]
        .transform(lambda s: (s.rank(method="average") - 1.0) / np.maximum(1.0, s.count() - 1.0))
        .fillna(0.5)
    )

    # Contemporaneous uncensored peer forward return on date t (only using uncensored rows in TR_k).
    uncens_mask = out[f"valid_{horizon}"] & ~out["censored"]
    peer_mean = (
        out.loc[uncens_mask]
        .groupby("Date")[f"fwd_{horizon}"]
        .mean()
        .rename("z_uncensored_peer_ret")
    )
    out = out.merge(peer_mean, on="Date", how="left")
    out["z_uncensored_peer_ret"] = out["z_uncensored_peer_ret"].fillna(0.0)

    # Censoring mechanism flags & rolling forward lock intensity strictly within TR_k.
    out["z_c_zero"] = out["c_zero"].astype(float)
    out["z_c_lock"] = out["c_lock"].astype(float)
    out["z_c_band"] = out["c_band"].astype(float)
    # Approximate lock severity around date t using trailing + contemporaneous lock flag strictly inside TR_k.
    out["z_window_lock_frac"] = (
        out.groupby("Ticker", sort=False)["z_c_lock"]
        .transform(lambda s: s.rolling(min(horizon, 20), min_periods=1).mean())
        .fillna(0.0)
    )
    out["z_within_firewall"] = (out["ord"] + horizon + lookahead_l) <= train_end_ord
    out.drop(columns=["_raw_post_ret"], inplace=True)
    return out


@dataclass
class PrivilegedTeacherFit:
    model: Any
    imputation_ic: float | None
    imputation_r2: float | None
    n_uncensored_fit: int


def fit_privileged_teacher(
    priv_train: pd.DataFrame,
    *,
    horizon: int,
    student_features: list[str],
) -> PrivilegedTeacherFit:
    """Rule 4: Fit T* strictly on uncensored rows in TR_k, and audit inner OOS imputation quality."""
    assert_student_features_clean(student_features)
    teacher_cols = list(student_features) + list(PRIVILEGED_COLS)

    uncens = priv_train[
        priv_train["eligible"]
        & priv_train["features_complete"]
        & priv_train[f"valid_{horizon}"]
        & ~priv_train["censored"]
        & priv_train["z_within_firewall"]
    ].copy()
    if len(uncens) < 1000:
        return PrivilegedTeacherFit(model=None, imputation_ic=None, imputation_r2=None, n_uncensored_fit=len(uncens))

    params = {
        "objective": "regression",
        "metric": "l2",
        "num_leaves": 31,
        "min_data_in_leaf": 150,
        "learning_rate": 0.05,
        "feature_fraction": 0.85,
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "seed": C.SEED,
        "verbosity": -1,
    }

    # Inner chronological 80/20 audit (purged by h) to measure T*'s imputation accuracy on real uncensored labels.
    dates = sorted(uncens["Date"].unique())
    split_idx = int(len(dates) * 0.8)
    imputation_ic: float | None = None
    imputation_r2: float | None = None
    if split_idx > horizon + 20 and split_idx < len(dates) - 20:
        cut_date = dates[split_idx - horizon]
        eval_start = dates[split_idx]
        inner_tr = uncens[uncens["Date"] <= cut_date]
        inner_ev = uncens[uncens["Date"] >= eval_start]
        if len(inner_tr) >= 500 and len(inner_ev) >= 200:
            ds_in = lgb.Dataset(inner_tr[teacher_cols].to_numpy(), label=inner_tr[f"y_rank_{horizon}"].to_numpy())
            m_in = lgb.train(params, ds_in, num_boost_round=200)
            preds = np.clip(m_in.predict(inner_ev[teacher_cols].to_numpy()), 0.0, 1.0)
            y_true = inner_ev[f"y_rank_{horizon}"].to_numpy()
            corr = stats.spearmanr(preds, y_true).statistic
            ss_res = float(np.sum((y_true - preds) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            imputation_ic = round(float(corr), 5) if np.isfinite(corr) else None
            imputation_r2 = round(1.0 - ss_res / ss_tot, 5) if ss_tot > 0 else None

    ds_full = lgb.Dataset(uncens[teacher_cols].to_numpy(), label=uncens[f"y_rank_{horizon}"].to_numpy())
    teacher_model = lgb.train(params, ds_full, num_boost_round=250)
    return PrivilegedTeacherFit(
        model=teacher_model,
        imputation_ic=imputation_ic,
        imputation_r2=imputation_r2,
        n_uncensored_fit=len(uncens),
    )


def _fit_and_score_student(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_dates: np.ndarray,
    val_x: np.ndarray,
    *,
    student_kind: str,
    feature_names: list[str],
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    if student_kind == "ridge":
        model = SkRidge(alpha=10.0, fit_intercept=True, random_state=None)
        model.fit(train_x, train_y, sample_weight=sample_weight)
        return np.asarray(model.predict(val_x), dtype=float)

    if student_kind == "lgbm_rank":
        # Sort by date for query grouping
        order = np.argsort(train_dates, kind="mergesort")
        x_ord = train_x[order]
        y_ord = train_y[order]
        d_ord = train_dates[order]
        w_ord = sample_weight[order] if sample_weight is not None else None
        _, counts = np.unique(d_ord, return_counts=True)
        grades = np.floor(np.clip(y_ord, 0.0, 0.999999) * C.RANK_GRADES).astype(int)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "num_leaves": 31,
            "min_data_in_leaf": 200,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "label_gain": list(range(C.RANK_GRADES)),
            "num_threads": 1,
            "deterministic": True,
            "force_row_wise": True,
            "seed": C.SEED,
            "verbosity": -1,
        }
        ds = lgb.Dataset(
            x_ord,
            label=grades,
            group=counts,
            weight=w_ord,
            feature_name=feature_names,
            free_raw_data=False,
        )
        booster = lgb.train(params, ds, num_boost_round=400)
        return np.asarray(booster.predict(val_x), dtype=float)

    raise ValueError(f"Unknown student_kind: {student_kind}")


def run_phase3_experiment(
    frame: pd.DataFrame,
    full_panel: pd.DataFrame,
    *,
    horizon: int,
    folds: list[splits.Fold],
    student_kind: str,
    mode: str,  # "e6_ctrl" | "e8_lupi" | "a18_shuffle"
    dataset_manifest: dict[str, Any],
    censored_weight: float = 0.5,
    record_ledger: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run one Phase 3 configuration across purged walk-forward folds."""
    student_feats = features.ranked_names()
    assert_student_features_clean(student_feats)
    teacher_cols = list(student_feats) + list(PRIVILEGED_COLS)

    rng = np.random.default_rng(C.SEED + horizon)
    pieces: list[pd.DataFrame] = []
    imputation_ics: list[float] = []
    imputation_r2s: list[float] = []
    repaired_counts: list[int] = []
    uncensored_counts: list[int] = []

    for fold in folds:
        train_raw, validate_raw = splits.slice_fold(frame, fold, horizon)
        uncens_train = train_raw[
            train_raw["eligible"] & train_raw["features_complete"] & train_raw[f"valid_{horizon}"] & ~train_raw["censored"]
        ].copy()
        validate = validate_raw[
            validate_raw["eligible"] & validate_raw["features_complete"] & validate_raw[f"valid_{horizon}"] & ~validate_raw["censored"]
        ].copy()
        if len(validate) < 500 or len(uncens_train) < 5000:
            continue

        if mode == "e6_ctrl":
            train_x = uncens_train[student_feats].to_numpy()
            train_y = uncens_train[f"y_rank_{horizon}"].to_numpy()
            train_dates = uncens_train["Date"].to_numpy()
            weights = np.ones(len(uncens_train), dtype=float)
            repaired_counts.append(0)
            uncensored_counts.append(len(uncens_train))
        else:
            train_end_ord = int(train_raw["ord"].max())
            validate_start_ord = int(frame.loc[frame["Date"] == fold.validate_start, "ord"].iloc[0])
            priv_train = build_privileged_train_frame(
                train_raw,
                horizon=horizon,
                train_end_ord=train_end_ord,
                validate_start_ord=validate_start_ord,
            )
            teacher_fit = fit_privileged_teacher(
                priv_train,
                horizon=horizon,
                student_features=student_feats,
            )
            if teacher_fit.imputation_ic is not None:
                imputation_ics.append(teacher_fit.imputation_ic)
            if teacher_fit.imputation_r2 is not None:
                imputation_r2s.append(teacher_fit.imputation_r2)

            cens_train = priv_train[
                priv_train["eligible"]
                & priv_train["features_complete"]
                & priv_train[f"valid_{horizon}"]
                & priv_train["censored"]
                & priv_train["z_within_firewall"]
            ].copy()

            if teacher_fit.model is None or cens_train.empty:
                train_x = uncens_train[student_feats].to_numpy()
                train_y = uncens_train[f"y_rank_{horizon}"].to_numpy()
                train_dates = uncens_train["Date"].to_numpy()
                weights = np.ones(len(uncens_train), dtype=float)
                repaired_counts.append(0)
                uncensored_counts.append(len(uncens_train))
            else:
                y_imputed = np.clip(
                    teacher_fit.model.predict(cens_train[teacher_cols].to_numpy()),
                    0.0,
                    1.0,
                )
                if mode == "a18_shuffle":
                    # Shuffle imputed targets within each date — mandatory leakage firewall test.
                    cens_train["_y_imp"] = y_imputed
                    y_imputed = (
                        cens_train.groupby("Date")["_y_imp"]
                        .transform(lambda s: rng.permutation(s.to_numpy()))
                        .to_numpy()
                    )

                train_x = np.vstack(
                    [uncens_train[student_feats].to_numpy(), cens_train[student_feats].to_numpy()]
                )
                train_y = np.concatenate(
                    [uncens_train[f"y_rank_{horizon}"].to_numpy(), y_imputed]
                )
                train_dates = np.concatenate(
                    [uncens_train["Date"].to_numpy(), cens_train["Date"].to_numpy()]
                )
                weights = np.concatenate(
                    [
                        np.ones(len(uncens_train), dtype=float),
                        np.full(len(cens_train), censored_weight, dtype=float),
                    ]
                )
                repaired_counts.append(len(cens_train))
                uncensored_counts.append(len(uncens_train))

        # Rule 1: Student receives ONLY point-in-time `student_feats` at inference.
        val_scores = _fit_and_score_student(
            train_x,
            train_y,
            train_dates,
            validate[student_feats].to_numpy(),
            student_kind=student_kind,
            feature_names=student_feats,
            sample_weight=weights,
        )
        scored = validate[["Date", "Ticker", "ord", "era", "year", f"fwd_{horizon}", f"y_rank_{horizon}"]].copy()
        scored["score"] = val_scores
        scored["fold_id"] = fold.fold_id
        pieces.append(scored)

    scored_all = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    model_id = f"{mode}_{student_kind}"
    target = f"fwd_{horizon}"

    ic = M.daily_ic(scored_all, "score", target)
    summary = M.ic_summary(ic, horizon)
    bootstrap = M.block_bootstrap_ci(ic, horizon)
    by_era = M.stratify(scored_all, "score", target, horizon, "era")

    pre_floor = scored_all[scored_all["Date"] <= pd.Timestamp("2021-12-31")]
    ic_pre = M.daily_ic(pre_floor, "score", target)
    summary_pre = M.ic_summary(ic_pre, horizon)

    port_metrics: dict[str, Any] = {}
    if horizon == C.HORIZON_EVALUATION and not scored_all.empty:
        sim = portfolio.simulate(scored_all, full_panel)
        tv_rf = risk_free.evaluate_time_varying_excess(sim.periods, rebalance=C.REBALANCE_SESSIONS)
        port_metrics = {"baseline_20_15": sim.metrics, "time_varying_rf": tv_rf}

    trial_num = 0
    if record_ledger:
        outcome = "robustness_phase3_shuffle" if mode == "a18_shuffle" else "phase3_walk_forward"
        trial_num = registry.record(
            experiment_id=f"{model_id}_h{horizon}",
            model_id=model_id,
            phase="phase3",
            horizon=horizon,
            config={
                "mode": mode,
                "student_kind": student_kind,
                "horizon": horizon,
                "privileged_lookahead_l": PRIVILEGED_LOOKAHEAD_L,
                "censored_weight": censored_weight,
            },
            dataset_manifest=dataset_manifest,
            outcome=outcome,
            metrics={"ic": summary, "ic_pre_floor": summary_pre},
        )

    total_repaired = int(sum(repaired_counts))
    total_uncens = int(sum(uncensored_counts))
    result = {
        "model_id": model_id,
        "mode": mode,
        "student_kind": student_kind,
        "horizon": horizon,
        "trial": trial_num,
        "ic_full": summary,
        "ic_pre_floor": summary_pre,
        "bootstrap_full": bootstrap,
        "by_era": by_era.round(5).to_dict(orient="index") if not by_era.empty else {},
        "teacher_imputation_mean_ic": round(float(np.mean(imputation_ics)), 5) if imputation_ics else None,
        "teacher_imputation_mean_r2": round(float(np.mean(imputation_r2s)), 5) if imputation_r2s else None,
        "total_censored_labels_repaired": total_repaired,
        "share_repaired_in_training": round(total_repaired / max(1, total_repaired + total_uncens), 4),
        "portfolio": port_metrics,
    }
    return result, scored_all


def run_phase3_suite() -> dict[str, Any]:
    """Execute the full pre-declared Phase 3 LUPI distillation suite (E6-ctrl, E8, A18)."""
    full_frame, manifest = P.build()
    dev = P.development(full_frame)
    report: dict[str, Any] = {
        "phase": "phase3_censored_label_distillation_lupi",
        "budget": TRIAL_BUDGET_PHASE3,
        "dataset": manifest,
        "horizons": {},
        "gate3_verdict": {},
    }

    for horizon in (C.HORIZON_SELECTION, C.HORIZON_EVALUATION):
        folds = splits.walk_forward(dev, horizon)
        h_out: dict[str, Any] = {}
        scored_map: dict[str, pd.DataFrame] = {}

        for student_kind in ("ridge", "lgbm_rank"):
            for mode in ("e6_ctrl", "e8_lupi", "a18_shuffle"):
                res, sc = run_phase3_experiment(
                    dev,
                    full_frame,
                    horizon=horizon,
                    folds=folds,
                    student_kind=student_kind,
                    mode=mode,
                    dataset_manifest=manifest,
                )
                key = f"{mode}_{student_kind}"
                h_out[key] = res
                scored_map[key] = sc

            # Paired within-date test: E8_lupi vs E6_ctrl
            ic_e8 = M.daily_ic(scored_map[f"e8_lupi_{student_kind}"], "score", f"fwd_{horizon}")
            ic_ctrl = M.daily_ic(scored_map[f"e6_ctrl_{student_kind}"], "score", f"fwd_{horizon}")
            ic_shuf = M.daily_ic(scored_map[f"a18_shuffle_{student_kind}"], "score", f"fwd_{horizon}")
            h_out[f"paired_e8_vs_ctrl_{student_kind}"] = M.paired_ic_test(ic_e8, ic_ctrl, horizon)
            h_out[f"paired_e8_vs_shuffle_{student_kind}"] = M.paired_ic_test(ic_e8, ic_shuf, horizon)

        report["horizons"][f"h{horizon}"] = h_out

    # Evaluate Gate 3 pre-declared criterion (protocol / matrix section 3)
    h20 = report["horizons"]["h20"]
    best_delta = max(
        float(h20["e8_lupi_ridge"]["ic_full"]["mean_ic"]) - float(h20["e6_ctrl_ridge"]["ic_full"]["mean_ic"]),
        float(h20["e8_lupi_lgbm_rank"]["ic_full"]["mean_ic"]) - float(h20["e6_ctrl_lgbm_rank"]["ic_full"]["mean_ic"]),
    )
    best_pre_delta = max(
        float(h20["e8_lupi_ridge"]["ic_pre_floor"]["mean_ic"]) - float(h20["e6_ctrl_ridge"]["ic_pre_floor"]["mean_ic"]),
        float(h20["e8_lupi_lgbm_rank"]["ic_pre_floor"]["mean_ic"]) - float(h20["e6_ctrl_lgbm_rank"]["ic_pre_floor"]["mean_ic"]),
    )
    gate3_pass = (best_delta >= C.GATE_DELTA_IC_H20) and (best_pre_delta > 0.0)
    report["gate3_verdict"] = {
        "passed": gate3_pass,
        "required_delta_ic_h20": C.GATE_DELTA_IC_H20,
        "observed_best_delta_ic_h20": round(best_delta, 5),
        "observed_best_pre_floor_delta_ic_h20": round(best_pre_delta, 5),
        "selection_trials_after_phase3": registry.selection_trial_count(),
        "total_ledger_entries_after_phase3": registry.trial_count(),
    }

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.RESULTS_DIR / "phase3_lupi_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_phase3_suite()["gate3_verdict"], indent=2))
