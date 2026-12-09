"""Phase 1 experiment runner and the Gate 1 decision.

Walk-forward only. The holdout is never read here; `panel.development()` is the only
frame this module sees, and `splits.walk_forward` raises if a fold would reach the
holdout boundary.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any, cast

import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import (
    config as C,
)
from app.research.distillation import (
    cpcv,
    features,
    models,
    portfolio,
    registry,
    splits,
)
from app.research.distillation import (
    metrics as M,
)
from app.research.distillation import (
    panel as P,
)


@dataclass
class ModelRun:
    model_id: str
    horizon: int
    trial: int
    ic: dict[str, Any]
    bootstrap: dict[str, float]
    deciles: dict[str, float]
    by_era: dict[str, Any]
    by_year: dict[str, Any]
    folds: list[dict[str, str]]
    extras: dict[str, Any]


def _scorer_params(scorer: models.Scorer) -> dict[str, Any]:
    """Public dataclass fields of a scorer, for the trial ledger.

    Private fields are skipped: `_model` holds a fitted estimator, which is neither
    serialisable nor part of the configuration that identifies a trial.
    """
    if not is_dataclass(scorer):
        return {}
    return {
        f.name: getattr(scorer, f.name)
        for f in fields(scorer)
        if not f.name.startswith("_")
    }


def _oos_scores(
    frame: pd.DataFrame, scorer: models.Scorer, horizon: int, folds: list[splits.Fold]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit on each fold's purged training block, score its validation block.

    A rule does not fit, but it still runs through the same loop so that its scores
    cover exactly the same dates as a fitted model's. Comparing a rule scored on the
    full sample against a model scored only out-of-sample is the comparison that makes
    rules look worse than they are.
    """
    pieces: list[pd.DataFrame] = []
    extras: dict[str, Any] = {}
    for fold in folds:
        train, validate = splits.slice_fold(frame, fold, horizon)
        train = train[train[f"valid_{horizon}"] & ~train.censored]
        validate = validate[validate[f"valid_{horizon}"] & ~validate.censored]
        if len(train) < 5000 or len(validate) < 500:
            continue

        scorer.fit(train, horizon)
        scored = validate[["Date", "Ticker", "ord", "era", "year", f"fwd_{horizon}", f"y_rank_{horizon}"]].copy()
        scored["score"] = scorer.score(validate)
        scored["fold_id"] = fold.fold_id
        pieces.append(scored)

        if isinstance(scorer, models.LgbmRank):
            extras.setdefault("importances", {})[fold.fold_id] = scorer.importances()
        if isinstance(scorer, models.Ridge):
            extras.setdefault("coefficients", {})[fold.fold_id] = scorer.coefficients()

    if not pieces:
        return pd.DataFrame(), extras
    return pd.concat(pieces, ignore_index=True), extras


def run_model(
    frame: pd.DataFrame,
    full_panel: pd.DataFrame,
    scorer: models.Scorer,
    horizon: int,
    folds: list[splits.Fold],
    dataset_manifest: dict[str, Any],
) -> tuple[ModelRun, pd.DataFrame]:
    target = f"fwd_{horizon}"
    scored, extras = _oos_scores(frame, scorer, horizon, folds)
    if scored.empty:
        trial = registry.record(
            experiment_id=f"{scorer.model_id}_h{horizon}",
            model_id=scorer.model_id,
            phase="phase1",
            horizon=horizon,
            config={"model": scorer.model_id, "horizon": horizon},
            dataset_manifest=dataset_manifest,
            outcome="failed_no_scores",
        )
        return (
            ModelRun(scorer.model_id, horizon, trial, {}, {}, {}, {}, {}, [f.as_dict() for f in folds], extras),
            scored,
        )

    ic = M.daily_ic(scored, "score", target)
    summary = M.ic_summary(ic, horizon)
    bootstrap = M.block_bootstrap_ci(ic, horizon)
    deciles = M.decile_spread(scored, "score", target)
    by_era = M.stratify(scored, "score", target, horizon, "era")
    by_year = M.stratify(scored, "score", target, horizon, "year")

    trial = registry.record(
        experiment_id=f"{scorer.model_id}_h{horizon}",
        model_id=scorer.model_id,
        phase="phase1",
        horizon=horizon,
        config={
            "model": scorer.model_id,
            "horizon": horizon,
            "params": _scorer_params(scorer),
            "features": features.ranked_names(),
            "purge": horizon,
            "embargo": C.EMBARGO_SESSIONS,
            "universe_adv": C.ADV20_MIN_BDT,
            "closure_spans": [list(s) for s in C.CLOSURE_SPANS],
            "band_tiers": [list(t) for t in C.BAND_TIERS],
        },
        dataset_manifest=dataset_manifest,
        outcome="walk_forward_complete",
        metrics={"ic": summary, "deciles": deciles},
    )

    run = ModelRun(
        model_id=scorer.model_id,
        horizon=horizon,
        trial=trial,
        ic=summary,
        bootstrap=bootstrap,
        deciles=deciles,
        by_era=by_era.round(5).to_dict(orient="index") if not by_era.empty else {},
        by_year=by_year.round(5).to_dict(orient="index") if not by_year.empty else {},
        folds=[f.as_dict() for f in folds],
        extras=extras,
    )
    return run, scored


def evaluate_gate1(runs: dict[str, ModelRun], horizon: int) -> dict[str, Any]:
    """GATE 1, exactly as pre-declared in the experiment matrix."""
    threshold = C.GATE_DELTA_IC_H5 if horizon == C.HORIZON_SELECTION else C.GATE_DELTA_IC_H20

    def mean_ic(model_id: str) -> float | None:
        run = runs.get(model_id)
        if run is None or not run.ic:
            return None
        return run.ic.get("mean_ic")

    lgbm = mean_ic("E2b_lgbm_rank")
    ridge = mean_ic("E2a_ridge")
    lowvol = mean_ic("E1b_low_volatility")
    zero = mean_ic("E1a_zero_signal")
    zero_run = runs.get("E1a_zero_signal")
    zero_t = zero_run.ic.get("t_stat") if zero_run is not None and zero_run.ic else None

    clause_harness = zero is not None and zero_t is not None and abs(zero_t) < 2.0
    clause_nonlinear = lgbm is not None and ridge is not None and (lgbm - ridge) >= threshold
    clause_beats_rule = lgbm is not None and lowvol is not None and lgbm > lowvol

    return {
        "horizon": horizon,
        "threshold_delta_ic": threshold,
        "mean_ic": {
            "E1a_zero_signal": zero,
            "E1b_low_volatility": lowvol,
            "E2a_ridge": ridge,
            "E2b_lgbm_rank": lgbm,
        },
        "delta_lgbm_minus_ridge": round(lgbm - ridge, 5) if lgbm is not None and ridge is not None else None,
        "delta_lgbm_minus_lowvol": round(lgbm - lowvol, 5) if lgbm is not None and lowvol is not None else None,
        "clause_harness_sane": bool(clause_harness),
        "clause_nonlinearity_adds": bool(clause_nonlinear),
        "clause_beats_low_vol_rule": bool(clause_beats_rule),
        "verdict": "PASS" if (clause_harness and clause_nonlinear and clause_beats_rule) else "FAIL",
    }


def run_phase1(*, horizons: tuple[int, ...] = (C.HORIZON_SELECTION, C.HORIZON_EVALUATION)) -> dict[str, Any]:
    full, manifest = P.build(horizons=horizons)
    dev = P.development(full)
    dataset_manifest = cast(dict[str, Any], manifest["dataset"])

    report: dict[str, Any] = {
        "panel_manifest": manifest,
        "trial_count_before": registry.trial_count(),
        "horizons": {},
    }

    best_scored: dict[int, tuple[str, pd.DataFrame]] = {}

    for horizon in horizons:
        rows = P.modelling_rows(dev, horizon)
        folds = splits.walk_forward(rows, horizon)
        runs: dict[str, ModelRun] = {}
        scored_by_model: dict[str, pd.DataFrame] = {}

        for scorer in models.phase1_scorers():
            run, scored = run_model(rows, full, scorer, horizon, folds, dataset_manifest)
            runs[scorer.model_id] = run
            if not scored.empty:
                scored_by_model[scorer.model_id] = scored

        gate = evaluate_gate1(runs, horizon)
        ranked = sorted(
            ((m, r.ic.get("mean_ic")) for m, r in runs.items() if r.ic),
            key=lambda kv: -(kv[1] or -9),
        )
        if ranked and ranked[0][0] in scored_by_model:
            best_scored[horizon] = (ranked[0][0], scored_by_model[ranked[0][0]])

        report["horizons"][horizon] = {
            "n_rows": int(len(rows)),
            "n_dates": int(rows.Date.nunique()),
            "n_tickers": int(rows.Ticker.nunique()),
            "median_names_per_date": int(rows.groupby("Date").size().median()),
            "independent_periods": int(rows.Date.nunique() // horizon),
            "folds": [f.as_dict() for f in folds],
            "models": {m: asdict(r) for m, r in runs.items()},
            "gate1": gate,
            "ranking_by_mean_ic": ranked,
        }

    # Economic evaluation at the rebalance horizon only.
    if C.HORIZON_EVALUATION in best_scored:
        model_id, scored = best_scored[C.HORIZON_EVALUATION]
        result = portfolio.simulate(scored, full)
        surface = portfolio.cost_surface(scored, full)
        report["economic"] = {
            "model_id": model_id,
            "metrics": result.metrics,
            "cost_surface": surface.to_dict(orient="records"),
        }
        if result.metrics:
            sharpe = result.metrics.get("sharpe_excess")
            report["economic"]["deflated_sharpe"] = M.deflated_sharpe(
                float(sharpe) if sharpe is not None else 0.0,
                # Configurations tried, not fits performed: a robustness refit of a
                # fixed configuration is not a selection opportunity. Identical to
                # trial_count() for the Phase 1-1c record.
                n_trials=max(1, registry.selection_trial_count()),
                n_periods=int(result.metrics.get("rebalances") or 0),
            )

    report["trial_count_after"] = registry.trial_count()
    report["budget_status"] = registry.budget_status()
    report["holdout_evaluations"] = len(registry.holdout_evaluations())

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / "phase1_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(out)
    return report


def run_cpcv_robustness(
    *,
    horizon: int = C.HORIZON_EVALUATION,
    pbo_scorer_ids: tuple[str, ...] = (
        "E1b_low_volatility",
        "E1c_momentum_long",
        "E1c_momentum_reversed",
        "E2a_ridge",
    ),
) -> dict[str, Any]:
    """Validation protocol section 6.4: the CPCV robustness distribution, plus PBO.

    Two runs with different geometries, because they estimate different things — see
    `cpcv`'s module docstring. Both refit already-declared configurations, so each is
    recorded under a `robustness_` outcome and neither deflates the Sharpe ratio.

    `E1a_zero_signal` is excluded from the PBO configuration set: it has no parameters
    and no signal, so including it would pad the ranking denominator with a config no
    researcher would ever select. `E2b_lgbm_rank` is excluded on cost — 70 splits of
    gradient boosting is hours, and Phase 1 already established it loses to ridge by
    0.038 IC.
    """
    full, manifest = P.build()
    frame = P.development(full)
    report: dict[str, Any] = {
        "horizon": horizon,
        "panel_rows": int(len(frame)),
        "panel_manifest": manifest,
        "features_declared": len(features.FEATURES),
        "selection_trials_before": registry.selection_trial_count(),
    }

    ridge = models.Ridge()
    distribution = cpcv.run_cpcv(frame, ridge, horizon=horizon)
    report["cpcv"] = distribution
    registry.record(
        experiment_id="phase1d_cpcv_robustness",
        model_id=ridge.model_id,
        phase="phase1d_robustness",
        horizon=horizon,
        config={"scheme": "cpcv", "paths": len(distribution["paths_detail"])},
        dataset_manifest={"rows": int(len(frame))},
        outcome="robustness_cpcv",
        metrics=distribution["all_paths"],
        note=(
            f"{len(distribution['paths_detail'])} refits of one declared configuration; "
            "no new configuration, so not a selection trial"
        ),
    )

    roster = {s.model_id: s for s in models.phase1_scorers()}
    missing = [m for m in pbo_scorer_ids if m not in roster]
    if missing:
        raise ValueError(f"unknown scorer ids for PBO: {missing}")
    scorers = [roster[m] for m in pbo_scorer_ids]
    pbo = cpcv.run_pbo(frame, scorers, horizon=horizon)
    report["pbo"] = pbo
    registry.record(
        experiment_id="phase1d_pbo",
        model_id="+".join(pbo_scorer_ids),
        phase="phase1d_robustness",
        horizon=horizon,
        config={"scheme": "cscv", "splits": pbo["splits"], "configs": list(pbo_scorer_ids)},
        dataset_manifest={"rows": int(len(frame))},
        outcome="robustness_pbo",
        metrics={k: v for k, v in pbo.items() if isinstance(v, (int, float))},
        note="CSCV over declared configurations; refits only, not selection trials",
    )

    report["selection_trials_after"] = registry.selection_trial_count()
    report["ledger_entries_after"] = registry.trial_count()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "phase1d_robustness_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return report


def run_paired_ridge_vs_rule(
    *,
    horizon: int = C.HORIZON_EVALUATION,
    max_date: str | None = None,
    era_label: str = "full_development",
) -> dict[str, Any]:
    """Section 9 item 2: the paired per-date test of ridge against the low-volatility rule.

    The standing null is "ridge is a low-volatility portfolio". Section 3 compared the two
    with marginal bootstrap intervals, which overlap — but both IC series are driven by the
    same market on the same dates, so their marginal spreads are wide and largely shared.
    Differencing within date removes that common component, which is the whole point: a
    paired comparison can be decisive where two marginal intervals are not.

    Scored through the same fold loop as `run_model`, against the same `fwd_{h}` target, so
    the ICs here are directly comparable to the published numbers. `max_date` mirrors
    `attribution.run`: pass "2021-12-31" for the clean pre-floor era, which is the figure
    `docs/research/README.md` says to quote.

    Both configurations are already declared and neither is being chosen here, so this is
    recorded as a robustness outcome and does not deflate the Sharpe ratio.
    """
    full, manifest = P.build()
    dataset_manifest = cast(dict[str, Any], manifest["dataset"])
    dev = P.development(full)
    if max_date is not None:
        dev = dev[dev.Date <= pd.Timestamp(max_date)]
    rows = P.modelling_rows(dev, horizon)
    folds = splits.walk_forward(rows, horizon)
    if not folds:
        raise RuntimeError("no walk-forward folds; the sample is too short for a paired test")

    target = f"fwd_{horizon}"
    rule = models.SingleFeatureRule(
        feature="r_vol_20", sign=-1.0, model_id="E1b_low_volatility"
    )
    ridge_scored, _ = _oos_scores(rows, models.Ridge(), horizon, folds)
    rule_scored, _ = _oos_scores(rows, rule, horizon, folds)
    if ridge_scored.empty or rule_scored.empty:
        raise RuntimeError("one model produced no out-of-sample scores")

    ic_ridge = M.daily_ic(ridge_scored, "score", target)
    ic_rule = M.daily_ic(rule_scored, "score", target)
    paired = M.paired_ic_test(
        ic_ridge, ic_rule, horizon, label_a="ridge", label_b="low_volatility"
    )

    # The protocol requires era-stratified reporting, always.
    by_era: dict[str, Any] = {}
    for era in sorted(set(ridge_scored.era.unique()) & set(rule_scored.era.unique())):
        era_ridge = M.daily_ic(ridge_scored[ridge_scored.era == era], "score", target)
        era_rule = M.daily_ic(rule_scored[rule_scored.era == era], "score", target)
        by_era[str(era)] = M.paired_ic_test(
            era_ridge, era_rule, horizon, label_a="ridge", label_b="low_volatility"
        )

    report: dict[str, Any] = {
        "phase": "phase1d_paired_test",
        "era_label": era_label,
        "max_date": max_date,
        "horizon": horizon,
        "folds": [f.as_dict() for f in folds],
        "marginal_ridge": M.ic_summary(ic_ridge, horizon),
        "marginal_low_volatility": M.ic_summary(ic_rule, horizon),
        "marginal_bootstrap_ridge": M.block_bootstrap_ci(ic_ridge, horizon),
        "marginal_bootstrap_low_volatility": M.block_bootstrap_ci(ic_rule, horizon),
        "paired": paired,
        "paired_by_era": by_era,
        "selection_trials": registry.selection_trial_count(),
    }
    registry.record(
        experiment_id=f"paired_ridge_vs_rule_{era_label}",
        model_id="E2a_ridge_vs_E1b_low_volatility",
        phase="phase1d_robustness",
        horizon=horizon,
        config={
            "scheme": "paired_per_date_ic",
            "era_label": era_label,
            "max_date": max_date,
            "note": "pre-declared null; no model selection, no new forecaster",
        },
        dataset_manifest=dataset_manifest,
        outcome="robustness_paired_test",
        metrics={k: v for k, v in paired.items() if isinstance(v, (int, float))},
    )

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / f"phase1d_paired_{era_label}.json"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    report["report_path"] = str(out)
    return report
