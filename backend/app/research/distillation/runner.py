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
                n_trials=max(1, registry.trial_count()),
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
