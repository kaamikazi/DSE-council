"""Phase 1c: is the ridge edge just the emerging-market low-volatility effect?

`DSE_DISTILLATION_RESEARCH.md` §5 declared this as the standing null before any model
was fitted: low volatility was the only signal clearing a t = 3 bar in the audit, and
§7 of the Phase 1 results found ridge loading hardest on `r_range_20`. Until the null
is tested, "ridge forecasts DSE returns" cannot be distinguished from "ridge is a
low-volatility portfolio".

Three independent tests, all pre-declared, none involving model selection:

  (a) FORECAST LEVEL. Regress ridge's per-date IC on the low-volatility rule's
      per-date IC. The intercept is the IC ridge adds beyond the factor.

  (b) ORTHOGONALISED SCORE. Within each date, regress the ridge score on the risk
      features and keep the residual, then measure that residual's IC. This is the
      sharpest of the three: if ridge is only the low-volatility factor, the residual
      carries no information.

  (c) RETURN LEVEL. Regress the ridge portfolio's period returns on the low-volatility
      portfolio's returns and the equal-weight universe return, under the same policy.
      The intercept is alpha net of both.

No statsmodels in this environment, so OLS and its standard errors are computed
directly. Rebalance periods are non-overlapping, so plain OLS standard errors are
appropriate at the return level; at the forecast level the t on the intercept uses
n_dates / h effective observations, as everywhere else in this package.
"""

from __future__ import annotations

import json
from typing import Any, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import (
    config as C,
)
from app.research.distillation import (
    metrics as M,
)
from app.research.distillation import (
    models,
    portfolio,
    registry,
    runner,
    splits,
)
from app.research.distillation import (
    panel as P,
)

PHASE = "phase1c_attribution"
RISK_CONTROLS = ["r_vol_20", "r_range_20", "r_downside_dev_20", "r_vol_60"]
# Orthogonalising on the risk family alone answers the low-volatility null, but Phase 1
# section 7 found ridge also loading -0.079 on turnover rank, which is a liquidity or
# size axis rather than the volatility factor. The extended set tests whether the
# residual survives both.
LIQUIDITY_CONTROLS = ["r_turnover_20", "r_amihud_20", "r_zero_ret_share_20"]
CONTROL_SETS = {
    "risk_only": RISK_CONTROLS,
    "risk_and_liquidity": RISK_CONTROLS + LIQUIDITY_CONTROLS,
}


def ols(y: np.ndarray, x: np.ndarray, *, names: list[str]) -> dict[str, Any]:
    """OLS with an intercept, returning coefficients, standard errors and t-stats."""
    design = np.column_stack([np.ones(len(y)), x]) if x.ndim > 1 else np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = max(1, len(y) - design.shape[1])
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(design.T @ design)
    se = np.sqrt(np.maximum(1e-30, sigma2 * np.diag(xtx_inv)))
    labels = ["alpha", *names]
    total = float(((y - y.mean()) ** 2).sum())
    return {
        "coefficients": {
            label: {"estimate": round(float(b), 6), "se": round(float(s), 6), "t": round(float(b / s), 3)}
            for label, b, s in zip(labels, beta, se, strict=True)
        },
        "r_squared": round(1.0 - float(resid @ resid) / total, 4) if total > 0 else None,
        "n_obs": int(len(y)),
        "residual_sd": round(float(np.sqrt(sigma2)), 6),
    }


def _equal_weight_universe_periods(scored: pd.DataFrame, panel: pd.DataFrame, rebalance: int) -> pd.DataFrame:
    """Gross open-to-open return of every eligible name, same periods as the strategy."""
    opens = panel[["Ticker", "ord", "Open"]].dropna().set_index(["Ticker", "ord"]).Open
    dates = pd.DatetimeIndex(sorted(scored.Date.unique()))
    marks = list(dates[::rebalance])
    rows = []
    for i, signal_date in enumerate(marks[:-1]):
        block = scored[scored.Date == signal_date]
        if block.empty:
            continue
        entry_ord = int(block["ord"].iloc[0]) + 1
        exit_ord = int(scored.loc[scored.Date == marks[i + 1], "ord"].iloc[0]) + 1
        returns = []
        for ticker in block.Ticker:
            entry = opens.get((ticker, entry_ord))
            exit_price = opens.get((ticker, exit_ord))
            if entry is None or exit_price is None or not np.isfinite(entry) or entry <= 0:
                continue
            returns.append(float(exit_price) / float(entry) - 1.0)
        if returns:
            rows.append({"signal_date": signal_date, "universe_return": float(np.mean(returns))})
    return pd.DataFrame(rows)


def run(
    *,
    horizon: int = C.HORIZON_EVALUATION,
    max_date: str | None = None,
    era_label: str = "full_development",
) -> dict[str, Any]:
    """Attribution over the development era, or over a sub-period.

    `max_date` truncates the sample. It exists to answer one specific ambiguity: the
    liquidity control set contains `r_zero_ret_share_20`, which is partly a censoring
    indicator during the 2022-24 price floor. Re-running with
    `max_date="2021-12-31"` excludes the floor entirely, so any liquidity attribution
    that survives cannot be the censoring artefact.
    """
    full, manifest = P.build()
    dataset_manifest = cast(dict[str, Any], manifest["dataset"])
    dev = P.development(full)
    if max_date is not None:
        dev = dev[dev.Date <= pd.Timestamp(max_date)]
    rows = P.modelling_rows(dev, horizon)
    folds = splits.walk_forward(rows, horizon)
    target = f"fwd_{horizon}"

    ridge_scored, _ = runner._oos_scores(rows, models.Ridge(), horizon, folds)
    lowvol_scored, _ = runner._oos_scores(
        rows, models.SingleFeatureRule(feature="r_vol_20", sign=-1.0, model_id="E1b_low_volatility"), horizon, folds
    )

    report: dict[str, Any] = {
        "phase": PHASE,
        "horizon": horizon,
        "era_label": era_label,
        "max_date": max_date,
        "n_rows": int(len(rows)),
        "n_dates": int(rows.Date.nunique()),
        "folds": [f.fold_id for f in folds],
    }

    # ---- (a) forecast level -------------------------------------------------------
    ic_ridge = M.daily_ic(ridge_scored, "score", target)
    ic_lowvol = M.daily_ic(lowvol_scored, "score", target)
    aligned = pd.DataFrame({"ridge": ic_ridge, "lowvol": ic_lowvol}).dropna()
    fit_a = ols(aligned.ridge.to_numpy(), aligned.lowvol.to_numpy(), names=["lowvol_ic"])
    n_eff = max(1.0, len(aligned) / horizon)
    alpha = fit_a["coefficients"]["alpha"]
    fit_a["alpha_t_on_independent_periods"] = round(
        alpha["estimate"] / (fit_a["residual_sd"] / np.sqrt(n_eff)), 3
    )
    fit_a["n_independent_periods"] = int(n_eff)
    report["a_forecast_level"] = {
        "description": "per-date IC of ridge regressed on per-date IC of the low-volatility rule",
        "mean_ic_ridge": round(float(aligned.ridge.mean()), 5),
        "mean_ic_lowvol": round(float(aligned.lowvol.mean()), 5),
        "correlation_of_ic_series": round(float(aligned.ridge.corr(aligned.lowvol)), 4),
        "regression": fit_a,
    }

    # ---- (b) orthogonalised score -------------------------------------------------
    all_controls = sorted(set(RISK_CONTROLS) | set(LIQUIDITY_CONTROLS))
    merged = ridge_scored.merge(
        full[["Date", "Ticker", *all_controls]], on=["Date", "Ticker"], how="left"
    ).dropna(subset=all_controls)

    report["b_orthogonalised_score"] = {
        "description": "ridge score residualised within each date on the control set, then its IC",
        "raw_mean_ic": round(float(ic_ridge.mean()), 5),
        "sets": {},
    }
    for set_name, controls in CONTROL_SETS.items():
        residuals = np.full(len(merged), np.nan)
        positions = {key: i for i, key in enumerate(merged.index)}
        for _date, group in merged.groupby("Date", sort=False):
            if len(group) < C.MIN_NAMES_PER_DATE:
                continue
            design = np.column_stack([np.ones(len(group)), group[controls].to_numpy()])
            coefficients, *_ = np.linalg.lstsq(design, group.score.to_numpy(), rcond=None)
            resid = group.score.to_numpy() - design @ coefficients
            for key, value in zip(group.index, resid, strict=True):
                residuals[positions[key]] = value
        column = f"score_orthogonal_{set_name}"
        merged[column] = residuals
        orthogonal = merged.dropna(subset=[column])
        ic_orth = M.daily_ic(orthogonal, column, target)
        report["b_orthogonalised_score"]["sets"][set_name] = {
            "controls": controls,
            "ic_summary": M.ic_summary(ic_orth, horizon),
            "bootstrap": M.block_bootstrap_ci(ic_orth, horizon),
            "share_of_raw_ic_retained": round(float(ic_orth.mean()) / float(ic_ridge.mean()), 4)
            if float(ic_ridge.mean()) != 0
            else None,
            "clears_hlz_bar": bool(abs(float(ic_orth.mean())) >= C.HLZ_BAR_IC_H20),
        }

    # ---- (c) return level ---------------------------------------------------------
    policies = {"control_20_15": (20, 15), "best_60_45": (60, 45)}
    report["c_return_level"] = {}
    for label, (rebalance, buffer_k) in policies.items():
        ridge_result = portfolio.simulate(ridge_scored, full, rebalance=rebalance, buffer_k=buffer_k)
        lowvol_result = portfolio.simulate(lowvol_scored, full, rebalance=rebalance, buffer_k=buffer_k)
        if ridge_result.periods.empty or lowvol_result.periods.empty:
            continue
        universe = _equal_weight_universe_periods(ridge_scored, full, rebalance)
        joined = (
            ridge_result.periods[["signal_date", "net_return", "gross_return"]]
            .rename(columns={"net_return": "ridge_net", "gross_return": "ridge_gross"})
            .merge(
                lowvol_result.periods[["signal_date", "net_return", "gross_return"]].rename(
                    columns={"net_return": "lowvol_net", "gross_return": "lowvol_gross"}
                ),
                on="signal_date",
            )
            .merge(universe, on="signal_date", how="left")
            .dropna()
        )
        periods_per_year = portfolio.SESSIONS_PER_YEAR / rebalance
        single = ols(
            joined.ridge_gross.to_numpy(), joined.lowvol_gross.to_numpy(), names=["lowvol_gross"]
        )
        two_factor = ols(
            joined.ridge_gross.to_numpy(),
            joined[["lowvol_gross", "universe_return"]].to_numpy(),
            names=["lowvol_gross", "universe_return"],
        )
        for fit in (single, two_factor):
            est = fit["coefficients"]["alpha"]["estimate"]
            fit["alpha_annualised_percent"] = round(100.0 * ((1.0 + est) ** periods_per_year - 1.0), 3)
        report["c_return_level"][label] = {
            "rebalance_sessions": rebalance,
            "buffer_k": buffer_k,
            "n_periods": int(len(joined)),
            "ridge_annualised_net_percent": ridge_result.metrics["annualised_net_percent"],
            "lowvol_annualised_net_percent": lowvol_result.metrics["annualised_net_percent"],
            "single_factor": single,
            "two_factor": two_factor,
        }
        registry.record(
            experiment_id=f"attribution_{era_label}_{label}",
            model_id="E2a_ridge_vs_E1b_low_volatility",
            phase=PHASE,
            horizon=horizon,
            config={
                "policy": label,
                "era_label": era_label,
                "max_date": max_date,
                "rebalance_sessions": rebalance,
                "buffer_k": buffer_k,
                "controls": RISK_CONTROLS,
                "note": "pre-declared attribution; no model selection, no new forecaster",
            },
            dataset_manifest=dataset_manifest,
            outcome="attribution_analysis",
            metrics={"single_factor": single, "two_factor": two_factor},
        )

    report["trial_count_total"] = registry.trial_count()

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / f"phase1c_attribution_{era_label}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(out)
    return report
