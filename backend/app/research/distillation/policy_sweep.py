"""Phase 1b: does reducing turnover rescue the net return?

Phase 1 found a strong forecast (ridge, mean IC +0.1167 at h=20, t = 5.70) that turns
+11.96% gross into +1.17% net, because full reconstitution of a top-15 book every 20
sessions runs 79% turnover against a 1.30% round-trip cost. The failure is in the
decision policy, not the forecast.

This sweep varies ONLY the policy. The forecaster is the same pre-declared ridge
configuration refitted on the same folds, so no new forecaster search occurs and the
scores are identical to Phase 1's. Each policy cell is nevertheless a trial and is
logged, because a search over policies inflates the best observed Sharpe exactly as a
search over models does.

PRE-DECLARED GRID, fixed before the first run: rebalance in {20, 60} sessions crossed
with a hysteresis band of {1x, 2x, 3x} top_k, at top_k = 15. Six cells. The (20, 1x)
cell reproduces Phase 1 and is included as the control, not as a candidate.

Not varied, and therefore still untested: top_k, inverse-volatility weighting, an
explicit expected-edge threshold, and any finer grid. Those need their own declared
budget.
"""

from __future__ import annotations

import json
from typing import Any, cast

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

PHASE = "phase1b_policy"
REBALANCE_GRID = (20, 60)
BUFFER_MULTIPLES = (1.0, 2.0, 3.0)
TRIAL_BUDGET = len(REBALANCE_GRID) * len(BUFFER_MULTIPLES)


def ridge_oos_scores(horizon: int = C.HORIZON_EVALUATION) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Out-of-sample ridge scores on the development era. No new forecaster trial.

    This is a re-execution of the Phase 1 configuration, not a search: same features,
    same folds, same hyperparameters, same seed, so the config hash is unchanged.
    """
    full, manifest = P.build()
    rows = P.modelling_rows(P.development(full), horizon)
    folds = splits.walk_forward(rows, horizon)
    scored, _extras = runner._oos_scores(rows, models.Ridge(), horizon, folds)
    return scored, full, cast(dict[str, Any], manifest["dataset"])


def run(*, horizon: int = C.HORIZON_EVALUATION) -> dict[str, Any]:
    scored, full, dataset_manifest = ridge_oos_scores(horizon)
    ic = M.ic_summary(M.daily_ic(scored, "score", f"fwd_{horizon}"), horizon)

    cells: list[dict[str, Any]] = []
    for rebalance in REBALANCE_GRID:
        for multiple in BUFFER_MULTIPLES:
            buffer_k = int(round(C.TOP_K * multiple))
            result = portfolio.simulate(
                scored,
                full,
                top_k=C.TOP_K,
                buffer_k=buffer_k,
                rebalance=rebalance,
            )
            if not result.metrics:
                continue
            config = {
                "policy": "equal_weight_top_k_with_hysteresis",
                "top_k": C.TOP_K,
                "buffer_k": buffer_k,
                "buffer_multiple": multiple,
                "rebalance_sessions": rebalance,
                "forecaster": "E2a_ridge (Phase 1 configuration, unchanged)",
                "fee_percent": C.FEE_PERCENT,
                "slippage_percent": C.SLIPPAGE_PERCENT,
            }
            trial = registry.record(
                experiment_id=f"policy_r{rebalance}_b{buffer_k}",
                model_id="E2a_ridge",
                phase=PHASE,
                horizon=horizon,
                config=config,
                dataset_manifest=dataset_manifest,
                outcome="policy_sweep_cell",
                metrics=result.metrics,
                note="decision-policy variation only; forecaster unchanged from Phase 1",
            )
            cells.append(
                {
                    "trial": trial,
                    "rebalance_sessions": rebalance,
                    "buffer_k": buffer_k,
                    "buffer_multiple": multiple,
                    "is_phase1_control": rebalance == 20 and multiple == 1.0,
                    "metrics": result.metrics,
                }
            )

    table = pd.DataFrame(
        [
            {
                "rebalance": c["rebalance_sessions"],
                "buffer_k": c["buffer_k"],
                "gross_%": c["metrics"]["annualised_gross_percent"],
                "net_%": c["metrics"]["annualised_net_percent"],
                "turnover_%": round(100.0 * float(c["metrics"]["mean_turnover"]), 1),
                "cost_drag_%": c["metrics"]["total_cost_drag_percent"],
                "sharpe": c["metrics"]["sharpe_excess"],
                "max_dd_%": c["metrics"]["max_drawdown_percent"],
                "rebalances": c["metrics"]["rebalances"],
            }
            for c in cells
        ]
    )

    best = max(cells, key=lambda c: float(c["metrics"]["annualised_net_percent"])) if cells else None
    report: dict[str, Any] = {
        "phase": PHASE,
        "declared_grid": {
            "rebalance_sessions": list(REBALANCE_GRID),
            "buffer_multiples": list(BUFFER_MULTIPLES),
            "top_k": C.TOP_K,
            "cells": TRIAL_BUDGET,
        },
        "forecaster_ic": ic,
        "cells": cells,
        "table": table.to_dict(orient="records"),
        "best_by_net": best,
        "trial_count_total": registry.trial_count(),
        "not_varied": [
            "top_k",
            "inverse-volatility weighting",
            "explicit expected-edge threshold",
            "finer rebalance or buffer grids",
        ],
    }

    if best is not None:
        sharpe = best["metrics"].get("sharpe_excess")
        report["deflated_sharpe_best_cell"] = M.deflated_sharpe(
            float(sharpe) if sharpe is not None else 0.0,
            n_trials=max(1, registry.trial_count()),
            n_periods=int(best["metrics"].get("rebalances") or 0),
        )

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / "phase1b_policy_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(out)
    return report
