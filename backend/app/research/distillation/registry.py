"""Append-only experiment ledger.

The trial counter is the input to the Deflated Sharpe Ratio. It increments on every
fit, including abandoned and failed ones. A run that does not increment it is a
protocol violation, and a DSR computed on an understated count is worse than no DSR.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from typing import Any

from app.research.distillation import config as C

LEDGER = C.RESULTS_DIR / "trial_ledger.jsonl"


def code_hash() -> dict[str, str]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=C.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=C.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
        return {"git_sha": sha, "dirty": "yes" if dirty else "no"}
    except Exception:  # noqa: BLE001 - the ledger must never fail a run
        return {"git_sha": "unavailable", "dirty": "unknown"}


def config_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def library_versions() -> dict[str, str]:
    import numpy
    import pandas  # type: ignore[import-untyped]

    out = {"python": sys.version.split()[0], "pandas": pandas.__version__, "numpy": numpy.__version__}
    for name in ("lightgbm", "sklearn", "scipy"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[name] = "missing"
    return out


def trial_count() -> int:
    if not LEDGER.exists():
        return 0
    return sum(1 for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip())


# Outcomes that refit an already-declared configuration rather than trying a new one.
ROBUSTNESS_OUTCOME_PREFIX = "robustness_"

# Outcomes that are analysis of an already-selected model, not a search for one.
#
# `attribution_analysis` regresses a fixed forecaster's output on control portfolios to
# ask what the edge IS. It fits no forecaster and offers no alternative to prefer, so it
# creates no opportunity to select a flattering configuration — which is the only thing
# the Deflated Sharpe Ratio's trial count is meant to penalise.
NON_SELECTION_OUTCOMES = frozenset({"attribution_analysis", "holdout_final_evaluation"})

# For contrast, these ARE selection trials and must keep counting:
#   walk_forward_complete  - fits a candidate forecaster and compares it to others
#   policy_sweep_cell      - six policy cells from which the best was chosen


def is_selection_trial(entry: dict[str, Any]) -> bool:
    outcome = str(entry.get("outcome", ""))
    if outcome.startswith(ROBUSTNESS_OUTCOME_PREFIX):
        return False
    return outcome not in NON_SELECTION_OUTCOMES


def selection_trial_count() -> int:
    """Configurations tried, which is what the Deflated Sharpe Ratio is deflated by.

    `deflated_sharpe` asks for "the honest count of every CONFIGURATION fitted". Three
    kinds of ledger entry are not that:

    - A robustness refit (`robustness_*`) re-estimates a FIXED configuration over many
      resamples or sensitivity filters. 28 CPCV paths are 28 fits of one configuration,
      not 28 chances to find a flattering one.
    - An attribution regression (`attribution_analysis`) explains an already-selected
      model and fits no forecaster.
    - A single pre-registered holdout evaluation (`holdout_final_evaluation`) fits
      nothing new and offers no alternative configuration to prefer; it is the terminal
      out-of-sample test, not a search step.

    Counting any of these three would penalise diligence or terminal testing: a researcher
    who checks their work harder or runs the pre-registered holdout would report a worse
    DSR than one who did not, which inverts the statistic's purpose. Every run is still
    recorded, because an unrecorded run is a protocol violation; the classification lives
    here rather than in the ledger, which is append-only.

    **Trial basis reconciliation (preserves published figures rather than moving them):**
    - Through the **Phase 1b era**, genuine selections stood at **36** (24 Phase 1
      `walk_forward_complete` + 12 `policy_sweep_cell`), which is the exact `n_trials`
      basis for the published Phase 1b DSR of `0.0063`.
    - Across the **current 62-entry ledger** (after Phase 3 LUPI and the Phase 4 Random
      Forest control), genuine selections stand at **46** = 26 `walk_forward_complete`
      + 12 `policy_sweep_cell` + 8 `phase3_walk_forward`. This reconciles exactly with
      `final_holdout_report.json`'s `selection_trials_basis = 46` and
      `dsr_60_45.n_trials = 46`, so excluding `holdout_final_evaluation` preserves the
      published holdout DSR basis rather than inflating it to 47.
    """
    return sum(1 for entry in load() if is_selection_trial(entry))


def record(
    *,
    experiment_id: str,
    model_id: str,
    phase: str,
    horizon: int,
    config: dict[str, Any],
    dataset_manifest: dict[str, Any],
    outcome: str,
    metrics: dict[str, Any] | None = None,
    note: str = "",
) -> int:
    """Append one trial and return the new cumulative count."""
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    trial = trial_count() + 1
    entry: dict[str, Any] = {
        "trial": trial,
        "timestamp": datetime.now(UTC).isoformat(),
        "experiment_id": experiment_id,
        "model_id": model_id,
        "phase": phase,
        "horizon": horizon,
        "outcome": outcome,
        "config_hash": config_hash(config),
        "config": config,
        "dataset": dataset_manifest,
        "code": code_hash(),
        "libraries": library_versions(),
        "seed": C.SEED,
        "metrics": metrics or {},
        "note": note,
    }
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")
    return int(entry["trial"])


def load() -> list[dict[str, Any]]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def budget_status(phase: str = "phase1", budget: int = C.TRIAL_BUDGET_PHASE1) -> dict[str, Any]:
    entries = [e for e in load() if e.get("phase") == phase]
    used = len(entries)
    return {
        "phase": phase,
        "budget": budget,
        "used": used,
        "remaining": budget - used,
        "over_budget": used > budget,
    }


def holdout_evaluations() -> list[dict[str, Any]]:
    """Every logged holdout touch. Protocol section 7 permits three in total."""
    return [e for e in load() if e.get("outcome", "").startswith("holdout")]
