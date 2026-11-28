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
