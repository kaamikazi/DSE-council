"""Cross-sectional machine-learning research stream for the Dhaka Stock Exchange.

RESEARCH ONLY. Nothing in this package participates in paper trading, order
submission, risk control or any production path. It imports nothing from
app.services, app.brokers, app.risk or app.api, and nothing there imports it.

Design, evidence and gates:
  docs/research/DSE_DISTILLATION_RESEARCH.md
  docs/research/DSE_DISTILLATION_ARCHITECTURE.md
  docs/research/DSE_DISTILLATION_EXPERIMENT_MATRIX.md
  docs/research/DSE_DISTILLATION_VALIDATION_PROTOCOL.md

The holdout period (2024-02-01 onward) is evaluated at most three times across the
whole programme and only after a phase gate has passed on walk-forward validation.
`splits.walk_forward` raises `HoldoutBreach` rather than silently returning a fold
that reaches it.
"""

from __future__ import annotations

__all__ = [
    "censoring",
    "config",
    "dataset",
    "features",
    "labels",
    "metrics",
    "models",
    "panel",
    "portfolio",
    "registry",
    "runner",
    "splits",
    "universe",
]
