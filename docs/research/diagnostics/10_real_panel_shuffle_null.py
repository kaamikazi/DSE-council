"""THE leakage test: shuffle the REAL panel's labels within date and confirm the
walk-forward edge collapses.

The synthetic shuffle test proves the pipeline does not fabricate signal from random
data. It cannot validate the real panel's measured IC, because the synthetic panel
has no signal to destroy. This does.

Runs ridge (the best Phase 1 model) and the low-volatility rule under real and
permuted labels, at h=20, on the development era only.
"""
import sys

sys.path.insert(0, "E:/DSE AutoTrader/backend")
sys.path.insert(0, "E:/DSE AutoTrader")

import numpy as np
import pandas as pd

from app.research.distillation import config as C, metrics as M, models, panel as P, splits

full, _ = P.build()
dev = P.development(full)
rows = P.modelling_rows(dev, 20)
folds = splits.walk_forward(rows, 20)
print("rows %d | dates %d | folds %s" % (len(rows), rows.Date.nunique(), [f.fold_id for f in folds]))


def oos(frame, scorer):
    parts = []
    for fold in folds:
        tr, va = splits.slice_fold(frame, fold, 20)
        tr = tr[tr.valid_20 & ~tr.censored]
        va = va[va.valid_20 & ~va.censored]
        if len(tr) < 5000 or len(va) < 500:
            continue
        scorer.fit(tr, 20)
        p = va[["Date", "fwd_20"]].copy()
        p["score"] = scorer.score(va)
        parts.append(p)
    s = pd.concat(parts, ignore_index=True)
    return M.ic_summary(M.daily_ic(s, "score", "fwd_20"), 20)


rng = np.random.default_rng(3)
shuffled = rows.copy()
for c in ("fwd_20", "y_rank_20", "grade_20"):
    shuffled[c] = shuffled.groupby("Date", sort=False)[c].transform(
        lambda s: s.to_numpy()[rng.permutation(len(s))]
    )

for name, scorer in (("E2a_ridge", models.Ridge()), ("E1b_low_vol", models.SingleFeatureRule(feature="r_vol_20", sign=-1.0))):
    print()
    print("%-12s REAL     : %s" % (name, oos(rows, scorer)))
    print("%-12s SHUFFLED : %s" % (name, oos(shuffled, scorer)))
