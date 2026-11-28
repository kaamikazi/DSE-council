"""Builds the analysis panel: features, labels, universe, censoring, eras.

Cached to parquet because the build takes a couple of minutes and every experiment
consumes the same frame. The cache key includes the config values that change the
frame, so a changed threshold cannot silently reuse a stale panel.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import censoring, dataset, features, labels, universe
from app.research.distillation import config as C


def _cache_key(horizons: tuple[int, ...]) -> str:
    payload = {
        "adv": C.ADV20_MIN_BDT,
        "close": C.MIN_CLOSE_BDT,
        "history": C.MIN_HISTORY_SESSIONS,
        "min_names": C.MIN_NAMES_PER_DATE,
        "horizons": list(horizons),
        "features": features.FEATURES,
        "bands": [list(t) for t in C.BAND_TIERS],
        "band_tol": C.BAND_TOLERANCE,
        "closure_spans": [list(s) for s in C.CLOSURE_SPANS],
        "slack": features.SLACK,
        "version": 4,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build(
    horizons: tuple[int, ...] = (C.HORIZON_SELECTION, C.HORIZON_EVALUATION),
    *,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(horizons)
    cache_path = C.CACHE_DIR / f"panel_{key}.parquet"
    manifest_path = C.CACHE_DIR / f"panel_{key}.manifest.json"

    if use_cache and cache_path.exists() and manifest_path.exists():
        frame = pd.read_parquet(cache_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return frame, manifest

    raw, dataset_manifest = dataset.load_panel()
    closure_ords = dataset.closure_boundary_ords(raw)
    market = dataset.market_series(raw)

    frame = dataset.equities(raw)
    frame = censoring.add_censoring(frame)
    frame = universe.add_liquidity(frame)
    frame = universe.add_eligibility(frame)
    frame = features.build(frame, market)
    frame = features.rank_within_date(frame)
    frame = labels.add_forward(frame, horizons, closure_ords)

    frame["admin_state"] = censoring.admin_state(frame.Date)
    frame["era"] = censoring.era(frame.Date)
    frame["year"] = frame.Date.dt.year

    ranked = features.ranked_names()
    frame["features_complete"] = frame[ranked].notna().all(axis=1)

    keep = [
        "Date", "Ticker", "ord", "Open", "High", "Low", "Close", "Volume",
        "prior_close", "ret_1", "band_limit", "c_zero", "c_lock", "c_band", "censored",
        "taka", "adv20", "history", "eligible", "reject_reason",
        "admin_state", "era", "year", "features_complete", "fwd_vol_20",
    ]
    keep += features.FEATURES + ranked
    for h in horizons:
        keep += [f"fwd_{h}", f"valid_{h}", f"spans_closure_{h}", f"y_rank_{h}", f"grade_{h}"]
    frame = frame[[c for c in keep if c in frame.columns]].copy()

    manifest = {
        "cache_key": key,
        "dataset": dataset_manifest.as_dict(),
        "closure_boundary_ords": closure_ords,
        "rows": len(frame),
        "eligible_rows": int(frame.eligible.sum()),
        "label_report": labels.label_report(frame, horizons).to_dict(orient="records"),
        "feature_families": features.FAMILIES,
        "config": {
            "adv20_min_bdt": C.ADV20_MIN_BDT,
            "min_close_bdt": C.MIN_CLOSE_BDT,
            "min_history_sessions": C.MIN_HISTORY_SESSIONS,
            "holdout_start": C.HOLDOUT_START,
            "purge_sessions": C.PURGE_SESSIONS,
            "embargo_sessions": C.EMBARGO_SESSIONS,
        },
    }

    frame.to_parquet(cache_path, index=False)
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return frame, manifest


def development(frame: pd.DataFrame) -> pd.DataFrame:
    """Development era only. The holdout is not returned by this function at all."""
    return frame[frame.Date <= pd.Timestamp(C.DEVELOPMENT_END)].copy()


def holdout(frame: pd.DataFrame) -> pd.DataFrame:
    """The holdout. Calling this is a logged event; see protocol section 7."""
    return frame[frame.Date >= pd.Timestamp(C.HOLDOUT_START)].copy()


def modelling_rows(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Rows usable for fitting or scoring at a given horizon.

    Censored observations are excluded from SCORING in Phase 1 and 2 but their
    censoring history remains available as a feature, which is the distinction the
    research design rests on.
    """
    mask = frame.eligible & frame.features_complete & frame[f"valid_{horizon}"] & ~frame.censored
    return frame[mask].copy()
