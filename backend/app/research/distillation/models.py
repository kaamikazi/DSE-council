"""Phase 1 scorers: E1a zero-signal, E1b low-volatility rule, E1c cross-sectional
momentum (both signs), E2a ridge, E2b LightGBM LambdaRank.

Every scorer implements the same two-method contract, so the runner cannot
accidentally give one model information another did not get:

    fit(train_frame, horizon) -> None
    score(frame) -> np.ndarray      # higher is more attractive

Rules do not fit. They are still passed through `fit` so the trial ledger counts them
and the call path is identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C
from app.research.distillation import features


class Scorer:
    model_id: str = "abstract"
    fits: bool = False

    def fit(self, train: pd.DataFrame, horizon: int) -> None:  # noqa: ARG002
        return None

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


@dataclass
class ZeroSignal(Scorer):
    """E1a. Random within-date ranks. Mean IC must be indistinguishable from zero.

    If this returns a non-zero IC the harness is broken and nothing downstream is
    interpretable, so it is the first thing the runner reports.
    """

    seed: int = C.SEED
    model_id: str = "E1a_zero_signal"

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return np.asarray(rng.random(len(frame)), dtype=float)


@dataclass
class SingleFeatureRule(Scorer):
    """E1b / E1c. A deterministic rank rule on one already-ranked feature."""

    feature: str = "r_vol_20"
    sign: float = -1.0
    model_id: str = "rule"

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.sign * frame[self.feature].to_numpy(), dtype=float)


@dataclass
class Ridge(Scorer):
    """E2a. Ridge on ranked features, target = cross-sectional rank label.

    Standardisation is not needed: every input is already a within-date percentile
    rank in [0, 1], which is also why no scaler can leak here.
    """

    alpha: float = 10.0
    feature_names: list[str] = field(default_factory=features.ranked_names)
    model_id: str = "E2a_ridge"
    fits: bool = True
    _model: Any = None

    def fit(self, train: pd.DataFrame, horizon: int) -> None:
        from sklearn.linear_model import Ridge as SkRidge  # type: ignore[import-untyped]

        x = train[self.feature_names].to_numpy()
        y = train[f"y_rank_{horizon}"].to_numpy()
        model = SkRidge(alpha=self.alpha, fit_intercept=True, random_state=None)
        model.fit(x, y)
        self._model = model

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Ridge.score called before fit")
        return np.asarray(self._model.predict(frame[self.feature_names].to_numpy()), dtype=float)

    def coefficients(self) -> dict[str, float]:
        if self._model is None:
            return {}
        return {
            name: round(float(coefficient), 5)
            for name, coefficient in zip(self.feature_names, self._model.coef_, strict=True)
        }


@dataclass
class LgbmRank(Scorer):
    """E2b. LightGBM LambdaRank, one query group per session.

    Pairwise rather than listwise, on Poh et al. (JFDS 2021): financial data may be
    too noisy for the structural learning listwise objectives attempt. That choice is
    ablation A11, not an assumption.

    Determinism is forced (single thread, deterministic=True) so the reproducibility
    claim in the architecture spec is real.
    """

    num_leaves: int = 31
    min_data_in_leaf: int = 200
    learning_rate: float = 0.05
    n_estimators: int = 400
    feature_fraction: float = 0.8
    objective: str = "lambdarank"
    feature_names: list[str] = field(default_factory=features.ranked_names)
    model_id: str = "E2b_lgbm_rank"
    fits: bool = True
    _model: Any = None

    def fit(self, train: pd.DataFrame, horizon: int) -> None:
        import lightgbm as lgb

        ordered = train.sort_values(["Date", "Ticker"], kind="mergesort")
        groups = ordered.groupby("Date", sort=True).size().to_numpy()
        x = ordered[self.feature_names].to_numpy()
        y = ordered[f"grade_{horizon}"].astype(int).to_numpy()

        params = {
            "objective": self.objective,
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "learning_rate": self.learning_rate,
            "feature_fraction": self.feature_fraction,
            "label_gain": list(range(C.RANK_GRADES)),
            "num_threads": 1,
            "deterministic": True,
            "force_row_wise": True,
            "seed": C.SEED,
            "verbosity": -1,
        }
        dataset = lgb.Dataset(x, label=y, group=groups, feature_name=self.feature_names, free_raw_data=False)
        self._model = lgb.train(params, dataset, num_boost_round=self.n_estimators)

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LgbmRank.score called before fit")
        return np.asarray(self._model.predict(frame[self.feature_names].to_numpy()), dtype=float)

    def importances(self) -> dict[str, int]:
        if self._model is None:
            return {}
        gains = self._model.feature_importance(importance_type="gain")
        return {
            name: int(value)
            for name, value in sorted(
                zip(self.feature_names, gains, strict=True), key=lambda kv: -kv[1]
            )
        }


@dataclass
class LgbmRegression(Scorer):
    """E2b-alt. Same trees, plain regression on the rank label.

    Ablation A12: does the ranking objective matter, or would any supervised target do?
    """

    feature_names: list[str] = field(default_factory=features.ranked_names)
    model_id: str = "E2b_alt_lgbm_regression"
    fits: bool = True
    n_estimators: int = 400
    _model: Any = None

    def fit(self, train: pd.DataFrame, horizon: int) -> None:
        import lightgbm as lgb

        params = {
            "objective": "regression",
            "metric": "l2",
            "num_leaves": 31,
            "min_data_in_leaf": 200,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "num_threads": 1,
            "deterministic": True,
            "force_row_wise": True,
            "seed": C.SEED,
            "verbosity": -1,
        }
        dataset = lgb.Dataset(
            train[self.feature_names].to_numpy(),
            label=train[f"y_rank_{horizon}"].to_numpy(),
            feature_name=self.feature_names,
            free_raw_data=False,
        )
        self._model = lgb.train(params, dataset, num_boost_round=self.n_estimators)

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LgbmRegression.score called before fit")
        return np.asarray(self._model.predict(frame[self.feature_names].to_numpy()), dtype=float)


def phase1_scorers() -> list[Scorer]:
    """The pre-declared Phase 1 model set. Five cells, six scorers (E1c runs twice)."""
    return [
        ZeroSignal(),
        SingleFeatureRule(feature="r_vol_20", sign=-1.0, model_id="E1b_low_volatility"),
        SingleFeatureRule(feature="r_mom_60", sign=+1.0, model_id="E1c_momentum_long"),
        SingleFeatureRule(feature="r_mom_60", sign=-1.0, model_id="E1c_momentum_reversed"),
        Ridge(),
        LgbmRank(),
    ]
