"""Gradient boosting challenger for 1X2 prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import TABULAR_FEATURES
try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


@dataclass
class BoostingModel:
    model: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, n_estimators: int = 400) -> "BoostingModel":
        if lgb is None:
            raise ImportError("lightgbm is required for the boosting model. Install prediction/requirements.txt.")
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbose=-1,
        )
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        return self.model.predict_proba(X)


def fit_boosting(
    train_df,
    feature_columns: list[str] | None = None,
    n_estimators: int = 400,
) -> BoostingModel:
    cols = feature_columns or TABULAR_FEATURES
    X = train_df[cols]
    y = train_df["result_class"].to_numpy()
    return BoostingModel().fit(X, y, n_estimators=n_estimators)


def predict_boosting(model: BoostingModel, df, feature_columns: list[str] | None = None) -> np.ndarray:
    cols = feature_columns or TABULAR_FEATURES
    X = df[cols]
    return model.predict_proba(X)
