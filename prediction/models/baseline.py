"""Baseline Elo + logistic regression model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import TABULAR_FEATURES
from ..elo import elo_probs_to_class_vector, elo_result_probabilities
from ..features import select_feature_columns


@dataclass
class BaselineModel:
    classifier: Pipeline | None = None
    blend_weight: float = 0.55

    def fit(self, X: np.ndarray, y: np.ndarray, elo_home: np.ndarray, elo_away: np.ndarray, neutral: np.ndarray) -> "BaselineModel":
        self.classifier = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        solver="lbfgs",
                        C=1.0,
                    ),
                ),
            ]
        )
        self.classifier.fit(X, y)
        self._elo_home = elo_home
        self._elo_away = elo_away
        self._neutral = neutral
        return self

    def _elo_matrix(self, elo_home: np.ndarray, elo_away: np.ndarray, neutral: np.ndarray) -> np.ndarray:
        probs = []
        for eh, ea, n in zip(elo_home, elo_away, neutral, strict=True):
            adv = 0.0 if n >= 0.5 else 65.0
            probs.append(elo_probs_to_class_vector(elo_result_probabilities(eh, ea, home_advantage=adv)))
        return np.asarray(probs, dtype=float)

    def predict_proba(
        self,
        X: np.ndarray,
        elo_home: np.ndarray,
        elo_away: np.ndarray,
        neutral: np.ndarray,
    ) -> np.ndarray:
        if self.classifier is None:
            raise RuntimeError("Model is not fitted.")
        lr_probs = self.classifier.predict_proba(X)
        elo_probs = self._elo_matrix(elo_home, elo_away, neutral)
        blended = self.blend_weight * lr_probs + (1.0 - self.blend_weight) * elo_probs
        blended /= blended.sum(axis=1, keepdims=True)
        return blended


def fit_baseline(train_df, feature_columns: list[str] | None = None) -> BaselineModel:
    cols = feature_columns or TABULAR_FEATURES
    X = select_feature_columns(train_df, cols)
    y = train_df["result_class"].to_numpy()
    model = BaselineModel()
    model.fit(
        X,
        y,
        train_df["elo_home"].to_numpy(),
        train_df["elo_away"].to_numpy(),
        train_df["neutral"].to_numpy(),
    )
    return model


def predict_baseline(model: BaselineModel, df, feature_columns: list[str] | None = None) -> np.ndarray:
    cols = feature_columns or TABULAR_FEATURES
    X = select_feature_columns(df, cols)
    return model.predict_proba(
        X,
        df["elo_home"].to_numpy(),
        df["elo_away"].to_numpy(),
        df["neutral"].to_numpy(),
    )
