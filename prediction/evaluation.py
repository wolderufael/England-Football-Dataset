"""Evaluation metrics for probabilistic match forecasts."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, log_loss


RESULT_LABELS = ["away", "draw", "home"]


def multiclass_log_loss(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(log_loss(y_true, proba, labels=[0, 1, 2]))


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    scores = []
    for i, label in enumerate(y_true):
        one_hot = np.zeros(3)
        one_hot[int(label)] = 1.0
        scores.append(np.mean((proba[i] - one_hot) ** 2))
    return float(np.mean(scores))


def top1_accuracy(y_true: np.ndarray, proba: np.ndarray) -> float:
    preds = np.argmax(proba, axis=1)
    return float(accuracy_score(y_true, preds))


def calibration_bins(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Reliability summary for the predicted class probability."""
    confidences = proba.max(axis=1)
    preds = proba.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    output: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi if i < n_bins - 1 else confidences <= hi)
        if mask.sum() == 0:
            continue
        output.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": float(mask.sum()),
                "mean_confidence": float(confidences[mask].mean()),
                "empirical_accuracy": float((preds[mask] == y_true[mask]).mean()),
            }
        )
    return output


def summarize_predictions(name: str, y_true: np.ndarray, proba: np.ndarray) -> dict[str, float | str]:
    return {
        "model": name,
        "log_loss": multiclass_log_loss(y_true, proba),
        "brier_score": multiclass_brier_score(y_true, proba),
        "accuracy": top1_accuracy(y_true, proba),
        "n_matches": int(len(y_true)),
    }
