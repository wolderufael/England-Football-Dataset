"""English club football match prediction package."""

from .predict import MatchPrediction, predict_match
from .training import train_all

__all__ = ["MatchPrediction", "predict_match", "train_all"]
