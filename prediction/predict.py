"""Predict outcomes for upcoming English club fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .competitions import classify_tournament
from .config import ELO_HOME_ADVANTAGE, PREDICT_MATRIX_MAX_GOALS, DEFAULT_TOURNAMENT, PipelineConfig
from .elo import elo_probs_to_class_vector, elo_result_probabilities
from .features import FeatureBuilder
from .models.baseline import predict_baseline
from .models.boosting import predict_boosting
from .score_matrix import build_score_matrix_payload
from .teams import canonicalize_team
from .training import build_live_feature_builder, load_bundle


RESULT_LABELS = ["away_win", "draw", "home_win"]


@dataclass
class MatchPrediction:
    home_team: str
    away_team: str
    date: str
    tournament: str
    neutral: bool
    models: dict[str, dict[str, float]]
    expected_goals: dict[str, float]
    ensemble: dict[str, float]
    score_matrix: dict

    def to_dict(self) -> dict:
        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "date": self.date,
            "tournament": self.tournament,
            "neutral": self.neutral,
            "models": self.models,
            "expected_goals": self.expected_goals,
            "ensemble": self.ensemble,
            "score_matrix": self.score_matrix,
        }


def _feature_row_from_builder(
    builder: FeatureBuilder,
    home_team: str,
    away_team: str,
    match_date: str,
    tournament: str,
    neutral: bool,
) -> dict:
    tier = classify_tournament(tournament)
    return builder.snapshot_match(
        home=home_team,
        away=away_team,
        match_date=pd.Timestamp(match_date),
        tier=tier,
        neutral=neutral,
        home_score=0,
        away_score=0,
        result="draw",
        result_class=1,
    )


def predict_match(
    home_team: str,
    away_team: str,
    match_date: str,
    tournament: str = DEFAULT_TOURNAMENT,
    neutral: bool = False,
    artifacts_dir: Path | str | None = None,
    config: PipelineConfig | None = None,
    matrix_max_goals: int = PREDICT_MATRIX_MAX_GOALS,
) -> MatchPrediction:
    cfg = config or PipelineConfig()
    home_team = canonicalize_team(home_team)
    away_team = canonicalize_team(away_team)
    bundle = load_bundle(artifacts_dir or cfg.artifacts_dir)
    builder = build_live_feature_builder(cfg)

    feature_dict = _feature_row_from_builder(builder, home_team, away_team, match_date, tournament, neutral)
    feature_df = pd.DataFrame([feature_dict])

    baseline_probs = predict_baseline(bundle.baseline, feature_df, bundle.feature_columns)[0]
    boosting_probs = predict_boosting(bundle.boosting, feature_df, bundle.feature_columns)[0]
    poisson_probs = bundle.poisson.result_probabilities(home_team, away_team, neutral=neutral)
    elo_probs = np.array(
        elo_probs_to_class_vector(
            elo_result_probabilities(
                feature_dict["elo_home"],
                feature_dict["elo_away"],
                home_advantage=0.0 if neutral else ELO_HOME_ADVANTAGE,
            )
        ),
        dtype=float,
    )

    model_probs = {
        "baseline": baseline_probs,
        "poisson": poisson_probs,
        "boosting": boosting_probs,
        "elo_only": elo_probs,
    }
    ensemble = np.mean(np.vstack(list(model_probs.values())), axis=0)
    ensemble /= ensemble.sum()
    lh, la = bundle.poisson.expected_goals(home_team, away_team, neutral=neutral)
    raw_matrix = bundle.poisson.score_matrix(
        home_team,
        away_team,
        neutral=neutral,
        max_goals=max(matrix_max_goals, 10),
    )
    score_matrix = build_score_matrix_payload(
        raw_matrix,
        home_team=home_team,
        away_team=away_team,
        max_goals=matrix_max_goals,
    )

    return MatchPrediction(
        home_team=home_team,
        away_team=away_team,
        date=match_date,
        tournament=tournament,
        neutral=neutral,
        models={name: {RESULT_LABELS[i]: float(p[i]) for i in range(3)} for name, p in model_probs.items()},
        expected_goals={"home": float(lh), "away": float(la)},
        ensemble={RESULT_LABELS[i]: float(ensemble[i]) for i in range(3)},
        score_matrix=score_matrix,
    )
