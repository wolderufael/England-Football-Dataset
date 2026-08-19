"""Configuration for the English club match prediction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .competitions import TIERS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# Elo parameters
ELO_INITIAL = 1500.0
ELO_HOME_ADVANTAGE = 65.0
ELO_K_BY_TIER: dict[str, float] = {
    "premier_league": 48.0,
    "championship": 40.0,
    "league_one": 32.0,
    "league_two": 28.0,
    "national_league": 24.0,
    "fa_cup": 36.0,
    "efl_cup": 28.0,
    "playoff": 32.0,
    "other": 28.0,
}

# Rolling form windows (number of matches)
FORM_WINDOWS = (5, 10)

# Time decay for long-run strength (half-life in days)
STRENGTH_HALF_LIFE_DAYS = 365 * 2

# Dixon-Coles Poisson model
POISSON_TIME_DECAY_XI = 0.002  # per day
POISSON_MAX_GOALS = 10
POISSON_HOME_ADV_INIT = 0.25
POISSON_MAXITER = 250
POISSON_MAXFUN = 500_000
POISSON_FAST_MAXITER = 200
POISSON_FAST_MAXFUN = 80_000
POISSON_RECENT_YEARS = 12
POISSON_FAST_RECENT_YEARS = 8
POISSON_FTOL = 1e-6
POISSON_GTOL = 1e-5

PREDICT_MATRIX_MAX_GOALS = 5

# Boosting model
BOOSTING_ESTIMATORS = 400
BOOSTING_FAST_ESTIMATORS = 120

# Season-aligned chronological splits
DEFAULT_TRAIN_END = "2022-07-31"
DEFAULT_VAL_END = "2024-07-31"
BACKTEST_START_YEAR = 2015

DEFAULT_TOURNAMENT = "English Premier League"

# Model feature columns used by tabular models
TABULAR_FEATURES: list[str] = [
    "elo_home",
    "elo_away",
    "elo_diff",
    "elo_expected_home",
    "attack_form_home_5",
    "attack_form_away_5",
    "defense_form_home_5",
    "defense_form_away_5",
    "attack_form_home_10",
    "attack_form_away_10",
    "defense_form_home_10",
    "defense_form_away_10",
    "days_rest_home",
    "days_rest_away",
    "days_rest_diff",
    "h2h_home_win_rate",
    "h2h_draw_rate",
    "h2h_matches",
    *[f"tier_{tier}" for tier in TIERS],
    "neutral",
    "home_advantage_active",
]


@dataclass
class PipelineConfig:
    results_path: Path = RESULTS_PATH
    artifacts_dir: Path = ARTIFACTS_DIR
    train_end: str = DEFAULT_TRAIN_END
    val_end: str = DEFAULT_VAL_END
    tabular_features: list[str] = field(default_factory=lambda: list(TABULAR_FEATURES))
    elo_initial: float = ELO_INITIAL
    strength_half_life_days: float = STRENGTH_HALF_LIFE_DAYS
    fast_mode: bool = False
    verbose: bool = True
    poisson_maxiter: int = POISSON_MAXITER
    poisson_maxfun: int = POISSON_MAXFUN
    poisson_recent_years: int = POISSON_RECENT_YEARS
    boosting_estimators: int = BOOSTING_ESTIMATORS
