"""Dynamic Elo rating system for English club football."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import ELO_HOME_ADVANTAGE, ELO_INITIAL, ELO_K_BY_TIER


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def match_outcome(home_score: int, away_score: int) -> tuple[float, float]:
    if home_score > away_score:
        return 1.0, 0.0
    if home_score < away_score:
        return 0.0, 1.0
    return 0.5, 0.5


@dataclass
class EloState:
    ratings: dict[str, float] = field(default_factory=dict)

    def get(self, team: str) -> float:
        return self.ratings.get(team, ELO_INITIAL)

    def expected_home_win(
        self,
        home: str,
        away: str,
        home_advantage: float | None = ELO_HOME_ADVANTAGE,
    ) -> float:
        adv = ELO_HOME_ADVANTAGE if home_advantage is None else home_advantage
        return expected_score(self.get(home) + adv, self.get(away))

    def update(
        self,
        home: str,
        away: str,
        home_score: int,
        away_score: int,
        tier: str,
        home_advantage_active: bool = True,
    ) -> None:
        k = ELO_K_BY_TIER.get(tier, ELO_K_BY_TIER["other"])
        home_rating = self.get(home)
        away_rating = self.get(away)
        adv = ELO_HOME_ADVANTAGE if home_advantage_active else 0.0
        exp_home = expected_score(home_rating + adv, away_rating)
        act_home, act_away = match_outcome(home_score, away_score)
        self.ratings[home] = home_rating + k * (act_home - exp_home)
        self.ratings[away] = away_rating + k * (act_away - (1.0 - exp_home))


def elo_result_probabilities(
    elo_home: float,
    elo_away: float,
    home_advantage: float = ELO_HOME_ADVANTAGE,
    draw_rate: float = 0.24,
) -> dict[str, float]:
    """
    Convert Elo difference into 1X2 probabilities using a draw allocation heuristic.
    Draw rate is anchored near historical English league levels.
    """
    p_home_win = expected_score(elo_home + home_advantage, elo_away)
    p_away_win = 1.0 - p_home_win
    draw = min(draw_rate, p_home_win * 0.45, p_away_win * 0.45)
    scale = 1.0 - draw
    return {
        "home": p_home_win * scale,
        "draw": draw,
        "away": p_away_win * scale,
    }


def elo_probs_to_class_vector(probs: dict[str, float]) -> list[float]:
    return [probs["away"], probs["draw"], probs["home"]]
