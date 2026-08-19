"""Chronological feature engineering without future leakage."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .competitions import tier_one_hot
from .config import FORM_WINDOWS, ELO_HOME_ADVANTAGE, STRENGTH_HALF_LIFE_DAYS, TABULAR_FEATURES
from .elo import EloState


@dataclass
class TeamHistory:
    last_date: pd.Timestamp | None = None
    recent: deque[tuple[int, int, float]] = field(default_factory=lambda: deque(maxlen=max(FORM_WINDOWS)))
    weighted_gf: float = 0.0
    weighted_ga: float = 0.0
    weight_sum: float = 0.0


@dataclass
class HeadToHead:
    home_wins: int = 0
    draws: int = 0
    away_wins: int = 0

    @property
    def total(self) -> int:
        return self.home_wins + self.draws + self.away_wins


class FeatureBuilder:
    """Stateful builder that snapshots pre-match features then updates team state."""

    def __init__(self, strength_half_life_days: float = STRENGTH_HALF_LIFE_DAYS) -> None:
        self.elo = EloState()
        self.team_history: dict[str, TeamHistory] = defaultdict(TeamHistory)
        self.h2h: dict[tuple[str, str], HeadToHead] = defaultdict(HeadToHead)
        self.decay_lambda = math.log(2) / strength_half_life_days

    def _team(self, name: str) -> TeamHistory:
        return self.team_history[name]

    def _decay_weight(self, days_ago: float) -> float:
        return math.exp(-self.decay_lambda * max(days_ago, 0.0))

    def _rolling_form(self, team: str, window: int) -> tuple[float, float]:
        history = self._team(team).recent
        if not history:
            return 1.25, 1.25
        subset = list(history)[-window:]
        gf = np.mean([g[0] for g in subset])
        ga = np.mean([g[1] for g in subset])
        return float(gf), float(ga)

    def _days_rest(self, team: str, match_date: pd.Timestamp) -> float:
        last = self._team(team).last_date
        if last is None:
            return 30.0
        return float((match_date - last).days)

    def _h2h_features(self, home: str, away: str) -> dict[str, float]:
        key = tuple(sorted((home, away)))
        record = self.h2h[key]
        total = record.total
        if total == 0:
            return {"h2h_home_win_rate": 0.33, "h2h_draw_rate": 0.34, "h2h_matches": 0.0}
        if key[0] == home:
            hw, d, aw = record.home_wins, record.draws, record.away_wins
        else:
            hw, d, aw = record.away_wins, record.draws, record.home_wins
        return {
            "h2h_home_win_rate": hw / total,
            "h2h_draw_rate": d / total,
            "h2h_matches": float(total),
        }

    def _snapshot_core(
        self,
        *,
        home: str,
        away: str,
        match_date: pd.Timestamp,
        tier: str,
        neutral: bool,
        home_score: int,
        away_score: int,
        result: str,
        result_class: int,
    ) -> dict[str, Any]:
        home_adv = not neutral

        elo_home = self.elo.get(home)
        elo_away = self.elo.get(away)
        atk5_h, def5_h = self._rolling_form(home, 5)
        atk5_a, def5_a = self._rolling_form(away, 5)
        atk10_h, def10_h = self._rolling_form(home, 10)
        atk10_a, def10_a = self._rolling_form(away, 10)
        rest_h = self._days_rest(home, match_date)
        rest_a = self._days_rest(away, match_date)

        features: dict[str, Any] = {
            "date": match_date,
            "home_team": home,
            "away_team": away,
            "home_score": home_score,
            "away_score": away_score,
            "result": result,
            "result_class": result_class,
            "tier": tier,
            "neutral": float(neutral),
            "home_advantage_active": float(home_adv),
            "elo_home": elo_home,
            "elo_away": elo_away,
            "elo_diff": elo_home - elo_away,
            "elo_expected_home": self.elo.expected_home_win(
                home, away, home_advantage=0.0 if neutral else ELO_HOME_ADVANTAGE
            ),
            "attack_form_home_5": atk5_h,
            "attack_form_away_5": atk5_a,
            "defense_form_home_5": def5_h,
            "defense_form_away_5": def5_a,
            "attack_form_home_10": atk10_h,
            "attack_form_away_10": atk10_a,
            "defense_form_home_10": def10_h,
            "defense_form_away_10": def10_a,
            "days_rest_home": rest_h,
            "days_rest_away": rest_a,
            "days_rest_diff": rest_h - rest_a,
        }
        features.update(self._h2h_features(home, away))
        features.update(tier_one_hot(tier))
        return features

    def snapshot(self, row: pd.Series) -> dict[str, Any]:
        return self._snapshot_core(
            home=row["home_team"],
            away=row["away_team"],
            match_date=row["date"],
            tier=row["tier"],
            neutral=bool(row["neutral"]),
            home_score=int(row["home_score"]),
            away_score=int(row["away_score"]),
            result=row["result"],
            result_class=int(row["result_class"]),
        )

    def snapshot_match(
        self,
        *,
        home: str,
        away: str,
        match_date: pd.Timestamp,
        tier: str,
        neutral: bool,
        home_score: int = 0,
        away_score: int = 0,
        result: str = "draw",
        result_class: int = 1,
    ) -> dict[str, Any]:
        return self._snapshot_core(
            home=home,
            away=away,
            match_date=match_date,
            tier=tier,
            neutral=neutral,
            home_score=home_score,
            away_score=away_score,
            result=result,
            result_class=result_class,
        )

    def _update_core(
        self,
        *,
        home: str,
        away: str,
        match_date: pd.Timestamp,
        hs: int,
        aws: int,
        tier: str,
        neutral: bool,
        result: str,
    ) -> None:
        for team, gf, ga in ((home, hs, aws), (away, aws, hs)):
            hist = self._team(team)
            if hist.last_date is not None:
                days_ago = (match_date - hist.last_date).days
                w = self._decay_weight(days_ago)
                hist.weighted_gf += w * gf
                hist.weighted_ga += w * ga
                hist.weight_sum += w
            hist.recent.append((gf, ga, 1.0))
            hist.last_date = match_date

        key = tuple(sorted((home, away)))
        record = self.h2h[key]
        if result == "draw":
            record.draws += 1
        elif result == "home":
            if key[0] == home:
                record.home_wins += 1
            else:
                record.away_wins += 1
        else:
            if key[0] == away:
                record.home_wins += 1
            else:
                record.away_wins += 1

        self.elo.update(home, away, hs, aws, tier, home_advantage_active=not neutral)

    def update(self, row: pd.Series) -> None:
        self._update_core(
            home=row["home_team"],
            away=row["away_team"],
            match_date=row["date"],
            hs=int(row["home_score"]),
            aws=int(row["away_score"]),
            tier=row["tier"],
            neutral=bool(row["neutral"]),
            result=row["result"],
        )

    def update_match(
        self,
        *,
        home: str,
        away: str,
        match_date: pd.Timestamp,
        hs: int,
        aws: int,
        tier: str,
        neutral: bool,
        result: str,
    ) -> None:
        self._update_core(
            home=home,
            away=away,
            match_date=match_date,
            hs=hs,
            aws=aws,
            tier=tier,
            neutral=neutral,
            result=result,
        )


def build_feature_matrix(df: pd.DataFrame, strength_half_life_days: float = STRENGTH_HALF_LIFE_DAYS) -> pd.DataFrame:
    """Process matches in order and return one pre-match feature row per match."""
    builder = FeatureBuilder(strength_half_life_days=strength_half_life_days)
    rows: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        rows.append(
            builder.snapshot_match(
                home=row.home_team,
                away=row.away_team,
                match_date=row.date,
                tier=row.tier,
                neutral=bool(row.neutral),
                home_score=int(row.home_score),
                away_score=int(row.away_score),
                result=row.result,
                result_class=int(row.result_class),
            )
        )
        builder.update_match(
            home=row.home_team,
            away=row.away_team,
            match_date=row.date,
            hs=int(row.home_score),
            aws=int(row.away_score),
            tier=row.tier,
            neutral=bool(row.neutral),
            result=row.result,
        )
    return pd.DataFrame(rows)


def select_feature_columns(df: pd.DataFrame, columns: list[str] | None = None) -> np.ndarray:
    cols = columns or TABULAR_FEATURES
    return df[cols].to_numpy(dtype=float)
