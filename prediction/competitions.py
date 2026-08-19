"""English competition tier classification for match context features."""

from __future__ import annotations

import re

TIERS = (
    "premier_league",
    "championship",
    "league_one",
    "league_two",
    "national_league",
    "fa_cup",
    "efl_cup",
    "playoff",
)

POISSON_FIT_TIERS = frozenset(
    {"premier_league", "championship", "league_one", "league_two"}
)

FILE_COMPETITIONS: dict[str, tuple[str, str]] = {
    "1-premierleague": ("English Premier League", "premier_league"),
    "2-championship": ("English Championship", "championship"),
    "2-division1": ("English Division 1", "championship"),
    "3-league1": ("English League One", "league_one"),
    "3-division2": ("English Division 2", "league_one"),
    "4-league2": ("English League Two", "league_two"),
    "4-division3": ("English Division 3", "league_two"),
    "5-nationalleague": ("English National League", "national_league"),
    "facup": ("English FA Cup", "fa_cup"),
    "eflcup": ("English EFL Cup", "efl_cup"),
    "leaguecup": ("English EFL Cup", "efl_cup"),
}

_PLAYOFF_IN_NAME = re.compile(r"play-?offs?", re.IGNORECASE)


def classify_tournament(tournament: str, stage: str = "") -> str:
    """Return one of the English competition tiers."""
    name = (tournament or "").strip().lower()
    stage_text = (stage or "").strip().lower()
    blob = f"{name} {stage_text}".strip()

    if _PLAYOFF_IN_NAME.search(blob) or "play-offs" in name:
        return "playoff"

    if "premier league" in name:
        return "premier_league"
    if "championship" in name or "division 1" in name or "division one" in name:
        return "championship"
    if "league one" in name or "division 2" in name or "division two" in name:
        return "league_one"
    if "league two" in name or "division 3" in name or "division three" in name:
        return "league_two"
    if "national league" in name or "conference" in name:
        return "national_league"
    if "fa cup" in name or "fa-cup" in name:
        return "fa_cup"
    if "efl cup" in name or "league cup" in name or "carabao" in name:
        return "efl_cup"
    return "championship"


def tier_one_hot(tier: str) -> dict[str, float]:
    return {f"tier_{t}": float(tier == t) for t in TIERS}


def competition_from_filename(stem: str) -> tuple[str, str] | None:
    return FILE_COMPETITIONS.get(stem.lower())
