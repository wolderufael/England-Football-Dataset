"""Parse openfootball Football.TXT season files into a canonical results table."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from .competitions import FILE_COMPETITIONS, competition_from_filename
from .teams import canonicalize_team

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_COLUMNS = [
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "city",
    "country",
    "neutral",
    "season",
    "stage",
]

SEASON_DIR_RE = re.compile(r"^\d{4}-\d{2}$")
MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
DATE_RE = re.compile(
    r"^(?:mon|tue|wed|thu|fri|sat|sun)\s+"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+"
    r"(\d{1,2})(?:\s+(\d{4}))?\b",
    re.IGNORECASE,
)
TIME_RE = re.compile(r"^\d{1,2}:\d{2}\b")
STAGE_RE = re.compile(r"^[▪•]\s*(.+)$")
SKIP_STATUS_RE = re.compile(
    r"\b(w/o|wo|bye|abd|abandoned|awarded|cancelled|canceled|ppd|postponed)\b",
    re.IGNORECASE,
)
SCORE_CORE = (
    r"\d+\s*-\s*\d+"
    r"(?:\s+pen\.?(?:\s+\d+\s*-\s*\d+)?)?"
    r"(?:\s+a\.e\.t\.?)?"
    r"(?:\s+\(\s*\d+\s*-\s*\d+(?:\s*,\s*\d+\s*-\s*\d+)?\s*\))?"
)
SCORE_TOKEN_RE = re.compile(
    r"(?P<main>\d+\s*-\s*\d+)"
    r"(?:\s+pen\.?(?:\s+(?P<after_pen>\d+\s*-\s*\d+))?)?"
    r"(?:\s+a\.e\.t\.?)?"
    r"(?:\s+\(\s*(?P<p1>\d+\s*-\s*\d+)(?:\s*,\s*(?P<p2>\d+\s*-\s*\d+))?\s*\))?",
    re.IGNORECASE,
)
V_LINE_RE = re.compile(
    rf"^(?P<home>.+?)\s+v\s+(?P<away>.+?)(?:\s+(?P<score>{SCORE_CORE}))?\s*$",
    re.IGNORECASE,
)
MID_SCORE_RE = re.compile(
    rf"^(?P<home>.+?)\s+(?P<score>{SCORE_CORE})\s+(?P<away>.+?)\s*$",
    re.IGNORECASE,
)
LEAGUE_FILE_TIERS = {
    "premier_league",
    "championship",
    "league_one",
    "league_two",
    "national_league",
}


@dataclass
class ParsedMatch:
    date: date
    home_team: str
    away_team: str
    home_score: int | None
    away_score: int | None
    tournament: str
    city: str
    country: str
    neutral: bool
    season: str
    stage: str


def _season_years(season: str) -> tuple[int, int]:
    start = int(season.split("-")[0])
    return start, start + 1


def _date_for_season(month: int, day: int, season: str, explicit_year: int | None) -> date:
    start_year, end_year = _season_years(season)
    year = explicit_year if explicit_year is not None else (start_year if month >= 7 else end_year)
    return date(year, month, day)


def _parse_score_pair(text: str) -> tuple[int, int]:
    home, away = re.split(r"\s*-\s*", text.strip(), maxsplit=1)
    return int(home), int(away)


def extract_regulation_score(score_blob: str) -> tuple[int, int] | None:
    """Return 90-minute score; ignore penalties and extra-time increments when possible."""
    match = SCORE_TOKEN_RE.search(score_blob or "")
    if not match:
        return None
    extra = bool(re.search(r"pen\.|a\.e\.t\.", score_blob, re.IGNORECASE))
    p1 = match.group("p1")
    if extra and p1:
        return _parse_score_pair(p1)
    return _parse_score_pair(match.group("main"))


def _is_playoff_stage(stage: str) -> bool:
    text = (stage or "").lower()
    return "playoff" in text or "play-off" in text or "finals" in text


def _is_neutral_stage(stage: str) -> bool:
    text = (stage or "").lower()
    if "semifinal" in text:
        return False
    return bool(re.search(r"\bfinal\b", text))


def _strip_time(line: str) -> str:
    text = line.strip()
    if TIME_RE.match(text):
        return TIME_RE.sub("", text, count=1).strip()
    return text


def parse_match_line(line: str) -> tuple[str, str, str | None] | None:
    body = _strip_time(line)
    if not body or body.startswith("(") or body.startswith("#"):
        return None
    if SKIP_STATUS_RE.search(body):
        return None

    v_match = V_LINE_RE.match(body)
    if v_match:
        home = v_match.group("home").strip()
        away = v_match.group("away").strip()
        score = v_match.group("score")
        return home, away, score.strip() if score else None

    mid = MID_SCORE_RE.match(body)
    if mid:
        return mid.group("home").strip(), mid.group("away").strip(), mid.group("score").strip()
    return None


def _iter_season_dirs(root: Path) -> list[Path]:
    dirs: list[Path] = []
    for path in root.iterdir():
        if path.is_dir() and SEASON_DIR_RE.match(path.name):
            start_year = int(path.name.split("-")[0])
            if start_year >= 1992:
                dirs.append(path)
    nineties = root / "archive" / "1990s"
    if nineties.is_dir():
        for path in nineties.iterdir():
            if path.is_dir() and SEASON_DIR_RE.match(path.name):
                start_year = int(path.name.split("-")[0])
                if start_year >= 1992:
                    dirs.append(path)
    return sorted(dirs, key=lambda p: p.name)


def _match_files(season_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(season_dir.glob("*.txt")):
        stem = path.stem.lower()
        if stem.endswith("-full") or stem.startswith("."):
            continue
        if stem in FILE_COMPETITIONS or competition_from_filename(stem):
            files.append(path)
    return files


def parse_season_file(path: Path, season: str) -> list[ParsedMatch]:
    mapped = competition_from_filename(path.stem)
    if mapped is None:
        return []
    base_tournament, file_tier = mapped
    matches: list[ParsedMatch] = []
    stage = "Regular"
    current_date: date | None = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("=") or stripped.startswith("#"):
            continue
        stage_match = STAGE_RE.match(stripped)
        if stage_match:
            stage = stage_match.group(1).strip()
            continue
        date_match = DATE_RE.match(stripped)
        if date_match:
            month = MONTHS[date_match.group(1).lower()]
            day = int(date_match.group(2))
            year = int(date_match.group(3)) if date_match.group(3) else None
            current_date = _date_for_season(month, day, season, year)
            continue
        if current_date is None:
            continue
        if stripped.startswith("("):
            continue

        parsed = parse_match_line(stripped)
        if parsed is None:
            continue
        home_raw, away_raw, score_blob = parsed
        home = canonicalize_team(home_raw)
        away = canonicalize_team(away_raw)
        if not home or not away or home == away:
            continue

        home_score: int | None = None
        away_score: int | None = None
        if score_blob:
            pair = extract_regulation_score(score_blob)
            if pair is None:
                continue
            home_score, away_score = pair

        tournament = base_tournament
        if file_tier in LEAGUE_FILE_TIERS and _is_playoff_stage(stage):
            tournament = f"{base_tournament} Play-Offs"

        matches.append(
            ParsedMatch(
                date=current_date,
                home_team=home,
                away_team=away,
                home_score=home_score,
                away_score=away_score,
                tournament=tournament,
                city="",
                country="England",
                neutral=_is_neutral_stage(stage),
                season=season,
                stage=stage,
            )
        )
    return matches


def parse_all_matches(root: Path | None = None) -> pd.DataFrame:
    base = Path(root) if root else PROJECT_ROOT
    rows: list[dict] = []
    for season_dir in _iter_season_dirs(base):
        season = season_dir.name
        for path in _match_files(season_dir):
            for match in parse_season_file(path, season):
                rows.append(
                    {
                        "date": match.date.isoformat(),
                        "home_team": match.home_team,
                        "away_team": match.away_team,
                        "home_score": match.home_score,
                        "away_score": match.away_score,
                        "tournament": match.tournament,
                        "city": match.city,
                        "country": match.country,
                        "neutral": match.neutral,
                        "season": match.season,
                        "stage": match.stage,
                    }
                )
    df = pd.DataFrame(rows, columns=RESULTS_COLUMNS)
    if df.empty:
        return df
    df = df.drop_duplicates(
        subset=["date", "home_team", "away_team", "tournament"],
        keep="last",
    )
    df = df.sort_values(["date", "tournament", "home_team"]).reset_index(drop=True)
    return df


def parse_and_write(
    output_path: Path | str | None = None,
    root: Path | None = None,
    verbose: bool = True,
) -> Path:
    out = Path(output_path) if output_path else PROJECT_ROOT / "results.csv"
    df = parse_all_matches(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if verbose:
        scored = df.dropna(subset=["home_score", "away_score"])
        print(f"[parse] wrote {len(df):,} rows ({len(scored):,} scored) to {out}")
        if not df.empty:
            print(f"[parse] date range {df['date'].min()} -> {df['date'].max()}")
            print(f"[parse] unique teams {df['home_team'].nunique() + df['away_team'].nunique()} raw name slots")
            print(f"[parse] competitions:\n{df['tournament'].value_counts().to_string()}")
    return out
