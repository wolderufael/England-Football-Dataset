"""Load and preprocess English club match results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .competitions import classify_tournament


def _parse_neutral(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().upper()
    return text in {"TRUE", "T", "1", "YES"}


def load_results(path: Path | str | None = None) -> pd.DataFrame:
    """Load results.csv with parsed dates and derived outcome columns."""
    csv_path = Path(path) if path else Path(__file__).resolve().parent.parent / "results.csv"
    if not csv_path.exists():
        from .parse import parse_and_write

        parse_and_write(csv_path)

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    if "neutral" not in df.columns:
        df["neutral"] = False
    df["neutral"] = df["neutral"].map(_parse_neutral)
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["total_goals"] = df["home_score"] + df["away_score"]
    df["goal_diff"] = df["home_score"] - df["away_score"]
    stage = df["stage"] if "stage" in df.columns else pd.Series([""] * len(df), index=df.index)
    df["tier"] = [
        classify_tournament(str(tournament), str(stage_value) if pd.notna(stage_value) else "")
        for tournament, stage_value in zip(df["tournament"], stage, strict=True)
    ]
    df["home_advantage_active"] = ~df["neutral"]

    df["result"] = "draw"
    df.loc[df["goal_diff"] > 0, "result"] = "home"
    df.loc[df["goal_diff"] < 0, "result"] = "away"
    df["result_class"] = df["result"].map({"away": 0, "draw": 1, "home": 2})

    df = df.sort_values("date").reset_index(drop=True)
    return df


def split_by_date(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically into train, validation, and test sets."""
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    train = df[df["date"] <= train_end_ts].copy()
    val = df[(df["date"] > train_end_ts) & (df["date"] <= val_end_ts)].copy()
    test = df[df["date"] > val_end_ts].copy()
    return train, val, test
