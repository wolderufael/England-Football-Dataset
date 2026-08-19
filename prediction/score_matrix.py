"""Scoreline probability matrix formatting and heatmap export."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def team_abbrev(team: str) -> str:
    """Build a short 3-letter style label from a team name."""
    letters = "".join(ch for ch in team.upper() if ch.isalpha())
    return (letters[:3] or "TM").ljust(3, "X")


def score_matrix_to_percent(matrix: np.ndarray) -> np.ndarray:
    return matrix * 100.0


def build_score_matrix_payload(
    matrix: np.ndarray,
    home_team: str,
    away_team: str,
    max_goals: int = 5,
) -> dict:
    """Return scoreline probabilities as percentages for goals 0..max_goals."""
    size = max_goals + 1
    sliced = matrix[:size, :size]
    percent = score_matrix_to_percent(sliced)
    home_code = team_abbrev(home_team)
    away_code = team_abbrev(away_team)

    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_abbrev": home_code,
        "away_abbrev": away_code,
        "max_goals": max_goals,
        "row_labels": [f"{home_code} {i}" for i in range(size)],
        "col_labels": [f"{away_code} {i}" for i in range(size)],
        "percent": [[round(float(v), 1) for v in row] for row in percent],
        "total_percent_in_matrix": round(float(percent.sum()), 1),
    }


def format_score_matrix_table(payload: dict) -> str:
    """Render the matrix as a fixed-width text table."""
    col_labels = payload["col_labels"]
    percent = payload["percent"]
    row_labels = payload["row_labels"]
    home_team = payload["home_team"]
    away_team = payload["away_team"]

    cell_width = 6
    header = " " * 10 + "".join(f"{label:>{cell_width}}" for label in col_labels)
    lines = [
        f"Scoreline probability (%) - {home_team} vs {away_team}",
        f"Goals {home_team} (rows) x Goals {away_team} (columns)",
        header,
    ]
    for row_label, row in zip(row_labels, percent, strict=True):
        cells = "".join(f"{value:>{cell_width}.1f}" for value in row)
        lines.append(f"{row_label:>10}{cells}")
    lines.append(f"Total probability shown in matrix: {payload['total_percent_in_matrix']:.1f}%")
    return "\n".join(lines)


def save_score_matrix_heatmap(payload: dict, output_path: Path | str) -> Path:
    """Save a heatmap image similar to the reference scoreline matrix."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for heatmap export. Install prediction/requirements.txt."
        ) from exc

    percent = np.array(payload["percent"], dtype=float)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(percent, cmap="YlOrRd", origin="upper", aspect="auto")

    ax.set_xticks(range(len(payload["col_labels"])))
    ax.set_yticks(range(len(payload["row_labels"])))
    ax.set_xticklabels(payload["col_labels"])
    ax.set_yticklabels(payload["row_labels"])
    ax.set_xlabel(f"Goals {payload['away_team']}")
    ax.set_ylabel(f"Goals {payload['home_team']}")
    ax.set_title("Scoreline probability (%)")

    for i in range(percent.shape[0]):
        for j in range(percent.shape[1]):
            value = percent[i, j]
            text = "0.0" if value < 0.05 else f"{value:.1f}"
            color = "white" if value >= percent.max() * 0.55 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Probability (%)")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output
