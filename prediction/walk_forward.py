"""Walk-forward backtesting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import BACKTEST_START_YEAR, PipelineConfig
from .data import load_results
from .evaluation import summarize_predictions
from .features import build_feature_matrix
from .models.baseline import fit_baseline, predict_baseline
from .models.boosting import fit_boosting, predict_boosting
from .models.poisson import PoissonGoalModel
from .training import poisson_training_frame


@dataclass
class BacktestFold:
    year: int
    n_matches: int
    metrics: list[dict[str, float | str]]


def yearly_walk_forward(
    config: PipelineConfig | None = None,
    start_year: int = BACKTEST_START_YEAR,
) -> list[BacktestFold]:
    cfg = config or PipelineConfig()
    results = load_results(cfg.results_path)
    features = build_feature_matrix(results, strength_half_life_days=cfg.strength_half_life_days)
    features["year"] = features["date"].dt.year

    folds: list[BacktestFold] = []
    years = sorted(y for y in features["year"].unique() if y >= start_year)

    for year in years:
        train = features[features["year"] < year]
        test = features[features["year"] == year]
        if len(train) < 1000 or len(test) == 0:
            continue

        baseline = fit_baseline(train, cfg.tabular_features)
        boosting = fit_boosting(train, cfg.tabular_features)
        poisson = PoissonGoalModel().fit(poisson_training_frame(train, cfg.poisson_recent_years))

        y_true = test["result_class"].to_numpy()
        metrics = [
            summarize_predictions("baseline", y_true, predict_baseline(baseline, test, cfg.tabular_features)),
            summarize_predictions("poisson", y_true, poisson.predict_dataframe(test)),
            summarize_predictions("boosting", y_true, predict_boosting(boosting, test, cfg.tabular_features)),
        ]
        folds.append(BacktestFold(year=year, n_matches=len(test), metrics=metrics))
    return folds


def aggregate_fold_metrics(folds: list[BacktestFold]) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for fold in folds:
        for metric in fold.metrics:
            rows.append({"year": fold.year, **metric})
    return pd.DataFrame(rows)


def mean_metrics_by_model(folds: list[BacktestFold]) -> pd.DataFrame:
    agg = aggregate_fold_metrics(folds)
    if agg.empty:
        return agg
    return (
        agg.groupby("model", as_index=False)[["log_loss", "brier_score", "accuracy"]]
        .mean()
        .sort_values("log_loss")
    )
