"""Train, evaluate, and persist all prediction models."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from .competitions import POISSON_FIT_TIERS
from .config import PipelineConfig
from .data import load_results, split_by_date
from .evaluation import calibration_bins, summarize_predictions
from .features import FeatureBuilder, build_feature_matrix
from .models.baseline import fit_baseline, predict_baseline
from .models.boosting import fit_boosting, predict_boosting
from .models.poisson import PoissonGoalModel


@dataclass
class TrainedBundle:
    baseline: object
    boosting: object
    poisson: PoissonGoalModel
    feature_columns: list[str]
    config: PipelineConfig


def _ensure_artifacts_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log(cfg: PipelineConfig, message: str) -> None:
    if cfg.verbose:
        print(message, flush=True)


def _recent_subset(df: pd.DataFrame, recent_years: int) -> pd.DataFrame:
    if df.empty:
        return df
    cutoff = df["date"].max() - pd.DateOffset(years=recent_years)
    subset = df[df["date"] >= cutoff].copy()
    return subset if not subset.empty else df


def poisson_training_frame(df: pd.DataFrame, recent_years: int) -> pd.DataFrame:
    """Fit Dixon-Coles on recent professional-league matches only."""
    recent = _recent_subset(df, recent_years)
    if "tier" not in recent.columns:
        return recent
    filtered = recent[recent["tier"].isin(POISSON_FIT_TIERS)].copy()
    return filtered if len(filtered) >= 1000 else recent


def train_all(config: PipelineConfig | None = None) -> tuple[TrainedBundle, pd.DataFrame, dict]:
    cfg = config or PipelineConfig()
    started = time.perf_counter()
    _log(cfg, "[train] loading results")
    results = load_results(cfg.results_path)
    _log(cfg, f"[train] loaded {len(results):,} completed matches from {cfg.results_path}")

    feature_started = time.perf_counter()
    _log(cfg, "[train] building chronological feature matrix")
    features = build_feature_matrix(results, strength_half_life_days=cfg.strength_half_life_days)
    _log(cfg, f"[train] feature matrix shape={features.shape} built in {time.perf_counter() - feature_started:.1f}s")

    train_df, val_df, test_df = split_by_date(features, cfg.train_end, cfg.val_end)
    train_fit = pd.concat([train_df, val_df], ignore_index=True)
    _log(
        cfg,
        "[train] split sizes "
        f"train={len(train_df):,} validation={len(val_df):,} test={len(test_df):,} fit={len(train_fit):,}",
    )

    baseline_started = time.perf_counter()
    _log(cfg, "[train] fitting baseline model (elo + logistic regression)")
    baseline = fit_baseline(train_fit, cfg.tabular_features)
    _log(cfg, f"[train] baseline fitted in {time.perf_counter() - baseline_started:.1f}s")

    boosting_started = time.perf_counter()
    _log(cfg, f"[train] fitting boosting model (n_estimators={cfg.boosting_estimators})")
    boosting = fit_boosting(train_fit, cfg.tabular_features, n_estimators=cfg.boosting_estimators)
    _log(cfg, f"[train] boosting fitted in {time.perf_counter() - boosting_started:.1f}s")

    poisson_train = poisson_training_frame(train_fit, cfg.poisson_recent_years)
    poisson_started = time.perf_counter()
    _log(
        cfg,
        "[train] fitting Poisson model "
        f"on recent league subset of {len(poisson_train):,} matches spanning {cfg.poisson_recent_years} years "
        f"(maxiter={cfg.poisson_maxiter})",
    )
    poisson = PoissonGoalModel(verbose=cfg.verbose).fit(
        poisson_train,
        maxiter=cfg.poisson_maxiter,
        maxfun=cfg.poisson_maxfun,
    )
    _log(cfg, f"[train] poisson fitted in {time.perf_counter() - poisson_started:.1f}s")

    evaluation_rows = []
    calibration = {}
    for split_name, split_df in (("validation", val_df), ("test", test_df)):
        if split_df.empty:
            continue
        split_started = time.perf_counter()
        _log(cfg, f"[train] evaluating {split_name} split on {len(split_df):,} matches")
        y_true = split_df["result_class"].to_numpy()
        model_outputs = {
            "baseline": predict_baseline(baseline, split_df, cfg.tabular_features),
            "poisson": poisson.predict_dataframe(split_df),
            "boosting": predict_boosting(boosting, split_df, cfg.tabular_features),
        }
        for model_name, proba in model_outputs.items():
            summary = summarize_predictions(model_name, y_true, proba)
            summary["split"] = split_name
            evaluation_rows.append(summary)
            if split_name == "test":
                calibration[model_name] = calibration_bins(y_true, proba)
        _log(cfg, f"[train] completed {split_name} evaluation in {time.perf_counter() - split_started:.1f}s")

    metrics_df = pd.DataFrame(evaluation_rows)
    bundle = TrainedBundle(
        baseline=baseline,
        boosting=boosting,
        poisson=poisson,
        feature_columns=cfg.tabular_features,
        config=cfg,
    )
    _log(cfg, f"[train] training pipeline completed in {time.perf_counter() - started:.1f}s")
    return bundle, metrics_df, calibration


def save_bundle(bundle: TrainedBundle, metrics_df: pd.DataFrame, calibration: dict, artifacts_dir: Path | None = None) -> Path:
    out = _ensure_artifacts_dir(artifacts_dir or bundle.config.artifacts_dir)
    joblib.dump(bundle.baseline, out / "baseline.joblib")
    joblib.dump(bundle.boosting, out / "boosting.joblib")
    joblib.dump(bundle.poisson, out / "poisson.joblib")
    metrics_df.to_csv(out / "evaluation_metrics.csv", index=False)
    with (out / "calibration_test.json").open("w", encoding="utf-8") as fh:
        json.dump(calibration, fh, indent=2)
    meta = {
        "feature_columns": bundle.feature_columns,
        "train_end": bundle.config.train_end,
        "val_end": bundle.config.val_end,
        "results_path": str(bundle.config.results_path),
        "fast_mode": bundle.config.fast_mode,
        "poisson_maxiter": bundle.config.poisson_maxiter,
        "poisson_maxfun": bundle.config.poisson_maxfun,
        "poisson_recent_years": bundle.config.poisson_recent_years,
        "boosting_estimators": bundle.config.boosting_estimators,
    }
    with (out / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return out


def load_bundle(artifacts_dir: Path | str) -> TrainedBundle:
    root = Path(artifacts_dir)
    with (root / "metadata.json").open(encoding="utf-8") as fh:
        meta = json.load(fh)
    cfg = PipelineConfig(
        train_end=meta["train_end"],
        val_end=meta["val_end"],
        results_path=Path(meta["results_path"]),
        artifacts_dir=root,
        tabular_features=meta["feature_columns"],
        fast_mode=meta.get("fast_mode", False),
        poisson_maxiter=meta.get("poisson_maxiter", PipelineConfig().poisson_maxiter),
        poisson_maxfun=meta.get("poisson_maxfun", PipelineConfig().poisson_maxfun),
        poisson_recent_years=meta.get("poisson_recent_years", PipelineConfig().poisson_recent_years),
        boosting_estimators=meta.get("boosting_estimators", PipelineConfig().boosting_estimators),
    )
    return TrainedBundle(
        baseline=joblib.load(root / "baseline.joblib"),
        boosting=joblib.load(root / "boosting.joblib"),
        poisson=joblib.load(root / "poisson.joblib"),
        feature_columns=meta["feature_columns"],
        config=cfg,
    )


def build_live_feature_builder(config: PipelineConfig | None = None) -> FeatureBuilder:
    cfg = config or PipelineConfig()
    results = load_results(cfg.results_path)
    builder = FeatureBuilder(strength_half_life_days=cfg.strength_half_life_days)
    for row in results.itertuples(index=False):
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
    return builder
