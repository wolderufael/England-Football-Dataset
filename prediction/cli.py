"""Command-line interface for training and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import (
    BOOSTING_FAST_ESTIMATORS,
    DEFAULT_TOURNAMENT,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    POISSON_FAST_MAXFUN,
    POISSON_FAST_MAXITER,
    POISSON_FAST_RECENT_YEARS,
    RESULTS_PATH,
    PipelineConfig,
)
from .parse import parse_and_write
from .predict import predict_match
from .score_matrix import format_score_matrix_table, save_score_matrix_heatmap
from .training import save_bundle, train_all
from .walk_forward import mean_metrics_by_model, yearly_walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="English club football match prediction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    parse = sub.add_parser("parse", help="Parse Football.TXT season files into results.csv")
    parse.add_argument("--output", default=None, help="CSV output path (default: repo-root results.csv)")
    parse.add_argument("--quiet", action="store_true")

    train = sub.add_parser("train", help="Train models and save artifacts")
    train.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    train.add_argument("--val-end", default=DEFAULT_VAL_END)
    train.add_argument("--artifacts-dir", default=None)
    train.add_argument("--fast", action="store_true", help="Use faster training settings optimized for modest hardware")
    train.add_argument("--quiet", action="store_true", help="Reduce progress logging")
    train.add_argument("--poisson-maxiter", type=int, default=None)
    train.add_argument("--poisson-maxfun", type=int, default=None)
    train.add_argument("--poisson-recent-years", type=int, default=None)
    train.add_argument("--boosting-estimators", type=int, default=None)

    backtest = sub.add_parser("backtest", help="Run yearly walk-forward backtest")
    backtest.add_argument("--start-year", type=int, default=2015)

    predict = sub.add_parser("predict", help="Predict one upcoming fixture")
    predict.add_argument("--home", required=True)
    predict.add_argument("--away", required=True)
    predict.add_argument("--date", required=True, help="YYYY-MM-DD")
    predict.add_argument("--tournament", default=DEFAULT_TOURNAMENT)
    predict.add_argument("--neutral", action="store_true")
    predict.add_argument("--artifacts-dir", default=None)
    predict.add_argument("--max-goals", type=int, default=5, help="Score matrix size (0..N goals per team)")
    predict.add_argument(
        "--heatmap",
        default=None,
        help="Optional PNG output path for scoreline heatmap, e.g. prediction/artifacts/ars_cov_matrix.png",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "parse":
        out = parse_and_write(
            output_path=Path(args.output) if args.output else RESULTS_PATH,
            verbose=not args.quiet,
        )
        print(f"Saved results to {out}")

    elif args.command == "train":
        fast_mode = bool(args.fast)
        cfg = PipelineConfig(
            train_end=args.train_end,
            val_end=args.val_end,
            artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else PipelineConfig().artifacts_dir,
            fast_mode=fast_mode,
            verbose=not args.quiet,
            poisson_maxiter=args.poisson_maxiter or (POISSON_FAST_MAXITER if fast_mode else PipelineConfig().poisson_maxiter),
            poisson_maxfun=args.poisson_maxfun or (POISSON_FAST_MAXFUN if fast_mode else PipelineConfig().poisson_maxfun),
            poisson_recent_years=args.poisson_recent_years or (
                POISSON_FAST_RECENT_YEARS if fast_mode else PipelineConfig().poisson_recent_years
            ),
            boosting_estimators=args.boosting_estimators or (
                BOOSTING_FAST_ESTIMATORS if fast_mode else PipelineConfig().boosting_estimators
            ),
        )
        if cfg.verbose:
            print(
                "[train] configuration "
                f"fast_mode={cfg.fast_mode} train_end={cfg.train_end} val_end={cfg.val_end} "
                f"poisson_maxiter={cfg.poisson_maxiter} poisson_maxfun={cfg.poisson_maxfun} "
                f"poisson_recent_years={cfg.poisson_recent_years} "
                f"boosting_estimators={cfg.boosting_estimators}",
                flush=True,
            )
        bundle, metrics_df, calibration = train_all(cfg)
        out = save_bundle(bundle, metrics_df, calibration, cfg.artifacts_dir)
        print(f"Saved artifacts to {out}")
        print(metrics_df.to_string(index=False))

    elif args.command == "backtest":
        folds = yearly_walk_forward(start_year=args.start_year)
        summary = mean_metrics_by_model(folds)
        print("Walk-forward mean metrics by model:")
        print(summary.to_string(index=False))
        for fold in folds:
            print(f"\nYear {fold.year} ({fold.n_matches} matches)")
            for metric in fold.metrics:
                print(
                    f"  {metric['model']}: log_loss={metric['log_loss']:.4f}, "
                    f"brier={metric['brier_score']:.4f}, acc={metric['accuracy']:.4f}"
                )

    elif args.command == "predict":
        artifacts = Path(args.artifacts_dir) if args.artifacts_dir else PipelineConfig().artifacts_dir
        result = predict_match(
            home_team=args.home,
            away_team=args.away,
            match_date=args.date,
            tournament=args.tournament,
            neutral=args.neutral,
            artifacts_dir=artifacts,
            matrix_max_goals=args.max_goals,
        )
        print(format_score_matrix_table(result.score_matrix))
        print()
        if args.heatmap:
            heatmap_path = save_score_matrix_heatmap(result.score_matrix, args.heatmap)
            print(f"Saved scoreline heatmap to {heatmap_path}")
            print()
        print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
