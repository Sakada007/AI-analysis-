"""Command-line entry point for the XAUUSD analysis AI."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime

from src.collect_data import collect_historical_data, collect_multiple_timeframes
from src.config import (
    DEFAULT_LIVE_CANDLES,
    DEFAULT_LIVE_INTERVAL_SECONDS,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    HISTORICAL_DATA_PATH,
    MULTI_TIMEFRAME_DATA_PATHS,
)
from src.data_quality import validate_market_data
from src.evaluate_model import evaluate_model
from src.feature_engineering import load_market_data
from src.live_analysis import run_live_analysis
from src.predict import predict_latest
from src.train_model import train_model
from src.walk_forward import walk_forward_validate


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def parse_date(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid date '{value}'. Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="XAUUSD Machine Learning Trading Analysis AI")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser("collect", help="Collect read-only historical candles from MetaTrader 5.")
    collect_parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Symbol to collect, default XAUUSD.")
    collect_parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME, help="MT5 timeframe: M1, M5, M15, M30, H1, H4, D1.")
    collect_parser.add_argument("--start", required=True, type=parse_date, help="Start date, e.g. 2024-01-01.")
    collect_parser.add_argument("--end", required=True, type=parse_date, help="End date, e.g. 2026-06-12.")

    collect_mtf_parser = subparsers.add_parser(
        "collect-mtf",
        help="Collect H1 plus M15/H4/D1 CSV files for multi-timeframe training features.",
    )
    collect_mtf_parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Symbol to collect, default XAUUSD.")
    collect_mtf_parser.add_argument("--main-timeframe", default=DEFAULT_TIMEFRAME, help="Main model timeframe, default H1.")
    collect_mtf_parser.add_argument("--start", required=True, type=parse_date, help="Start date, e.g. 2020-01-01.")
    collect_mtf_parser.add_argument("--end", required=True, type=parse_date, help="End date, e.g. 2026-06-12.")

    train_parser = subparsers.add_parser("train", help="Train and save the market analysis model.")
    train_parser.add_argument(
        "--model",
        default="random_forest",
        choices=["random_forest", "extra_trees", "hist_gradient_boosting", "logistic_regression", "auto"],
        help="Model to train. Use auto to compare supported models and save the best validation model.",
    )
    subparsers.add_parser("evaluate", help="Evaluate the saved model.")
    subparsers.add_parser("predict", help="Predict the latest market state.")
    subparsers.add_parser("quality", help="Run data quality checks on historical_data.csv.")

    walk_parser = subparsers.add_parser("walk-forward", help="Run expanding-window walk-forward validation.")
    walk_parser.add_argument("--folds", type=int, default=5, help="Number of walk-forward folds.")
    walk_parser.add_argument("--min-train-size", type=int, default=1000, help="Minimum starting training rows.")
    walk_parser.add_argument(
        "--model",
        default="random_forest",
        choices=["random_forest", "extra_trees", "hist_gradient_boosting", "logistic_regression"],
        help="Model to validate.",
    )

    live_parser = subparsers.add_parser("live", help="Run local read-only live analysis from MT5.")
    live_parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Symbol to analyze, default XAUUSD.")
    live_parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME, help="MT5 timeframe: M1, M5, M15, M30, H1, H4, D1.")
    live_parser.add_argument("--candles", type=int, default=DEFAULT_LIVE_CANDLES, help="Recent candles to load each cycle.")
    live_parser.add_argument(
        "--interval-seconds",
        type=int,
        default=DEFAULT_LIVE_INTERVAL_SECONDS,
        help="Seconds between analysis cycles.",
    )
    live_parser.add_argument("--once", action="store_true", help="Run one live analysis cycle and exit.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.verbose)

    try:
        if args.command == "collect":
            df = collect_historical_data(args.symbol, args.timeframe, args.start, args.end)
            print(f"Collected {len(df)} candles for {args.symbol}.")
        elif args.command == "collect-mtf":
            counts = collect_multiple_timeframes(
                symbol=args.symbol,
                timeframes=MULTI_TIMEFRAME_DATA_PATHS,
                start=args.start,
                end=args.end,
                main_timeframe=args.main_timeframe,
                main_output_path=HISTORICAL_DATA_PATH,
            )
            for timeframe, count in counts.items():
                print(f"Collected {count} candles for {args.symbol} {timeframe}.")
        elif args.command == "train":
            result = train_model(model_name=args.model)
            print(result["classification_report"])
            print(f"Model: {result['model_name']}")
            print(f"Balanced accuracy: {result['balanced_accuracy']:.4f}")
            print(f"Macro F1: {result['macro_f1']:.4f}")
            if not result["model_comparison"].empty:
                print(result["model_comparison"].to_string(index=False))
            print(f"Saved model: {result['model_path']}")
        elif args.command == "evaluate":
            result = evaluate_model()
            print(result["classification_report"])
            print(f"Saved confusion matrix: {result['confusion_matrix_path']}")
        elif args.command == "predict":
            print(predict_latest())
        elif args.command == "quality":
            raw_df = load_market_data(HISTORICAL_DATA_PATH)
            warnings = validate_market_data(raw_df)
            if warnings:
                print("Data quality warnings:")
                for warning in warnings:
                    print(f"- {warning}")
            else:
                print("Data quality checks passed.")
        elif args.command == "walk-forward":
            result = walk_forward_validate(folds=args.folds, min_train_size=args.min_train_size, model_name=args.model)
            print(result["results"].to_string(index=False))
            print(f"Saved results: {result['summary']['results_path']}")
            print(
                "Mean scores: "
                f"accuracy={result['summary']['mean_accuracy']:.4f}, "
                f"balanced_accuracy={result['summary']['mean_balanced_accuracy']:.4f}, "
                f"macro_f1={result['summary']['mean_macro_f1']:.4f}"
            )
        elif args.command == "live":
            run_live_analysis(
                symbol=args.symbol,
                timeframe=args.timeframe,
                candles=args.candles,
                interval_seconds=args.interval_seconds,
                once=args.once,
            )
        else:
            parser.error(f"Unknown command: {args.command}")
    except Exception as exc:
        logging.exception("Command failed.")
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
