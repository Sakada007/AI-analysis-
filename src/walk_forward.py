"""Walk-forward validation for time-series model evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import FEATURE_COLUMNS, HISTORICAL_DATA_PATH, LABEL_LOOKAHEAD_PERIODS, WALK_FORWARD_RESULTS_PATH
from src.feature_engineering import load_market_data, prepare_training_frame
from src.train_model import build_model

logger = logging.getLogger(__name__)


def walk_forward_validate(
    data_path: Path = HISTORICAL_DATA_PATH,
    output_path: Path = WALK_FORWARD_RESULTS_PATH,
    folds: int = 5,
    min_train_size: int = 1000,
    model_name: str = "random_forest",
) -> dict:
    """Run expanding-window walk-forward validation."""
    raw_df = load_market_data(data_path)
    training_df = prepare_training_frame(raw_df)

    if len(training_df) < min_train_size + folds * 100:
        raise ValueError(
            f"Not enough rows for walk-forward validation. Have {len(training_df)}, "
            f"need at least about {min_train_size + folds * 100}."
        )

    test_size = (len(training_df) - min_train_size) // folds
    rows: list[dict] = []

    for fold in range(folds):
        train_end = min_train_size + fold * test_size
        test_start = train_end
        test_end = test_start + test_size
        if fold == folds - 1:
            test_end = len(training_df)

        safe_train_end = max(0, train_end - LABEL_LOOKAHEAD_PERIODS)
        train_df = training_df.iloc[:safe_train_end]
        test_df = training_df.iloc[test_start:test_end]

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["label"].astype(int)
        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df["label"].astype(int)

        if y_train.nunique() < 2 or y_test.empty:
            logger.warning("Skipping fold %d because it has insufficient class variety.", fold + 1)
            continue

        model = build_model(model_name)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        rows.append(
            {
                "fold": fold + 1,
                "train_start": str(train_df["time"].min()),
                "train_end": str(train_df["time"].max()),
                "test_start": str(test_df["time"].min()),
                "test_end": str(test_df["time"].max()),
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "accuracy": accuracy_score(y_test, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            }
        )

    if not rows:
        raise ValueError("No valid walk-forward folds were produced.")

    results_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    summary = {
        "folds": len(results_df),
        "mean_accuracy": float(results_df["accuracy"].mean()),
        "mean_balanced_accuracy": float(results_df["balanced_accuracy"].mean()),
        "mean_macro_f1": float(results_df["macro_f1"].mean()),
        "results_path": str(output_path),
    }
    logger.info("Walk-forward summary: %s", summary)
    return {"summary": summary, "results": results_df}
