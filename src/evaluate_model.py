"""Evaluate a saved market classifier."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import CONFUSION_MATRIX_PATH, HISTORICAL_DATA_PATH, LABEL_NAMES, MODEL_PATH, TEST_SIZE
from src.data_quality import validate_market_data
from src.feature_engineering import load_market_data, prepare_training_frame

logger = logging.getLogger(__name__)


def evaluate_model(
    data_path: Path = HISTORICAL_DATA_PATH,
    model_path: Path = MODEL_PATH,
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> dict:
    """Evaluate the saved model on the latest chronological test split."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train it first with: python main.py train")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    raw_df = load_market_data(data_path)
    quality_warnings = validate_market_data(raw_df)
    for warning in quality_warnings:
        logger.warning("Data quality warning: %s", warning)

    training_df = prepare_training_frame(raw_df)
    X = training_df[feature_columns]
    y = training_df["label"].astype(int)

    _, X_test, _, y_test = train_test_split(X, y, test_size=TEST_SIZE, shuffle=False)
    predictions = model.predict(X_test)

    labels = sorted(LABEL_NAMES)
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=[LABEL_NAMES[label] for label in labels],
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[LABEL_NAMES[label] for label in labels],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("XAUUSD Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    logger.info("Saved confusion matrix to %s.", output_path)
    logger.info("Evaluation report:\n%s", report)
    return {
        "classification_report": report,
        "confusion_matrix_path": str(output_path),
        "quality_warnings": quality_warnings,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    result = evaluate_model()
    print(result["classification_report"])
