"""Load the trained model and predict the latest XAUUSD market state."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from src.config import HISTORICAL_DATA_PATH, MODEL_PATH
from src.feature_engineering import build_features, load_market_data
from src.report import PredictionReport, build_prediction_report, format_prediction_report

logger = logging.getLogger(__name__)


def _load_model_bundle(model_path: Path) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train it first with: python main.py train")
    return joblib.load(model_path)


def predict_from_dataframe(
    raw_df: pd.DataFrame,
    model_path: Path = MODEL_PATH,
    technical_context: list[str] | None = None,
    context_biases: dict[str, str] | None = None,
) -> PredictionReport:
    """Predict the latest market state from an in-memory candle DataFrame."""
    bundle = _load_model_bundle(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    label_names = bundle["label_names"]

    features_df = build_features(raw_df, dropna=True)
    if features_df.empty:
        raise ValueError("No feature rows available for prediction.")

    latest_row = features_df.iloc[-1]
    X_latest = latest_row[feature_columns].to_frame().T

    predicted_label = int(model.predict(X_latest)[0])
    class_probabilities = model.predict_proba(X_latest)[0]
    classes = [int(label) for label in model.classes_]
    probabilities_by_label = {label: 0.0 for label in label_names}
    probabilities_by_label.update(dict(zip(classes, class_probabilities)))

    report = build_prediction_report(
        predicted_label,
        probabilities_by_label,
        latest_row,
        technical_context=technical_context,
        context_biases=context_biases,
        model_metadata=bundle,
    )
    logger.info("Generated latest prediction: %s", report.prediction)
    return report


def predict_latest_report(data_path: Path = HISTORICAL_DATA_PATH, model_path: Path = MODEL_PATH) -> PredictionReport:
    """Predict the latest market state from a CSV file and return a structured report."""
    raw_df = load_market_data(data_path)
    return predict_from_dataframe(raw_df, model_path)


def predict_latest(data_path: Path = HISTORICAL_DATA_PATH, model_path: Path = MODEL_PATH) -> str:
    """Predict the latest market state and return a formatted report."""
    report = predict_latest_report(data_path, model_path)
    return format_prediction_report(report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    print(predict_latest())
