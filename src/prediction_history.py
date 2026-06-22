"""Prediction history logging for local analysis sessions."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import PREDICTION_HISTORY_PATH
from src.report import PredictionReport

logger = logging.getLogger(__name__)


def append_prediction_history(
    report: PredictionReport,
    symbol: str,
    timeframe: str,
    candle_time: datetime | str,
    output_path: Path = PREDICTION_HISTORY_PATH,
) -> None:
    """Append one prediction row to CSV for later review."""
    row = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "symbol": symbol,
        "timeframe": timeframe,
        "candle_time": str(candle_time),
        "prediction": report.prediction,
        "confidence": report.confidence,
        "bullish_probability": report.probabilities.get("Bullish", 0.0),
        "neutral_probability": report.probabilities.get("Neutral", 0.0),
        "bearish_probability": report.probabilities.get("Bearish", 0.0),
        "indicators": " | ".join(report.indicators),
        "confidence_notes": " | ".join(report.confidence_notes),
        "technical_context": " | ".join(report.technical_context),
        "fundamental_context": " | ".join(report.fundamental_context),
        "model_context": " | ".join(report.model_context),
        "reasoning": " | ".join(report.reasoning),
        "assistant_view": report.assistant_view,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = not output_path.exists()
    pd.DataFrame([row]).to_csv(output_path, mode="a", header=header, index=False)
    logger.info("Saved prediction history row to %s.", output_path)
