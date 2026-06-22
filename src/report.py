"""Human-readable market analysis reporting."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import (
    HIGH_CONFIDENCE_MIN_MARGIN,
    HIGH_CONFIDENCE_MIN_PROBABILITY,
    LABEL_BEARISH,
    LABEL_BULLISH,
    LABEL_NEUTRAL,
    LABEL_NAMES,
    MEDIUM_CONFIDENCE_MIN_MARGIN,
    MEDIUM_CONFIDENCE_MIN_PROBABILITY,
    MIN_VALIDATION_BALANCED_ACCURACY_FOR_CONFIDENCE,
)
from src.fundamental_data import summarize_fundamental_context


@dataclass(frozen=True)
class PredictionReport:
    prediction: str
    probabilities: dict[str, float]
    confidence: str
    indicators: list[str]
    reasoning: list[str]
    confidence_notes: list[str] = field(default_factory=list)
    technical_context: list[str] = field(default_factory=list)
    fundamental_context: list[str] = field(default_factory=list)
    model_context: list[str] = field(default_factory=list)
    assistant_view: str = ""


def _probability_margin(probabilities: dict[str, float]) -> tuple[str, float, float]:
    ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    top_label, top_probability = ordered[0]
    second_probability = ordered[1][1] if len(ordered) > 1 else 0.0
    return top_label, top_probability, top_probability - second_probability


def confidence_from_probabilities(
    probabilities: dict[str, float],
    prediction: str,
    latest_row: pd.Series,
    context_biases: dict[str, str] | None = None,
    model_metadata: dict | None = None,
) -> tuple[str, list[str]]:
    """Calculate confidence from probability strength, margin, and context agreement."""
    top_label, top_probability, margin = _probability_margin(probabilities)
    notes: list[str] = []

    if top_label != prediction:
        notes.append("Model top probability does not match the predicted label.")
    if top_probability < MEDIUM_CONFIDENCE_MIN_PROBABILITY:
        notes.append("Top probability is below the medium-confidence threshold.")
    if margin < MEDIUM_CONFIDENCE_MIN_MARGIN:
        notes.append("Top two probabilities are close, so directional edge is weak.")

    conflict_count = 0
    if prediction == "Bullish":
        if latest_row["ema20"] <= latest_row["ema50"]:
            conflict_count += 1
        if latest_row["macd"] <= latest_row["macd_signal"]:
            conflict_count += 1
        if latest_row["rsi"] < 50:
            conflict_count += 1
    elif prediction == "Bearish":
        if latest_row["ema20"] >= latest_row["ema50"]:
            conflict_count += 1
        if latest_row["macd"] >= latest_row["macd_signal"]:
            conflict_count += 1
        if latest_row["rsi"] > 50:
            conflict_count += 1

    if conflict_count:
        notes.append(f"{conflict_count} core technical signal(s) conflict with the prediction.")

    context_biases = context_biases or {}
    directional_context = [bias for bias in context_biases.values() if bias in {"Bullish", "Bearish"}]
    if prediction in {"Bullish", "Bearish"} and directional_context:
        agreements = sum(1 for bias in directional_context if bias == prediction)
        disagreements = sum(1 for bias in directional_context if bias != prediction)
        if disagreements > agreements:
            notes.append("Higher/lower timeframe context conflicts with the prediction.")

    macro_event_active = latest_row.get("fomc_event", 0.0) or latest_row.get("high_impact_event", 0.0)
    if macro_event_active:
        notes.append("High-impact fundamental event flag is active.")

    model_metadata = model_metadata or {}
    validation_balanced_accuracy = model_metadata.get("validation_balanced_accuracy")
    if validation_balanced_accuracy is not None and validation_balanced_accuracy < MIN_VALIDATION_BALANCED_ACCURACY_FOR_CONFIDENCE:
        notes.append(
            "Saved model validation is weak, so high-confidence output is disabled until retraining improves."
        )

    if top_probability >= HIGH_CONFIDENCE_MIN_PROBABILITY and margin >= HIGH_CONFIDENCE_MIN_MARGIN and not notes:
        return "High", notes
    if top_probability >= MEDIUM_CONFIDENCE_MIN_PROBABILITY and margin >= MEDIUM_CONFIDENCE_MIN_MARGIN and conflict_count <= 1:
        return "Medium", notes
    return "Low", notes


def build_assistant_view(prediction: str, confidence: str, confidence_notes: list[str]) -> str:
    """Create a concise assistant-style final view."""
    if confidence == "High":
        return f"{prediction} is the dominant model view and supporting conditions are aligned."
    if confidence == "Medium":
        return f"{prediction} is the model view, but some confirmation is still missing."
    if prediction == "Neutral":
        return "Market direction is unclear; technical conditions do not justify a strong directional view."
    if confidence_notes:
        return f"{prediction} is only a weak model lean; treat it as uncertain because {confidence_notes[0].lower()}"
    return f"{prediction} is only a weak model lean; wait for clearer confirmation."


def explain_latest_row(row: pd.Series) -> tuple[list[str], list[str]]:
    """Create concise indicator facts and model reasoning hints."""
    indicators: list[str] = []
    reasoning: list[str] = []

    indicators.append("EMA20 > EMA50" if row["ema20"] > row["ema50"] else "EMA20 <= EMA50")
    indicators.append(f"RSI = {row['rsi']:.2f}")
    indicators.append("MACD = Bullish" if row["macd"] > row["macd_signal"] else "MACD = Bearish")

    if row["ema20"] > row["ema50"] > row["ema200"]:
        reasoning.append("Short and medium EMAs are aligned above the long-term EMA, indicating bullish trend structure.")
    elif row["ema20"] < row["ema50"] < row["ema200"]:
        reasoning.append("Short and medium EMAs are aligned below the long-term EMA, indicating bearish trend structure.")
    else:
        reasoning.append("EMA alignment is mixed, which reduces directional conviction.")

    if row["rsi"] >= 70:
        reasoning.append("RSI is elevated, so bullish momentum may be extended.")
    elif row["rsi"] <= 30:
        reasoning.append("RSI is depressed, so bearish momentum may be extended.")
    elif row["rsi"] >= 55:
        reasoning.append("RSI supports positive momentum.")
    elif row["rsi"] <= 45:
        reasoning.append("RSI supports negative momentum.")
    else:
        reasoning.append("RSI is near the middle of its range, supporting a neutral read.")

    if row["macd"] > row["macd_signal"]:
        reasoning.append("MACD is above its signal line, supporting bullish momentum.")
    else:
        reasoning.append("MACD is below its signal line, supporting bearish momentum.")

    return indicators, reasoning


def build_prediction_report(
    predicted_label: int,
    probabilities_by_label: dict[int, float],
    latest_row: pd.Series,
    technical_context: list[str] | None = None,
    context_biases: dict[str, str] | None = None,
    model_metadata: dict | None = None,
) -> PredictionReport:
    """Build structured prediction report."""
    prediction = LABEL_NAMES[predicted_label]
    probabilities = {
        LABEL_NAMES[LABEL_BULLISH]: probabilities_by_label.get(LABEL_BULLISH, 0.0),
        LABEL_NAMES[LABEL_NEUTRAL]: probabilities_by_label.get(LABEL_NEUTRAL, 0.0),
        LABEL_NAMES[LABEL_BEARISH]: probabilities_by_label.get(LABEL_BEARISH, 0.0),
    }
    indicators, reasoning = explain_latest_row(latest_row)
    confidence, confidence_notes = confidence_from_probabilities(
        probabilities,
        prediction,
        latest_row,
        context_biases,
        model_metadata,
    )
    fundamental_context = summarize_fundamental_context(latest_row)
    model_context = []
    if model_metadata:
        if model_metadata.get("model_name"):
            model_context.append(f"Model = {model_metadata['model_name']}")
        if model_metadata.get("validation_balanced_accuracy") is not None:
            model_context.append(f"Validation balanced accuracy = {model_metadata['validation_balanced_accuracy']:.4f}")
        if model_metadata.get("validation_macro_f1") is not None:
            model_context.append(f"Validation macro F1 = {model_metadata['validation_macro_f1']:.4f}")
    assistant_view = build_assistant_view(prediction, confidence, confidence_notes)
    return PredictionReport(
        prediction=prediction,
        probabilities=probabilities,
        confidence=confidence,
        indicators=indicators,
        reasoning=reasoning,
        confidence_notes=confidence_notes,
        technical_context=technical_context or [],
        fundamental_context=fundamental_context,
        model_context=model_context,
        assistant_view=assistant_view,
    )


def format_prediction_report(report: PredictionReport) -> str:
    """Format a report for console output."""
    probability_lines = "\n".join(
        f"{label}: {probability * 100:.2f}%" for label, probability in report.probabilities.items()
    )
    indicator_lines = "\n".join(report.indicators)
    reasoning_lines = "\n".join(f"- {line}" for line in report.reasoning)
    confidence_note_lines = "\n".join(f"- {line}" for line in report.confidence_notes) or "- No major confidence warnings."
    technical_context_lines = "\n".join(f"- {line}" for line in report.technical_context) or "- No multi-timeframe context supplied."
    fundamental_context_lines = "\n".join(f"- {line}" for line in report.fundamental_context)
    model_context_lines = "\n".join(f"- {line}" for line in report.model_context) or "- No saved model validation metadata."

    return f"""==================================
XAUUSD AI MARKET ANALYSIS
==================================

Prediction:
{report.prediction}

Probability:
{probability_lines}

Indicators:
{indicator_lines}

Confidence:
{report.confidence}

Confidence Checks:
{confidence_note_lines}

Technical Context:
{technical_context_lines}

Fundamental Context:
{fundamental_context_lines}

Model Context:
{model_context_lines}

Reasoning:
{reasoning_lines}

Assistant View:
{report.assistant_view}

=================================="""
