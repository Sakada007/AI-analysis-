"""Multi-timeframe feature and live-context utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import CONTEXT_TIMEFRAMES, MULTI_TIMEFRAME_DATA_PATHS, MULTI_TIMEFRAME_FEATURE_COLUMNS
from src.indicators import add_indicators

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeframeContext:
    lines: list[str]
    biases: dict[str, str]


def _empty_multi_timeframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in MULTI_TIMEFRAME_FEATURE_COLUMNS:
        result[column] = 0.0
    return result


def _base_context_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    features = add_indicators(raw_df)
    features["close_to_ema200"] = (features["close"] - features["ema200"]) / features["atr"].replace(0, pd.NA)
    features["trend_bias"] = 0
    features.loc[(features["ema20"] > features["ema50"]) & (features["ema50"] > features["ema200"]), "trend_bias"] = 1
    features.loc[(features["ema20"] < features["ema50"]) & (features["ema50"] < features["ema200"]), "trend_bias"] = -1
    return features.replace([float("inf"), float("-inf")], pd.NA).dropna(
        subset=["rsi", "macd_hist", "trend_bias", "trend_strength", "close_to_ema200"]
    )


def add_multi_timeframe_features(market_df: pd.DataFrame, data_paths: dict[str, Path] | None = None) -> pd.DataFrame:
    """Merge optional M15/H4/D1 context features into the main timeframe."""
    result = market_df.sort_values("time").copy()
    data_paths = data_paths or MULTI_TIMEFRAME_DATA_PATHS

    for timeframe in CONTEXT_TIMEFRAMES:
        prefix = timeframe.lower()
        defaults = {
            f"{prefix}_rsi": 50.0,
            f"{prefix}_macd_hist": 0.0,
            f"{prefix}_trend_bias": 0.0,
            f"{prefix}_trend_strength": 0.0,
            f"{prefix}_close_to_ema200": 0.0,
        }
        path = data_paths.get(timeframe)
        if path is None or not path.exists() or path.stat().st_size == 0:
            for column, value in defaults.items():
                result[column] = value
            continue

        try:
            raw_context = pd.read_csv(path)
            if raw_context.empty:
                raise ValueError("context file is empty")
            raw_context.columns = [column.strip().lower() for column in raw_context.columns]
            raw_context["time"] = pd.to_datetime(raw_context["time"], errors="coerce")
            numeric_columns = [column for column in raw_context.columns if column != "time"]
            raw_context[numeric_columns] = raw_context[numeric_columns].apply(pd.to_numeric, errors="coerce")
            raw_context = raw_context.dropna(subset=["time", "open", "high", "low", "close"]).sort_values("time")
            context_features = _base_context_features(raw_context)
            context_features = context_features[["time", "rsi", "macd_hist", "trend_bias", "trend_strength", "close_to_ema200"]]
            context_features = context_features.rename(
                columns={
                    "rsi": f"{prefix}_rsi",
                    "macd_hist": f"{prefix}_macd_hist",
                    "trend_bias": f"{prefix}_trend_bias",
                    "trend_strength": f"{prefix}_trend_strength",
                    "close_to_ema200": f"{prefix}_close_to_ema200",
                }
            )
            result = pd.merge_asof(result, context_features, on="time", direction="backward")
            for column, value in defaults.items():
                result[column] = result[column].ffill().fillna(value)
            logger.info("Merged %s context features from %s.", timeframe, path)
        except Exception as exc:
            logger.warning("Could not merge %s context features from %s: %s", timeframe, path, exc)
            for column, value in defaults.items():
                if column not in result.columns:
                    result[column] = value
                result[column] = result[column].fillna(value)

    return result


def summarize_live_timeframes(timeframe_data: dict[str, pd.DataFrame]) -> TimeframeContext:
    """Summarize live M15/H4/D1 context for the assistant report."""
    lines: list[str] = []
    biases: dict[str, str] = {}

    for timeframe, raw_df in timeframe_data.items():
        try:
            features = _base_context_features(raw_df)
            if features.empty:
                continue
            latest = features.iloc[-1]
            if latest["trend_bias"] > 0:
                bias = "Bullish"
            elif latest["trend_bias"] < 0:
                bias = "Bearish"
            else:
                bias = "Neutral"
            biases[timeframe] = bias
            macd_state = "bullish" if latest["macd_hist"] > 0 else "bearish"
            lines.append(
                f"{timeframe}: {bias} trend, RSI {latest['rsi']:.2f}, MACD histogram {macd_state}."
            )
        except Exception as exc:
            logger.warning("Could not summarize %s context: %s", timeframe, exc)

    if not lines:
        lines.append("No higher/lower timeframe context was available.")

    return TimeframeContext(lines=lines, biases=biases)
