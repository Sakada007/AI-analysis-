"""Feature and label generation for model training and prediction."""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    LABEL_BEARISH,
    LABEL_BULLISH,
    LABEL_LOOKAHEAD_PERIODS,
    LABEL_NEUTRAL,
    NEUTRAL_ATR_MULTIPLIER,
)
from src.fundamental_data import add_fundamental_features
from src.indicators import add_indicators
from src.multi_timeframe import add_multi_timeframe_features
from src.smc_features import add_smc_features

logger = logging.getLogger(__name__)


def _parse_time_column(series: pd.Series) -> pd.Series:
    """Parse ISO datetimes or Unix timestamps in seconds/milliseconds."""
    numeric_time = pd.to_numeric(series, errors="coerce")
    if numeric_time.notna().mean() > 0.90:
        median_value = numeric_time.dropna().median()
        unit = "ms" if median_value > 10_000_000_000 else "s"
        return pd.to_datetime(numeric_time, errors="coerce", unit=unit)
    return pd.to_datetime(series, errors="coerce", utc=False)


def load_market_data(path: str | bytes | os.PathLike[str]) -> pd.DataFrame:
    """Load OHLCV data from CSV and normalize schema."""
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"No market data found in {path}. Add historical candles before training.")

    df.columns = [column.strip().lower() for column in df.columns]
    required = {"time", "open", "high", "low", "close"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Historical data is missing required columns: {missing}")

    df["time"] = _parse_time_column(df["time"])
    numeric_columns = [column for column in df.columns if column != "time"]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["time", "open", "high", "low", "close"])
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    if len(df) < 250:
        raise ValueError("At least 250 candles are recommended because EMA200 and labels need warm-up data.")

    return df


def build_features(df: pd.DataFrame, dropna: bool = True, include_external: bool = True) -> pd.DataFrame:
    """Create model-ready features from raw candles."""
    result = add_indicators(df)

    result["close_to_ema20"] = (result["close"] - result["ema20"]) / result["atr"].replace(0, np.nan)
    result["close_to_ema50"] = (result["close"] - result["ema50"]) / result["atr"].replace(0, np.nan)
    result["close_to_ema200"] = (result["close"] - result["ema200"]) / result["atr"].replace(0, np.nan)
    result["ema20_above_ema50"] = (result["ema20"] > result["ema50"]).astype(int)
    result["ema50_above_ema200"] = (result["ema50"] > result["ema200"]).astype(int)

    result = add_smc_features(result)
    if include_external:
        result = add_fundamental_features(result)
        result = add_multi_timeframe_features(result)

    result = result.replace([np.inf, -np.inf], np.nan)

    for column in FEATURE_COLUMNS:
        if column not in result.columns:
            result[column] = 0.0

    if dropna:
        result = result.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    logger.debug("Built features with shape %s.", result.shape)
    return result


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create labels from future price movement normalized by ATR."""
    if "atr" not in df.columns:
        raise ValueError("ATR is required before creating labels. Call build_features first.")

    result = df.copy()
    future_close = result["close"].shift(-LABEL_LOOKAHEAD_PERIODS)
    future_return_points = future_close - result["close"]
    neutral_threshold = result["atr"] * NEUTRAL_ATR_MULTIPLIER

    result["label"] = LABEL_NEUTRAL
    result.loc[future_return_points > neutral_threshold, "label"] = LABEL_BULLISH
    result.loc[future_return_points < -neutral_threshold, "label"] = LABEL_BEARISH
    result = result.dropna(subset=["label", "close"]).iloc[:-LABEL_LOOKAHEAD_PERIODS].reset_index(drop=True)

    class_counts = result["label"].value_counts().to_dict()
    logger.info("Generated labels with class distribution: %s", class_counts)
    return result


def prepare_training_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create a complete training frame containing features and labels."""
    features = build_features(raw_df, dropna=True)
    labeled = add_labels(features)
    if labeled.empty:
        raise ValueError("No labeled training rows were produced. Provide more historical data.")
    return labeled
