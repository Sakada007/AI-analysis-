"""Technical indicator calculations used by the ML pipeline."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def ema(series: pd.Series, span: int) -> pd.Series:
    """Return exponential moving average."""
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Return Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    average_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    average_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = average_gain / average_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(50)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Return Average True Range."""
    _require_columns(df, ["high", "low", "close"])
    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Return MACD line, signal line, and histogram."""
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_hist": histogram,
        }
    )


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all V1 indicators to a candle DataFrame."""
    _require_columns(df, ["open", "high", "low", "close"])
    result = df.copy()

    volume_column = "tick_volume" if "tick_volume" in result.columns else "real_volume"
    if volume_column not in result.columns:
        raise ValueError("Data must contain either tick_volume or real_volume.")

    result["ema20"] = ema(result["close"], 20)
    result["ema50"] = ema(result["close"], 50)
    result["ema200"] = ema(result["close"], 200)
    result["rsi"] = rsi(result["close"])
    result["atr"] = atr(result)

    macd_values = macd(result["close"])
    result = pd.concat([result, macd_values], axis=1)

    result["volume"] = result[volume_column].fillna(0)
    result["candle_body_size"] = (result["close"] - result["open"]).abs()
    result["candle_range"] = result["high"] - result["low"]
    result["trend_strength"] = (result["ema20"] - result["ema200"]).abs() / result["atr"].replace(0, np.nan)

    logger.debug("Added technical indicators to %d rows.", len(result))
    return result
