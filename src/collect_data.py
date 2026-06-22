"""Read-only historical data collection from MetaTrader 5."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import HISTORICAL_DATA_PATH

logger = logging.getLogger(__name__)


TIMEFRAME_MAP = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
}


def _load_mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise RuntimeError("MetaTrader5 package is not installed. Run: pip install MetaTrader5") from exc
    return mt5


def _resolve_timeframe(mt5, timeframe: str):
    key = timeframe.upper()
    if key not in TIMEFRAME_MAP:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Supported: {sorted(TIMEFRAME_MAP)}")
    return getattr(mt5, TIMEFRAME_MAP[key])


def collect_historical_data(
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    output_path: Path = HISTORICAL_DATA_PATH,
) -> pd.DataFrame:
    """Collect OHLCV candles from MT5 without executing any trades."""
    if start >= end:
        raise ValueError("start must be earlier than end.")

    mt5 = _load_mt5()
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Unable to select symbol {symbol}: {mt5.last_error()}")

        mt5_timeframe = _resolve_timeframe(mt5, timeframe)
        rates = mt5.copy_rates_range(symbol, mt5_timeframe, start, end)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No rates returned for {symbol} {timeframe}: {mt5.last_error()}")

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        expected_columns = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
        df = df[expected_columns]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Saved %d candles to %s.", len(df), output_path)
        return df
    finally:
        mt5.shutdown()


def collect_recent_data(symbol: str, timeframe: str, candles: int = 500) -> pd.DataFrame:
    """Collect the most recent OHLCV candles from MT5 without executing any trades."""
    if candles < 250:
        raise ValueError("At least 250 candles are required for EMA200 warm-up and reliable features.")

    mt5 = _load_mt5()
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Unable to select symbol {symbol}: {mt5.last_error()}")

        mt5_timeframe = _resolve_timeframe(mt5, timeframe)
        rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, candles)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No recent rates returned for {symbol} {timeframe}: {mt5.last_error()}")

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        expected_columns = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
        df = df[expected_columns].sort_values("time").reset_index(drop=True)
        logger.info("Collected %d recent candles for %s %s.", len(df), symbol, timeframe)
        return df
    finally:
        mt5.shutdown()


def collect_multiple_timeframes(
    symbol: str,
    timeframes: dict[str, Path],
    start: datetime,
    end: datetime,
    main_timeframe: str = "H1",
    main_output_path: Path = HISTORICAL_DATA_PATH,
) -> dict[str, int]:
    """Collect several timeframe CSV files for stronger model context features."""
    counts: dict[str, int] = {}
    main_df = collect_historical_data(symbol, main_timeframe, start, end, main_output_path)
    counts[main_timeframe] = len(main_df)

    for timeframe, output_path in timeframes.items():
        df = collect_historical_data(symbol, timeframe, start, end, output_path)
        counts[timeframe] = len(df)

    return counts
