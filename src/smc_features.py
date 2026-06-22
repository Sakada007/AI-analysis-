"""Simple Smart Money Concepts style feature extraction.

These are quantitative approximations designed for ML features, not discretionary
chart annotations. They encode market structure events as numeric columns.
"""

from __future__ import annotations

import pandas as pd


def add_smc_features(df: pd.DataFrame, swing_window: int = 5, liquidity_window: int = 20) -> pd.DataFrame:
    """Add BOS, CHOCH, FVG, order block, and liquidity sweep features."""
    result = df.copy()

    previous_high = result["high"].shift(1)
    previous_low = result["low"].shift(1)

    swing_high = result["high"].rolling(swing_window, center=True).max()
    swing_low = result["low"].rolling(swing_window, center=True).min()
    confirmed_swing_high = result["high"].where(result["high"].eq(swing_high)).ffill().shift(1)
    confirmed_swing_low = result["low"].where(result["low"].eq(swing_low)).ffill().shift(1)

    result["bos_bullish"] = (result["close"] > confirmed_swing_high).astype(int)
    result["bos_bearish"] = (result["close"] < confirmed_swing_low).astype(int)

    structure_bias = result["bos_bullish"].replace(0, pd.NA).ffill().fillna(0)
    structure_bias = structure_bias.where(result["bos_bearish"].eq(0), -1).replace(0, pd.NA).ffill().fillna(0)
    previous_bias = structure_bias.shift(1).fillna(0)
    result["choch_bullish"] = ((previous_bias < 0) & result["bos_bullish"].eq(1)).astype(int)
    result["choch_bearish"] = ((previous_bias > 0) & result["bos_bearish"].eq(1)).astype(int)

    result["fvg_bullish"] = (result["low"] > result["high"].shift(2)).astype(int)
    result["fvg_bearish"] = (result["high"] < result["low"].shift(2)).astype(int)

    rolling_high = previous_high.rolling(liquidity_window).max()
    rolling_low = previous_low.rolling(liquidity_window).min()
    result["liquidity_sweep_bearish"] = ((result["high"] > rolling_high) & (result["close"] < rolling_high)).astype(int)
    result["liquidity_sweep_bullish"] = ((result["low"] < rolling_low) & (result["close"] > rolling_low)).astype(int)

    previous_bearish_candle = result["close"].shift(1) < result["open"].shift(1)
    previous_bullish_candle = result["close"].shift(1) > result["open"].shift(1)
    result["order_block_bullish"] = (result["bos_bullish"].eq(1) & previous_bearish_candle).astype(int)
    result["order_block_bearish"] = (result["bos_bearish"].eq(1) & previous_bullish_candle).astype(int)

    return result
