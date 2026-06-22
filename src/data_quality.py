"""Market data quality checks."""

from __future__ import annotations

import pandas as pd


def validate_market_data(df: pd.DataFrame) -> list[str]:
    """Return human-readable data quality warnings."""
    warnings: list[str] = []
    if df.empty:
        return ["Data file is empty."]

    required = {"time", "open", "high", "low", "close"}
    missing = sorted(required - set(df.columns))
    if missing:
        return [f"Missing required columns: {missing}"]

    duplicate_count = int(df["time"].duplicated().sum())
    if duplicate_count:
        warnings.append(f"Found {duplicate_count} duplicate timestamps.")

    invalid_ohlc = ((df["high"] < df[["open", "close", "low"]].max(axis=1)) | (df["low"] > df[["open", "close", "high"]].min(axis=1))).sum()
    if invalid_ohlc:
        warnings.append(f"Found {int(invalid_ohlc)} invalid OHLC rows.")

    time_diff = df.sort_values("time")["time"].diff().dropna()
    if not time_diff.empty:
        median_diff = time_diff.median()
        large_gaps = int((time_diff > median_diff * 1.5).sum())
        if large_gaps:
            warnings.append(f"Found {large_gaps} possible missing-candle gaps.")

    volume_column = "tick_volume" if "tick_volume" in df.columns else "real_volume" if "real_volume" in df.columns else None
    if volume_column:
        zero_volume = int((df[volume_column] <= 0).sum())
        if zero_volume:
            warnings.append(f"Found {zero_volume} rows with zero or negative {volume_column}.")

    if "spread" in df.columns and df["spread"].notna().any():
        spread = df["spread"].dropna()
        threshold = spread.quantile(0.99) * 3
        abnormal_spread = int((spread > threshold).sum()) if threshold > 0 else 0
        if abnormal_spread:
            warnings.append(f"Found {abnormal_spread} abnormal spread outliers.")

    return warnings
