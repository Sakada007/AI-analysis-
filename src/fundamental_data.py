"""Optional fundamental feature support for XAUUSD analysis."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import FUNDAMENTAL_DATA_PATH, FUNDAMENTAL_FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def load_fundamental_data(path: Path = FUNDAMENTAL_DATA_PATH) -> pd.DataFrame:
    """Load optional fundamental data.

    Expected columns:
    time,dxy,us10y_yield,real_yield_10y,vix,cpi_surprise,nfp_surprise,
    unemployment_rate,fomc_event,high_impact_event
    """
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["time", *FUNDAMENTAL_FEATURE_COLUMNS])

    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=["time", *FUNDAMENTAL_FEATURE_COLUMNS])

    df.columns = [column.strip().lower() for column in df.columns]
    if "time" not in df.columns:
        raise ValueError(f"Fundamental data at {path} must contain a time column.")

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for column in FUNDAMENTAL_FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = 0.0
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates(subset=["time"])
    return df[["time", *FUNDAMENTAL_FEATURE_COLUMNS]]


def add_fundamental_features(market_df: pd.DataFrame, path: Path = FUNDAMENTAL_DATA_PATH) -> pd.DataFrame:
    """Merge optional macro/fundamental features onto market rows."""
    result = market_df.copy()
    fundamentals = load_fundamental_data(path)

    if fundamentals.empty:
        for column in FUNDAMENTAL_FEATURE_COLUMNS:
            result[column] = 0.0
        result["has_fundamental_data"] = 0
        return result

    result = pd.merge_asof(
        result.sort_values("time"),
        fundamentals.sort_values("time"),
        on="time",
        direction="backward",
    )
    for column in FUNDAMENTAL_FEATURE_COLUMNS:
        result[column] = result[column].ffill().fillna(0.0)
    result["has_fundamental_data"] = 1
    logger.info("Merged %d fundamental rows into market features.", len(fundamentals))
    return result


def summarize_fundamental_context(row: pd.Series) -> list[str]:
    """Create assistant-readable fundamental context from the latest feature row."""
    if int(row.get("has_fundamental_data", 0)) == 0:
        return ["No fundamental CSV data is loaded, so the view is technical-only."]

    notes: list[str] = []
    dxy = row.get("dxy", 0.0)
    us10y = row.get("us10y_yield", 0.0)
    real_yield = row.get("real_yield_10y", 0.0)
    vix = row.get("vix", 0.0)

    if dxy:
        notes.append(f"DXY = {dxy:.2f}; stronger USD can pressure gold, weaker USD can support gold.")
    if us10y:
        notes.append(f"US 10Y yield = {us10y:.2f}; rising yields often reduce gold appeal.")
    if real_yield:
        notes.append(f"10Y real yield = {real_yield:.2f}; higher real yields are usually bearish for gold.")
    if vix:
        notes.append(f"VIX = {vix:.2f}; elevated risk stress can support safe-haven demand.")
    if row.get("fomc_event", 0.0) or row.get("high_impact_event", 0.0):
        notes.append("High-impact macro event flag is active; confidence should be treated more carefully.")
    return notes or ["Fundamental data is loaded, but no major macro pressure is flagged."]
