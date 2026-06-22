"""Central configuration for the XAUUSD market analysis system."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

HISTORICAL_DATA_PATH = DATA_DIR / "historical_data.csv"
FUNDAMENTAL_DATA_PATH = DATA_DIR / "fundamental_data.csv"
PREDICTION_HISTORY_PATH = DATA_DIR / "predictions.csv"
MODEL_PATH = MODELS_DIR / "model.pkl"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_CSV_PATH = MODELS_DIR / "feature_importance.csv"
FEATURE_IMPORTANCE_PNG_PATH = MODELS_DIR / "feature_importance.png"
WALK_FORWARD_RESULTS_PATH = MODELS_DIR / "walk_forward_results.csv"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

DEFAULT_SYMBOL = "XAUUSD"
DEFAULT_TIMEFRAME = "H1"
DEFAULT_LIVE_CANDLES = 500
DEFAULT_LIVE_INTERVAL_SECONDS = 300
CONTEXT_TIMEFRAMES = ["M15", "H4", "D1"]

MULTI_TIMEFRAME_DATA_PATHS = {
    "M15": DATA_DIR / "historical_data_m15.csv",
    "H4": DATA_DIR / "historical_data_h4.csv",
    "D1": DATA_DIR / "historical_data_d1.csv",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2

LABEL_BEARISH = 0
LABEL_NEUTRAL = 1
LABEL_BULLISH = 2

LABEL_NAMES = {
    LABEL_BEARISH: "Bearish",
    LABEL_NEUTRAL: "Neutral",
    LABEL_BULLISH: "Bullish",
}

BASE_FEATURE_COLUMNS = [
    "ema20",
    "ema50",
    "ema200",
    "rsi",
    "atr",
    "macd",
    "macd_signal",
    "macd_hist",
    "volume",
    "candle_body_size",
    "candle_range",
    "trend_strength",
    "close_to_ema20",
    "close_to_ema50",
    "close_to_ema200",
    "ema20_above_ema50",
    "ema50_above_ema200",
]

SMC_FEATURE_COLUMNS = [
    "bos_bullish",
    "bos_bearish",
    "choch_bullish",
    "choch_bearish",
    "fvg_bullish",
    "fvg_bearish",
    "liquidity_sweep_bullish",
    "liquidity_sweep_bearish",
    "order_block_bullish",
    "order_block_bearish",
]

FUNDAMENTAL_FEATURE_COLUMNS = [
    "dxy",
    "us10y_yield",
    "real_yield_10y",
    "vix",
    "cpi_surprise",
    "nfp_surprise",
    "unemployment_rate",
    "fomc_event",
    "high_impact_event",
]

MULTI_TIMEFRAME_FEATURE_COLUMNS = [
    "m15_rsi",
    "m15_macd_hist",
    "m15_trend_bias",
    "m15_trend_strength",
    "m15_close_to_ema200",
    "h4_rsi",
    "h4_macd_hist",
    "h4_trend_bias",
    "h4_trend_strength",
    "h4_close_to_ema200",
    "d1_rsi",
    "d1_macd_hist",
    "d1_trend_bias",
    "d1_trend_strength",
    "d1_close_to_ema200",
]

FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + SMC_FEATURE_COLUMNS + FUNDAMENTAL_FEATURE_COLUMNS + MULTI_TIMEFRAME_FEATURE_COLUMNS

LABEL_LOOKAHEAD_PERIODS = 3
NEUTRAL_ATR_MULTIPLIER = 0.20

HIGH_CONFIDENCE_MIN_PROBABILITY = 0.65
HIGH_CONFIDENCE_MIN_MARGIN = 0.15
MEDIUM_CONFIDENCE_MIN_PROBABILITY = 0.55
MEDIUM_CONFIDENCE_MIN_MARGIN = 0.08
MIN_VALIDATION_BALANCED_ACCURACY_FOR_CONFIDENCE = 0.45
