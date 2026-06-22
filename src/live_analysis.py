"""Local live market analysis loop.

This module reads recent MT5 candles, predicts the latest XAUUSD market state,
and logs the prediction. It never places orders.
"""

from __future__ import annotations

import logging
import time

from src.collect_data import collect_recent_data
from src.config import CONTEXT_TIMEFRAMES, DEFAULT_LIVE_CANDLES, DEFAULT_LIVE_INTERVAL_SECONDS, DEFAULT_SYMBOL, DEFAULT_TIMEFRAME
from src.multi_timeframe import summarize_live_timeframes
from src.prediction_history import append_prediction_history
from src.predict import predict_from_dataframe
from src.report import format_prediction_report

logger = logging.getLogger(__name__)


def run_live_analysis(
    symbol: str = DEFAULT_SYMBOL,
    timeframe: str = DEFAULT_TIMEFRAME,
    candles: int = DEFAULT_LIVE_CANDLES,
    interval_seconds: int = DEFAULT_LIVE_INTERVAL_SECONDS,
    once: bool = False,
) -> None:
    """Run local read-only live analysis until stopped."""
    if interval_seconds < 30:
        raise ValueError("interval_seconds should be at least 30 to avoid excessive MT5 polling.")

    logger.info(
        "Starting read-only live analysis for %s %s. Press Ctrl+C to stop.",
        symbol,
        timeframe,
    )

    while True:
        try:
            candles_df = collect_recent_data(symbol=symbol, timeframe=timeframe, candles=candles)
            context_data = {}
            for context_timeframe in CONTEXT_TIMEFRAMES:
                if context_timeframe == timeframe:
                    continue
                try:
                    context_data[context_timeframe] = collect_recent_data(
                        symbol=symbol,
                        timeframe=context_timeframe,
                        candles=candles,
                    )
                except Exception as exc:
                    logger.warning("Could not collect %s context: %s", context_timeframe, exc)

            context = summarize_live_timeframes(context_data)
            report = predict_from_dataframe(
                candles_df,
                technical_context=context.lines,
                context_biases=context.biases,
            )
            latest_candle_time = candles_df.iloc[-1]["time"]
            append_prediction_history(report, symbol, timeframe, latest_candle_time)
            print(format_prediction_report(report))
        except Exception:
            logger.exception("Live analysis cycle failed.")

        if once:
            return

        time.sleep(interval_seconds)
