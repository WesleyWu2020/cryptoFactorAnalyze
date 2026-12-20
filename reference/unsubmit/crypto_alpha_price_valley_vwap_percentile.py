import os
from typing import Optional

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
JUMP_STD_MULT = float(os.getenv("FACTOR_JUMP_STD_MULT", "1.0"))
MIN_VALID_MINUTES = int(os.getenv("FACTOR_MIN_VALID_MINUTES", "30"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_valley_vwap_percentile",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_valley_vwap_percentile",
    "category": "price_volume_structure",
}

SETTING = {
    "data_needed": ["high", "low", "close", "volume", "dollar_volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _to_target_tz(frame: pd.DataFrame) -> pd.DataFrame:
    if TARGET_TZ.upper() == "UTC" and frame.index.tz is None:
        return frame
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _valid_ohlc(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    return (
        high.notna() & low.notna() & close.notna()
        & np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
        & (high > 0) & (low > 0) & (close > 0)
        & (high >= low)
    )


def _minute_vwap(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dollar_volume: Optional[pd.DataFrame],
) -> pd.DataFrame:
    valid_volume = volume.notna() & np.isfinite(volume) & (volume > 0)

    if dollar_volume is not None:
        dollar_volume = dollar_volume.astype(np.float32, copy=False)
        valid_dollar_volume = dollar_volume.notna() & np.isfinite(dollar_volume)
        vwap = (dollar_volume / volume).where(valid_volume & valid_dollar_volume)
    else:
        vwap = close.where(valid_volume)

    return vwap.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _calc_chunk(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dollar_volume: Optional[pd.DataFrame],
) -> pd.DataFrame:
    high_tz = _to_target_tz(high).astype(np.float32, copy=False)
    low_tz = _to_target_tz(low).astype(np.float32, copy=False)
    close_tz = _to_target_tz(close).astype(np.float32, copy=False)
    volume_tz = _to_target_tz(volume).astype(np.float32, copy=False)
    dollar_volume_tz = None
    if dollar_volume is not None:
        dollar_volume_tz = _to_target_tz(dollar_volume).astype(np.float32, copy=False)

    valid = _valid_ohlc(high_tz, low_tz, close_tz)
    amplitude = ((high_tz - low_tz) / close_tz).where(valid)
    amplitude = amplitude.replace([np.inf, -np.inf], np.nan)

    day_index = amplitude.index.normalize()
    amp_std = amplitude.groupby(day_index).transform("std")
    valley = amplitude.le(amp_std * JUMP_STD_MULT).fillna(False)

    minute_vwap = _minute_vwap(close_tz, volume_tz, dollar_volume_tz)
    valid_minute = minute_vwap.notna()
    valid_volume = volume_tz.notna() & np.isfinite(volume_tz) & (volume_tz > 0)
    valid_weight = valid_minute & valid_volume

    weighted_price = (minute_vwap * volume_tz).where(valid_weight)
    valley_weight = valid_weight & valley
    valley_value = weighted_price.where(valley_weight).groupby(day_index).sum(min_count=1)
    valley_volume = volume_tz.where(valley_weight).groupby(day_index).sum(min_count=1)
    valley_vwap = valley_value / valley_volume

    valid_count = valid_minute.groupby(day_index).sum()
    valley_vwap_by_minute = valley_vwap.reindex(day_index)
    valley_vwap_by_minute.index = minute_vwap.index

    below_or_equal = minute_vwap.le(valley_vwap_by_minute).where(valid_minute, False)
    percentile_count = below_or_equal.groupby(day_index).sum()
    percentile = percentile_count / valid_count
    percentile = percentile.where(
        (valley_volume > 0)
        & (valid_count >= MIN_VALID_MINUTES)
        & valley_vwap.notna()
    )
    percentile = percentile.replace([np.inf, -np.inf], np.nan)

    factor_daily = percentile.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(day_index)
    factor.index = close.index
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high = data_ctx["high"]
    low = data_ctx["low"]
    close = data_ctx["close"]
    volume = data_ctx["volume"]
    dollar_volume = data_ctx.get("dollar_volume")

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        dollar_volume_chunk = None
        if dollar_volume is not None:
            dollar_volume_chunk = dollar_volume.loc[:, cols]

        factor.loc[:, cols] = _calc_chunk(
            high.loc[:, cols],
            low.loc[:, cols],
            close.loc[:, cols],
            volume.loc[:, cols],
            dollar_volume_chunk,
        )

    return factor
