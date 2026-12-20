import os
from typing import Optional

import numpy as np
import pandas as pd


TYPE = "regular"

VALLEY_WINDOW_DAYS = int(os.getenv("FACTOR_VALLEY_WINDOW_DAYS", "60"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
JUMP_STD_MULT = float(os.getenv("FACTOR_JUMP_STD_MULT", "1.0"))
FAST_SPAN = int(os.getenv("FACTOR_VMACD_FAST_SPAN", "5"))
SLOW_SPAN = int(os.getenv("FACTOR_VMACD_SLOW_SPAN", "60"))
SIGNAL_SPAN = int(os.getenv("FACTOR_VMACD_SIGNAL_SPAN", "5"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
WARMUP_BARS = (max(VALLEY_WINDOW_DAYS, SLOW_SPAN + SIGNAL_SPAN) + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_valley_vmacd_volume",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_valley_vmacd_volume",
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


def _cross_sectional_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.mean(axis=1)
    std = frame.std(axis=1).replace(0.0, np.nan)
    zscore = frame.sub(mean, axis=0).div(std, axis=0)
    return zscore.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _concat_daily_parts(parts: list[pd.DataFrame], columns: pd.Index) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(index=pd.DatetimeIndex([]), columns=columns, dtype=np.float32)
    return pd.concat(parts, axis=1).reindex(columns=columns).astype(np.float32, copy=False)


def _aligned_like_close(frame: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    if frame.index.equals(close.index) and frame.columns.equals(close.columns):
        return frame
    return frame.reindex(index=close.index, columns=close.columns)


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
        valid_dollar_volume = dollar_volume.notna() & np.isfinite(dollar_volume)
        vwap = (dollar_volume / volume).where(valid_volume & valid_dollar_volume)
    else:
        vwap = close.where(valid_volume)

    return vwap.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _calc_price_valley_relative_vwap_daily_chunk(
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
    valid_weight = volume_tz.notna() & np.isfinite(volume_tz) & (volume_tz > 0) & minute_vwap.notna()

    weighted_price = (minute_vwap * volume_tz).where(valid_weight)
    total_value = weighted_price.groupby(day_index).sum(min_count=1)
    total_volume = volume_tz.where(valid_weight).groupby(day_index).sum(min_count=1)
    total_vwap = total_value / total_volume

    valley_weight = valid_weight & valley
    valley_value = weighted_price.where(valley_weight).groupby(day_index).sum(min_count=1)
    valley_volume = volume_tz.where(valley_weight).groupby(day_index).sum(min_count=1)
    valley_vwap = valley_value / valley_volume

    daily_factor = (valley_vwap / total_vwap).where(
        (valley_volume > 0) & (total_volume > 0)
    )
    daily_factor = daily_factor.replace([np.inf, -np.inf], np.nan)
    factor_daily = daily_factor.rolling(
        VALLEY_WINDOW_DAYS,
        min_periods=VALLEY_WINDOW_DAYS,
    ).mean().shift(1)

    return factor_daily.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _calc_price_valley_relative_vwap_daily(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dollar_volume: Optional[pd.DataFrame],
) -> pd.DataFrame:
    parts = []
    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        dollar_volume_chunk = None
        if dollar_volume is not None:
            dollar_volume_chunk = dollar_volume.loc[:, cols]
        parts.append(
            _calc_price_valley_relative_vwap_daily_chunk(
                high.loc[:, cols],
                low.loc[:, cols],
                close.loc[:, cols],
                volume.loc[:, cols],
                dollar_volume_chunk,
            )
        )
    return _concat_daily_parts(parts, close.columns)


def _calc_vmacd_volume_daily_chunk(volume: pd.DataFrame) -> pd.DataFrame:
    daily_volume = volume.clip(lower=0).resample(
        "1440min",
        origin="epoch",
        label="left",
        closed="left",
    ).sum()

    fast_ema = daily_volume.ewm(
        span=FAST_SPAN,
        min_periods=FAST_SPAN,
        adjust=False,
    ).mean()
    slow_ema = daily_volume.ewm(
        span=SLOW_SPAN,
        min_periods=SLOW_SPAN,
        adjust=False,
    ).mean()
    diff = fast_ema - slow_ema
    dea = diff.ewm(
        span=SIGNAL_SPAN,
        min_periods=SIGNAL_SPAN,
        adjust=False,
    ).mean()
    return (diff - dea).shift(1).replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _calc_vmacd_volume_daily(volume: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for cols in _chunk_columns(list(volume.columns), CHUNK_SIZE):
        parts.append(_calc_vmacd_volume_daily_chunk(volume.loc[:, cols]))
    return _concat_daily_parts(parts, volume.columns)


def _broadcast_daily_to_minutes(
    factor_daily: pd.DataFrame,
    original_index: pd.Index,
    day_index: pd.Index,
    columns: pd.Index,
) -> pd.DataFrame:
    out = np.empty((len(day_index), len(columns)), dtype=np.float32)
    out.fill(np.nan)
    if len(day_index) == 0 or len(columns) == 0:
        return pd.DataFrame(out, index=original_index, columns=columns)

    indexer = factor_daily.index.get_indexer(day_index)
    valid_rows = indexer >= 0
    col_start = 0
    for cols in _chunk_columns(list(columns), CHUNK_SIZE):
        col_end = col_start + len(cols)
        daily_values = factor_daily.loc[:, cols].to_numpy(dtype=np.float32, copy=False)
        if valid_rows.any():
            out[valid_rows, col_start:col_end] = daily_values[indexer[valid_rows], :]
        col_start = col_end

    return pd.DataFrame(out, index=original_index, columns=columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    high = _aligned_like_close(data_ctx["high"], close)
    low = _aligned_like_close(data_ctx["low"], close)
    volume = _aligned_like_close(data_ctx["volume"], close)
    dollar_volume = _aligned_like_close(data_ctx["dollar_volume"], close)

    valley_daily = _calc_price_valley_relative_vwap_daily(
        high,
        low,
        close,
        volume,
        dollar_volume,
    )
    vmacd_daily = _calc_vmacd_volume_daily(volume).reindex(
        index=valley_daily.index,
        columns=valley_daily.columns,
    )

    valley_discount_score = _cross_sectional_zscore(1.0 - valley_daily)
    volume_score = _cross_sectional_zscore(vmacd_daily)
    agreement_gate = 0.5 + 0.5 * (valley_discount_score * volume_score).rank(axis=1, pct=True)
    factor_daily = (
        valley_discount_score * agreement_gate
    ).replace([np.inf, -np.inf], np.nan).astype(np.float32)

    return _broadcast_daily_to_minutes(
        factor_daily,
        close.index,
        close.index.normalize(),
        close.columns,
    )
