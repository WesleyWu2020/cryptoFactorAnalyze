import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "10"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
STRICT_REPORT_FORMULA = os.getenv("FACTOR_STRICT_REPORT_FORMULA", "0") == "1"
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_reversal_maxret_mix",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "reversal_maxret_mix",
    "category": "reversal",
}

SETTING = {
    "data_needed": ["close"],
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
    std = frame.std(axis=1).replace(0, np.nan)
    return frame.sub(mean, axis=0).div(std, axis=0)


def _daily_components(daily_close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_close = daily_close.where(
        daily_close.notna() & np.isfinite(daily_close) & (daily_close > 0)
    )
    daily_ret = daily_close.pct_change(fill_method=None)
    daily_ret = daily_ret.replace([np.inf, -np.inf], np.nan)

    rev = -daily_ret.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).sum()
    maxret_raw = daily_ret.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).max()
    return rev.astype(np.float32), maxret_raw.astype(np.float32)


def _daily_mix_from_components(rev: pd.DataFrame, maxret_raw: pd.DataFrame) -> pd.DataFrame:
    if STRICT_REPORT_FORMULA:
        mix = 0.5 * rev + 0.5 * maxret_raw
    else:
        maxret_alpha = -maxret_raw
        mix = 0.5 * _cross_sectional_zscore(rev) + 0.5 * _cross_sectional_zscore(maxret_alpha)

    return mix.shift(1).replace([np.inf, -np.inf], np.nan).astype(np.float32)

def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx.get("close")
    if close is None:
        close = data_ctx["closes"]

    close_tz = _to_target_tz(close)
    all_days = pd.DatetimeIndex(close_tz.index.normalize()).unique()
    rev_daily = pd.DataFrame(index=all_days, columns=close.columns, dtype=np.float32)
    maxret_daily = pd.DataFrame(index=all_days, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        close_chunk = close_tz.loc[:, cols].astype(np.float32, copy=False)
        daily_close = close_chunk.resample("1D", label="left", closed="left").last()
        rev_chunk, maxret_chunk = _daily_components(daily_close)
        rev_daily.loc[rev_chunk.index, cols] = rev_chunk
        maxret_daily.loc[maxret_chunk.index, cols] = maxret_chunk

    mix_daily = _daily_mix_from_components(rev_daily, maxret_daily)
    day_index = close_tz.index.normalize()
    factor = mix_daily.reindex(day_index)
    factor.index = close.index
    return -factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)
