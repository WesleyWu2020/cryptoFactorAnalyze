import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "60"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
OUTPUT_RAW = os.getenv("FACTOR_OUTPUT_RAW", "0") == "1"
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_max_single_day_return",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "max_single_day_return",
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


def _calc_chunk(close: pd.DataFrame) -> pd.DataFrame:
    close_tz = _to_target_tz(close).astype(np.float32, copy=False)
    daily_close = close_tz.where(
        close_tz.notna() & np.isfinite(close_tz) & (close_tz > 0)
    ).resample("1D", label="left", closed="left").last()

    daily_ret = daily_close.pct_change(fill_method=None)
    daily_ret = daily_ret.replace([np.inf, -np.inf], np.nan)

    raw_maxret = daily_ret.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).max().shift(1)

    factor_daily = raw_maxret if OUTPUT_RAW else -raw_maxret
    factor_daily = factor_daily.replace([np.inf, -np.inf], np.nan).astype(np.float32)

    day_index = close_tz.index.normalize()
    factor = factor_daily.reindex(day_index)
    factor.index = close.index
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx.get("close")
    if close is None:
        close = data_ctx["closes"]

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols])

    return -factor
