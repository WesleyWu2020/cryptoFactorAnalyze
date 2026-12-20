import os
from typing import List

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "2"))
TARGET_TZ = "America/New_York"
US_START_MINUTE = 9 * 60 + 30
US_END_MINUTE = 16 * 60

META = {
    "factor_name": "crypto_alpha_us_volume_dominance_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "us_volume_dominance",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: List[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _to_et_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _daily_us_session_volume(volume_et: pd.DataFrame, day_index: pd.Index, us_mask: np.ndarray) -> pd.DataFrame:
    return volume_et.loc[us_mask].groupby(day_index[us_mask]).sum()


def _calc_chunk(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_et_index(volume).clip(lower=0).astype(np.float32, copy=False)
    day_index = volume_et.index.normalize()
    minute_of_day = volume_et.index.hour * 60 + volume_et.index.minute
    us_mask = np.asarray((minute_of_day >= US_START_MINUTE) & (minute_of_day <= US_END_MINUTE))

    us_volume = _daily_us_session_volume(volume_et, day_index, us_mask)
    all_volume = volume_et.groupby(day_index).sum()
    signal_daily = us_volume / all_volume.replace(0, np.nan)
    factor_daily = signal_daily.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(volume_et.index.normalize())
    factor.index = volume.index
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx["volume"]
    factor = pd.DataFrame(index=volume.index, columns=volume.columns, dtype=np.float32)

    for cols in _chunk_columns(list(volume.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(volume.loc[:, cols])

    return factor
