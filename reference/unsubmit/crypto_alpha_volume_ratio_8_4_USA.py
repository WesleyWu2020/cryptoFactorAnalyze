import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 10
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = "America/New_York"
FIRST_START = "15:45"
FIRST_END = "16:00"
SECOND_START = "11:45"
SECOND_END = "12:00"

META = {
    "factor_name": "crypto_alpha_volume_ratio_8_4_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_ratio_8_4",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _to_et_index(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _daily_dual_session_ratio(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_et_index(volume).clip(lower=0)

    first_volume_daily = volume_et.between_time(
        FIRST_START,
        FIRST_END,
        inclusive="left",
    ).groupby(lambda idx: idx.normalize()).sum()
    second_volume_daily = volume_et.between_time(
        SECOND_START,
        SECOND_END,
        inclusive="left",
    ).groupby(lambda idx: idx.normalize()).sum()

    all_days = first_volume_daily.index.union(second_volume_daily.index)
    first_volume_daily = first_volume_daily.reindex(all_days, fill_value=0.0)
    second_volume_daily = second_volume_daily.reindex(all_days, fill_value=0.0)

    ratio_daily = first_volume_daily / second_volume_daily.replace(0, np.nan)
    return ratio_daily.replace([np.inf, -np.inf], np.nan)


def _calc_chunk(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_et_index(volume)
    ratio_daily = _daily_dual_session_ratio(volume)
    factor_daily = ratio_daily.rolling(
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
