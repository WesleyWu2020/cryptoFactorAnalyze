import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 10
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
ET_TZ = "America/New_York"
ASIA_TZ = "Asia/Shanghai"
ET_START = "09:30"
ET_END = "09:45"
ASIA_START = "09:30"
ASIA_END = "09:45"

META = {
    "factor_name": "crypto_alpha_volume_ratio_1_5_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_ratio_1_5",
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


def _to_local_index(frame: pd.DataFrame, timezone: str) -> pd.DataFrame:
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(timezone)
    return frame.tz_convert(timezone)


def _daily_dual_session_ratio(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_local_index(volume, ET_TZ).clip(lower=0)

    first_volume_daily = volume_et.between_time(
        ET_START,
        ET_END,
        inclusive="left",
    ).groupby(lambda idx: idx.normalize()).sum()

    asia_session_et = _to_local_index(volume, ASIA_TZ).clip(lower=0).between_time(
        ASIA_START,
        ASIA_END,
        inclusive="left",
    ).tz_convert(ET_TZ)
    second_volume_daily = asia_session_et.groupby(lambda idx: idx.normalize()).sum()

    all_days = first_volume_daily.index.union(second_volume_daily.index)
    first_volume_daily = first_volume_daily.reindex(all_days)
    second_volume_daily = second_volume_daily.reindex(all_days)

    ratio_daily = first_volume_daily / second_volume_daily.replace(0, np.nan)
    return ratio_daily.replace([np.inf, -np.inf], np.nan)


def _calc_chunk(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_local_index(volume, ET_TZ)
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
