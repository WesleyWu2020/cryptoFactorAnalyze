import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 30
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = "America/New_York"
ACTIVE_START = "09:30"
ACTIVE_END = "10:30"
SESSION_START = "09:30"
SESSION_END = "16:00"

META = {
    "factor_name": "crypto_alpha_volume_intraday_std_1_stability_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_intraday_std_1_stability",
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


def _daily_active_std(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_et_index(volume).clip(lower=0)
    session_volume_et = volume_et.between_time(
        SESSION_START,
        SESSION_END,
        inclusive="left",
    )
    day_index = session_volume_et.index.normalize()

    total_volume_daily = session_volume_et.groupby(day_index).sum()
    active_volume_daily = session_volume_et.between_time(
        ACTIVE_START,
        ACTIVE_END,
        inclusive="left",
    )
    active_std_daily = active_volume_daily.groupby(lambda idx: idx.normalize()).std()
    active_std_daily = active_std_daily.reindex(total_volume_daily.index)

    normalized_std_daily = active_std_daily / total_volume_daily.replace(0, np.nan)
    return normalized_std_daily.replace([np.inf, -np.inf], np.nan)


def _calc_chunk(volume: pd.DataFrame) -> pd.DataFrame:
    volume_et = _to_et_index(volume)
    std_daily = _daily_active_std(volume)
    factor_daily = std_daily.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).var().shift(1)

    factor = factor_daily.reindex(volume_et.index.normalize())
    factor.index = volume.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx["volume"]
    factor = pd.DataFrame(index=volume.index, columns=volume.columns, dtype=np.float32)

    for cols in _chunk_columns(list(volume.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(volume.loc[:, cols])

    return factor
