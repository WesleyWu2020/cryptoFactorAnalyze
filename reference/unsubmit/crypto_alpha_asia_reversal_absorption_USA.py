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
ASIA_START_MINUTE = 19 * 60
ASIA_END_MINUTE = 3 * 60

META = {
    "factor_name": "crypto_alpha_asia_reversal_absorption_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "asia_reversal_absorption",
    "category": "reversal",
}

SETTING = {
    "data_needed": ["close", "volume"],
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


def _asia_session_day(day_index: pd.Index, minute_of_day: pd.Index, asia_mask: np.ndarray) -> pd.Index:
    asia_day_index = day_index[asia_mask]
    asia_minute = minute_of_day[asia_mask]
    return asia_day_index + pd.to_timedelta((asia_minute >= ASIA_START_MINUTE).astype(np.int8), unit="D")


def _daily_asia_session_return(close_et: pd.DataFrame, asia_session_day: pd.Index, asia_mask: np.ndarray) -> pd.DataFrame:
    session_close = close_et.loc[asia_mask]
    session_start = session_close.groupby(asia_session_day).first().where(lambda x: x > 0)
    session_end = session_close.groupby(asia_session_day).last().where(lambda x: x > 0)
    return np.log(session_end / session_start).replace([np.inf, -np.inf], np.nan)


def _daily_asia_session_volume(volume_et: pd.DataFrame, asia_session_day: pd.Index, asia_mask: np.ndarray) -> pd.DataFrame:
    return volume_et.loc[asia_mask].groupby(asia_session_day).sum()


def _calc_chunk(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close).astype(np.float32, copy=False)
    volume_et = _to_et_index(volume).clip(lower=0).astype(np.float32, copy=False)
    day_index = close_et.index.normalize()
    minute_of_day = close_et.index.hour * 60 + close_et.index.minute
    asia_mask = np.asarray((minute_of_day >= ASIA_START_MINUTE) | (minute_of_day <= ASIA_END_MINUTE))
    asia_session_day = _asia_session_day(day_index, minute_of_day, asia_mask)

    asia_return = _daily_asia_session_return(close_et, asia_session_day, asia_mask)
    asia_volume = _daily_asia_session_volume(volume_et, asia_session_day, asia_mask)
    all_volume = volume_et.groupby(day_index).sum()
    volume_ratio = asia_volume / all_volume.replace(0, np.nan)
    signal_daily = (-asia_return) * volume_ratio
    factor_daily = signal_daily.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(close_et.index.normalize())
    factor.index = close.index
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    volume = data_ctx["volume"]
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(
            close.loc[:, cols],
            volume.loc[:, cols],
        )

    return factor
