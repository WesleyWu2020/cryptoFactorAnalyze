import os
from typing import List

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = "America/New_York"
ASIA_START_MINUTE = 19 * 60
ASIA_END_MINUTE = 3 * 60

META = {
    "factor_name": "crypto_alpha_asia_session_reversal_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "asia_session_reversal",
    "category": "reversal",
}

SETTING = {
    "data_needed": ["close"],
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


def _daily_asia_session_return(close: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close).astype(np.float32, copy=False)
    close_et = close_et.where(close_et > 0)
    minute_of_day = close_et.index.hour * 60 + close_et.index.minute
    mask = (minute_of_day >= ASIA_START_MINUTE) | (minute_of_day <= ASIA_END_MINUTE)
    session_close = close_et.loc[mask]

    session_label = session_close.index.normalize().to_series(index=session_close.index)
    session_label.loc[minute_of_day[mask] >= ASIA_START_MINUTE] = (
        session_label.loc[minute_of_day[mask] >= ASIA_START_MINUTE] + pd.Timedelta(days=1)
    )

    session_start = session_close.groupby(session_label).first()
    session_end = session_close.groupby(session_label).last()
    session_return = np.log(session_end / session_start)
    return session_return.replace([np.inf, -np.inf], np.nan)


def _calc_chunk(close: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close)
    signal_daily = -_daily_asia_session_return(close)
    factor_daily = signal_daily.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean().shift(1)

    factor = factor_daily.reindex(close_et.index.normalize())
    factor.index = close.index
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols])

    return factor
