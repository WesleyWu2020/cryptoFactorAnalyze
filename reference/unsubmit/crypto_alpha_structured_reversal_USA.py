import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = os.getenv("FACTOR_SIGNAL_FREQ", "1min")
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:30")
SESSION_END = os.getenv("FACTOR_SESSION_END", "12:00")
USE_ET_SESSION_ONLY = os.getenv("FACTOR_USE_ET_SESSION_ONLY", "1") == "1"
USE_FULL_DAY_VOLUME = os.getenv("FACTOR_USE_FULL_DAY_VOLUME", "1") == "1"

META = {
    "factor_name": "crypto_alpha_structured_reversal_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "structured_reversal",
    "category": "reversal",
}

SETTING = {
    "data_needed": ["close", "volume"],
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


def _calc_chunk(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close)
    volume_et = _to_et_index(volume)

    signal_close = close_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    signal_volume = volume_et.clip(lower=0).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum()

    day_index = signal_close.index.normalize()

    if USE_FULL_DAY_VOLUME:
        daily_volume = signal_volume.groupby(day_index).sum()
    else:
        session_volume_for_total = signal_volume.between_time(
            SESSION_START,
            SESSION_END,
            inclusive="left",
        )
        daily_volume = session_volume_for_total.groupby(
            session_volume_for_total.index.normalize()
        ).sum()

    if USE_ET_SESSION_ONLY:
        signal_close = signal_close.between_time(
            SESSION_START,
            SESSION_END,
            inclusive="left",
        )
        signal_volume = signal_volume.between_time(
            SESSION_START,
            SESSION_END,
            inclusive="left",
        )

    log_close = np.log(signal_close.where(signal_close > 0))
    session_day_index = signal_close.index.normalize()
    minute_return = log_close - log_close.groupby(session_day_index).shift(1)

    volume_weight = signal_volume / daily_volume.reindex(session_day_index).to_numpy()
    weighted_return = minute_return * volume_weight

    structured_return = weighted_return.groupby(session_day_index).sum(min_count=30)

    factor_daily = (-structured_return).rolling(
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