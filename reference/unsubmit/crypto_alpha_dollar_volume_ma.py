import os

import numpy as np
import pandas as pd


TYPE = "regular"

MINUTES_PER_DAY = 1440
WINDOW_DAYS = 20
RANK_SMOOTH_DAYS = 5
WARMUP_BARS = (WINDOW_DAYS + RANK_SMOOTH_DAYS) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")

META = {
    "factor_name": "crypto_alpha_dollar_volume_ma",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "dollar_volume_ma_rank_USA",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["dollar_volume"],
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


def _calc_factor(dollar_volume: pd.DataFrame) -> pd.DataFrame:
    dollar_volume_et = _to_et_index(dollar_volume).clip(lower=0)
    daily_dollar_volume = dollar_volume_et.between_time(
        SESSION_START,
        SESSION_END,
        inclusive="left",
    ).groupby(lambda idx: idx.normalize()).sum()

    dollar_volume_ma = daily_dollar_volume.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).mean()
    factor_daily = (-dollar_volume_ma).rank(axis=1, pct=True).rolling(
        RANK_SMOOTH_DAYS,
        min_periods=RANK_SMOOTH_DAYS,
    ).mean().shift(1)
    factor = factor_daily.reindex(dollar_volume_et.index.normalize())
    factor.index = dollar_volume.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    dollar_volume = data_ctx["dollar_volume"]
    return _calc_factor(dollar_volume)
