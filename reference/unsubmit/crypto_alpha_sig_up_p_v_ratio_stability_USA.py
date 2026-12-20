import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 10
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = "3min"
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = "America/New_York"

META = {
    "factor_name": "crypto_alpha_sig_up_p_v_ratio_stability_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "sig_up_p_v_ratio_stability",
    "category": "behavior",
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


def _daily_sig_up_ratio(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close).astype(np.float32, copy=False)
    volume_et = _to_et_index(volume).clip(lower=0).astype(np.float32, copy=False)

    signal_close = close_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    signal_volume = volume_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum()

    signal_close = signal_close.where(signal_close != 0)
    ret = signal_close.pct_change(fill_method=None)
    day_index = signal_close.index.normalize()

    daily_ret_mean = ret.groupby(day_index).transform("mean")
    daily_ret_std = ret.groupby(day_index).transform("std")
    sig_mask = (ret > 0.0) & (ret > (daily_ret_mean + daily_ret_std))

    sig_ret_std_daily = ret.where(sig_mask).groupby(day_index).std()
    daily_avg_volume = signal_volume.groupby(day_index).mean()
    sig_avg_volume_daily = signal_volume.where(sig_mask).groupby(day_index).mean()
    sig_volume_ratio_daily = sig_avg_volume_daily / daily_avg_volume.replace(0, np.nan)

    factor_daily = sig_ret_std_daily * sig_volume_ratio_daily
    return factor_daily.replace([np.inf, -np.inf], np.nan)


def _calc_chunk(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close)
    signal_daily = _daily_sig_up_ratio(close, volume)
    factor_daily = signal_daily.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).var().shift(1)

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
