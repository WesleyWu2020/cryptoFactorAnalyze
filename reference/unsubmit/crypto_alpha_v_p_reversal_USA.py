import os
from typing import List, Tuple

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 30
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = "15min"
N_BINS = 10
BIN_EDGES = np.linspace(0.0, 1.0, N_BINS + 1)
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "4"))
TARGET_TZ = "America/New_York"
SESSION_START = "09:30"
SESSION_END = "16:00"

META = {
    "factor_name": "crypto_alpha_v_p_reversal_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "v_p_reversal",
    "category": "behavior",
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


def _resample_intraday_series(close: pd.Series, volume: pd.Series) -> Tuple[pd.Series, pd.Series]:
    close = close.astype(np.float32, copy=False)
    volume = volume.clip(lower=0).astype(np.float32, copy=False)
    signal_close = close.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    signal_volume = volume.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum()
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
    return signal_close, signal_volume


def _daily_reversal_value(price_values: np.ndarray, volume_values: np.ndarray) -> float:
    valid = np.isfinite(price_values) & np.isfinite(volume_values)
    if valid.sum() < 2:
        return np.nan

    price_valid = price_values[valid]
    volume_valid = volume_values[valid]
    quantile_edges = np.nanquantile(price_valid, BIN_EDGES)
    if not np.all(np.isfinite(quantile_edges)):
        return np.nan

    bin_ids = np.searchsorted(quantile_edges[1:-1], price_valid, side="right")
    volume_by_bin = np.bincount(
        bin_ids,
        weights=volume_valid,
        minlength=N_BINS,
    ).astype(np.float64, copy=False)

    smoothed_volume = volume_by_bin.copy()
    if N_BINS > 1:
        smoothed_volume[0] = volume_by_bin[0] * 2.0 + volume_by_bin[1]
        smoothed_volume[-1] = volume_by_bin[-1] * 2.0 + volume_by_bin[-2]
    if N_BINS > 2:
        smoothed_volume[1:-1] = volume_by_bin[:-2] + volume_by_bin[1:-1] + volume_by_bin[2:]

    poc_group = int(np.argmax(smoothed_volume)) + 1
    close_group = int(np.searchsorted(quantile_edges[1:-1], price_valid[-1], side="right")) + 1

    first_price = price_valid[0]
    if first_price <= 0:
        return np.nan

    day_return = (price_valid[-1] / first_price) - 1.0
    if day_return < 0.0:
        return float((poc_group - close_group + 1) * day_return)
    if day_return > 0.0:
        return float((close_group - poc_group + 1) * day_return)
    return 0.0


def _daily_v_p_reversal_series(close: pd.Series, volume: pd.Series) -> pd.Series:
    signal_close, signal_volume = _resample_intraday_series(close, volume)
    day_index = signal_close.index.normalize()
    unique_days = pd.Index(day_index.unique())
    close_values = signal_close.to_numpy(dtype=np.float64, copy=False)
    volume_values = signal_volume.to_numpy(dtype=np.float64, copy=False)
    daily_result = np.full(len(unique_days), np.nan, dtype=np.float32)

    for i, day in enumerate(unique_days):
        positions = np.flatnonzero(day_index == day)
        daily_result[i] = _daily_reversal_value(close_values[positions], volume_values[positions])

    return pd.Series(daily_result, index=unique_days, dtype=np.float32).replace([np.inf, -np.inf], np.nan)


def _calc_chunk(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close)
    volume_et = _to_et_index(volume)
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for column in close.columns:
        signal_daily = _daily_v_p_reversal_series(
            close_et[column],
            volume_et[column],
        )
        factor_daily = signal_daily.rolling(
            WINDOW_DAYS,
            min_periods=WINDOW_DAYS,
        ).mean().shift(1)

        factor.loc[:, column] = factor_daily.reindex(close_et.index.normalize()).to_numpy(dtype=np.float32, copy=False)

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
