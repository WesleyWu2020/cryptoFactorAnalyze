import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 30
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = "15min"
N_BINS = 10
BIN_EDGES = np.linspace(0.0, 1.0, N_BINS + 1)
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = "Asia/Singapore"
SESSION_START = "08:00"
SESSION_END = "16:00"
BIN_LABELS = np.arange(1, N_BINS + 1, dtype=np.float64)

META = {
    "factor_name": "crypto_alpha_v_p_skewness_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "v_p_skewness",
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


def _resample_intraday(close: pd.DataFrame, volume: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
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


def _volume_by_price_bin(price_values: np.ndarray, volume_values: np.ndarray) -> Optional[np.ndarray]:
    valid = np.isfinite(price_values) & np.isfinite(volume_values)
    if valid.sum() < 2:
        return None

    price_valid = price_values[valid]
    volume_valid = volume_values[valid]
    quantile_edges = np.nanquantile(price_valid, BIN_EDGES)
    if not np.all(np.isfinite(quantile_edges)):
        return None

    bin_ids = np.searchsorted(quantile_edges[1:-1], price_valid, side="right")
    return np.bincount(
        bin_ids,
        weights=volume_valid,
        minlength=N_BINS,
    ).astype(np.float64, copy=False)


def _pearson_median_skew(volume_by_bin: np.ndarray) -> float:
    total_volume = volume_by_bin.sum()
    if total_volume <= 0:
        return np.nan

    mean_value = np.dot(BIN_LABELS, volume_by_bin) / total_volume
    median_value = BIN_LABELS[np.searchsorted(np.cumsum(volume_by_bin), total_volume * 0.5, side="left")]
    variance = np.dot((BIN_LABELS - mean_value) ** 2, volume_by_bin) / total_volume
    std_value = np.sqrt(variance)
    if std_value <= 0:
        return np.nan

    return float(3.0 * (mean_value - median_value) / std_value)


def _daily_v_p_skewness(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    signal_close, signal_volume = _resample_intraday(close, volume)
    day_index = signal_close.index.normalize()
    unique_days = pd.Index(day_index.unique())
    day_positions = [np.flatnonzero(day_index == day) for day in unique_days]

    factor_daily = pd.DataFrame(index=unique_days, columns=signal_close.columns, dtype=np.float32)

    for col in signal_close.columns:
        close_values = signal_close[col].to_numpy(dtype=np.float64, copy=False)
        volume_values = signal_volume[col].to_numpy(dtype=np.float64, copy=False)
        daily_result = np.full(len(unique_days), np.nan, dtype=np.float32)

        for i, positions in enumerate(day_positions):
            volume_by_bin = _volume_by_price_bin(close_values[positions], volume_values[positions])
            if volume_by_bin is None:
                continue
            daily_result[i] = _pearson_median_skew(volume_by_bin)

        factor_daily[col] = daily_result

    return factor_daily.replace([np.inf, -np.inf], np.nan)


def _calc_chunk(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    close_et = _to_et_index(close)
    signal_daily = _daily_v_p_skewness(close, volume)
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
