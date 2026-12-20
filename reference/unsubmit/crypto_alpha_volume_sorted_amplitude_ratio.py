import os

import numpy as np
import pandas as pd
from numba import njit, prange


TYPE = "regular"

WINDOW_DAYS = 20
TAIL_DAYS = 10
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "2"))
TARGET_TZ = "America/New_York"
SIGNAL_FREQ = "15min"
SESSION_START = "09:30"
SESSION_END = "12:00"

META = {
    "factor_name": "crypto_alpha_volume_sorted_amplitude_ratio",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_sorted_amplitude_ratio",
    "category": "volatility",
}

SETTING = {
    "data_needed": ["high", "low", "close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _to_et_datetime_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        return index.tz_localize("UTC").tz_convert(TARGET_TZ)
    return index.tz_convert(TARGET_TZ)


def _set_index_fast(frame: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    out = frame.copy(deep=False)
    out.index = index
    return out


def _resample_us_session_chunk(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    volume: pd.DataFrame,
    et_index: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    close_et = _set_index_fast(close.astype(np.float32, copy=False), et_index)
    high_et = _set_index_fast(high.astype(np.float32, copy=False), et_index)
    low_et = _set_index_fast(low.astype(np.float32, copy=False), et_index)
    volume_et = _set_index_fast(volume.clip(lower=0).astype(np.float32, copy=False), et_index)

    signal_close = close_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    signal_high = high_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).max()
    signal_low = low_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).min()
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
    signal_high = signal_high.reindex(signal_close.index)
    signal_low = signal_low.reindex(signal_close.index)
    signal_volume = signal_volume.reindex(signal_close.index)

    return signal_close, signal_high, signal_low, signal_volume


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    close_np: np.ndarray,
    high_np: np.ndarray,
    low_np: np.ndarray,
    volume_np: np.ndarray,
    day_ids: np.ndarray,
    n_days: int,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        daily_close = np.empty(n_days, dtype=np.float32)
        daily_high = np.empty(n_days, dtype=np.float32)
        daily_low = np.empty(n_days, dtype=np.float32)
        daily_volume = np.empty(n_days, dtype=np.float32)
        factor_by_day = np.empty(n_days, dtype=np.float32)
        signal_window = np.empty(WINDOW_DAYS, dtype=np.float32)
        volume_window = np.empty(WINDOW_DAYS, dtype=np.float32)

        daily_close[:] = np.nan
        daily_high[:] = np.nan
        daily_low[:] = np.nan
        daily_volume[:] = np.nan
        factor_by_day[:] = np.nan

        for row in range(n_rows):
            day = day_ids[row]

            close_val = close_np[row, col]
            if not np.isnan(close_val):
                daily_close[day] = close_val

            high_val = high_np[row, col]
            if not np.isnan(high_val):
                prev_high = daily_high[day]
                if np.isnan(prev_high) or high_val > prev_high:
                    daily_high[day] = high_val

            low_val = low_np[row, col]
            if not np.isnan(low_val):
                prev_low = daily_low[day]
                if np.isnan(prev_low) or low_val < prev_low:
                    daily_low[day] = low_val

            volume_val = volume_np[row, col]
            if not np.isnan(volume_val):
                if volume_val < 0.0:
                    volume_val = 0.0
                prev_volume = daily_volume[day]
                if np.isnan(prev_volume):
                    daily_volume[day] = volume_val
                else:
                    daily_volume[day] = prev_volume + volume_val

        for end_day in range(WINDOW_DAYS - 1, n_days):
            start_day = end_day - WINDOW_DAYS + 1
            valid_count = 0

            for offset in range(WINDOW_DAYS):
                day = start_day + offset
                close_val = daily_close[day]
                high_val = daily_high[day]
                low_val = daily_low[day]
                volume_val = daily_volume[day]
                signal_val = np.nan

                if (
                    not np.isnan(close_val)
                    and close_val != 0.0
                    and not np.isnan(high_val)
                    and not np.isnan(low_val)
                    and not np.isnan(volume_val)
                ):
                    signal_val = (high_val - low_val) / close_val
                    if not np.isfinite(signal_val):
                        signal_val = np.nan

                signal_window[offset] = signal_val
                volume_window[offset] = volume_val
                if not np.isnan(signal_val) and not np.isnan(volume_val):
                    valid_count += 1

            if valid_count < WINDOW_DAYS:
                continue

            order = np.argsort(volume_window)
            low_sum = 0.0
            high_sum = 0.0
            for idx in range(TAIL_DAYS):
                low_sum += signal_window[order[idx]]
                high_sum += signal_window[order[WINDOW_DAYS - TAIL_DAYS + idx]]

            if low_sum == 0.0:
                continue

            ratio = high_sum / low_sum
            if end_day + 1 < n_days and np.isfinite(ratio):
                factor_by_day[end_day + 1] = np.float32(ratio)

        for row in range(n_rows):
            factor_np[row, col] = factor_by_day[day_ids[row]]

    return factor_np


def _calc_chunk(
    close_chunk: pd.DataFrame,
    high_chunk: pd.DataFrame,
    low_chunk: pd.DataFrame,
    volume_chunk: pd.DataFrame,
    day_ids: np.ndarray,
    n_days: int,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
        high_chunk.to_numpy(dtype=np.float32, copy=False),
        low_chunk.to_numpy(dtype=np.float32, copy=False),
        volume_chunk.to_numpy(dtype=np.float32, copy=False),
        day_ids,
        n_days,
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    high = data_ctx["high"]
    low = data_ctx["low"]
    volume = data_ctx["volume"]

    et_index = _to_et_datetime_index(close.index)
    original_day_index = et_index.normalize()

    n_cols = close.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)
        cols = close.columns[col_start:col_end]

        signal_close, signal_high, signal_low, signal_volume = _resample_us_session_chunk(
            close.loc[:, cols],
            high.loc[:, cols],
            low.loc[:, cols],
            volume.loc[:, cols],
            et_index,
        )

        day_ids, day_index = pd.factorize(signal_close.index.normalize(), sort=False)
        day_ids = day_ids.astype(np.int32, copy=False)

        factor_np_chunk = _calc_chunk(
            signal_close,
            signal_high,
            signal_low,
            signal_volume,
            day_ids,
            len(day_index),
        )

        factor_session = pd.DataFrame(
            factor_np_chunk,
            index=signal_close.index,
            columns=cols,
            copy=False,
        )
        factor_daily = factor_session.groupby(factor_session.index.normalize()).last()
        factor_chunk = factor_daily.reindex(original_day_index)
        factor_chunk.index = close.index
        out.loc[:, cols] = factor_chunk.astype(np.float32, copy=False)

    return out