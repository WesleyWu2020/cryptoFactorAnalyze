import os

import numpy as np
import pandas as pd
from numba import njit, prange


TYPE = "regular"

WINDOW_DAYS = 30
TAIL_DAYS = 15
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "2"))
TARGET_TZ = "America/New_York"
SIGNAL_FREQ = "5min"
SESSION_START = "09:30"
SESSION_END = "11:30"

META = {
    "factor_name": "crypto_alpha_volume_sorted_momentum_ratio",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_sorted_momentum_ratio",
    "category": "momentum",
}

SETTING = {
    "data_needed": ["close", "volume"],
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
    volume: pd.DataFrame,
    et_index: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_et = _set_index_fast(close.astype(np.float32, copy=False), et_index)
    volume_et = _set_index_fast(volume.clip(lower=0).astype(np.float32, copy=False), et_index)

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
    signal_volume = signal_volume.reindex(signal_close.index)

    return signal_close, signal_volume


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    close_np: np.ndarray,
    volume_np: np.ndarray,
    day_ids: np.ndarray,
    n_days: int,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        daily_close = np.empty(n_days, dtype=np.float32)
        daily_volume = np.empty(n_days, dtype=np.float32)
        factor_by_day = np.empty(n_days, dtype=np.float32)
        ret_window = np.empty(WINDOW_DAYS, dtype=np.float32)
        volume_window = np.empty(WINDOW_DAYS, dtype=np.float32)

        daily_close[:] = np.nan
        daily_volume[:] = np.nan
        factor_by_day[:] = np.nan

        for row in range(n_rows):
            day = day_ids[row]

            close_val = close_np[row, col]
            if not np.isnan(close_val):
                daily_close[day] = close_val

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
                prev_close = np.nan
                volume_val = daily_volume[day]
                ret_val = np.nan

                if day > 0:
                    prev_close = daily_close[day - 1]

                if (
                    not np.isnan(close_val)
                    and not np.isnan(prev_close)
                    and prev_close != 0.0
                    and not np.isnan(volume_val)
                ):
                    ret_val = close_val / prev_close - 1.0

                ret_window[offset] = ret_val
                volume_window[offset] = volume_val
                if not np.isnan(ret_val) and not np.isnan(volume_val):
                    valid_count += 1

            if valid_count < WINDOW_DAYS:
                continue

            order = np.argsort(volume_window)
            low_sum = 0.0
            high_sum = 0.0
            for idx in range(TAIL_DAYS):
                low_sum += ret_window[order[idx]]
                high_sum += ret_window[order[WINDOW_DAYS - TAIL_DAYS + idx]]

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
    volume_chunk: pd.DataFrame,
    day_ids: np.ndarray,
    n_days: int,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
        volume_chunk.to_numpy(dtype=np.float32, copy=False),
        day_ids,
        n_days,
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    volume = data_ctx["volume"]

    et_index = _to_et_datetime_index(close.index)
    original_day_index = et_index.normalize()

    n_cols = close.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)
        cols = close.columns[col_start:col_end]

        signal_close, signal_volume = _resample_us_session_chunk(
            close.loc[:, cols],
            volume.loc[:, cols],
            et_index,
        )

        day_ids, day_index = pd.factorize(signal_close.index.normalize(), sort=False)
        day_ids = day_ids.astype(np.int32, copy=False)

        factor_np_chunk = _calc_chunk(
            signal_close,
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
