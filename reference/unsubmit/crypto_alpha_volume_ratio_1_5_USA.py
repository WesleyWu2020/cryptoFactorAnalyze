import os

import numpy as np
import pandas as pd
from numba import njit


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "2"))
TARGET_TZ = "America/New_York"
FIRST_START = "09:30"
FIRST_END = "10:00"
SECOND_START = "10:00"
SECOND_END = "10:30"
FIRST_START_MINUTE = 9 * 60 + 30
FIRST_END_MINUTE = 10 * 60
SECOND_START_MINUTE = 10 * 60
SECOND_END_MINUTE = 10 * 60 + 30

META = {
    "factor_name": "crypto_alpha_volume_ratio_1_5_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_ratio_1_5",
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


@njit(cache=False)
def _calc_ratio_daily_col_nb(
    volume_col: np.ndarray,
    day_ids: np.ndarray,
    first_mask: np.ndarray,
    second_mask: np.ndarray,
    n_days: int,
) -> np.ndarray:
    ratio_daily = np.empty(n_days, dtype=np.float32)
    ratio_daily[:] = np.nan
    first_sum = np.zeros(n_days, dtype=np.float32)
    second_sum = np.zeros(n_days, dtype=np.float32)

    for row in range(volume_col.shape[0]):
        volume_val = volume_col[row]
        if np.isnan(volume_val):
            continue
        if volume_val < 0.0:
            volume_val = 0.0

        day = day_ids[row]
        if first_mask[row]:
            first_sum[day] += volume_val
        elif second_mask[row]:
            second_sum[day] += volume_val

    for day in range(n_days):
        denom = second_sum[day]
        if denom != 0.0:
            ratio_daily[day] = first_sum[day] / denom

    return ratio_daily


def _prepare_time_arrays(index: pd.DatetimeIndex) -> tuple[np.ndarray, pd.Index, np.ndarray, np.ndarray]:
    if index.tz is None:
        local_index = index.tz_localize("UTC").tz_convert(TARGET_TZ)
    else:
        local_index = index.tz_convert(TARGET_TZ)

    day_ids, unique_days = pd.factorize(local_index.normalize(), sort=False)
    minute_of_day = local_index.hour * 60 + local_index.minute
    first_mask = (minute_of_day >= FIRST_START_MINUTE) & (minute_of_day < FIRST_END_MINUTE)
    second_mask = (minute_of_day >= SECOND_START_MINUTE) & (minute_of_day < SECOND_END_MINUTE)

    return (
        day_ids.astype(np.int32, copy=False),
        pd.Index(unique_days),
        np.asarray(first_mask, dtype=np.bool_),
        np.asarray(second_mask, dtype=np.bool_),
    )


def _calc_chunk(
    volume: pd.DataFrame,
    day_ids: np.ndarray,
    unique_days: pd.Index,
    first_mask: np.ndarray,
    second_mask: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = volume.shape
    factor_chunk = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_chunk[:] = np.nan
    minute_day_index = unique_days.take(day_ids)

    for col_idx, column in enumerate(volume.columns):
        ratio_daily_col = _calc_ratio_daily_col_nb(
            volume.iloc[:, col_idx].to_numpy(dtype=np.float32, copy=False),
            day_ids,
            first_mask,
            second_mask,
            len(unique_days),
        )
        factor_daily_col = pd.Series(ratio_daily_col, index=unique_days, dtype=np.float32).rolling(
            WINDOW_DAYS,
            min_periods=WINDOW_DAYS,
        ).mean().shift(1)
        factor_chunk[:, col_idx] = factor_daily_col.reindex(minute_day_index).to_numpy(dtype=np.float32, copy=False)

    return factor_chunk


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx["volume"]
    day_ids, unique_days, first_mask, second_mask = _prepare_time_arrays(volume.index)
    factor_np = np.empty(volume.shape, dtype=np.float32)
    factor_np[:] = np.nan

    columns = list(volume.columns)
    for col_start in range(0, len(columns), max(int(CHUNK_SIZE), 1)):
        col_end = min(col_start + max(int(CHUNK_SIZE), 1), len(columns))
        cols = columns[col_start:col_end]
        factor_np[:, col_start:col_end] = _calc_chunk(
            volume.loc[:, cols],
            day_ids,
            unique_days,
            first_mask,
            second_mask,
        )

    return -pd.DataFrame(
        factor_np,
        index=volume.index,
        columns=volume.columns,
        copy=False,
    )
