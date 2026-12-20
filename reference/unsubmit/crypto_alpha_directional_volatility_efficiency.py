import os

import numpy as np
import pandas as pd
from numba import njit, prange


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
EPS = 1e-12
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "32"))

META = {
    "factor_name": "crypto_alpha_directional_volatility_efficiency",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "directional_volatility_efficiency",
    "category": "volatility",
}

SETTING = {
    "data_needed": ["open", "high", "low"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    open_np: np.ndarray,
    high_np: np.ndarray,
    low_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = open_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        up_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        down_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        up_buffer[:] = np.nan
        down_buffer[:] = np.nan

        up_sum = 0.0
        down_sum = 0.0
        up_count = 0
        down_count = 0

        for row in range(n_rows):
            slot = row % WINDOW_BARS

            old_up = up_buffer[slot]
            if not np.isnan(old_up):
                up_sum -= old_up
                up_count -= 1

            old_down = down_buffer[slot]
            if not np.isnan(old_down):
                down_sum -= old_down
                down_count -= 1

            open_val = open_np[row, col]
            if open_val == 0.0:
                open_val = np.nan

            high_val = high_np[row, col]
            low_val = low_np[row, col]

            up_vol = np.nan
            down_vol = np.nan
            if (
                not np.isnan(open_val)
                and not np.isnan(high_val)
                and not np.isnan(low_val)
            ):
                up_vol = (high_val - open_val) / open_val
                down_vol = (open_val - low_val) / open_val

            up_buffer[slot] = np.float32(up_vol)
            down_buffer[slot] = np.float32(down_vol)

            if not np.isnan(up_vol):
                up_sum += up_vol
                up_count += 1

            if not np.isnan(down_vol):
                down_sum += down_vol
                down_count += 1

            if row < WINDOW_BARS:
                continue

            base_open = open_np[row - WINDOW_BARS, col]
            if base_open == 0.0:
                base_open = np.nan

            if (
                np.isnan(base_open)
                or np.isnan(high_val)
                or np.isnan(low_val)
                or up_count < WINDOW_BARS
                or down_count < WINDOW_BARS
            ):
                continue

            up_roc = (high_val - base_open) / base_open
            down_roc = (base_open - low_val) / base_open

            signal = (up_roc / (up_sum / WINDOW_BARS + EPS)) - (
                down_roc / (down_sum / WINDOW_BARS + EPS)
            )

            if np.isfinite(signal):
                factor_np[row, col] = np.float32(signal)

    return factor_np


def _calc_chunk(
    open_chunk: pd.DataFrame,
    high_chunk: pd.DataFrame,
    low_chunk: pd.DataFrame,
) -> np.ndarray:
    return _calc_chunk_nb(
        open_chunk.to_numpy(dtype=np.float32, copy=False),
        high_chunk.to_numpy(dtype=np.float32, copy=False),
        low_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    open_ = data_ctx["open"].astype(np.float32, copy=False)
    high = data_ctx["high"].astype(np.float32, copy=False)
    low = data_ctx["low"].astype(np.float32, copy=False)

    n_cols = open_.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)
    factor_np = np.empty(open_.shape, dtype=np.float32)
    factor_np[:] = np.nan

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)
        factor_np[:, col_start:col_end] = _calc_chunk(
            open_.iloc[:, col_start:col_end],
            high.iloc[:, col_start:col_end],
            low.iloc[:, col_start:col_end],
        )

    return pd.DataFrame(
        factor_np,
        index=open_.index,
        columns=open_.columns,
        copy=False,
    )
