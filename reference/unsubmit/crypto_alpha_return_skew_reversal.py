import os

import numpy as np
import pandas as pd
from numba import njit, prange


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
EPS = 1e-12
WARMUP_BARS = WINDOW_BARS + 1
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "32"))

META = {
    "factor_name": "crypto_alpha_return_skew_reversal",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "return_skew_reversal",
    "category": "reversal",
}

SETTING = {
    "data_needed": [
        "close",
    ],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    close_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        ret_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        ret_buffer[:] = np.nan

        ret_sum = 0.0
        ret_sq_sum = 0.0
        ret_cube_sum = 0.0
        valid_count = 0

        for row in range(n_rows):
            slot = row % WINDOW_BARS

            old_ret = ret_buffer[slot]
            if not np.isnan(old_ret):
                ret_sum -= old_ret
                ret_sq_sum -= old_ret * old_ret
                ret_cube_sum -= old_ret * old_ret * old_ret
                valid_count -= 1

            ret = np.nan
            if row > 0:
                close_val = close_np[row, col]
                prev_close = close_np[row - 1, col]

                if (
                    not np.isnan(close_val)
                    and not np.isnan(prev_close)
                    and close_val > EPS
                    and prev_close > EPS
                ):
                    ret = close_val / prev_close - 1.0

            ret_buffer[slot] = np.float32(ret)

            if not np.isnan(ret):
                ret_sum += ret
                ret_sq_sum += ret * ret
                ret_cube_sum += ret * ret * ret
                valid_count += 1

            if valid_count < WINDOW_BARS:
                continue

            mean_ret = ret_sum / WINDOW_BARS
            mean_ret_sq = ret_sq_sum / WINDOW_BARS
            mean_ret_cube = ret_cube_sum / WINDOW_BARS

            variance = mean_ret_sq - mean_ret * mean_ret
            if variance <= EPS:
                continue

            third_central_moment = (
                mean_ret_cube
                - 3.0 * mean_ret * mean_ret_sq
                + 2.0 * mean_ret * mean_ret * mean_ret
            )

            skew = third_central_moment / (variance ** 1.5)
            signal = -1.0 * skew

            if np.isfinite(signal):
                factor_np[row, col] = np.float32(signal)

    return factor_np


def _calc_chunk(
    close_chunk: pd.DataFrame,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"].astype(np.float32, copy=False)

    n_cols = close.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)

    factor_np = np.empty(close.shape, dtype=np.float32)
    factor_np[:] = np.nan

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)

        factor_np[:, col_start:col_end] = _calc_chunk(
            close.iloc[:, col_start:col_end],
        )

    return pd.DataFrame(
        factor_np,
        index=close.index,
        columns=close.columns,
        copy=False,
    )