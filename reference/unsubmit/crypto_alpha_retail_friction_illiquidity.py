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
    "factor_name": "crypto_alpha_retail_friction_illiquidity",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "retail_friction_illiquidity",
    "category": "liquidity",
}

SETTING = {
    "data_needed": [
        "close",
        "quote_volume",
        "trade_count",
    ],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    close_np: np.ndarray,
    quote_volume_np: np.ndarray,
    trade_count_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        buffer[:] = np.nan

        rolling_sum = 0.0
        valid_count = 0

        for row in range(n_rows):
            slot = row % WINDOW_BARS

            old_val = buffer[slot]
            if not np.isnan(old_val):
                rolling_sum -= old_val
                valid_count -= 1

            friction = np.nan

            if row > 0:
                close_val = close_np[row, col]
                prev_close = close_np[row - 1, col]
                quote_volume_val = quote_volume_np[row, col]
                trade_count_val = trade_count_np[row, col]

                if (
                    not np.isnan(close_val)
                    and not np.isnan(prev_close)
                    and not np.isnan(quote_volume_val)
                    and not np.isnan(trade_count_val)
                    and close_val > EPS
                    and prev_close > EPS
                    and quote_volume_val >= 0.0
                    and trade_count_val >= 0.0
                ):
                    ret_abs = abs(close_val / prev_close - 1.0)

                    # (ABS(PCT_CHANGE(CLOSE, 1)) / (QUOTE_VOLUME + eps)) * TRADES_COUNT
                    friction = (
                        ret_abs
                        / (quote_volume_val + EPS)
                        * trade_count_val
                    )

            buffer[slot] = np.float32(friction)

            if not np.isnan(friction):
                rolling_sum += friction
                valid_count += 1

            if valid_count < WINDOW_BARS:
                continue

            signal = rolling_sum / WINDOW_BARS

            if np.isfinite(signal):
                factor_np[row, col] = np.float32(signal)

    return factor_np


def _calc_chunk(
    close_chunk: pd.DataFrame,
    quote_volume_chunk: pd.DataFrame,
    trade_count_chunk: pd.DataFrame,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
        quote_volume_chunk.to_numpy(dtype=np.float32, copy=False),
        trade_count_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"].astype(np.float32, copy=False)
    quote_volume = data_ctx["quote_volume"].astype(np.float32, copy=False)
    trade_count = data_ctx["trade_count"].astype(np.float32, copy=False)

    n_cols = close.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)

    factor_np = np.empty(close.shape, dtype=np.float32)
    factor_np[:] = np.nan

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)

        factor_np[:, col_start:col_end] = _calc_chunk(
            close.iloc[:, col_start:col_end],
            quote_volume.iloc[:, col_start:col_end],
            trade_count.iloc[:, col_start:col_end],
        )

    return pd.DataFrame(
        factor_np,
        index=close.index,
        columns=close.columns,
        copy=False,
    )