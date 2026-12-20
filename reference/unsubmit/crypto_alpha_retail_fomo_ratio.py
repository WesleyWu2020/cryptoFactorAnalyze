import os

import numpy as np
import pandas as pd
from numba import njit, prange


TYPE = "regular"

WINDOW_DAYS = 20
MINUTES_PER_DAY = 1440
WINDOW_BARS = WINDOW_DAYS * MINUTES_PER_DAY
EPS = 1e-12
WARMUP_BARS = WINDOW_BARS
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "32"))

META = {
    "factor_name": "crypto_alpha_retail_fomo_ratio",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "retail_fomo_ratio",
    "category": "microstructure",
}

SETTING = {
    "data_needed": [
        "close",
        "trade_count",
    ],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    close_np: np.ndarray,
    trade_count_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        fomo_trade_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        total_trade_buffer = np.empty(WINDOW_BARS, dtype=np.float32)

        fomo_trade_buffer[:] = np.nan
        total_trade_buffer[:] = np.nan

        fomo_trade_sum = 0.0
        total_trade_sum = 0.0
        valid_count = 0

        for row in range(n_rows):
            slot = row % WINDOW_BARS

            old_fomo_trade = fomo_trade_buffer[slot]
            if not np.isnan(old_fomo_trade):
                fomo_trade_sum -= old_fomo_trade

            old_total_trade = total_trade_buffer[slot]
            if not np.isnan(old_total_trade):
                total_trade_sum -= old_total_trade
                valid_count -= 1

            close_val = close_np[row, col]
            trade_count_val = trade_count_np[row, col]

            fomo_trade = np.nan
            total_trade = np.nan

            if not np.isnan(trade_count_val) and trade_count_val >= 0.0:
                total_trade = trade_count_val

                # SUMIF(CLOSE > DELAY(CLOSE, 1), TRADES_COUNT, window)
                # 等价于 IF 条件成立则 trade_count，否则 0。
                # close 或 prev_close 缺失时，条件视为不成立。
                fomo_trade = 0.0

                if row > 0:
                    prev_close = close_np[row - 1, col]
                    if (
                        not np.isnan(close_val)
                        and not np.isnan(prev_close)
                        and close_val > prev_close
                    ):
                        fomo_trade = trade_count_val

            fomo_trade_buffer[slot] = np.float32(fomo_trade)
            total_trade_buffer[slot] = np.float32(total_trade)

            if not np.isnan(fomo_trade):
                fomo_trade_sum += fomo_trade

            if not np.isnan(total_trade):
                total_trade_sum += total_trade
                valid_count += 1

            if valid_count < WINDOW_BARS:
                continue

            if total_trade_sum <= EPS:
                continue

            signal = fomo_trade_sum / (total_trade_sum + EPS)

            if np.isfinite(signal):
                factor_np[row, col] = np.float32(signal)

    return factor_np


def _calc_chunk(
    close_chunk: pd.DataFrame,
    trade_count_chunk: pd.DataFrame,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
        trade_count_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"].astype(np.float32, copy=False)
    trade_count = data_ctx["trade_count"].astype(np.float32, copy=False)

    n_cols = close.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)

    factor_np = np.empty(close.shape, dtype=np.float32)
    factor_np[:] = np.nan

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)

        factor_np[:, col_start:col_end] = _calc_chunk(
            close.iloc[:, col_start:col_end],
            trade_count.iloc[:, col_start:col_end],
        )

    return pd.DataFrame(
        -factor_np,
        index=close.index,
        columns=close.columns,
        copy=False,
    )