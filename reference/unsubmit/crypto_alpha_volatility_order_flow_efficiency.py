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
    "factor_name": "crypto_alpha_volatility_order_flow_efficiency",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volatility_order_flow_efficiency",
    "category": "microstructure",
}

SETTING = {
    "data_needed": [
        "close",
        "high",
        "low",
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
    high_np: np.ndarray,
    low_np: np.ndarray,
    quote_volume_np: np.ndarray,
    trade_count_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        range_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        trade_count_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        avg_trade_size_buffer = np.empty(WINDOW_BARS, dtype=np.float32)

        range_buffer[:] = np.nan
        trade_count_buffer[:] = np.nan
        avg_trade_size_buffer[:] = np.nan

        range_sum = 0.0
        trade_count_sum = 0.0
        avg_trade_size_sum = 0.0

        range_count = 0
        trade_count_count = 0
        avg_trade_size_count = 0

        for row in range(n_rows):
            slot = row % WINDOW_BARS

            old_range = range_buffer[slot]
            if not np.isnan(old_range):
                range_sum -= old_range
                range_count -= 1

            old_trade_count = trade_count_buffer[slot]
            if not np.isnan(old_trade_count):
                trade_count_sum -= old_trade_count
                trade_count_count -= 1

            old_avg_trade_size = avg_trade_size_buffer[slot]
            if not np.isnan(old_avg_trade_size):
                avg_trade_size_sum -= old_avg_trade_size
                avg_trade_size_count -= 1

            close_val = close_np[row, col]
            high_val = high_np[row, col]
            low_val = low_np[row, col]
            quote_volume_val = quote_volume_np[row, col]
            trade_count_val = trade_count_np[row, col]

            range_pct = np.nan
            if row > 0:
                prev_close = close_np[row - 1, col]
                if (
                    not np.isnan(prev_close)
                    and not np.isnan(high_val)
                    and not np.isnan(low_val)
                    and prev_close > EPS
                ):
                    range_pct = (high_val - low_val) / prev_close

            valid_trade_count = np.nan
            if not np.isnan(trade_count_val) and trade_count_val >= 0.0:
                valid_trade_count = trade_count_val

            avg_trade_size = np.nan
            if (
                not np.isnan(quote_volume_val)
                and not np.isnan(trade_count_val)
                and quote_volume_val > 0.0
                and trade_count_val > 0.0
            ):
                avg_trade_size = quote_volume_val / trade_count_val

            range_buffer[slot] = np.float32(range_pct)
            trade_count_buffer[slot] = np.float32(valid_trade_count)
            avg_trade_size_buffer[slot] = np.float32(avg_trade_size)

            if not np.isnan(range_pct):
                range_sum += range_pct
                range_count += 1

            if not np.isnan(valid_trade_count):
                trade_count_sum += valid_trade_count
                trade_count_count += 1

            if not np.isnan(avg_trade_size):
                avg_trade_size_sum += avg_trade_size
                avg_trade_size_count += 1

            if row < WINDOW_BARS:
                continue

            base_close = close_np[row - WINDOW_BARS, col]
            if (
                np.isnan(close_val)
                or np.isnan(base_close)
                or close_val <= EPS
                or base_close <= EPS
                or range_count < WINDOW_BARS
                or trade_count_count < WINDOW_BARS
                or avg_trade_size_count < WINDOW_BARS
                or np.isnan(valid_trade_count)
                or np.isnan(avg_trade_size)
            ):
                continue

            range_mean = range_sum / WINDOW_BARS
            trade_count_mean = trade_count_sum / WINDOW_BARS
            avg_trade_size_mean = avg_trade_size_sum / WINDOW_BARS

            if (
                range_mean <= EPS
                or trade_count_mean <= EPS
                or avg_trade_size_mean <= EPS
                or avg_trade_size <= EPS
            ):
                continue

            roc = close_val / base_close - 1.0
            vol_eff = roc / (range_mean + EPS)

            trades_ratio = valid_trade_count / (trade_count_mean + EPS)
            avg_trade_size_ratio = avg_trade_size / (avg_trade_size_mean + EPS)

            order_flow = trades_ratio / (avg_trade_size_ratio + EPS)
            signal = vol_eff * order_flow

            if np.isfinite(signal):
                factor_np[row, col] = np.float32(signal)

    return factor_np


def _calc_chunk(
    close_chunk: pd.DataFrame,
    high_chunk: pd.DataFrame,
    low_chunk: pd.DataFrame,
    quote_volume_chunk: pd.DataFrame,
    trade_count_chunk: pd.DataFrame,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
        high_chunk.to_numpy(dtype=np.float32, copy=False),
        low_chunk.to_numpy(dtype=np.float32, copy=False),
        quote_volume_chunk.to_numpy(dtype=np.float32, copy=False),
        trade_count_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"].astype(np.float32, copy=False)
    high = data_ctx["high"].astype(np.float32, copy=False)
    low = data_ctx["low"].astype(np.float32, copy=False)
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
            high.iloc[:, col_start:col_end],
            low.iloc[:, col_start:col_end],
            quote_volume.iloc[:, col_start:col_end],
            trade_count.iloc[:, col_start:col_end],
        )

    return pd.DataFrame(
        factor_np,
        index=close.index,
        columns=close.columns,
        copy=False,
    )