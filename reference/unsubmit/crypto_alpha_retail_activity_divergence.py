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
    "factor_name": "crypto_alpha_retail_activity_divergence",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "retail_activity_divergence",
    "category": "microstructure",
}

SETTING = {
    "data_needed": [
        "trade_count",
        "quote_volume",
    ],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


@njit(cache=False, parallel=True)
def _rolling_mean_chunk_nb(values_np: np.ndarray) -> np.ndarray:
    n_rows, n_cols = values_np.shape
    ma_np = np.empty((n_rows, n_cols), dtype=np.float32)
    ma_np[:] = np.nan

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

            val = values_np[row, col]
            clean_val = np.nan

            if not np.isnan(val) and val >= 0.0:
                clean_val = val

            buffer[slot] = np.float32(clean_val)

            if not np.isnan(clean_val):
                rolling_sum += clean_val
                valid_count += 1

            if valid_count >= WINDOW_BARS:
                ma_val = rolling_sum / WINDOW_BARS
                if np.isfinite(ma_val):
                    ma_np[row, col] = np.float32(ma_val)

    return ma_np


@njit(cache=False)
def _rank_pct_row(values: np.ndarray, ranks: np.ndarray) -> None:
    n = values.shape[0]

    valid_values = np.empty(n, dtype=np.float32)
    valid_cols = np.empty(n, dtype=np.int64)

    valid_count = 0
    for col in range(n):
        val = values[col]
        if not np.isnan(val) and np.isfinite(val):
            valid_values[valid_count] = val
            valid_cols[valid_count] = col
            valid_count += 1

    if valid_count == 0:
        return

    order = np.argsort(valid_values[:valid_count])

    pos = 0
    while pos < valid_count:
        start = pos
        v = valid_values[order[pos]]

        pos += 1
        while pos < valid_count and valid_values[order[pos]] == v:
            pos += 1

        # pandas rank(pct=True, method="average") style:
        # ranks are 1-based, then divided by valid_count.
        avg_rank = 0.5 * ((start + 1) + pos)
        pct_rank = avg_rank / valid_count

        for k in range(start, pos):
            col = valid_cols[order[k]]
            ranks[col] = pct_rank


@njit(cache=False, parallel=True)
def _rank_divergence_nb(
    trade_count_ma_np: np.ndarray,
    quote_volume_ma_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = trade_count_ma_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for row in prange(n_rows):
        trade_ranks = np.empty(n_cols, dtype=np.float32)
        quote_ranks = np.empty(n_cols, dtype=np.float32)

        trade_ranks[:] = np.nan
        quote_ranks[:] = np.nan

        _rank_pct_row(trade_count_ma_np[row], trade_ranks)
        _rank_pct_row(quote_volume_ma_np[row], quote_ranks)

        for col in range(n_cols):
            trade_rank = trade_ranks[col]
            quote_rank = quote_ranks[col]

            if not np.isnan(trade_rank) and not np.isnan(quote_rank):
                signal = trade_rank - quote_rank
                if np.isfinite(signal):
                    factor_np[row, col] = np.float32(signal)

    return factor_np


def _rolling_mean_chunk(values_chunk: pd.DataFrame) -> np.ndarray:
    return _rolling_mean_chunk_nb(
        values_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    trade_count = data_ctx["trade_count"].astype(np.float32, copy=False)
    quote_volume = data_ctx["quote_volume"].astype(np.float32, copy=False)

    n_cols = trade_count.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)

    trade_count_ma_np = np.empty(trade_count.shape, dtype=np.float32)
    quote_volume_ma_np = np.empty(quote_volume.shape, dtype=np.float32)

    trade_count_ma_np[:] = np.nan
    quote_volume_ma_np[:] = np.nan

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)

        trade_count_ma_np[:, col_start:col_end] = _rolling_mean_chunk(
            trade_count.iloc[:, col_start:col_end],
        )
        quote_volume_ma_np[:, col_start:col_end] = _rolling_mean_chunk(
            quote_volume.iloc[:, col_start:col_end],
        )

    factor_np = _rank_divergence_nb(
        trade_count_ma_np,
        quote_volume_ma_np,
    )

    return pd.DataFrame(
        factor_np,
        index=trade_count.index,
        columns=trade_count.columns,
        copy=False,
    )