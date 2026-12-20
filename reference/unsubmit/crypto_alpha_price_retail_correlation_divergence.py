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
    "factor_name": "crypto_alpha_price_retail_correlation_divergence",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_retail_correlation_divergence",
    "category": "microstructure",
}

SETTING = {
    "data_needed": [
        "close",
        "trade_count",
        "quote_volume",
    ],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


@njit(cache=False, parallel=True)
def _calc_chunk_nb(
    close_np: np.ndarray,
    trade_count_np: np.ndarray,
    quote_volume_np: np.ndarray,
) -> np.ndarray:
    n_rows, n_cols = close_np.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    for col in prange(n_cols):
        ret_trade_x_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        ret_trade_y_buffer = np.empty(WINDOW_BARS, dtype=np.float32)

        ret_quote_x_buffer = np.empty(WINDOW_BARS, dtype=np.float32)
        ret_quote_y_buffer = np.empty(WINDOW_BARS, dtype=np.float32)

        ret_trade_x_buffer[:] = np.nan
        ret_trade_y_buffer[:] = np.nan
        ret_quote_x_buffer[:] = np.nan
        ret_quote_y_buffer[:] = np.nan

        rt_sum_x = 0.0
        rt_sum_y = 0.0
        rt_sum_x2 = 0.0
        rt_sum_y2 = 0.0
        rt_sum_xy = 0.0
        rt_count = 0

        rq_sum_x = 0.0
        rq_sum_y = 0.0
        rq_sum_x2 = 0.0
        rq_sum_y2 = 0.0
        rq_sum_xy = 0.0
        rq_count = 0

        for row in range(n_rows):
            slot = row % WINDOW_BARS

            old_rt_x = ret_trade_x_buffer[slot]
            old_rt_y = ret_trade_y_buffer[slot]
            if not np.isnan(old_rt_x) and not np.isnan(old_rt_y):
                rt_sum_x -= old_rt_x
                rt_sum_y -= old_rt_y
                rt_sum_x2 -= old_rt_x * old_rt_x
                rt_sum_y2 -= old_rt_y * old_rt_y
                rt_sum_xy -= old_rt_x * old_rt_y
                rt_count -= 1

            old_rq_x = ret_quote_x_buffer[slot]
            old_rq_y = ret_quote_y_buffer[slot]
            if not np.isnan(old_rq_x) and not np.isnan(old_rq_y):
                rq_sum_x -= old_rq_x
                rq_sum_y -= old_rq_y
                rq_sum_x2 -= old_rq_x * old_rq_x
                rq_sum_y2 -= old_rq_y * old_rq_y
                rq_sum_xy -= old_rq_x * old_rq_y
                rq_count -= 1

            ret = np.nan
            trade_chg = np.nan
            quote_chg = np.nan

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

                trade_count_val = trade_count_np[row, col]
                prev_trade_count = trade_count_np[row - 1, col]

                if (
                    not np.isnan(trade_count_val)
                    and not np.isnan(prev_trade_count)
                    and trade_count_val >= 0.0
                    and prev_trade_count > EPS
                ):
                    trade_chg = trade_count_val / prev_trade_count - 1.0

                quote_volume_val = quote_volume_np[row, col]
                prev_quote_volume = quote_volume_np[row - 1, col]

                if (
                    not np.isnan(quote_volume_val)
                    and not np.isnan(prev_quote_volume)
                    and quote_volume_val >= 0.0
                    and prev_quote_volume > EPS
                ):
                    quote_chg = quote_volume_val / prev_quote_volume - 1.0

            rt_x = np.nan
            rt_y = np.nan
            if (
                not np.isnan(ret)
                and not np.isnan(trade_chg)
                and np.isfinite(ret)
                and np.isfinite(trade_chg)
            ):
                rt_x = ret
                rt_y = trade_chg

            rq_x = np.nan
            rq_y = np.nan
            if (
                not np.isnan(ret)
                and not np.isnan(quote_chg)
                and np.isfinite(ret)
                and np.isfinite(quote_chg)
            ):
                rq_x = ret
                rq_y = quote_chg

            ret_trade_x_buffer[slot] = np.float32(rt_x)
            ret_trade_y_buffer[slot] = np.float32(rt_y)
            ret_quote_x_buffer[slot] = np.float32(rq_x)
            ret_quote_y_buffer[slot] = np.float32(rq_y)

            if not np.isnan(rt_x) and not np.isnan(rt_y):
                rt_sum_x += rt_x
                rt_sum_y += rt_y
                rt_sum_x2 += rt_x * rt_x
                rt_sum_y2 += rt_y * rt_y
                rt_sum_xy += rt_x * rt_y
                rt_count += 1

            if not np.isnan(rq_x) and not np.isnan(rq_y):
                rq_sum_x += rq_x
                rq_sum_y += rq_y
                rq_sum_x2 += rq_x * rq_x
                rq_sum_y2 += rq_y * rq_y
                rq_sum_xy += rq_x * rq_y
                rq_count += 1

            if rt_count < WINDOW_BARS or rq_count < WINDOW_BARS:
                continue

            rt_mean_x = rt_sum_x / WINDOW_BARS
            rt_mean_y = rt_sum_y / WINDOW_BARS
            rt_cov = rt_sum_xy / WINDOW_BARS - rt_mean_x * rt_mean_y
            rt_var_x = rt_sum_x2 / WINDOW_BARS - rt_mean_x * rt_mean_x
            rt_var_y = rt_sum_y2 / WINDOW_BARS - rt_mean_y * rt_mean_y

            rq_mean_x = rq_sum_x / WINDOW_BARS
            rq_mean_y = rq_sum_y / WINDOW_BARS
            rq_cov = rq_sum_xy / WINDOW_BARS - rq_mean_x * rq_mean_y
            rq_var_x = rq_sum_x2 / WINDOW_BARS - rq_mean_x * rq_mean_x
            rq_var_y = rq_sum_y2 / WINDOW_BARS - rq_mean_y * rq_mean_y

            if (
                rt_var_x <= EPS
                or rt_var_y <= EPS
                or rq_var_x <= EPS
                or rq_var_y <= EPS
            ):
                continue

            corr_ret_trade = rt_cov / np.sqrt(rt_var_x * rt_var_y)
            corr_ret_quote = rq_cov / np.sqrt(rq_var_x * rq_var_y)

            signal = corr_ret_trade - corr_ret_quote

            if np.isfinite(signal):
                factor_np[row, col] = np.float32(signal)

    return factor_np


def _calc_chunk(
    close_chunk: pd.DataFrame,
    trade_count_chunk: pd.DataFrame,
    quote_volume_chunk: pd.DataFrame,
) -> np.ndarray:
    return _calc_chunk_nb(
        close_chunk.to_numpy(dtype=np.float32, copy=False),
        trade_count_chunk.to_numpy(dtype=np.float32, copy=False),
        quote_volume_chunk.to_numpy(dtype=np.float32, copy=False),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"].astype(np.float32, copy=False)
    trade_count = data_ctx["trade_count"].astype(np.float32, copy=False)
    quote_volume = data_ctx["quote_volume"].astype(np.float32, copy=False)

    n_cols = close.shape[1]
    chunk_size = max(int(CHUNK_SIZE), 1)

    factor_np = np.empty(close.shape, dtype=np.float32)
    factor_np[:] = np.nan

    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)

        factor_np[:, col_start:col_end] = _calc_chunk(
            close.iloc[:, col_start:col_end],
            trade_count.iloc[:, col_start:col_end],
            quote_volume.iloc[:, col_start:col_end],
        )

    return pd.DataFrame(
        factor_np,
        index=close.index,
        columns=close.columns,
        copy=False,
    )