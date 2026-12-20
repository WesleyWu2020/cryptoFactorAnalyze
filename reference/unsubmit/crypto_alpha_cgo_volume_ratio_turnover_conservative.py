import os

import numpy as np
import pandas as pd
from numba import njit, prange


TYPE = "regular"

MINUTES_PER_DAY = 1440
RESAMPLE_MINUTES = 5
AGG_FREQ = "5min"
BARS_PER_DAY = MINUTES_PER_DAY // RESAMPLE_MINUTES

TURNOVER_WINDOW_DAYS = 60
TURNOVER_EMA_DAYS = 2
MIN_VALID_DAYS = 10

TURNOVER_WINDOW_BARS = TURNOVER_WINDOW_DAYS * BARS_PER_DAY
TURNOVER_EMA_BARS = TURNOVER_EMA_DAYS * BARS_PER_DAY
MIN_VALID_BARS = MIN_VALID_DAYS * BARS_PER_DAY
WARMUP_BARS = (TURNOVER_WINDOW_DAYS + TURNOVER_EMA_DAYS + 2) * BARS_PER_DAY

EPS = 1e-12

DAILY_BASE_TURNOVER = 0.03
DAILY_TURNOVER_FLOOR = 0.01
DAILY_TURNOVER_CAP = 0.25
UPSIDE_TANH_SCALE = 0.38
UPSIDE_TANH_SPAN = 0.22
DOWNSIDE_TANH_SCALE = 1.61
DOWNSIDE_TANH_SPAN = 0.03
TURNOVER_EMA_ALPHA = 2.0 / (TURNOVER_EMA_BARS + 1.0)

CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "16"))
MAX_WORKING_MB = int(os.getenv("FACTOR_MAX_WORKING_MB", "256"))


META = {
    "factor_name": "crypto_alpha_cgo_volume_ratio_turnover_conservative",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "capital_gain_outstanding_volume_ratio_turnover_conservative_15m",
    "category": "behavior",
}


SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _resolve_chunk_size(n_rows, n_cols):
    requested_chunk = max(int(CHUNK_SIZE), 1)
    if n_rows <= 0 or MAX_WORKING_MB <= 0:
        return min(requested_chunk, n_cols)

    estimated_arrays_per_chunk = 3
    bytes_per_col = (
        n_rows
        * np.dtype(np.float32).itemsize
        * estimated_arrays_per_chunk
    )
    if bytes_per_col <= 0:
        return min(requested_chunk, n_cols)

    budget_bytes = int(MAX_WORKING_MB) * 1024 * 1024
    adaptive_chunk = max(1, budget_bytes // bytes_per_col)
    return min(requested_chunk, max(1, adaptive_chunk), n_cols)


def _resample_15m(df, method):
    # 右闭右标，确保每个 15m bar 只使用 <= 当前 bar 结束时刻的数据。
    resampler = df.resample(AGG_FREQ, origin="epoch", label="right", closed="right")
    if method == "last":
        return resampler.last()
    if method == "sum":
        out = resampler.sum()
        counts = resampler.count()
        return out.where(counts > 0)
    raise ValueError("unsupported resample method: %s" % method)


@njit(cache=False)
def _map_daily_turnover(volume_ratio):
    if volume_ratio >= 1.0:
        daily_turnover = DAILY_BASE_TURNOVER + UPSIDE_TANH_SPAN * np.tanh(
            UPSIDE_TANH_SCALE * (volume_ratio - 1.0)
        )
    else:
        daily_turnover = DAILY_BASE_TURNOVER - DOWNSIDE_TANH_SPAN * np.tanh(
            DOWNSIDE_TANH_SCALE * (1.0 - volume_ratio)
        )

    if daily_turnover < DAILY_TURNOVER_FLOOR:
        daily_turnover = DAILY_TURNOVER_FLOOR
    elif daily_turnover > DAILY_TURNOVER_CAP:
        daily_turnover = DAILY_TURNOVER_CAP

    return daily_turnover / BARS_PER_DAY


@njit(cache=False, parallel=True)
def _calc_cgo_chunk_nb(close_np, volume_np):
    n_rows, n_cols = close_np.shape
    out_np = np.empty((n_rows, n_cols), dtype=np.float32)
    out_np[:] = np.nan

    for col in prange(n_cols):
        volume_buffer = np.empty(TURNOVER_WINDOW_BARS, dtype=np.float32)
        volume_buffer[:] = np.nan

        volume_sum = 0.0
        volume_count = 0
        ema_turnover = np.nan
        prev_turnover = np.nan
        prev_ref = np.nan
        prev_price = np.nan

        for row in range(n_rows):
            price = close_np[row, col]
            if not np.isfinite(price) or price <= 0.0:
                price = np.nan

            volume = volume_np[row, col]
            if not np.isfinite(volume):
                volume = np.nan
            elif volume < 0.0:
                volume = 0.0

            slot = row % TURNOVER_WINDOW_BARS
            old_volume = volume_buffer[slot]
            if not np.isnan(old_volume):
                volume_sum -= old_volume
                volume_count -= 1

            volume_buffer[slot] = np.float32(volume)
            if not np.isnan(volume):
                volume_sum += volume
                volume_count += 1

            turnover = np.nan
            if volume_count >= MIN_VALID_BARS and not np.isnan(volume):
                avg_volume = volume_sum / volume_count
                volume_ratio = volume / (avg_volume + EPS)
                raw_turnover = _map_daily_turnover(volume_ratio)

                if np.isnan(ema_turnover):
                    ema_turnover = raw_turnover
                else:
                    ema_turnover = (
                        (1.0 - TURNOVER_EMA_ALPHA) * ema_turnover
                        + TURNOVER_EMA_ALPHA * raw_turnover
                    )

                turnover = ema_turnover

            if row == 0:
                ref_price = price
            else:
                applied_turnover = prev_turnover
                if np.isnan(applied_turnover):
                    applied_turnover = 0.0
                elif applied_turnover < 0.0:
                    applied_turnover = 0.0
                elif applied_turnover > 1.0:
                    applied_turnover = 1.0

                base_ref = prev_ref
                if np.isnan(base_ref):
                    base_ref = prev_price

                ref_price = base_ref * (1.0 - applied_turnover) + prev_price * applied_turnover
                if np.isnan(prev_price):
                    ref_price = base_ref

            if np.isfinite(price) and np.isfinite(ref_price) and volume_count >= MIN_VALID_BARS:
                cgo = (price - ref_price) / (ref_price + EPS)
                if cgo < -1.0:
                    cgo = -1.0
                elif cgo > 1.0:
                    cgo = 1.0
                out_np[row, col] = np.float32(cgo)

            prev_turnover = turnover
            prev_ref = ref_price
            prev_price = price

    return out_np


def calc_factor(data_ctx):
    close_15m = _resample_15m(data_ctx["close"], "last").astype(np.float32, copy=False)
    volume_15m = _resample_15m(data_ctx["volume"], "sum").astype(np.float32, copy=False)

    n_rows, n_cols = close_15m.shape
    factor_np = np.empty((n_rows, n_cols), dtype=np.float32)
    factor_np[:] = np.nan

    chunk_size = _resolve_chunk_size(n_rows, n_cols)
    for col_start in range(0, n_cols, chunk_size):
        col_end = min(col_start + chunk_size, n_cols)
        factor_np[:, col_start:col_end] = _calc_cgo_chunk_nb(
            close_15m.iloc[:, col_start:col_end].to_numpy(dtype=np.float32, copy=False),
            volume_15m.iloc[:, col_start:col_end].to_numpy(dtype=np.float32, copy=False),
        )

    return pd.DataFrame(
        factor_np,
        index=close_15m.index,
        columns=close_15m.columns,
        copy=False,
    )
