import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "60"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
JUMP_STD_MULT = float(os.getenv("FACTOR_JUMP_STD_MULT", "1.0"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:30")
SESSION_END = os.getenv("FACTOR_SESSION_END", "12:00")
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_ridge_minutes_USA",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_ridge_minutes_USA",
    "category": "price_structure",
}

SETTING = {
    "data_needed": ["high", "low", "close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _target_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if TARGET_TZ.upper() == "UTC" and index.tz is None:
        return index
    if index.tz is None:
        return index.tz_localize("UTC").tz_convert(TARGET_TZ)
    return index.tz_convert(TARGET_TZ)


def _day_codes(index: pd.DatetimeIndex) -> tuple[np.ndarray, int]:
    days = _target_index(index).normalize()
    codes, uniques = pd.factorize(days, sort=False)
    return codes.astype(np.int32, copy=False), len(uniques)


def _parse_hhmm(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def _session_mask(index: pd.DatetimeIndex) -> np.ndarray:
    target_index = _target_index(index)
    minute_of_day = target_index.hour * 60 + target_index.minute
    start = _parse_hhmm(SESSION_START)
    end = _parse_hhmm(SESSION_END)
    return np.asarray((minute_of_day >= start) & (minute_of_day < end), dtype=bool)


def _daily_std(values: np.ndarray, valid: np.ndarray, day_codes: np.ndarray, n_days: int) -> np.ndarray:
    safe_values = np.where(valid, values, 0.0).astype(np.float64, copy=False)
    counts = np.bincount(day_codes, weights=valid.astype(np.float64), minlength=n_days)
    sums = np.bincount(day_codes, weights=safe_values, minlength=n_days)
    sq_sums = np.bincount(day_codes, weights=safe_values * safe_values, minlength=n_days)

    std_by_day = np.full(n_days, np.nan, dtype=np.float64)
    enough = counts >= 2
    variance = np.empty(n_days, dtype=np.float64)
    variance.fill(np.nan)
    variance[enough] = (sq_sums[enough] - sums[enough] * sums[enough] / counts[enough]) / (counts[enough] - 1.0)
    variance[variance < 0.0] = 0.0
    std_by_day[enough] = np.sqrt(variance[enough])
    return std_by_day[day_codes].astype(np.float32, copy=False)


def _rolling_sum_shifted(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float32)
    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0).astype(np.float64, copy=False)
    valid_i = valid.astype(np.int32)

    csum = np.concatenate(([0.0], np.cumsum(filled)))
    ccnt = np.concatenate(([0], np.cumsum(valid_i)))
    sums = csum[window:] - csum[:-window]
    counts = ccnt[window:] - ccnt[:-window]

    full = counts[:-1] == window
    shifted_pos = np.arange(window, len(values))
    out[shifted_pos[full]] = sums[:-1][full].astype(np.float32, copy=False)
    return out


def _calc_column(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    day_codes: np.ndarray,
    n_days: int,
    prev_same_day: np.ndarray,
    next_same_day: np.ndarray,
    session_mask: np.ndarray,
) -> np.ndarray:
    high_arr = high.to_numpy(dtype=np.float32, copy=False)
    low_arr = low.to_numpy(dtype=np.float32, copy=False)
    close_arr = close.to_numpy(dtype=np.float32, copy=False)

    valid = (
        np.isfinite(high_arr) & np.isfinite(low_arr) & np.isfinite(close_arr)
        & (high_arr > 0.0) & (low_arr > 0.0) & (close_arr > 0.0)
        & (high_arr >= low_arr)
        & session_mask
    )

    amplitude = np.full(len(close_arr), np.nan, dtype=np.float32)
    np.divide(high_arr - low_arr, close_arr, out=amplitude, where=valid)
    amplitude[~np.isfinite(amplitude)] = np.nan

    amp_std = _daily_std(amplitude, np.isfinite(amplitude), day_codes, n_days)
    jump = np.isfinite(amplitude) & np.isfinite(amp_std) & (amplitude > amp_std * JUMP_STD_MULT)

    prev_jump = np.zeros_like(jump, dtype=bool)
    next_jump = np.zeros_like(jump, dtype=bool)
    prev_jump[1:] = jump[:-1]
    next_jump[:-1] = jump[1:]
    prev_jump &= prev_same_day
    next_jump &= next_same_day

    prev_valid = np.zeros_like(valid, dtype=bool)
    next_valid = np.zeros_like(valid, dtype=bool)
    prev_valid[1:] = valid[:-1]
    next_valid[:-1] = valid[1:]
    prev_valid &= prev_same_day
    next_valid &= next_same_day

    prev_low = np.empty_like(low_arr, dtype=np.float32)
    prev_high = np.empty_like(high_arr, dtype=np.float32)
    next_low = np.empty_like(low_arr, dtype=np.float32)
    next_high = np.empty_like(high_arr, dtype=np.float32)
    prev_low[0] = np.nan
    prev_high[0] = np.nan
    next_low[-1] = np.nan
    next_high[-1] = np.nan
    prev_low[1:] = low_arr[:-1]
    prev_high[1:] = high_arr[:-1]
    next_low[:-1] = low_arr[1:]
    next_high[:-1] = high_arr[1:]

    gap = (
        prev_valid & next_valid
        & ((prev_high < next_low) | (next_high < prev_low))
    )
    local_depression = (~prev_jump) & (~next_jump)
    price_ridge = jump & (~local_depression) & gap

    ridge_counts = np.bincount(day_codes, weights=price_ridge.astype(np.float32), minlength=n_days).astype(np.float32)
    valid_counts = np.bincount(day_codes, weights=valid.astype(np.float32), minlength=n_days)
    daily_ridge_count = np.where(valid_counts > 0, ridge_counts, np.nan).astype(np.float32)

    factor_daily = _rolling_sum_shifted(daily_ridge_count, WINDOW_DAYS)
    factor = -factor_daily[day_codes]
    factor[~np.isfinite(factor)] = np.nan
    return factor.astype(np.float32, copy=False)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high = data_ctx["high"]
    low = data_ctx["low"]
    close = data_ctx["close"]

    day_codes, n_days = _day_codes(close.index)
    session_mask = _session_mask(close.index)
    prev_same_day = np.zeros(len(close.index), dtype=bool)
    next_same_day = np.zeros(len(close.index), dtype=bool)
    prev_same_day[1:] = day_codes[1:] == day_codes[:-1]
    next_same_day[:-1] = day_codes[:-1] == day_codes[1:]

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        for col in cols:
            factor.loc[:, col] = _calc_column(
                high.loc[:, col],
                low.loc[:, col],
                close.loc[:, col],
                day_codes,
                n_days,
                prev_same_day,
                next_same_day,
                session_mask,
            )

    return factor
