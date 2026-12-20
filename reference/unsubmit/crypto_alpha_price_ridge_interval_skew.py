import gc
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Union

import numpy as np
import pandas as pd

TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
JUMP_STD_MULT = float(os.getenv("FACTOR_JUMP_STD_MULT", "1.0"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
# 并行线程数：内存有压力时调小，建议 2-4
MAX_WORKERS = int(os.getenv("FACTOR_MAX_WORKERS", str(min(4, (os.cpu_count() or 2)))))
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_ridge_interval_skew",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_ridge_interval_skew",
    "category": "price_structure",
}

SETTING = {
    "data_needed": ["high", "low", "close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}

Pandas1DOr2D = Union[pd.Series, pd.DataFrame]


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i : i + chunk_size]


def _day_codes(index: pd.DatetimeIndex) -> tuple[np.ndarray, int]:
    """DatetimeIndex → (codes, n_days)，只算一次，全列复用。"""
    codes, _ = index.normalize().factorize()
    return codes, int(codes.max()) + 1


def _day_std_vec(arr: np.ndarray, codes: np.ndarray, n_days: int) -> np.ndarray:
    """向量化 groupby(day).transform('std')，O(N)，无 Python 循环。"""
    nan_mask   = np.isnan(arr)
    valid_flag = (~nan_mask).astype(np.float64)
    arr_f64    = np.where(nan_mask, 0.0, arr.astype(np.float64))
    del nan_mask

    cnt = np.bincount(codes, weights=valid_flag,          minlength=n_days)
    s1  = np.bincount(codes, weights=arr_f64,             minlength=n_days)
    s2  = np.bincount(codes, weights=arr_f64 * arr_f64,   minlength=n_days)
    del arr_f64, valid_flag

    with np.errstate(invalid="ignore", divide="ignore"):
        mean  = s1 / cnt
        var   = np.maximum((s2 - cnt * mean * mean) / (cnt - 1.0), 0.0)
        std_d = np.where(cnt > 1, np.sqrt(var), np.nan)
    del cnt, s1, s2, mean, var

    return std_d[codes].astype(np.float32)


def _daily_interval_skew_vec(
    price_ridge: np.ndarray,   # bool (N,)
    codes:       np.ndarray,   # int  (N,)
    n_days:      int,
) -> np.ndarray:
    """
    ★ 核心优化：完全向量化的逐日 interval skew，O(R) R=ridge数量。

    思路：
      1. 找出所有 ridge 的全局位置索引
      2. 相邻 ridge 且同一天 → 构成一个 interval
      3. 用 bincount 分组计算 sum/sum²/sum³ → 向量化偏度公式
    """
    out = np.full(n_days, np.nan, dtype=np.float32)

    ridge_idx = np.where(price_ridge)[0]          # ridge 的全局行索引
    if len(ridge_idx) < 2:
        return out

    ridge_codes = codes[ridge_idx]                # 每个 ridge 所属的天

    # 相邻 ridge 是否同天
    same_day = ridge_codes[1:] == ridge_codes[:-1]  # (R-1,)
    if not same_day.any():
        return out

    # interval = 两个相邻同天 ridge 之间的分钟数差
    intervals     = np.diff(ridge_idx.astype(np.float64))[same_day]   # (M,)
    interval_days = ridge_codes[1:][same_day]                          # (M,)
    del ridge_idx, ridge_codes, same_day

    # 每天 interval 数量（需要 >= 2 才算，对应原始代码要求 ridge_pos >= 3）
    cnt = np.bincount(interval_days, minlength=n_days)
    enough = cnt >= 2                              # 至少 2 个 interval（3 个 ridge）

    if not enough.any():
        return out

    s1 = np.bincount(interval_days, weights=intervals,          minlength=n_days)
    s2 = np.bincount(interval_days, weights=intervals ** 2,     minlength=n_days)
    s3 = np.bincount(interval_days, weights=intervals ** 3,     minlength=n_days)
    del intervals, interval_days

    with np.errstate(invalid="ignore", divide="ignore"):
        mean     = s1 / cnt
        # variance = E[x²] - mean²
        variance = s2 / cnt - mean ** 2
        # E[(x-mean)³] = E[x³] - 3·mean·E[x²] + 2·mean³
        m3       = s3 / cnt - 3.0 * mean * (s2 / cnt) + 2.0 * mean ** 3
        skew     = np.where(
            enough & (variance > 1e-12),
            m3 / (variance ** 1.5),
            np.where(enough & (variance <= 1e-12), 0.0, np.nan),
        )
    del cnt, s1, s2, s3, mean, variance, m3, enough

    out[:] = skew.astype(np.float32)
    return out


def _rolling_mean_daily_vec(daily_vals: np.ndarray, window: int) -> np.ndarray:
    """向量化 rolling(window).mean()，O(N)，无 Python 循环。"""
    n   = len(daily_vals)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < window:
        return out

    nan_mask = np.isnan(daily_vals)
    filled   = np.where(nan_mask, 0.0, daily_vals.astype(np.float64))
    cs       = np.cumsum(filled)
    nan_cs   = np.cumsum(nan_mask)
    del filled, nan_mask

    idx      = np.arange(window - 1, n)
    start    = idx - window + 1
    prev_cs  = np.where(start > 0, cs[start - 1],    0.0)
    prev_nan = np.where(start > 0, nan_cs[start - 1], 0)
    sum_vals   = cs[idx]    - prev_cs
    nan_in_win = nan_cs[idx] - prev_nan
    del cs, nan_cs, prev_cs, prev_nan

    out[window - 1:] = np.where(
        nan_in_win == 0, sum_vals / window, np.nan
    ).astype(np.float32)
    return out


def _calc_column(
    high_arr:   np.ndarray,    # float32 (N,)，view 不拷贝
    low_arr:    np.ndarray,
    close_arr:  np.ndarray,
    codes:      np.ndarray,    # int (N,)，全列共享
    n_days:     int,
    orig_index: pd.Index,
) -> pd.Series:

    # ── valid ohlc ───────────────────────────────────────────────
    valid = (
        np.isfinite(high_arr) & np.isfinite(low_arr) & np.isfinite(close_arr)
        & (high_arr > 0) & (low_arr > 0) & (close_arr > 0)
        & (high_arr >= low_arr)
    )

    # ── amplitude & jump ─────────────────────────────────────────
    with np.errstate(invalid="ignore", divide="ignore"):
        amplitude = np.where(
            valid, (high_arr - low_arr) / close_arr, np.nan
        ).astype(np.float32)

    amp_std = _day_std_vec(amplitude, codes, n_days)
    jump = np.where(
        np.isfinite(amplitude) & np.isfinite(amp_std),
        amplitude > amp_std * JUMP_STD_MULT,
        False,
    )
    del amplitude, amp_std

    # ── same-day boundary masks（纯 numpy）──────────────────────
    prev_same = np.empty(len(codes), dtype=bool)
    next_same = np.empty(len(codes), dtype=bool)
    prev_same[0]   = False;  next_same[-1]  = False
    prev_same[1:]  = codes[1:]  == codes[:-1]
    next_same[:-1] = codes[:-1] == codes[1:]

    # ── shifted jump / valid ─────────────────────────────────────
    prev_jump  = np.concatenate([[False], jump[:-1]]);  prev_jump[~prev_same]  = False
    next_jump  = np.concatenate([jump[1:],  [False]]); next_jump[~next_same]  = False
    prev_valid = np.concatenate([[False], valid[:-1]]); prev_valid[~prev_same] = False
    next_valid = np.concatenate([valid[1:],  [False]]); next_valid[~next_same] = False

    # ── shifted high / low ───────────────────────────────────────
    prev_high = np.concatenate([[np.nan], high_arr[:-1]]); prev_high[~prev_same] = np.nan
    next_high = np.concatenate([high_arr[1:], [np.nan]]);  next_high[~next_same] = np.nan
    prev_low  = np.concatenate([[np.nan], low_arr[:-1]]);  prev_low[~prev_same]  = np.nan
    next_low  = np.concatenate([low_arr[1:],  [np.nan]]);  next_low[~next_same]  = np.nan
    del high_arr, low_arr, close_arr

    # ── gap & price ridge ────────────────────────────────────────
    with np.errstate(invalid="ignore"):
        gap = (
            prev_valid & next_valid
            & ((prev_high < next_low) | (next_high < prev_low))
        )
    del prev_high, next_high, prev_low, next_low
    del prev_valid, next_valid, prev_same, next_same

    local_depression = ~prev_jump & ~next_jump
    price_ridge = jump & ~local_depression & gap
    del jump, local_depression, gap, prev_jump, next_jump, valid

    # ── ★ 向量化 daily interval skew ────────────────────────────
    daily_skew = _daily_interval_skew_vec(price_ridge, codes, n_days)
    del price_ridge

    # ── rolling mean + sign + shift(1) ──────────────────────────
    factor_daily = _rolling_mean_daily_vec(daily_skew, WINDOW_DAYS)
    del daily_skew

    # economic sign 取反，shift(1)
    factor_daily = -np.concatenate([[np.nan], factor_daily[:-1]])

    # ── reindex 回分钟频率 ───────────────────────────────────────
    factor_minute = factor_daily[codes].astype(np.float32)
    factor_minute[~np.isfinite(factor_minute)] = np.nan
    del factor_daily

    return pd.Series(factor_minute, index=orig_index, dtype=np.float32)


def _calc_column_safe(
    col:        str,
    high_f32:   pd.DataFrame,
    low_f32:    pd.DataFrame,
    close_f32:  pd.DataFrame,
    codes:      np.ndarray,
    n_days:     int,
    orig_index: pd.Index,
) -> tuple[str, pd.Series]:
    try:
        result = _calc_column(
            high_f32[col].values,
            low_f32[col].values,
            close_f32[col].values,
            codes, n_days, orig_index,
        )
    except Exception as e:  # noqa: BLE001
        result = pd.Series(np.nan, index=orig_index, dtype=np.float32)
        print(f"[WARN] col={col}: {e}")
    return col, result


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high  = data_ctx["high"]
    low   = data_ctx["low"]
    close = data_ctx["close"]

    orig_index = close.index

    # ★ 入口统一转 float32（copy=False：已是 float32 则零拷贝）
    high_f32  = high.astype(np.float32,  copy=False)
    low_f32   = low.astype(np.float32,   copy=False)
    close_f32 = close.astype(np.float32, copy=False)
    del high, low, close

    # ★ 时区转换只做一次，codes 全列共享
    tz_index = orig_index
    if not (TARGET_TZ.upper() == "UTC" and orig_index.tz is None):
        tz_index = (
            orig_index.tz_localize("UTC").tz_convert(TARGET_TZ)
            if orig_index.tz is None
            else orig_index.tz_convert(TARGET_TZ)
        )
    codes, n_days = _day_codes(tz_index)
    del tz_index

    factor = pd.DataFrame(
        np.full((len(orig_index), len(close_f32.columns)), np.nan, dtype=np.float32),
        index=orig_index,
        columns=close_f32.columns,
    )

    all_cols = list(close_f32.columns)

    # ★ ThreadPoolExecutor 控制并发数（内存受限时调小 MAX_WORKERS）
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                _calc_column_safe,
                col, high_f32, low_f32, close_f32,
                codes, n_days, orig_index,
            ): col
            for col in all_cols
        }
        completed = 0
        for future in as_completed(futures):
            col, result = future.result()
            factor[col] = result
            del result
            completed += 1
            if completed % CHUNK_SIZE == 0:
                gc.collect()

    del high_f32, low_f32, close_f32, codes
    gc.collect()
    return factor