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
MAX_WORKERS = int(os.getenv("FACTOR_MAX_WORKERS", str(min(8, (os.cpu_count() or 4)))))
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_ridge_minute_return",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_ridge_minute_return",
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


def _to_target_tz(frame: Pandas1DOr2D) -> Pandas1DOr2D:
    if TARGET_TZ.upper() == "UTC" and frame.index.tz is None:
        return frame
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _day_codes(index: pd.DatetimeIndex) -> np.ndarray:
    """DatetimeIndex → 连续整数天编码，O(N)。"""
    codes, _ = index.normalize().factorize()
    return codes


def _day_std_by_code_vec(arr: np.ndarray, codes: np.ndarray, n_days: int) -> np.ndarray:
    """
    完全向量化的 groupby(day).transform('std')。
    用 bincount 一次性计算每天的 count / sum / sum_sq，避免 Python 循环。
    """
    nan_mask = np.isnan(arr)
    valid_flag = (~nan_mask).astype(np.float64)
    arr_f64 = np.where(nan_mask, 0.0, arr.astype(np.float64))

    cnt    = np.bincount(codes, weights=valid_flag,      minlength=n_days)  # (n_days,)
    s1     = np.bincount(codes, weights=arr_f64,         minlength=n_days)
    s2     = np.bincount(codes, weights=arr_f64 * arr_f64, minlength=n_days)

    # var = (sum_sq - n*mean^2) / (n-1)，仅在 cnt>1 时有效
    with np.errstate(invalid="ignore", divide="ignore"):
        mean  = s1 / cnt
        var   = (s2 - cnt * mean * mean) / (cnt - 1.0)
        var   = np.maximum(var, 0.0)        # 浮点误差修正
        std_d = np.where(cnt > 1, np.sqrt(var), np.nan)  # (n_days,)

    # broadcast 回分钟频率
    return std_d[codes].astype(np.float32)


def _rolling_sum_daily_vec(daily_vals: np.ndarray, window: int) -> np.ndarray:
    """
    完全向量化的 rolling sum（含 NaN 则输出 NaN）。
    用两次 cumsum 替代 Python for 循环，O(N) 时间 O(1) 额外内存。
    """
    n = len(daily_vals)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < window:
        return out

    nan_mask  = np.isnan(daily_vals)
    filled    = np.where(nan_mask, 0.0, daily_vals.astype(np.float64))
    cs        = np.cumsum(filled)          # cumsum of values
    nan_cs    = np.cumsum(nan_mask)        # cumsum of nan flags

    # 向量化窗口计算
    idx   = np.arange(window - 1, n)       # 右端点索引
    start = idx - window + 1               # 左端点索引

    sum_vals     = cs[idx] - np.where(start > 0, cs[start - 1], 0.0)
    nan_in_win   = nan_cs[idx] - np.where(start > 0, nan_cs[start - 1], 0)

    out[window - 1:] = np.where(nan_in_win == 0, sum_vals, np.nan).astype(np.float32)
    return out


def _calc_column(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    orig_index = close.index

    # ── 时区转换 → 立即转 numpy ─────────────────────────────────
    tz_close  = _to_target_tz(close)
    tz_index  = tz_close.index
    high_tz   = _to_target_tz(high).values.astype(np.float32)
    low_tz    = _to_target_tz(low).values.astype(np.float32)
    close_tz  = tz_close.values.astype(np.float32)
    del tz_close

    # ── minute return ────────────────────────────────────────────
    safe_close = close_tz.copy()
    bad = ~(np.isfinite(close_tz) & (close_tz > 0))
    safe_close[bad] = np.nan
    returns = np.empty_like(safe_close)
    returns[0] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        returns[1:] = (safe_close[1:] - safe_close[:-1]) / safe_close[:-1]
    returns[~np.isfinite(returns)] = np.nan
    del safe_close, bad

    # ── valid mask ───────────────────────────────────────────────
    valid = (
        np.isfinite(high_tz) & np.isfinite(low_tz) & np.isfinite(close_tz)
        & (high_tz > 0) & (low_tz > 0) & (close_tz > 0)
        & (high_tz >= low_tz)
    )

    # ── amplitude & jump（向量化 std）────────────────────────────
    with np.errstate(invalid="ignore", divide="ignore"):
        amplitude = np.where(valid, (high_tz - low_tz) / close_tz, np.nan).astype(np.float32)

    codes  = _day_codes(tz_index)
    n_days = int(codes.max()) + 1
    del tz_index

    # ★ 向量化替代 Python for 循环
    amp_std = _day_std_by_code_vec(amplitude, codes, n_days)
    jump = np.where(
        np.isfinite(amplitude) & np.isfinite(amp_std),
        amplitude > amp_std * JUMP_STD_MULT,
        False,
    )
    del amplitude, amp_std

    # ── same-day boundary masks ──────────────────────────────────
    prev_same_day = np.empty(len(codes), dtype=bool)
    next_same_day = np.empty(len(codes), dtype=bool)
    prev_same_day[0]   = False
    next_same_day[-1]  = False
    prev_same_day[1:]  = codes[1:]  == codes[:-1]
    next_same_day[:-1] = codes[:-1] == codes[1:]

    # ── shifted boolean arrays ───────────────────────────────────
    prev_jump = np.concatenate([[False], jump[:-1]])
    next_jump = np.concatenate([jump[1:],  [False]])
    prev_jump[~prev_same_day] = False
    next_jump[~next_same_day] = False

    prev_valid = np.concatenate([[False], valid[:-1]])
    next_valid = np.concatenate([valid[1:],  [False]])
    prev_valid[~prev_same_day] = False
    next_valid[~next_same_day] = False

    # ── shifted OHLC ─────────────────────────────────────────────
    prev_high = np.concatenate([[np.nan], high_tz[:-1]])
    next_high = np.concatenate([high_tz[1:], [np.nan]])
    prev_low  = np.concatenate([[np.nan], low_tz[:-1]])
    next_low  = np.concatenate([low_tz[1:],  [np.nan]])
    prev_high[~prev_same_day] = np.nan
    next_high[~next_same_day] = np.nan
    prev_low[~prev_same_day]  = np.nan
    next_low[~next_same_day]  = np.nan
    del high_tz, low_tz, close_tz

    # ── price ridge logic ────────────────────────────────────────
    with np.errstate(invalid="ignore"):
        gap = (
            prev_valid & next_valid
            & ((prev_high < next_low) | (next_high < prev_low))
        )
    del prev_high, next_high, prev_low, next_low
    del prev_valid, next_valid

    local_depression = ~prev_jump & ~next_jump
    price_ridge = jump & ~local_depression & gap
    del jump, local_depression, gap, prev_jump, next_jump

    # ── daily aggregations（bincount 替代 np.add.at，快 ~10x）───
    ridge_return_vals = np.where(price_ridge, returns, 0.0)

    # ★ bincount 要求 weights 为 float64
    daily_ridge_return = np.bincount(
        codes, weights=ridge_return_vals.astype(np.float64), minlength=n_days
    )
    daily_ridge_count = np.bincount(
        codes, weights=price_ridge.astype(np.float64), minlength=n_days
    ).astype(np.int32)
    daily_valid_count = np.bincount(
        codes, weights=valid.astype(np.float64), minlength=n_days
    ).astype(np.int32)
    del ridge_return_vals, returns, price_ridge, valid

    daily_ridge_return = np.where(daily_ridge_count > 0, daily_ridge_return, 0.0)
    daily_ridge_return = np.where(daily_valid_count > 0, daily_ridge_return, np.nan)
    del daily_ridge_count, daily_valid_count

    # ── rolling sum（★ 向量化替代 Python for 循环）───────────────
    factor_daily = _rolling_sum_daily_vec(
        daily_ridge_return.astype(np.float32), WINDOW_DAYS
    )
    del daily_ridge_return

    # shift(1) + economic sign
    factor_daily = np.concatenate([[np.nan], factor_daily[:-1]])
    factor_daily = -factor_daily

    # ── reindex 回分钟频率 ───────────────────────────────────────
    factor_minute = factor_daily[codes].astype(np.float32)
    del factor_daily, codes

    factor_minute[~np.isfinite(factor_minute)] = np.nan
    return pd.Series(factor_minute, index=orig_index, dtype=np.float32)


def _calc_column_safe(
    col: str,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> tuple[str, pd.Series]:
    """线程池 worker，捕获异常防止单列失败拖垮全局。"""
    try:
        result = _calc_column(high[col], low[col], close[col])
    except Exception as e:  # noqa: BLE001
        result = pd.Series(np.nan, index=close.index, dtype=np.float32)
        print(f"[WARN] _calc_column failed for {col}: {e}")
    return col, result


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high  = data_ctx["high"]
    low   = data_ctx["low"]
    close = data_ctx["close"]

    factor = pd.DataFrame(
        np.full((len(close), len(close.columns)), np.nan, dtype=np.float32),
        index=close.index,
        columns=close.columns,
    )

    all_cols = list(close.columns)

    # ★ 多线程并行：numpy 计算时释放 GIL，ThreadPoolExecutor 可有效利用多核
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(_calc_column_safe, col, high, low, close): col
            for col in all_cols
        }
        completed = 0
        for future in as_completed(futures):
            col, result = future.result()
            factor[col] = result
            completed += 1
            # 每完成 CHUNK_SIZE 列回收一次
            if completed % CHUNK_SIZE == 0:
                gc.collect()

    gc.collect()
    return factor