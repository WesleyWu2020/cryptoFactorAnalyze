import gc
import os
from typing import Optional, Union

import numpy as np
import pandas as pd

TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
JUMP_STD_MULT = float(os.getenv("FACTOR_JUMP_STD_MULT", "1.0"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
WARMUP_BARS = (WINDOW_DAYS + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_jump_amount_corr",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_jump_amount_corr",
    "category": "price_volume_structure",
}

SETTING = {
    "data_needed": ["high", "low", "close", "dollar_volume", "turnover", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}

Pandas1DOr2D = Union[pd.Series, pd.DataFrame]

# ── 需要处理的输入字段 ────────────────────────────────────────────
_DATA_KEYS = ["high", "low", "close", "dollar_volume", "turnover", "volume"]


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i : i + chunk_size]


def _tz_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if TARGET_TZ.upper() == "UTC" and index.tz is None:
        return index
    if index.tz is None:
        return index.tz_localize("UTC").tz_convert(TARGET_TZ)
    return index.tz_convert(TARGET_TZ)


def _day_codes(index: pd.DatetimeIndex) -> tuple[np.ndarray, int]:
    codes, _ = index.normalize().factorize()
    return codes, int(codes.max()) + 1


def _downcast_inplace(data_ctx: dict) -> None:
    """
    ★ 就地把 data_ctx 中所有 float64 DataFrame 替换为 float32。
    每个 key 转换后立即 gc，峰值内存只增加"一个 DataFrame"的量。
    这是解决内存爆炸的最关键步骤。
    """
    for key in _DATA_KEYS:
        df = data_ctx.get(key)
        if df is None:
            continue
        if df.values.dtype == np.float32:
            continue
        # 转换 → 替换引用 → 释放旧对象
        data_ctx[key] = df.astype(np.float32)
        del df
        gc.collect()


def _day_std_vec(arr: np.ndarray, codes: np.ndarray, n_days: int) -> np.ndarray:
    """向量化 groupby(day).transform('std')，O(N)。"""
    nan_mask   = np.isnan(arr)
    valid_flag = (~nan_mask).astype(np.float64)
    # ★ 先把 float32 升为 float64 做精度计算，但只保留一份
    arr_f64 = np.where(nan_mask, 0.0, arr.astype(np.float64))
    del nan_mask

    cnt = np.bincount(codes, weights=valid_flag,        minlength=n_days)
    s1  = np.bincount(codes, weights=arr_f64,           minlength=n_days)
    # ★ arr_f64 * arr_f64 是临时量，bincount 完立即消失
    s2  = np.bincount(codes, weights=arr_f64 * arr_f64, minlength=n_days)
    del arr_f64, valid_flag

    with np.errstate(invalid="ignore", divide="ignore"):
        mean  = s1 / cnt
        var   = np.maximum((s2 - cnt * mean * mean) / (cnt - 1.0), 0.0)
        std_d = np.where(cnt > 1, np.sqrt(var), np.nan)
    del cnt, s1, s2, mean, var

    return std_d[codes].astype(np.float32)


def _daily_jump_amount_corr_vec(
    amount: np.ndarray,   # float32 (N,)
    jump:   np.ndarray,   # bool    (N,)
    codes:  np.ndarray,   # int     (N,)
    n_days: int,
) -> np.ndarray:
    """向量化逐日 corr(amount[t], amount[t+1] | jump[t])，O(R)。"""
    out = np.full(n_days, np.nan, dtype=np.float32)

    # next_amount，跨天置 NaN
    next_amount = np.empty_like(amount)
    next_amount[-1] = np.nan
    next_amount[:-1] = amount[1:]
    next_amount[:-1] = np.where(codes[:-1] == codes[1:], next_amount[:-1], np.nan)

    sample = jump & np.isfinite(amount) & np.isfinite(next_amount)
    if not sample.any():
        del next_amount, sample
        return out

    # ★ 只对 sample 行提取，大幅缩小后续 float64 数组体积
    s_codes = codes[sample].astype(np.int64)
    x = amount[sample].astype(np.float64)        # 仅 ridge 行，远小于 N
    y = next_amount[sample].astype(np.float64)
    del next_amount, sample

    cnt = np.bincount(s_codes, minlength=n_days).astype(np.float64)
    sx  = np.bincount(s_codes, weights=x,     minlength=n_days)
    sy  = np.bincount(s_codes, weights=y,     minlength=n_days)
    sxx = np.bincount(s_codes, weights=x * x, minlength=n_days)
    syy = np.bincount(s_codes, weights=y * y, minlength=n_days)
    sxy = np.bincount(s_codes, weights=x * y, minlength=n_days)
    del s_codes, x, y

    enough = cnt >= 3
    with np.errstate(invalid="ignore", divide="ignore"):
        mx    = sx  / cnt
        my    = sy  / cnt
        var_x = sxx / cnt - mx * mx
        var_y = syy / cnt - my * my
        cov   = sxy / cnt - mx * my
        corr  = np.where(
            enough & (var_x > 1e-12) & (var_y > 1e-12),
            cov / np.sqrt(var_x * var_y),
            np.nan,
        )
    del cnt, sx, sy, sxx, syy, sxy, mx, my, var_x, var_y, cov, enough

    out[:] = np.clip(corr, -1.0, 1.0).astype(np.float32)
    return out


def _rolling_mean_daily_vec(daily_vals: np.ndarray, window: int) -> np.ndarray:
    """向量化 rolling(window).mean()，O(N)。"""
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
    sum_vals   = cs[idx]    - np.where(start > 0, cs[start - 1],    0.0)
    nan_in_win = nan_cs[idx] - np.where(start > 0, nan_cs[start - 1], 0)
    del cs, nan_cs

    out[window - 1:] = np.where(
        nan_in_win == 0, sum_vals / window, np.nan
    ).astype(np.float32)
    return out


def _resolve_amount(
    close_arr: np.ndarray,
    dv_arr:    Optional[np.ndarray],
    to_arr:    Optional[np.ndarray],
    vol_arr:   Optional[np.ndarray],
) -> np.ndarray:
    if dv_arr is not None:
        raw = dv_arr
    elif to_arr is not None:
        raw = to_arr
    elif vol_arr is not None:
        with np.errstate(invalid="ignore", over="ignore"):
            raw = (close_arr * vol_arr).astype(np.float32)
    else:
        return np.full(len(close_arr), np.nan, dtype=np.float32)
    return np.where(np.isfinite(raw) & (raw > 0), raw, np.nan).astype(np.float32)


def _calc_column(
    high_arr:   np.ndarray,
    low_arr:    np.ndarray,
    close_arr:  np.ndarray,
    dv_arr:     Optional[np.ndarray],
    to_arr:     Optional[np.ndarray],
    vol_arr:    Optional[np.ndarray],
    codes:      np.ndarray,
    n_days:     int,
    orig_index: pd.Index,
) -> np.ndarray:                        # ★ 返回裸 ndarray，不持有 index
    # ── valid & amplitude ────────────────────────────────────────
    valid = (
        np.isfinite(high_arr) & np.isfinite(low_arr) & np.isfinite(close_arr)
        & (high_arr > 0) & (low_arr > 0) & (close_arr > 0)
        & (high_arr >= low_arr)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        amplitude = np.where(
            valid, (high_arr - low_arr) / close_arr, np.nan
        ).astype(np.float32)
    del valid, high_arr, low_arr

    # ── jump ─────────────────────────────────────────────────────
    amp_std = _day_std_vec(amplitude, codes, n_days)
    jump = np.where(
        np.isfinite(amplitude) & np.isfinite(amp_std),
        amplitude > amp_std * JUMP_STD_MULT,
        False,
    )
    del amplitude, amp_std

    # ── amount ───────────────────────────────────────────────────
    amount = _resolve_amount(close_arr, dv_arr, to_arr, vol_arr)
    del close_arr, dv_arr, to_arr, vol_arr

    # ── daily corr → rolling mean → reindex ──────────────────────
    daily_corr   = _daily_jump_amount_corr_vec(amount, jump, codes, n_days)
    del amount, jump

    factor_daily = _rolling_mean_daily_vec(daily_corr, WINDOW_DAYS)
    del daily_corr

    factor_daily  = -np.concatenate([[np.nan], factor_daily[:-1]])
    factor_minute = factor_daily[codes].astype(np.float32)
    factor_minute[~np.isfinite(factor_minute)] = np.nan
    del factor_daily

    return factor_minute   # ndarray，不含 index


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    # ★★★ 最关键一步：就地把所有输入降精度到 float32
    #     每次只有"旧版+新版"一个 DataFrame 同时存在，完成后旧版释放
    _downcast_inplace(data_ctx)

    orig_index = data_ctx["close"].index
    all_cols   = list(data_ctx["close"].columns)
    codes, n_days = _day_codes(_tz_index(orig_index))

    # ★ 用 dict 收集裸 ndarray，最后一次性 column_stack
    #   避免逐列赋值触发 pandas 内部拷贝
    result_arrays: dict[str, np.ndarray] = {}

    for i, col in enumerate(all_cols):
        # ★ 直接取 .values（已是 float32，返回 view，零拷贝）
        high_arr  = data_ctx["high"][col].values
        low_arr   = data_ctx["low"][col].values
        close_arr = data_ctx["close"][col].values

        dv  = data_ctx.get("dollar_volume")
        to  = data_ctx.get("turnover")
        vol = data_ctx.get("volume")

        dv_arr  = dv[col].values  if dv  is not None else None
        to_arr  = to[col].values  if to  is not None else None
        vol_arr = vol[col].values if vol is not None else None

        result_arrays[col] = _calc_column(
            high_arr, low_arr, close_arr,
            dv_arr, to_arr, vol_arr,
            codes, n_days, orig_index,
        )
        del high_arr, low_arr, close_arr, dv_arr, to_arr, vol_arr

        if (i + 1) % CHUNK_SIZE == 0:
            gc.collect()

    # ★ 一次性拼装，np.column_stack 只做一次内存分配
    factor = pd.DataFrame(
        np.column_stack(list(result_arrays.values())).astype(np.float32),
        index=orig_index,
        columns=all_cols,
    )
    del result_arrays, codes
    gc.collect()
    return factor