import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "Asia/Shanghai")
SESSION_START = os.getenv("FACTOR_SESSION_START", "08:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")
USE_LOCAL_SESSION_ONLY = os.getenv("FACTOR_USE_LOCAL_SESSION_ONLY", "1") == "1"

# raw：输出“放量下跌波动率”原值，值越大代表放量下跌状态下的波动越强
# alpha：输出 -“放量下跌波动率”，值越大代表放量下跌波动率越低，更适合高值选多
OUTPUT_MODE = os.getenv("FACTOR_OUTPUT_MODE", "alpha").lower()

META = {
    "factor_name": "crypto_alpha_volume_down_fall_volatility_ASIA_session",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "volume_down_fall_volatility_ASIA_session",
    "category": "volatility",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _get_local_day_and_session_info(index: pd.Index):
    idx = pd.DatetimeIndex(index)

    if idx.tz is None:
        idx_local = idx.tz_localize("UTC").tz_convert(TARGET_TZ)
    else:
        idx_local = idx.tz_convert(TARGET_TZ)

    minute_days = idx_local.normalize()
    all_days = pd.DatetimeIndex(minute_days.unique()).sort_values()
    day_codes_all = all_days.get_indexer(minute_days).astype(np.int32)

    if USE_LOCAL_SESSION_ONLY:
        session_pos = idx_local.indexer_between_time(
            SESSION_START,
            SESSION_END,
            include_start=True,
            include_end=False,
        )
        session_pos = np.asarray(session_pos, dtype=np.int64)
    else:
        session_pos = np.arange(len(idx_local), dtype=np.int64)

    if session_pos.size == 0:
        starts = np.array([], dtype=np.int64)
        ends = np.array([], dtype=np.int64)
        slice_day_codes = np.array([], dtype=np.int32)
        return all_days, day_codes_all, starts, ends, slice_day_codes

    session_day_codes = day_codes_all[session_pos]

    block_breaks = np.flatnonzero(
        (session_pos[1:] != session_pos[:-1] + 1)
        | (session_day_codes[1:] != session_day_codes[:-1])
    ) + 1

    block_starts = np.r_[0, block_breaks]
    block_ends = np.r_[block_breaks, session_pos.size]

    starts = session_pos[block_starts].astype(np.int64)
    ends = (session_pos[block_ends - 1] + 1).astype(np.int64)
    slice_day_codes = session_day_codes[block_starts].astype(np.int32)

    return all_days, day_codes_all, starts, ends, slice_day_codes


def _cs_zscore_np(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    finite = np.isfinite(values)

    count = finite.sum(axis=1).astype(np.float32)
    x = np.where(finite, values, 0.0).astype(np.float32, copy=False)

    row_sum = x.sum(axis=1, dtype=np.float64)
    mean = np.full(values.shape[0], np.nan, dtype=np.float32)

    valid_count = count > 0
    mean[valid_count] = (row_sum[valid_count] / count[valid_count]).astype(np.float32)

    diff = np.where(finite, values - mean[:, None], 0.0).astype(np.float32, copy=False)
    row_ss = (diff * diff).sum(axis=1, dtype=np.float64)

    var = np.full(values.shape[0], np.nan, dtype=np.float32)
    var[valid_count] = (row_ss[valid_count] / count[valid_count]).astype(np.float32)

    std = np.sqrt(var).astype(np.float32)
    valid_std = np.isfinite(std) & (std > 0)

    out = np.full_like(values, np.nan, dtype=np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        out[valid_std, :] = (
            values[valid_std, :] - mean[valid_std, None]
        ) / std[valid_std, None]

    out[~finite] = np.nan
    return out.astype(np.float32, copy=False)


def _rolling_std_shifted_np(values: np.ndarray, window: int) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    n_days, n_assets = values.shape

    out = np.full((n_days, n_assets), np.nan, dtype=np.float32)

    if window <= 1 or n_days <= window:
        return out

    finite = np.isfinite(values)
    x = np.where(finite, values, 0.0).astype(np.float64, copy=False)

    csum = np.empty((n_days + 1, n_assets), dtype=np.float64)
    csum2 = np.empty((n_days + 1, n_assets), dtype=np.float64)
    ccnt = np.empty((n_days + 1, n_assets), dtype=np.int32)

    csum[0, :] = 0.0
    csum2[0, :] = 0.0
    ccnt[0, :] = 0

    np.cumsum(x, axis=0, out=csum[1:, :])
    np.cumsum(x * x, axis=0, out=csum2[1:, :])
    np.cumsum(finite.astype(np.int32), axis=0, out=ccnt[1:, :])

    # 等价于：
    # z2.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).std().shift(1)
    # out[i] 使用 [i - window, i) 这 window 天，不使用第 i 天自身信息
    for i in range(window, n_days):
        win_sum = csum[i, :] - csum[i - window, :]
        win_sum2 = csum2[i, :] - csum2[i - window, :]
        win_count = ccnt[i, :] - ccnt[i - window, :]

        ok = win_count == window
        if not ok.any():
            continue

        var = (win_sum2 - win_sum * win_sum / window) / (window - 1)
        var = np.maximum(var, 0.0)

        row = np.full(n_assets, np.nan, dtype=np.float32)
        row[ok] = np.sqrt(var[ok]).astype(np.float32)
        out[i, :] = row

    return out


def _state_volatility_factor_np(state_return_daily: np.ndarray) -> np.ndarray:
    # 研报修正波动率算法：
    # 1. 日度状态收益率做截面标准化
    # 2. 取绝对值
    # 3. 再做截面标准化
    # 4. 计算过去 WINDOW_DAYS 日标准差
    # 5. shift(1)，避免使用当日信息
    z1 = _cs_zscore_np(state_return_daily)
    z2 = _cs_zscore_np(np.abs(z1))

    return _rolling_std_shifted_np(z2, WINDOW_DAYS)


def _calc_one_asset_volume_down_fall_return_np(
    close_values: np.ndarray,
    volume_values: np.ndarray,
    n_days: int,
    starts: np.ndarray,
    ends: np.ndarray,
    slice_day_codes: np.ndarray,
) -> np.ndarray:
    out = np.full(n_days, np.nan, dtype=np.float32)

    close_values = close_values.astype(np.float64, copy=False)
    volume_values = volume_values.astype(np.float64, copy=False)

    for st, ed, day_code in zip(starts, ends, slice_day_codes):
        c = close_values[st:ed]
        v_raw = volume_values[st:ed]

        n = ed - st
        if n <= 1:
            continue

        v = np.where(np.isfinite(v_raw), np.maximum(v_raw, 0.0), np.nan)

        ret = np.full(n, np.nan, dtype=np.float64)
        prev = c[:-1]
        curr = c[1:]

        valid_ret = np.isfinite(prev) & np.isfinite(curr) & (prev != 0)
        ret[1:][valid_ret] = curr[valid_ret] / prev[valid_ret] - 1.0

        sign = np.sign(ret)
        finite_price_volume = np.isfinite(ret) & np.isfinite(v)

        if not finite_price_volume.any():
            continue

        valid = finite_price_volume & (sign != 0)

        volume_down_fall_sum = 0.0

        current_sign = 0.0
        current_seg_last_vol = np.nan
        prev_seg_last_vol = np.nan
        has_current_seg = False
        has_prev_seg = False

        for i in range(n):
            if not valid[i]:
                continue

            sgn = sign[i]
            vol_i = v[i]

            # 状态分类方法一：
            # 按分钟收益率符号划分上涨 / 下跌趋势段。
            # 当前分钟成交量与上一个趋势段最后一分钟成交量比较。
            # 若当前分钟下跌，且 vol_i > prev_seg_last_vol，则为“放量下跌”。
            if (not has_current_seg) or (sgn != current_sign):
                if has_current_seg:
                    prev_seg_last_vol = current_seg_last_vol
                    has_prev_seg = True

                current_sign = sgn
                current_seg_last_vol = vol_i
                has_current_seg = True
            else:
                current_seg_last_vol = vol_i

            if (
                has_prev_seg
                and np.isfinite(prev_seg_last_vol)
                and sgn < 0
                and vol_i > prev_seg_last_vol
            ):
                volume_down_fall_sum += ret[i]

        out[day_code] = np.float32(volume_down_fall_sum)

    return out


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    volume = data_ctx["volume"]

    columns = [col for col in close.columns if col in volume.columns]

    if len(columns) == 0:
        return pd.DataFrame(index=close.index, dtype=np.float32)

    n_minutes = len(close.index)
    n_assets = len(columns)

    (
        all_days,
        day_codes_all,
        starts,
        ends,
        slice_day_codes,
    ) = _get_local_day_and_session_info(close.index)

    n_days = len(all_days)

    volume_index_same = volume.index.equals(close.index)

    # 日度“放量下跌”状态收益率。
    # 这里只用本地 SESSION_START 到 SESSION_END 的分钟数据计算。
    volume_down_fall_daily = np.full(
        (n_days, n_assets),
        np.nan,
        dtype=np.float32,
    )

    for j, col in enumerate(columns):
        close_values = close[col].to_numpy(dtype=np.float64, copy=False)

        if volume_index_same:
            volume_values = volume[col].to_numpy(dtype=np.float64, copy=False)
        else:
            volume_values = volume[col].reindex(close.index).to_numpy(
                dtype=np.float64,
                copy=False,
            )

        volume_down_fall_daily[:, j] = _calc_one_asset_volume_down_fall_return_np(
            close_values=close_values,
            volume_values=volume_values,
            n_days=n_days,
            starts=starts,
            ends=ends,
            slice_day_codes=slice_day_codes,
        )

    volume_down_fall_vol_daily = _state_volatility_factor_np(volume_down_fall_daily)

    if OUTPUT_MODE == "alpha":
        factor_daily = -volume_down_fall_vol_daily
    else:
        factor_daily = volume_down_fall_vol_daily

    # 将日度因子映射回分钟级。
    # 注意：因子值由本地 SESSION_START 到 SESSION_END 数据计算，但输出会覆盖该本地自然日所有分钟。
    factor_values = np.empty((n_minutes, n_assets), dtype=np.float32)
    factor_values[:, :] = factor_daily[day_codes_all, :]

    factor = pd.DataFrame(
        factor_values,
        index=close.index,
        columns=columns,
        copy=False,
    )

    return -factor.replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)