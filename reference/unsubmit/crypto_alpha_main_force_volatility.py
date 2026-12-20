import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:30")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")
USE_ET_SESSION_ONLY = os.getenv("FACTOR_USE_ET_SESSION_ONLY", "1") == "1"

# raw：输出主力波动率原值，值越大代表主力行为带来的波动越强
# alpha：输出 -主力波动率，值越大代表主力波动率越低，更适合高值选多
OUTPUT_MODE = os.getenv("FACTOR_OUTPUT_MODE", "alpha").lower()

META = {
    "factor_name": "crypto_alpha_main_force_volatility_USA_session",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "main_force_volatility_USA_session",
    "category": "volatility",
}

SETTING = {
    "data_needed": ["close", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


STATE_M1_VOL_UP_UP = 0
STATE_M1_VOL_UP_DOWN = 1
STATE_M2_VOL_UP_CONT_UP = 2
STATE_M2_VOL_UP_CONT_DOWN = 3
N_STATES = 4


def _get_et_day_and_session_info(index: pd.Index):
    idx = pd.DatetimeIndex(index)

    if idx.tz is None:
        idx_et = idx.tz_localize("UTC").tz_convert(TARGET_TZ)
    else:
        idx_et = idx.tz_convert(TARGET_TZ)

    minute_days = idx_et.normalize()
    all_days = pd.DatetimeIndex(minute_days.unique()).sort_values()
    day_codes_all = all_days.get_indexer(minute_days).astype(np.int32)

    if USE_ET_SESSION_ONLY:
        session_pos = idx_et.indexer_between_time(
            SESSION_START,
            SESSION_END,
            include_start=True,
            include_end=False,
        )
        session_pos = np.asarray(session_pos, dtype=np.int64)
    else:
        session_pos = np.arange(len(idx_et), dtype=np.int64)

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
    # 研报算法：
    # 1. 日度状态收益率做截面标准化
    # 2. 取绝对值
    # 3. 再做截面标准化
    # 4. 计算过去 WINDOW_DAYS 日标准差
    # 5. shift(1)，避免使用当日信息
    z1 = _cs_zscore_np(state_return_daily)
    z2 = _cs_zscore_np(np.abs(z1))

    return _rolling_std_shifted_np(z2, WINDOW_DAYS)


def _safe_add_selected(ret: np.ndarray, mask: np.ndarray) -> float:
    selected = ret[mask & np.isfinite(ret)]
    if selected.size == 0:
        return 0.0
    return float(selected.sum())


def _calc_one_asset_state_returns_np(
    close_values: np.ndarray,
    volume_values: np.ndarray,
    n_days: int,
    starts: np.ndarray,
    ends: np.ndarray,
    slice_day_codes: np.ndarray,
) -> np.ndarray:
    out = np.full((n_days, N_STATES), np.nan, dtype=np.float32)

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

        m1_up = np.zeros(n, dtype=bool)
        m1_down = np.zeros(n, dtype=bool)
        m2_cont_up = np.zeros(n, dtype=bool)
        m2_cont_down = np.zeros(n, dtype=bool)

        # 方法一：单 K 线量价方向判断
        current_sign = 0.0
        current_seg_last_vol = np.nan
        prev_seg_last_vol = np.nan
        has_current_seg = False
        has_prev_seg = False

        # 方法二：连续 K 线量价方向判断
        m2_sign = 0.0
        m2_seg_min_vol = np.nan
        m2_seg_max_vol = np.nan
        m2_has_seg = False

        for i in range(n):
            if not valid[i]:
                continue

            sgn = sign[i]
            vol_i = v[i]

            # 方法一：
            # 当前分钟成交量与上一个趋势段最后一分钟成交量比较。
            # 若 vol_i > prev_seg_last_vol，则为放量。
            if (not has_current_seg) or (sgn != current_sign):
                if has_current_seg:
                    prev_seg_last_vol = current_seg_last_vol
                    has_prev_seg = True

                current_sign = sgn
                current_seg_last_vol = vol_i
                has_current_seg = True
            else:
                current_seg_last_vol = vol_i

            if has_prev_seg and np.isfinite(prev_seg_last_vol):
                if vol_i > prev_seg_last_vol:
                    if sgn > 0:
                        m1_up[i] = True
                    elif sgn < 0:
                        m1_down[i] = True

            # 方法二：
            # 当前分钟成交量与当前趋势段内此前分钟成交量最大值比较。
            # 若 vol_i > m2_seg_max_vol，则为放量持续上涨 / 下跌。
            if (not m2_has_seg) or (sgn != m2_sign):
                m2_sign = sgn
                m2_seg_min_vol = vol_i
                m2_seg_max_vol = vol_i
                m2_has_seg = True
            else:
                if np.isfinite(m2_seg_max_vol) and vol_i > m2_seg_max_vol:
                    if sgn > 0:
                        m2_cont_up[i] = True
                    elif sgn < 0:
                        m2_cont_down[i] = True

                if np.isfinite(m2_seg_min_vol):
                    m2_seg_min_vol = min(m2_seg_min_vol, vol_i)
                else:
                    m2_seg_min_vol = vol_i

                if np.isfinite(m2_seg_max_vol):
                    m2_seg_max_vol = max(m2_seg_max_vol, vol_i)
                else:
                    m2_seg_max_vol = vol_i

        if np.isnan(out[day_code, 0]):
            out[day_code, :] = 0.0

        out[day_code, STATE_M1_VOL_UP_UP] += np.float32(
            _safe_add_selected(ret, m1_up)
        )
        out[day_code, STATE_M1_VOL_UP_DOWN] += np.float32(
            _safe_add_selected(ret, m1_down)
        )
        out[day_code, STATE_M2_VOL_UP_CONT_UP] += np.float32(
            _safe_add_selected(ret, m2_cont_up)
        )
        out[day_code, STATE_M2_VOL_UP_CONT_DOWN] += np.float32(
            _safe_add_selected(ret, m2_cont_down)
        )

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
    ) = _get_et_day_and_session_info(close.index)

    n_days = len(all_days)

    volume_index_same = volume.index.equals(close.index)

    # 只保存日度状态收益率，避免保存分钟级中间结果。
    # 这里的日度状态收益率只使用美东 09:30-16:00 内的分钟数据计算。
    state_returns = np.full(
        (N_STATES, n_days, n_assets),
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

        one_asset_states = _calc_one_asset_state_returns_np(
            close_values=close_values,
            volume_values=volume_values,
            n_days=n_days,
            starts=starts,
            ends=ends,
            slice_day_codes=slice_day_codes,
        )

        state_returns[:, :, j] = one_asset_states.T

    # 四个状态分别计算修正波动率，然后等权合成。
    factor_sum = np.zeros((n_days, n_assets), dtype=np.float32)
    factor_count = np.zeros((n_days, n_assets), dtype=np.int8)

    for state_id in range(N_STATES):
        state_factor = _state_volatility_factor_np(state_returns[state_id])

        finite = np.isfinite(state_factor)
        factor_sum[finite] += state_factor[finite]
        factor_count[finite] += 1

    main_force_vol_daily = np.full((n_days, n_assets), np.nan, dtype=np.float32)

    valid_count = factor_count > 0
    main_force_vol_daily[valid_count] = (
        factor_sum[valid_count] / factor_count[valid_count].astype(np.float32)
    )

    if OUTPUT_MODE == "alpha":
        factor_daily = -main_force_vol_daily
    else:
        factor_daily = main_force_vol_daily

    # 将日度因子映射回分钟级。
    # 计算只使用美东 09:30-16:00，但输出覆盖该美东自然日所有分钟。
    factor_values = np.empty((n_minutes, n_assets), dtype=np.float32)
    factor_values[:, :] = factor_daily[day_codes_all, :]

    factor = pd.DataFrame(
        factor_values,
        index=close.index,
        columns=columns,
        copy=False,
    )

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32, copy=False)