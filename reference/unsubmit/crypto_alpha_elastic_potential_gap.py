import os

import numpy as np
import pandas as pd
from numba import njit


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = os.getenv("FACTOR_SIGNAL_FREQ", "3min")
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
USE_SESSION_ONLY = os.getenv("FACTOR_USE_SESSION_ONLY", "0") == "1"
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")
TREND_RADIUS = int(os.getenv("FACTOR_TREND_RADIUS", "13"))
MIN_TREND_BARS = int(os.getenv("FACTOR_MIN_TREND_BARS", "2"))
MIN_CS_ASSETS = int(os.getenv("FACTOR_MIN_CS_ASSETS", "5"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
# The raw expected-return gap uses a 20-day smoothed elasticity coefficient, then
# the final low-frequency factor uses a 20-day rolling std. Keep two windows of warmup.
WARMUP_BARS = (2 * WINDOW_DAYS + 3) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_elastic_potential_gap",
    "author": "chatgpt",
    "level": "minutes",
    "tag": "elastic_potential_gap",
    "category": "price_volume_tension",
}

SETTING = {
    "data_needed": ["close", "high", "low", "dollar_volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _get_frame(data_ctx: dict[str, pd.DataFrame], *names: str) -> pd.DataFrame:
    for name in names:
        frame = data_ctx.get(name)
        if frame is not None:
            return frame
    raise KeyError(f"None of these fields are available in data_ctx: {names}")


def _to_target_tz(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert index to TARGET_TZ; naive timestamps are treated as UTC."""
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _resample_last(frame_et: pd.DataFrame) -> pd.DataFrame:
    return frame_et.resample(SIGNAL_FREQ, origin="epoch", label="left", closed="left").last()


def _signal_index(frame_et: pd.DataFrame) -> pd.DatetimeIndex:
    if frame_et.shape[1] == 0:
        return pd.DatetimeIndex([], tz=frame_et.index.tz)
    return _resample_last(frame_et.iloc[:, :1]).index


def _resample_max(frame_et: pd.DataFrame) -> pd.DataFrame:
    return frame_et.resample(SIGNAL_FREQ, origin="epoch", label="left", closed="left").max()


def _resample_min(frame_et: pd.DataFrame) -> pd.DataFrame:
    return frame_et.resample(SIGNAL_FREQ, origin="epoch", label="left", closed="left").min()


def _resample_sum(frame_et: pd.DataFrame) -> pd.DataFrame:
    return frame_et.clip(lower=0).resample(
        SIGNAL_FREQ, origin="epoch", label="left", closed="left"
    ).sum(min_count=1)


def _resample_mask(mask_et: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    mask = mask_et.reindex(columns=columns).resample(
        SIGNAL_FREQ, origin="epoch", label="left", closed="left"
    ).last()
    return mask.reindex(index=index, columns=columns).fillna(False).astype(bool)


def _maybe_session_only(frame: pd.DataFrame) -> pd.DataFrame:
    # Crypto is 24/7 by default. Turn on this switch only if you deliberately want
    # to test a fixed timezone session such as the U.S. cash-equity session.
    if not USE_SESSION_ONLY:
        return frame
    return frame.between_time(SESSION_START, SESSION_END, inclusive="left")


def _cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    count = frame.count(axis=1)
    mean = frame.mean(axis=1, skipna=True)
    std = frame.std(axis=1, skipna=True, ddof=0).replace(0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    return z.where(count >= MIN_CS_ASSETS)


def _align_daily_to_original_index(factor_daily: pd.DataFrame, original_index: pd.Index) -> pd.DataFrame:
    if original_index.tz is None:
        tz_index = original_index.tz_localize("UTC").tz_convert(TARGET_TZ)
    else:
        tz_index = original_index.tz_convert(TARGET_TZ)

    daily = factor_daily.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    day_pos = daily.index.get_indexer(tz_index.normalize())
    out_values = np.full((len(original_index), len(daily.columns)), np.nan, dtype=np.float32)
    valid = day_pos >= 0
    if valid.any():
        daily_values = daily.to_numpy(dtype=np.float32, copy=False)
        out_values[valid] = daily_values[day_pos[valid]]
    return pd.DataFrame(out_values, index=original_index, columns=daily.columns)


def _local_extreme_flags(arr: np.ndarray, radius: int, mode: str) -> np.ndarray:
    """Return local min/max flags using a centered +/- radius window.

    The report uses 13 bars before and after the current 3-minute bar. At day edges,
    it uses available bars only. This function mirrors that behavior.
    """
    n = len(arr)
    flags = np.zeros(n, dtype=bool)
    radius = max(int(radius), 0)
    for i in range(n):
        x = arr[i]
        if not np.isfinite(x):
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        window = arr[lo:hi]
        if window.size == 0 or np.all(~np.isfinite(window)):
            continue
        extreme = np.nanmin(window) if mode == "min" else np.nanmax(window)
        flags[i] = x == extreme
    return flags


def _uptrend_totals_one_day(
    high_day: np.ndarray,
    low_day: np.ndarray,
    close_day: np.ndarray,
    force_day: np.ndarray,
) -> tuple[float, float]:
    """Calculate total up-trend return and total force for one asset-day.

    A 股研报中的趋势划分是逐 K 线遍历：上涨趋势起点为局部低点，终点为其后
    的局部高点。这里用 3-minute bars、+/-13 bar local extrema and a left-to-right
    pairing rule to create an implementable crypto version.
    """
    n = len(close_day)
    if n < max(MIN_TREND_BARS, 2):
        return np.nan, np.nan

    high = high_day.astype(float, copy=False)
    low = low_day.astype(float, copy=False)
    close = close_day.astype(float, copy=False)
    force = force_day.astype(float, copy=False)

    valid_price = np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (close > 0)
    valid_force = np.isfinite(force) & (force > 0)
    if valid_price.sum() < max(MIN_TREND_BARS, 2) or valid_force.sum() < 1:
        return np.nan, np.nan

    local_low = _local_extreme_flags(low, TREND_RADIUS, "min") & valid_price
    local_high = _local_extreme_flags(high, TREND_RADIUS, "max") & valid_price
    log_close = np.log(np.where(close > 0, close, np.nan))
    bar_ret = np.diff(log_close, prepend=np.nan)

    total_ret = 0.0
    total_force = 0.0
    start = None

    for i in range(n):
        if start is None:
            if local_low[i]:
                start = i
            continue

        # If a lower local low appears before the high, reset the up-trend start.
        if local_low[i] and np.isfinite(low[i]) and np.isfinite(low[start]) and low[i] <= low[start]:
            start = i
            continue

        if local_high[i] and i > start:
            if high[i] > low[start] and close[i] > close[start]:
                seg_ret = bar_ret[start + 1:i + 1]
                seg_force = force[start + 1:i + 1]
                ret_sum = float(np.nansum(seg_ret))
                force_sum = float(np.nansum(seg_force[valid_force[start + 1:i + 1]]))
                if np.isfinite(ret_sum) and ret_sum > 0 and np.isfinite(force_sum) and force_sum > 0:
                    total_ret += ret_sum
                    total_force += force_sum
            start = None

    if total_force <= 0:
        return np.nan, np.nan
    return total_ret, total_force


def _calc_daily_uptrend_totals_chunk(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    force: pd.DataFrame,
    valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    high = _maybe_session_only(high.where(valid))
    low = _maybe_session_only(low.where(valid))
    close = _maybe_session_only(close.where(valid))
    force = _maybe_session_only(force.where(valid))

    days = close.index.normalize().unique()
    up_ret = pd.DataFrame(index=days, columns=close.columns, dtype=float)
    up_force = pd.DataFrame(index=days, columns=close.columns, dtype=float)

    for day, close_day in close.groupby(close.index.normalize(), sort=False):
        idx = close_day.index
        high_day = high.loc[idx]
        low_day = low.loc[idx]
        force_day = force.loc[idx]
        for col in close.columns:
            ret_sum, force_sum = _uptrend_totals_one_day(
                high_day[col].to_numpy(dtype=float),
                low_day[col].to_numpy(dtype=float),
                close_day[col].to_numpy(dtype=float),
                force_day[col].to_numpy(dtype=float),
            )
            up_ret.at[day, col] = ret_sum
            up_force.at[day, col] = force_sum

    return up_ret, up_force




@njit(cache=False)
def _is_local_extreme_nb(
    values: np.ndarray,
    valid: np.ndarray,
    active_pos: np.ndarray,
    block_start: int,
    block_end: int,
    rel_i: int,
    col_idx: int,
    radius: int,
    want_min: bool,
) -> bool:
    row_i = active_pos[block_start + rel_i]
    x = values[row_i, col_idx]
    if (not valid[row_i, col_idx]) or (not np.isfinite(x)):
        return False

    lo = rel_i - radius
    if lo < 0:
        lo = 0
    hi = rel_i + radius + 1
    block_len = block_end - block_start
    if hi > block_len:
        hi = block_len

    found = False
    extreme = 0.0
    for rel_j in range(lo, hi):
        row_j = active_pos[block_start + rel_j]
        y = values[row_j, col_idx]
        if (not valid[row_j, col_idx]) or (not np.isfinite(y)):
            continue
        if not found:
            extreme = y
            found = True
        elif want_min:
            if y < extreme:
                extreme = y
        else:
            if y > extreme:
                extreme = y

    return found and x == extreme


@njit(cache=False)
def _uptrend_totals_one_day_nb(
    high_values: np.ndarray,
    low_values: np.ndarray,
    close_values: np.ndarray,
    force_values: np.ndarray,
    valid_values: np.ndarray,
    active_pos: np.ndarray,
    block_start: int,
    block_end: int,
    col_idx: int,
    trend_radius: int,
    min_trend_bars: int,
) -> tuple[float, float]:
    n = block_end - block_start
    if n < max(min_trend_bars, 2):
        return np.nan, np.nan

    valid_price_count = 0
    valid_force_count = 0
    for rel_i in range(n):
        row = active_pos[block_start + rel_i]
        if not valid_values[row, col_idx]:
            continue
        high = high_values[row, col_idx]
        low = low_values[row, col_idx]
        close = close_values[row, col_idx]
        force = force_values[row, col_idx]
        if np.isfinite(high) and np.isfinite(low) and np.isfinite(close) and close > 0.0:
            valid_price_count += 1
        if np.isfinite(force) and force > 0.0:
            valid_force_count += 1

    if valid_price_count < max(min_trend_bars, 2) or valid_force_count < 1:
        return np.nan, np.nan

    total_ret = 0.0
    total_force = 0.0
    start_rel = -1

    for rel_i in range(n):
        row_i = active_pos[block_start + rel_i]
        local_low = _is_local_extreme_nb(
            low_values,
            valid_values,
            active_pos,
            block_start,
            block_end,
            rel_i,
            col_idx,
            trend_radius,
            True,
        )
        local_high = _is_local_extreme_nb(
            high_values,
            valid_values,
            active_pos,
            block_start,
            block_end,
            rel_i,
            col_idx,
            trend_radius,
            False,
        )

        if start_rel < 0:
            if local_low:
                start_rel = rel_i
            continue

        row_start = active_pos[block_start + start_rel]
        low_i = low_values[row_i, col_idx]
        low_start = low_values[row_start, col_idx]
        if local_low and np.isfinite(low_i) and np.isfinite(low_start) and low_i <= low_start:
            start_rel = rel_i
            continue

        if local_high and rel_i > start_rel:
            high_i = high_values[row_i, col_idx]
            close_i = close_values[row_i, col_idx]
            close_start = close_values[row_start, col_idx]
            if high_i > low_start and close_i > close_start:
                ret_sum = 0.0
                force_sum = 0.0
                for rel_j in range(start_rel + 1, rel_i + 1):
                    row_j = active_pos[block_start + rel_j]
                    row_prev = active_pos[block_start + rel_j - 1]
                    close_j = close_values[row_j, col_idx]
                    close_prev = close_values[row_prev, col_idx]
                    if (
                        valid_values[row_j, col_idx]
                        and valid_values[row_prev, col_idx]
                        and np.isfinite(close_j)
                        and close_j > 0.0
                        and np.isfinite(close_prev)
                        and close_prev > 0.0
                    ):
                        ret_sum += np.log(close_j) - np.log(close_prev)

                    force_j = force_values[row_j, col_idx]
                    if valid_values[row_j, col_idx] and np.isfinite(force_j) and force_j > 0.0:
                        force_sum += force_j

                if np.isfinite(ret_sum) and ret_sum > 0.0 and np.isfinite(force_sum) and force_sum > 0.0:
                    total_ret += ret_sum
                    total_force += force_sum
            start_rel = -1

    if total_force <= 0.0:
        return np.nan, np.nan
    return total_ret, total_force


@njit(cache=False)
def _calc_daily_uptrend_totals_chunk_nb(
    high_values: np.ndarray,
    low_values: np.ndarray,
    close_values: np.ndarray,
    force_values: np.ndarray,
    valid_values: np.ndarray,
    active_pos: np.ndarray,
    day_codes: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    n_days: int,
    trend_radius: int,
    min_trend_bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_cols = close_values.shape[1]
    up_ret_values = np.empty((n_days, n_cols), dtype=np.float64)
    up_force_values = np.empty((n_days, n_cols), dtype=np.float64)
    up_ret_values[:, :] = np.nan
    up_force_values[:, :] = np.nan

    for col_idx in range(n_cols):
        for block_idx in range(starts.shape[0]):
            block_start = starts[block_idx]
            block_end = ends[block_idx]
            day_code = day_codes[block_start]
            ret_sum, force_sum = _uptrend_totals_one_day_nb(
                high_values,
                low_values,
                close_values,
                force_values,
                valid_values,
                active_pos,
                block_start,
                block_end,
                col_idx,
                trend_radius,
                min_trend_bars,
            )
            up_ret_values[day_code, col_idx] = ret_sum
            up_force_values[day_code, col_idx] = force_sum

    return up_ret_values, up_force_values

def _calc_daily_uptrend_totals_chunk_np(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    force: pd.DataFrame,
    valid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if USE_SESSION_ONLY:
        active_pos = close.index.indexer_between_time(
            SESSION_START,
            SESSION_END,
            include_start=True,
            include_end=False,
        )
        active_pos = np.asarray(active_pos, dtype=np.int64)
    else:
        active_pos = np.arange(len(close.index), dtype=np.int64)

    if active_pos.size == 0:
        empty = pd.DataFrame(
            index=pd.Index([], dtype=close.index.dtype),
            columns=close.columns,
            dtype=float,
        )
        return empty.copy(), empty.copy()

    active_days = close.index[active_pos].normalize()
    days = pd.DatetimeIndex(active_days.unique())
    day_codes = days.get_indexer(active_days).astype(np.int32)

    breaks = np.flatnonzero(day_codes[1:] != day_codes[:-1]) + 1
    starts = np.r_[0, breaks].astype(np.int64)
    ends = np.r_[breaks, active_pos.size].astype(np.int64)

    up_ret_values, up_force_values = _calc_daily_uptrend_totals_chunk_nb(
        high.to_numpy(dtype=np.float64, copy=False),
        low.to_numpy(dtype=np.float64, copy=False),
        close.to_numpy(dtype=np.float64, copy=False),
        force.to_numpy(dtype=np.float64, copy=False),
        valid.to_numpy(dtype=np.bool_, copy=False),
        active_pos.astype(np.int64, copy=False),
        day_codes,
        starts,
        ends,
        len(days),
        TREND_RADIUS,
        MIN_TREND_BARS,
    )

    return (
        pd.DataFrame(up_ret_values, index=days, columns=close.columns),
        pd.DataFrame(up_force_values, index=days, columns=close.columns),
    )


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    弹力势差，适配加密货币分钟数据，单文件版。

    研报逻辑：用 3 分钟 K 线划分上涨趋势，计算“上涨趋势总收益 / 上涨趋势总成交量”
    作为弹性系数；用过去 WINDOW_DAYS 天的平滑弹性系数乘以当日上涨趋势成交量，
    得到预期收益；实际上涨趋势收益减去预期收益得到收益预期差；最后对收益预期差
    做横截面标准化并计算过去 WINDOW_DAYS 天波动率。

    加密货币适配：不同币种的 base volume 单位不可比，默认用 dollar_volume 作为资金
    推动力；没有 dollar_volume 时才退化为 turnover/volume。

    方向：研报中该因子为反向因子；这里输出已取负，数值越大越偏多。
    """
    close = _get_frame(data_ctx, "close", "closes", "mark_close", "index_close")
    high = data_ctx.get("high", data_ctx.get("highs", close))
    low = data_ctx.get("low", data_ctx.get("lows", close))
    force = _get_frame(data_ctx, "dollar_volume", "turnover", "turnovers", "volume", "volumes")

    close_et = _to_target_tz(close)
    high_et = _to_target_tz(high)
    low_et = _to_target_tz(low)
    force_et = _to_target_tz(force)

    signal_index = _signal_index(close_et)
    all_columns = close.columns
    mask_frames = [
        _to_target_tz(data_ctx[name])
        for name in ("tradable_mask", "tradables", "listed_mask")
        if data_ctx.get(name) is not None
    ]

    ret_parts = []
    force_parts = []
    for cols in _chunk_columns(list(all_columns), CHUNK_SIZE):
        col_index = pd.Index(cols)
        close_chunk = _resample_last(close_et.reindex(columns=cols)).reindex(
            index=signal_index,
            columns=col_index,
        )
        high_chunk = _resample_max(high_et.reindex(columns=cols)).reindex(
            index=signal_index,
            columns=col_index,
        )
        low_chunk = _resample_min(low_et.reindex(columns=cols)).reindex(
            index=signal_index,
            columns=col_index,
        )
        force_chunk = _resample_sum(force_et.reindex(columns=cols)).reindex(
            index=signal_index,
            columns=col_index,
        )

        valid_chunk = (
            close_chunk.notna()
            & high_chunk.notna()
            & low_chunk.notna()
            & (close_chunk > 0)
            & (force_chunk > 0)
        )
        for mask_et in mask_frames:
            valid_chunk &= _resample_mask(mask_et, signal_index, col_index)

        up_ret, up_force = _calc_daily_uptrend_totals_chunk_np(
            high_chunk,
            low_chunk,
            close_chunk,
            force_chunk,
            valid_chunk,
        )
        ret_parts.append(up_ret)
        force_parts.append(up_force)

    up_ret_daily = pd.concat(ret_parts, axis=1).reindex(columns=all_columns) if ret_parts else pd.DataFrame()
    up_force_daily = pd.concat(force_parts, axis=1).reindex(columns=all_columns) if force_parts else pd.DataFrame()

    elastic_coeff = up_ret_daily.div(up_force_daily.where(up_force_daily > 0))
    smooth_coeff = elastic_coeff.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).mean().shift(1)
    expected_ret = smooth_coeff * up_force_daily
    expected_gap = up_ret_daily - expected_ret

    daily_z = _cs_zscore(expected_gap)
    raw_factor_daily = daily_z.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).std()
    factor_daily = -raw_factor_daily.shift(1)
    return _align_daily_to_original_index(factor_daily, close.index)
