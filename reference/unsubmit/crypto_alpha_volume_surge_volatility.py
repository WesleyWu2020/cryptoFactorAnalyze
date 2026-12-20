import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "30"))
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = os.getenv("FACTOR_SIGNAL_FREQ", "2min")
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
USE_SESSION_ONLY = os.getenv("FACTOR_USE_SESSION_ONLY", "0") == "1"
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "15:59")
# 研报为 A 股，剔除开盘 10 分钟。加密货币 24/7 没有自然开盘，默认不剔除；
# 如果需要模拟研报处理，可以设置 FACTOR_EXCLUDE_HEAD_MINUTES=10。
EXCLUDE_HEAD_MINUTES = int(os.getenv("FACTOR_EXCLUDE_HEAD_MINUTES", "0"))
VOLUME_SPLIT_ROUNDS = int(os.getenv("FACTOR_VOLUME_SPLIT_ROUNDS", "6"))
MIN_CS_ASSETS = int(os.getenv("FACTOR_MIN_CS_ASSETS", "5"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_volume_surge_volatility",
    "author": "chatgpt",
    "level": "minutes",
    "tag": "volume_surge_volatility",
    "category": "intraday_reversal",
}

SETTING = {
    "data_needed": ["close", "volume"],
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
    """Convert minute-bar index to TARGET_TZ; naive timestamps are treated as UTC."""
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _resample_close(close_et: pd.DataFrame) -> pd.DataFrame:
    """Use the last close in each signal bar; do not forward-fill missing bars."""
    return close_et.resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()


def _resample_sum(frame_et: pd.DataFrame) -> pd.DataFrame:
    """Sum non-negative flow-like data into signal bars."""
    return frame_et.clip(lower=0).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).sum(min_count=1)


def _resample_mask(
    mask_et: pd.DataFrame,
    index: pd.DatetimeIndex,
    columns: pd.Index,
) -> pd.DataFrame:
    """Align tradable/listed masks to signal bars. Missing mask means not tradable."""
    mask = mask_et.reindex(columns=columns).resample(
        SIGNAL_FREQ,
        origin="epoch",
        label="left",
        closed="left",
    ).last()
    return mask.reindex(index=index, columns=columns).fillna(False).astype(bool)


def _maybe_session_only(frame: pd.DataFrame) -> pd.DataFrame:
    """For 24/7 crypto keep the whole day by default; optional session filter is available."""
    if not USE_SESSION_ONLY:
        return frame
    return frame.between_time(SESSION_START, SESSION_END, inclusive="left")


def _align_daily_to_original_index(
    factor_daily: pd.DataFrame,
    original_index: pd.Index,
) -> pd.DataFrame:
    """Map daily factor values back to the original minute index."""
    if original_index.tz is None:
        et_index = original_index.tz_localize("UTC").tz_convert(TARGET_TZ)
    else:
        et_index = original_index.tz_convert(TARGET_TZ)

    out = factor_daily.reindex(et_index.normalize())
    out.index = original_index
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score by timestamp/date."""
    count = frame.count(axis=1)
    mean = frame.mean(axis=1, skipna=True)
    std = frame.std(axis=1, skipna=True, ddof=0).replace(0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    return z.where(count >= MIN_CS_ASSETS)


def _split_by_volume_peak(volume_arr: np.ndarray) -> list[tuple[int, int]]:
    """
    Recursively split a same-day volume sequence by volume peaks.

    The segment interval is half-open [start, end). For a segment with at least
    3 bars, the peak search excludes the first and last bar, and the peak bar
    belongs to the left segment, matching the report's description.
    """
    n = len(volume_arr)
    if n <= 0:
        return []

    segments: list[tuple[int, int]] = [(0, n)]
    for _ in range(max(int(VOLUME_SPLIT_ROUNDS), 0)):
        next_segments: list[tuple[int, int]] = []
        for start, end in segments:
            length = end - start
            if length >= 3:
                inner = volume_arr[start + 1:end - 1]
                if inner.size == 0 or np.all(~np.isfinite(inner)):
                    # If no valid volume exists, split near the middle to keep the procedure stable.
                    peak = start + length // 2 - 1
                else:
                    peak = start + 1 + int(np.nanargmax(inner))
                next_segments.append((start, peak + 1))
                next_segments.append((peak + 1, end))
            elif length == 2:
                next_segments.append((start, start + 1))
                next_segments.append((start + 1, end))
            elif length == 1:
                next_segments.append((start, end))
        segments = next_segments

    return segments


def _volume_surge_daily_one_asset(ret_day: np.ndarray, volume_day: np.ndarray) -> float:
    """
    Calculate one asset's one-day raw volume-surge volatility.

    1. Optionally drop the first EXCLUDE_HEAD_MINUTES bars of the day/session.
    2. Recursively split the remaining intraday timeline by volume peaks.
    3. Sum log returns inside each split segment.
    4. Return the standard deviation of those segment returns.
    """
    if ret_day.size == 0 or volume_day.size == 0:
        return np.nan

    start = min(max(int(EXCLUDE_HEAD_MINUTES), 0), ret_day.size)
    ret_arr = ret_day[start:]
    vol_arr = volume_day[start:]

    if ret_arr.size < 2 or vol_arr.size < 2:
        return np.nan

    ok = np.isfinite(ret_arr) & np.isfinite(vol_arr)
    if ok.sum() < 2:
        return np.nan

    segments = _split_by_volume_peak(vol_arr)
    segment_returns: list[float] = []

    for seg_start, seg_end in segments:
        seg_ret = ret_arr[seg_start:seg_end]
        if seg_ret.size == 0 or np.all(~np.isfinite(seg_ret)):
            continue
        # Log returns are additive across the segment.
        segment_returns.append(float(np.nansum(seg_ret)))

    if len(segment_returns) < 2:
        return np.nan

    return float(np.nanstd(segment_returns, ddof=1))


def _calc_daily_raw_chunk(
    ret: pd.DataFrame,
    volume: pd.DataFrame,
    valid: pd.DataFrame,
) -> pd.DataFrame:
    """Daily raw factor for one chunk of assets."""
    ret = _maybe_session_only(ret.where(valid))
    volume = _maybe_session_only(volume.where(valid))

    days = ret.index.normalize().unique()
    out = pd.DataFrame(index=days, columns=ret.columns, dtype=float)

    # The recursive partition is asset-day specific, so an explicit loop is clearer and safer.
    for day, ret_day in ret.groupby(ret.index.normalize(), sort=False):
        volume_day = volume.loc[ret_day.index]
        for col in ret.columns:
            out.at[day, col] = _volume_surge_daily_one_asset(
                ret_day[col].to_numpy(dtype=float),
                volume_day[col].to_numpy(dtype=float),
            )

    return out



def _calc_daily_raw_chunk_np(
    ret: pd.DataFrame,
    volume: pd.DataFrame,
    valid: pd.DataFrame,
) -> pd.DataFrame:
    """Daily raw factor for one asset chunk without full-size masked copies."""
    if USE_SESSION_ONLY:
        active_pos = ret.index.indexer_between_time(
            SESSION_START,
            SESSION_END,
            include_start=True,
            include_end=False,
        )
        active_pos = np.asarray(active_pos, dtype=np.int64)
    else:
        active_pos = np.arange(len(ret.index), dtype=np.int64)

    if active_pos.size == 0:
        return pd.DataFrame(
            index=pd.Index([], dtype=ret.index.dtype),
            columns=ret.columns,
            dtype=float,
        )

    active_days = ret.index[active_pos].normalize()
    days = pd.DatetimeIndex(active_days.unique())
    day_codes = days.get_indexer(active_days).astype(np.int32)

    ret_values = ret.to_numpy(dtype=np.float64, copy=False)
    volume_values = volume.to_numpy(dtype=np.float64, copy=False)
    valid_values = valid.to_numpy(dtype=bool, copy=False)

    out_values = np.full((len(days), len(ret.columns)), np.nan, dtype=np.float64)

    breaks = np.flatnonzero(day_codes[1:] != day_codes[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, active_pos.size]

    for start, end in zip(starts, ends):
        rows = active_pos[start:end]
        day_code = day_codes[start]
        for col_idx in range(len(ret.columns)):
            row_valid = valid_values[rows, col_idx]
            ret_day = ret_values[rows, col_idx].copy()
            volume_day = volume_values[rows, col_idx].copy()
            ret_day[~row_valid] = np.nan
            volume_day[~row_valid] = np.nan
            out_values[day_code, col_idx] = _volume_surge_daily_one_asset(
                ret_day,
                volume_day,
            )

    return pd.DataFrame(out_values, index=days, columns=ret.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    量涌波动率，适配加密货币分钟数据。

    逻辑：
    1. 用 close 计算 SIGNAL_FREQ 级别的对数收益率；
    2. 用 volume/volumes/turnover/turnovers/dollar_volume 作为成交活跃度字段；
    3. 对每个币种每天按成交量峰值递归切分日内区间；
    4. 计算每个切分区间的区间对数收益率，并求这些区间收益率的标准差，得到日频原始值；
    5. 对日频原始值做横截面标准化，再计算过去 WINDOW_DAYS 天标准差并滞后 1 天；
    6. 研报中该因子为负向因子，这里输出取负，保证数值越大越偏多。
    """
    close = _get_frame(data_ctx, "close", "closes", "mark_close", "index_close")
    volume = _get_frame(data_ctx, "volume", "volumes", "turnover", "turnovers", "dollar_volume")

    close_et = _to_target_tz(close)
    volume_et = _to_target_tz(volume)

    close_sig = _resample_close(close_et)
    mask_frames = [
        _to_target_tz(data_ctx[name])
        for name in ("tradable_mask", "tradables", "listed_mask")
        if data_ctx.get(name) is not None
    ]

    daily_raw_parts = []
    for cols in _chunk_columns(list(close_sig.columns), CHUNK_SIZE):
        close_chunk = close_sig.loc[:, cols]
        valid_chunk = close_chunk.notna() & (close_chunk > 0)
        for mask_et in mask_frames:
            valid_chunk &= _resample_mask(mask_et, close_sig.index, pd.Index(cols))

        volume_chunk = _resample_sum(
            volume_et.reindex(columns=cols)
        ).reindex(index=close_sig.index, columns=cols)
        log_close_chunk = np.log(close_chunk.where(close_chunk > 0))
        ret_chunk = log_close_chunk.diff()

        daily_raw_parts.append(
            _calc_daily_raw_chunk_np(
                ret_chunk,
                volume_chunk,
                valid_chunk,
            )
        )

    if daily_raw_parts:
        daily_raw = pd.concat(daily_raw_parts, axis=1).reindex(columns=close_sig.columns)
    else:
        daily_raw = pd.DataFrame(index=pd.Index([], dtype="datetime64[ns]"), columns=close_sig.columns, dtype=float)

    daily_z = _cs_zscore(daily_raw)
    raw_factor_daily = daily_z.rolling(
        WINDOW_DAYS,
        min_periods=WINDOW_DAYS,
    ).std()

    factor_daily = -raw_factor_daily.shift(1)
    return _align_daily_to_original_index(factor_daily, close.index)
