import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
MINUTES_PER_DAY = 1440
SIGNAL_FREQ = os.getenv("FACTOR_SIGNAL_FREQ", "1min")
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
USE_SESSION_ONLY = os.getenv("FACTOR_USE_SESSION_ONLY", "0") == "1"
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")
MIN_CS_ASSETS = int(os.getenv("FACTOR_MIN_CS_ASSETS", "5"))
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "16"))
WARMUP_BARS = (WINDOW_DAYS + 3) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_volume_energy_divergence",
    "author": "chatgpt",
    "level": "minutes",
    "tag": "volume_energy_divergence",
    "category": "price_volume_tension",
}

SETTING = {
    "data_needed": ["close", "volume", "dollar_volume"],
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
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _resample_last(frame_et: pd.DataFrame) -> pd.DataFrame:
    return frame_et.resample(SIGNAL_FREQ, origin="epoch", label="left", closed="left").last()


def _signal_index(frame_et: pd.DataFrame) -> pd.DatetimeIndex:
    if frame_et.shape[1] == 0:
        return pd.DatetimeIndex([], tz=frame_et.index.tz)
    return _resample_last(frame_et.iloc[:, :1]).index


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
    out = factor_daily.reindex(tz_index.normalize())
    out.index = original_index
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def _volume_energy_divergence_one_day(
    close_day: np.ndarray,
    volume_day: np.ndarray,
    dollar_volume_day: np.ndarray,
) -> float:
    """One asset-day raw 量能分歧.

    Rt = minute_vwap / daily_close - 1.
    Vt = minute_volume / daily_total_volume.
    Raw = sum(cumsum(Vt sorted by Rt ascending)) - sum(cumsum(Vt sorted by Rt descending)).
    """
    close = close_day.astype(float, copy=False)
    volume = volume_day.astype(float, copy=False)
    dollar_volume = dollar_volume_day.astype(float, copy=False)

    valid_close = np.isfinite(close) & (close > 0)
    if valid_close.sum() == 0:
        return np.nan
    daily_close = close[np.where(valid_close)[0][-1]]
    if not np.isfinite(daily_close) or daily_close <= 0:
        return np.nan

    valid = (
        np.isfinite(volume) & (volume > 0)
        & np.isfinite(dollar_volume) & (dollar_volume > 0)
    )
    if valid.sum() < 2:
        return np.nan

    vwap = dollar_volume[valid] / volume[valid]
    vol = volume[valid]
    ok = np.isfinite(vwap) & (vwap > 0) & np.isfinite(vol) & (vol > 0)
    if ok.sum() < 2:
        return np.nan

    r = vwap[ok] / daily_close - 1.0
    v = vol[ok] / np.nansum(vol[ok])
    ok2 = np.isfinite(r) & np.isfinite(v) & (v >= 0)
    r = r[ok2]
    v = v[ok2]
    if r.size < 2 or np.nansum(v) <= 0:
        return np.nan

    # Normalize once more after filtering.
    v = v / np.nansum(v)
    asc_order = np.argsort(r, kind="mergesort")
    desc_order = asc_order[::-1]
    positive_integral = np.cumsum(v[asc_order]).sum()
    negative_integral = np.cumsum(v[desc_order]).sum()
    return float(positive_integral - negative_integral)


def _calc_daily_raw_chunk(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    valid: pd.DataFrame,
) -> pd.DataFrame:
    close = _maybe_session_only(close.where(valid))
    volume = _maybe_session_only(volume.where(valid))
    dollar_volume = _maybe_session_only(dollar_volume.where(valid))

    days = close.index.normalize().unique()
    out = pd.DataFrame(index=days, columns=close.columns, dtype=float)

    for day, close_day in close.groupby(close.index.normalize(), sort=False):
        idx = close_day.index
        volume_day = volume.loc[idx]
        dollar_volume_day = dollar_volume.loc[idx]
        for col in close.columns:
            out.at[day, col] = _volume_energy_divergence_one_day(
                close_day[col].to_numpy(dtype=float),
                volume_day[col].to_numpy(dtype=float),
                dollar_volume_day[col].to_numpy(dtype=float),
            )
    return out



def _calc_daily_raw_chunk_np(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    valid: pd.DataFrame,
) -> pd.DataFrame:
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
        return pd.DataFrame(
            index=pd.Index([], dtype=close.index.dtype),
            columns=close.columns,
            dtype=float,
        )

    active_days = close.index[active_pos].normalize()
    days = pd.DatetimeIndex(active_days.unique())
    day_codes = days.get_indexer(active_days).astype(np.int32)

    close_values = close.to_numpy(dtype=np.float64, copy=False)
    volume_values = volume.to_numpy(dtype=np.float64, copy=False)
    dollar_volume_values = dollar_volume.to_numpy(dtype=np.float64, copy=False)
    valid_values = valid.to_numpy(dtype=bool, copy=False)

    n_cols = len(close.columns)
    out_values = np.full((len(days), n_cols), np.nan, dtype=np.float64)

    breaks = np.flatnonzero(day_codes[1:] != day_codes[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, active_pos.size]

    for start, end in zip(starts, ends):
        rows = active_pos[start:end]
        day_code = day_codes[start]
        for col_idx in range(n_cols):
            row_valid = valid_values[rows, col_idx]
            close_day = close_values[rows, col_idx].copy()
            volume_day = volume_values[rows, col_idx].copy()
            dollar_volume_day = dollar_volume_values[rows, col_idx].copy()
            close_day[~row_valid] = np.nan
            volume_day[~row_valid] = np.nan
            dollar_volume_day[~row_valid] = np.nan
            out_values[day_code, col_idx] = _volume_energy_divergence_one_day(
                close_day,
                volume_day,
                dollar_volume_day,
            )

    return pd.DataFrame(out_values, index=days, columns=close.columns)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    量能分歧，适配加密货币分钟数据，单文件版。

    研报逻辑：每分钟用成交额/成交量计算成交均价 VWAP；用 VWAP / 当日收盘价 - 1
    表示该分钟成交价位相对收盘价的偏离 Rt；用该分钟成交量占当日总成交量的比例 Vt
    表示该价位资金权重。将 Vt 按 Rt 正序和倒序分别排序后做累积积分，两者之差作为
    当日量能分歧原始值；再对日频原始值横截面标准化并计算过去 WINDOW_DAYS 天波动率。

    方向：研报中该因子为反向因子；这里输出已取负，数值越大越偏多。
    """
    close = _get_frame(data_ctx, "close", "closes", "mark_close", "index_close")
    volume = _get_frame(data_ctx, "volume", "volumes")
    dollar_volume = data_ctx.get("dollar_volume")

    close_et = _to_target_tz(close)
    volume_et = _to_target_tz(volume)
    dollar_volume_et = _to_target_tz(dollar_volume) if dollar_volume is not None else None

    signal_index = _signal_index(close_et)
    all_columns = close.columns
    mask_frames = [
        _to_target_tz(data_ctx[name])
        for name in ("tradable_mask", "tradables", "listed_mask")
        if data_ctx.get(name) is not None
    ]

    parts = []
    for cols in _chunk_columns(list(all_columns), CHUNK_SIZE):
        col_index = pd.Index(cols)
        close_chunk = _resample_last(close_et.reindex(columns=cols)).reindex(
            index=signal_index,
            columns=col_index,
        )
        volume_chunk = _resample_sum(volume_et.reindex(columns=cols)).reindex(
            index=signal_index,
            columns=col_index,
        )
        if dollar_volume_et is not None:
            dollar_volume_source = dollar_volume_et.reindex(columns=cols)
        else:
            dollar_volume_source = close_et.reindex(columns=cols) * volume_et.reindex(columns=cols)
        dollar_volume_chunk = _resample_sum(dollar_volume_source).reindex(
            index=signal_index,
            columns=col_index,
        )
        valid_chunk = (
            close_chunk.notna()
            & (close_chunk > 0)
            & (volume_chunk > 0)
            & (dollar_volume_chunk > 0)
        )
        for mask_et in mask_frames:
            valid_chunk &= _resample_mask(mask_et, signal_index, col_index)

        parts.append(
            _calc_daily_raw_chunk_np(
                close_chunk,
                volume_chunk,
                dollar_volume_chunk,
                valid_chunk,
            )
        )

    daily_raw = pd.concat(parts, axis=1).reindex(columns=all_columns) if parts else pd.DataFrame()
    daily_z = _cs_zscore(daily_raw)
    raw_factor_daily = daily_z.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).std()
    factor_daily = -raw_factor_daily.shift(1)
    return _align_daily_to_original_index(factor_daily, close.index)
