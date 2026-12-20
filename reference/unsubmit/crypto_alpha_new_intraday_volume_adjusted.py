import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
N_PARTS = int(os.getenv("FACTOR_N_PARTS", "5"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "America/New_York")
SESSION_START = os.getenv("FACTOR_SESSION_START", "09:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "16:00")
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
STRICT_REPORT_FORMULA = os.getenv("FACTOR_STRICT_REPORT_FORMULA", "0") == "1"
LIQUIDITY_FIELD = os.getenv("FACTOR_LIQUIDITY_FIELD", "turnover")
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_new_intraday_volume_adjusted",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "new_intraday_volume_adjusted",
    "category": "intraday",
}

SETTING = {
    "data_needed": list(dict.fromkeys(["open", "close", LIQUIDITY_FIELD, "tradable_mask"])),
    "universe": "tradable_mask",
    "pasteurization": False,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _to_target_tz_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if TARGET_TZ.upper() == "UTC" and index.tz is None:
        return index
    if index.tz is None:
        return index.tz_localize("UTC").tz_convert(TARGET_TZ)
    return index.tz_convert(TARGET_TZ)


def _to_target_tz(frame: pd.DataFrame) -> pd.DataFrame:
    target_index = _to_target_tz_index(frame.index)
    if target_index is frame.index:
        return frame
    out = frame.copy(deep=False)
    out.index = target_index
    return out


def _parse_hhmm(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def _session_mask(index: pd.DatetimeIndex) -> np.ndarray:
    minute_of_day = index.hour * 60 + index.minute
    start = _parse_hhmm(SESSION_START)
    end = _parse_hhmm(SESSION_END)
    if start <= end:
        return np.asarray((minute_of_day >= start) & (minute_of_day < end), dtype=bool)
    return np.asarray((minute_of_day >= start) | (minute_of_day < end), dtype=bool)


def _safe_positive_float32(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.astype(np.float32, copy=True)
    values = out.to_numpy(dtype=np.float32, copy=False)
    invalid = ~np.isfinite(values)
    invalid |= values <= 0
    values[invalid] = np.nan
    return out


def _safe_price(frame: pd.DataFrame) -> pd.DataFrame:
    return _safe_positive_float32(frame)


def _safe_liquidity(frame: pd.DataFrame) -> pd.DataFrame:
    return _safe_positive_float32(frame)


def _choose_liquidity(data_ctx: dict[str, pd.DataFrame]):
    candidates = (
        LIQUIDITY_FIELD,
        f"{LIQUIDITY_FIELD}s",
        "turnover",
        "turnovers",
        "dollar_volume",
        "volume",
    )
    for name in candidates:
        frame = data_ctx.get(name)
        if frame is not None:
            return frame
    raise KeyError(f"Missing liquidity field. Tried: {candidates}")


def _rolling_parts_by_liquidity(
    intraday_ret: np.ndarray,
    intraday_liquidity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    part1 = np.full(len(intraday_ret), np.nan, dtype=np.float32)
    part5 = np.full(len(intraday_ret), np.nan, dtype=np.float32)
    n_parts = max(int(N_PARTS), 1)

    for i in range(WINDOW_DAYS - 1, len(intraday_ret)):
        ret_window = intraday_ret[i - WINDOW_DAYS + 1:i + 1]
        liq_window = intraday_liquidity[i - WINDOW_DAYS + 1:i + 1]
        valid = np.isfinite(ret_window) & np.isfinite(liq_window)
        if int(valid.sum()) < n_parts:
            continue

        ret_valid = ret_window[valid]
        liq_valid = liq_window[valid]
        order = np.argsort(liq_valid, kind="mergesort")
        groups = np.array_split(order, n_parts)
        if len(groups[0]) == 0 or len(groups[-1]) == 0:
            continue

        p1 = float(np.mean(ret_valid[groups[0]]))
        p5 = float(np.mean(ret_valid[groups[-1]]))
        if np.isfinite(p1):
            part1[i] = p1
        if np.isfinite(p5):
            part5[i] = p5

    return part1, part5


def _calc_daily_parts(intraday_ret: pd.DataFrame, intraday_liquidity: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    part1 = pd.DataFrame(index=intraday_ret.index, columns=intraday_ret.columns, dtype=np.float32)
    part5 = pd.DataFrame(index=intraday_ret.index, columns=intraday_ret.columns, dtype=np.float32)

    for col in intraday_ret.columns:
        p1, p5 = _rolling_parts_by_liquidity(
            intraday_ret[col].to_numpy(dtype=np.float32, copy=False),
            intraday_liquidity[col].to_numpy(dtype=np.float32, copy=False),
        )
        part1[col] = p1
        part5[col] = p5

    return part1, part5


def _cross_sectional_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.mean(axis=1)
    std = frame.std(axis=1).replace(0, np.nan)
    return frame.sub(mean, axis=0).div(std, axis=0).replace([np.inf, -np.inf], np.nan)


def _all_days_from_target_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if len(index) == 0:
        return pd.DatetimeIndex([], tz=index.tz)
    if index.is_monotonic_increasing:
        return pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D", tz=index.tz)
    return pd.DatetimeIndex(index.normalize()).unique()


def _align_daily_to_original_index(
    factor_daily: pd.DataFrame,
    original_index: pd.DatetimeIndex,
    target_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    daily = factor_daily.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    out_values = np.empty((len(original_index), len(daily.columns)), dtype=np.float32)
    out_values.fill(np.nan)

    if len(original_index) == 0 or len(daily.index) == 0:
        return pd.DataFrame(out_values, index=original_index, columns=daily.columns)

    daily_values = daily.to_numpy(dtype=np.float32, copy=False)
    if target_index.is_monotonic_increasing:
        for row, day in enumerate(daily.index):
            start = target_index.searchsorted(day, side="left")
            end = target_index.searchsorted(day + pd.Timedelta(days=1), side="left")
            if start < end:
                out_values[start:end, :] = daily_values[row]
        return pd.DataFrame(out_values, index=original_index, columns=daily.columns)

    target_days = target_index.normalize().view(np.int64)
    daily_row_by_day = {day: i for i, day in enumerate(daily.index.view(np.int64))}
    change = np.empty(len(target_days), dtype=bool)
    change[0] = True
    change[1:] = target_days[1:] != target_days[:-1]
    starts = np.flatnonzero(change)
    ends = np.concatenate((starts[1:], np.array([len(target_days)], dtype=np.int64)))

    for start, end in zip(starts, ends):
        row = daily_row_by_day.get(target_days[start])
        if row is not None:
            out_values[start:end, :] = daily_values[row]

    return pd.DataFrame(out_values, index=original_index, columns=daily.columns)


def _calc_chunk(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    liquidity: pd.DataFrame,
    tradable_mask=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    open_tz = _safe_price(_to_target_tz(open_))
    close_tz = _safe_price(_to_target_tz(close))
    liquidity_tz = _safe_liquidity(_to_target_tz(liquidity))

    if tradable_mask is not None:
        mask_tz = _to_target_tz(tradable_mask).fillna(False).astype(bool, copy=False)
        open_tz = open_tz.where(mask_tz)
        close_tz = close_tz.where(mask_tz)
        liquidity_tz = liquidity_tz.where(mask_tz)

    session = _session_mask(open_tz.index)
    open_session = open_tz.loc[session]
    close_session = close_tz.loc[session]
    liquidity_session = liquidity_tz.loc[session]

    day_index = open_session.index.normalize()
    session_open = open_session.groupby(day_index).first()
    session_close = close_session.groupby(day_index).last()
    intraday_liquidity = liquidity_session.groupby(day_index).sum(min_count=1)

    intraday_ret = session_close / session_open - 1.0
    intraday_ret = intraday_ret.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    intraday_liquidity = intraday_liquidity.replace([np.inf, -np.inf], np.nan).astype(np.float32)

    return _calc_daily_parts(intraday_ret, intraday_liquidity)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    open_ = data_ctx.get("open")
    if open_ is None:
        open_ = data_ctx["opens"]

    close = data_ctx.get("close")
    if close is None:
        close = data_ctx["closes"]

    liquidity = _choose_liquidity(data_ctx)
    tradable_mask = data_ctx.get("tradable_mask")
    target_index = _to_target_tz_index(close.index)
    all_days = _all_days_from_target_index(target_index)
    part1 = pd.DataFrame(index=all_days, columns=close.columns, dtype=np.float32)
    part5 = pd.DataFrame(index=all_days, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        mask_chunk = None if tradable_mask is None else tradable_mask.loc[:, cols]
        p1_chunk, p5_chunk = _calc_chunk(
            open_.loc[:, cols],
            close.loc[:, cols],
            liquidity.loc[:, cols],
            mask_chunk,
        )
        part1.loc[p1_chunk.index, cols] = p1_chunk
        part5.loc[p5_chunk.index, cols] = p5_chunk

    part1_z = _cross_sectional_zscore(part1)
    part5_z = _cross_sectional_zscore(part5)

    if STRICT_REPORT_FORMULA:
        factor_daily = -part1_z + part5_z
    else:
        factor_daily = part1_z - part5_z

    factor_daily = factor_daily.shift(1)
    return _align_daily_to_original_index(factor_daily, close.index, target_index)
