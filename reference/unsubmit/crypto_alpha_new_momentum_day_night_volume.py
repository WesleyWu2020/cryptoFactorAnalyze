import gc
import os

import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "20"))
N_PARTS = int(os.getenv("FACTOR_N_PARTS", "5"))
MINUTES_PER_DAY = 1440
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")
SESSION_START = os.getenv("FACTOR_SESSION_START", "00:00")
SESSION_END = os.getenv("FACTOR_SESSION_END", "12:00")
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
STRICT_REPORT_FORMULA = os.getenv("FACTOR_STRICT_REPORT_FORMULA", "0") == "1"
LIQUIDITY_FIELD = os.getenv("FACTOR_LIQUIDITY_FIELD", "turnover")
WARMUP_BARS = (WINDOW_DAYS + 3) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_new_momentum_day_night_volume",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "new_momentum_day_night_volume",
    "category": "intraday",
}

SETTING = {
    "data_needed": ["open", "close", LIQUIDITY_FIELD],
    "universe": "tradable_mask",
    "pasteurization": True,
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
    returns: np.ndarray,
    liquidity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    part1 = np.full(len(returns), np.nan, dtype=np.float32)
    part5 = np.full(len(returns), np.nan, dtype=np.float32)
    n_parts = max(int(N_PARTS), 1)

    for i in range(WINDOW_DAYS - 1, len(returns)):
        ret_window = returns[i - WINDOW_DAYS + 1:i + 1]
        liq_window = liquidity[i - WINDOW_DAYS + 1:i + 1]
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


def _cross_sectional_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    values = _cross_sectional_zscore_values(frame.to_numpy(dtype=np.float32, copy=False))
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _cross_sectional_zscore_values(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32).copy()
    finite = np.isfinite(out)
    count = finite.sum(axis=1)

    sums = np.where(finite, out, 0.0).sum(axis=1, dtype=np.float64)
    mean = np.full(out.shape[0], np.nan, dtype=np.float64)
    valid_mean = count > 0
    mean[valid_mean] = sums[valid_mean] / count[valid_mean]

    out -= mean[:, None].astype(np.float32)
    out[~finite] = np.nan

    sq_sum = np.where(finite, out.astype(np.float64) * out.astype(np.float64), 0.0).sum(axis=1)
    std = np.full(out.shape[0], np.nan, dtype=np.float64)
    valid_std = count > 1
    std[valid_std] = np.sqrt(sq_sum[valid_std] / (count[valid_std] - 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        out /= std[:, None].astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32, copy=False)


def _calc_daily_inputs(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    liquidity: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    open_tz = _safe_price(_to_target_tz(open_))
    close_tz = _safe_price(_to_target_tz(close))
    liquidity_tz = _safe_liquidity(_to_target_tz(liquidity))

    session = _session_mask(open_tz.index)
    open_session = open_tz.loc[session]
    close_session = close_tz.loc[session]
    liquidity_session = liquidity_tz.loc[session]
    day_index = open_session.index.normalize()

    session_open = open_session.groupby(day_index).first()
    session_close = close_session.groupby(day_index).last()
    session_liquidity = liquidity_session.groupby(day_index).sum(min_count=1)

    intraday_ret = session_close / session_open - 1.0
    overnight_ret = session_open / session_close.shift(1) - 1.0
    overnight_liquidity = session_liquidity.shift(1)

    return (
        intraday_ret.replace([np.inf, -np.inf], np.nan).astype(np.float32),
        overnight_ret.replace([np.inf, -np.inf], np.nan).astype(np.float32),
        session_liquidity.replace([np.inf, -np.inf], np.nan).astype(np.float32),
        overnight_liquidity.replace([np.inf, -np.inf], np.nan).astype(np.float32),
    )


def _calc_part_factors(
    returns: pd.DataFrame,
    liquidity: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    part1 = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=np.float32)
    part5 = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=np.float32)

    for col in returns.columns:
        p1, p5 = _rolling_parts_by_liquidity(
            returns[col].to_numpy(dtype=np.float32, copy=False),
            liquidity[col].to_numpy(dtype=np.float32, copy=False),
        )
        part1[col] = p1
        part5[col] = p5

    return part1, part5


def _align_daily_to_original_index(
    factor_daily: pd.DataFrame,
    original_index: pd.DatetimeIndex,
    target_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    daily = factor_daily.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    daily_values = daily.to_numpy(dtype=np.float32, copy=False)
    out_values = np.empty((len(original_index), len(daily.columns)), dtype=np.float32)

    if len(original_index) == 0 or len(daily.index) == 0:
        out_values.fill(np.nan)
        return pd.DataFrame(out_values, index=original_index, columns=daily.columns)

    if target_index.is_monotonic_increasing:
        for row, day in enumerate(daily.index):
            start = target_index.searchsorted(day, side="left")
            end = target_index.searchsorted(day + pd.Timedelta(days=1), side="left")
            if start < end:
                out_values[start:end, :] = daily_values[row]
        return pd.DataFrame(out_values, index=original_index, columns=daily.columns)

    out_values.fill(np.nan)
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    intraday_ret, overnight_ret, intraday_liq, overnight_liq = _calc_daily_inputs(
        open_,
        close,
        liquidity,
    )
    intraday_part1, intraday_part5 = _calc_part_factors(intraday_ret, intraday_liq)
    overnight_part1, overnight_part5 = _calc_part_factors(overnight_ret, overnight_liq)
    return intraday_part1, intraday_part5, overnight_part1, overnight_part5


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    open_ = data_ctx.get("open")
    if open_ is None:
        open_ = data_ctx["opens"]

    close = data_ctx.get("close")
    if close is None:
        close = data_ctx["closes"]

    liquidity = _choose_liquidity(data_ctx)
    target_index = _to_target_tz_index(close.index)
    if len(target_index) == 0:
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
    if target_index.is_monotonic_increasing:
        all_days = pd.date_range(
            target_index[0].normalize(),
            target_index[-1].normalize(),
            freq="D",
            tz=target_index.tz,
        )
    else:
        all_days = pd.DatetimeIndex(target_index.normalize()).unique()
    columns = close.columns

    intraday_part1 = pd.DataFrame(index=all_days, columns=columns, dtype=np.float32)
    intraday_part5 = pd.DataFrame(index=all_days, columns=columns, dtype=np.float32)
    overnight_part1 = pd.DataFrame(index=all_days, columns=columns, dtype=np.float32)
    overnight_part5 = pd.DataFrame(index=all_days, columns=columns, dtype=np.float32)

    for cols in _chunk_columns(list(columns), CHUNK_SIZE):
        i_p1, i_p5, o_p1, o_p5 = _calc_chunk(
            open_.loc[:, cols],
            close.loc[:, cols],
            liquidity.loc[:, cols],
        )
        intraday_part1.loc[i_p1.index, cols] = i_p1
        intraday_part5.loc[i_p5.index, cols] = i_p5
        overnight_part1.loc[o_p1.index, cols] = o_p1
        overnight_part5.loc[o_p5.index, cols] = o_p5
        del i_p1, i_p5, o_p1, o_p5
        gc.collect()

    intraday_p1_z = _cross_sectional_zscore_values(
        intraday_part1.to_numpy(dtype=np.float32, copy=False)
    )
    del intraday_part1
    intraday_p5_z = _cross_sectional_zscore_values(
        intraday_part5.to_numpy(dtype=np.float32, copy=False)
    )
    del intraday_part5
    alpha_intraday = intraday_p1_z - intraday_p5_z
    del intraday_p1_z, intraday_p5_z

    overnight_p1_z = _cross_sectional_zscore_values(
        overnight_part1.to_numpy(dtype=np.float32, copy=False)
    )
    del overnight_part1
    overnight_p5_z = _cross_sectional_zscore_values(
        overnight_part5.to_numpy(dtype=np.float32, copy=False)
    )
    del overnight_part5
    alpha_overnight = -overnight_p1_z + overnight_p5_z
    del overnight_p1_z, overnight_p5_z

    intraday_z = _cross_sectional_zscore_values(alpha_intraday)
    del alpha_intraday
    overnight_z = _cross_sectional_zscore_values(alpha_overnight)
    del alpha_overnight
    factor_daily_values = intraday_z + overnight_z
    del intraday_z, overnight_z

    if STRICT_REPORT_FORMULA:
        factor_daily_values = -factor_daily_values

    shifted_daily_values = np.full_like(factor_daily_values, np.nan, dtype=np.float32)
    shifted_daily_values[1:] = factor_daily_values[:-1]
    factor_daily = pd.DataFrame(shifted_daily_values, index=all_days, columns=columns)
    del factor_daily_values, shifted_daily_values

    return _align_daily_to_original_index(factor_daily, close.index, target_index)
