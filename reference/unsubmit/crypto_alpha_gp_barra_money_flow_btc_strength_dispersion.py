from __future__ import annotations

import gc

import numpy as np
import pandas as pd


EPS = 1e-8
CHUNK_SIZE = 64

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_barra_money_flow_btc_strength_dispersion",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "money_flow_btc_strength_dispersion",
    "category": "gp_barra",
}

SETTING = {
    "data_needed": ["high", "low", "close", "volume", "turnover", "tradable_mask"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 30 * 1440,
}

CONFIG = {
    "data_needed": SETTING["data_needed"],
    "base": {
        "a_name": "money_flow",
        "b_name": "relative_strength_btc_5d",
        "op_name": "group_dispersion",
        "window": 240,
        "slice_value": 0.3,
        "mask_name": "return_abs",
        "mask_rule": "high_0.8",
        "lag": 0,
        "group_count": 6,
    },
    "cs": "none",
    "ts": {"op": "ts_decay", "window": 10},
    "direction": -1.0,
}

def _replace_inf(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], np.nan)


def _chunk_columns(columns: pd.Index, chunk_size: int = CHUNK_SIZE):
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, len(columns), chunk_size):
        yield columns[start:start + chunk_size]


def _day_groups(index: pd.Index) -> tuple[pd.Index, list[np.ndarray]]:
    day_index = index.normalize()
    day_values = pd.Index(day_index).drop_duplicates()
    positions = np.arange(len(index), dtype=np.int64)
    groups = [pos.to_numpy(dtype=np.int64, copy=False) for _, pos in pd.Series(positions, index=index).groupby(day_index, sort=True)]
    return day_values, groups


def _daily_sum_chunked(frame: pd.DataFrame, day_groups: list[np.ndarray], day_values: pd.Index, columns: pd.Index) -> pd.DataFrame:
    out = np.empty((len(day_groups), len(columns)), dtype=np.float32)
    col_idx = 0
    for cols in _chunk_columns(columns):
        n = len(cols)
        values = frame.loc[:, cols].to_numpy(copy=False)
        for i, pos in enumerate(day_groups):
            chunk = values[pos]
            finite = np.isfinite(chunk)
            sums = np.where(finite, chunk, np.float32(0.0)).sum(axis=0, dtype=np.float32)
            counts = finite.sum(axis=0)
            out[i, col_idx:col_idx + n] = np.where(counts > 0, sums, np.float32(np.nan))
        col_idx += n
    return pd.DataFrame(out, index=day_values, columns=columns, dtype=np.float32)


def _daily_sum_from_array(values: np.ndarray, day_groups: list[np.ndarray], day_values: pd.Index, columns: pd.Index) -> pd.DataFrame:
    out = np.empty((len(day_groups), len(columns)), dtype=np.float32)
    for i, pos in enumerate(day_groups):
        chunk = values[pos]
        finite = np.isfinite(chunk)
        sums = np.where(finite, chunk, np.float32(0.0)).sum(axis=0, dtype=np.float32)
        counts = finite.sum(axis=0)
        out[i] = np.where(counts > 0, sums, np.float32(np.nan))
    return pd.DataFrame(out, index=day_values, columns=columns, dtype=np.float32)


def _daily_last_bool_chunked(frame: pd.DataFrame, day_groups: list[np.ndarray], day_values: pd.Index, columns: pd.Index) -> pd.DataFrame:
    out = np.zeros((len(day_groups), len(columns)), dtype=bool)
    col_idx = 0
    for cols in _chunk_columns(columns):
        n = len(cols)
        values = frame.loc[:, cols].to_numpy(copy=False)
        for i, pos in enumerate(day_groups):
            out[i, col_idx:col_idx + n] = np.asarray(values[pos[-1]], dtype=bool)
        col_idx += n
    return pd.DataFrame(out, index=day_values, columns=columns, dtype=bool)


def _window_bounds(n_rows: int, window: int, slice_value: float | None) -> tuple[int, int]:
    window = min(int(window), int(n_rows))
    if window <= 0:
        return 0, 0
    if slice_value is None:
        return n_rows - window, n_rows
    center = int(float(slice_value) * max(n_rows - 1, 0))
    half = window // 2
    start = max(0, center - half)
    end = min(n_rows, start + window)
    if end == n_rows:
        start = max(0, n_rows - window)
    return start, end


def _intraday_return_window(close_day: pd.DataFrame) -> pd.DataFrame:
    ret = close_day.pct_change(fill_method=None).clip(lower=-0.5, upper=5.0)
    if len(ret):
        ret.iloc[0, :] = 0.0
    return ret


def _daily_rv20(close: pd.DataFrame) -> pd.DataFrame:
    day = close.index.normalize()
    daily_first = close.groupby(day).first()
    daily_last = close.groupby(day).last()
    daily_ret = daily_last / (daily_first + EPS) - 1.0
    return daily_ret.rolling(20, min_periods=8).std(ddof=0)


def _daily_path_efficiency(close: pd.DataFrame) -> pd.DataFrame:
    day = close.index.normalize()
    daily_first = close.groupby(day).first()
    daily_last = close.groupby(day).last()
    daily_ret = daily_last / (daily_first + EPS) - 1.0
    abs_ret = close.groupby(day).pct_change(fill_method=None).clip(lower=-0.5, upper=5.0).abs()
    first_rows = ~day.duplicated()
    abs_ret.iloc[first_rows, :] = 0.0
    path_len = abs_ret.groupby(day).sum(min_count=1)
    return daily_ret.abs() / (path_len + EPS)


def _daily_relative_strength_btc_5d(close: pd.DataFrame) -> pd.DataFrame:
    day = close.index.normalize()
    daily_close = close.groupby(day).last()
    daily_ret = daily_close.pct_change(fill_method=None)
    btc_col = "BTCUSDT" if "BTCUSDT" in daily_close.columns else None
    if btc_col is None:
        return pd.DataFrame(np.nan, index=daily_close.index, columns=daily_close.columns, dtype=np.float32)
    ret_sum5 = daily_ret.rolling(5, min_periods=3).sum()
    btc_sum5 = daily_ret[btc_col].rolling(5, min_periods=3).sum()
    relative = ret_sum5.sub(btc_sum5, axis=0)
    return relative.astype(np.float32)


def _mask_from_rule(mask_data: pd.DataFrame, rule: str) -> pd.DataFrame:
    values = mask_data.to_numpy(dtype=np.float32, copy=False)
    valid = np.isfinite(values)
    if rule == "none":
        return pd.DataFrame(valid, index=mask_data.index, columns=mask_data.columns)
    direction, quantile_text = rule.split("_", 1)
    quantile = float(quantile_text)
    fill_value = np.float32(-1e18) if direction == "high" else np.float32(1e18)
    filled = np.where(valid, values, fill_value)
    ranks = np.argsort(np.argsort(filled, axis=0), axis=0).astype(np.float32)
    n_valid = valid.sum(axis=0, keepdims=True).astype(np.float32)
    rank_norm = ranks / (n_valid - 1.0 + np.float32(EPS))
    if direction == "high":
        mask = rank_norm >= np.float32(1.0 - quantile)
    elif direction == "low":
        mask = rank_norm <= np.float32(quantile)
    else:
        raise ValueError(f"unsupported mask rule: {rule!r}")
    return pd.DataFrame(mask & valid, index=mask_data.index, columns=mask_data.columns)


def _ratio_mean(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    x = a.where(mask)
    y = b.where(mask)
    denom = y.mean(axis=0, skipna=True)
    return x.mean(axis=0, skipna=True) / denom.where(denom.abs() > EPS)


def _ratio_std(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    x = a.where(mask)
    y = b.where(mask)
    denom = y.std(axis=0, skipna=True, ddof=0)
    return x.std(axis=0, skipna=True, ddof=0) / denom.where(denom.abs() > EPS)


def _cov(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    valid = mask & np.isfinite(a) & np.isfinite(b)
    x = a.where(valid)
    y = b.where(valid)
    n = valid.sum(axis=0)
    x_mean = x.sum(axis=0, skipna=True) / (n + EPS)
    y_mean = y.sum(axis=0, skipna=True) / (n + EPS)
    xy_mean = (x * y).sum(axis=0, skipna=True) / (n + EPS)
    return (xy_mean - x_mean * y_mean).where(n >= 5)


def _slope(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    valid = mask & np.isfinite(a) & np.isfinite(b)
    y = b.where(valid)
    n = valid.sum(axis=0)
    cov = _cov(a, b, mask)
    y_mean = y.sum(axis=0, skipna=True) / (n + EPS)
    y2_mean = (y * y).sum(axis=0, skipna=True) / (n + EPS)
    var_y = y2_mean - y_mean * y_mean
    return (cov / (var_y + EPS)).where(n >= 5)


def _group_bounds(width: int, group_count: int) -> list[tuple[int, int]]:
    group_count = max(1, min(int(group_count), int(width)))
    return [(i * width // group_count, (i + 1) * width // group_count) for i in range(group_count)]


def _group_dispersion(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame, group_count: int) -> pd.Series:
    values = []
    for start, end in _group_bounds(a.shape[0], group_count):
        valid = mask.iloc[start:end] & np.isfinite(a.iloc[start:end])
        count = valid.sum(axis=0)
        total = a.iloc[start:end].where(valid).sum(axis=0, skipna=True)
        values.append((total / (count + EPS)).where(count > 0))
    group_means = pd.DataFrame(values, columns=a.columns, dtype=np.float32)
    n_valid = group_means.notna().sum(axis=0)
    return group_means.std(axis=0, skipna=True, ddof=1).where(n_valid >= 2)


def _constant_window_mask_from_rule(values: pd.Series, n_rows: int, rule: str) -> np.ndarray:
    valid_cols = np.isfinite(values.to_numpy(dtype=np.float32, copy=False))
    if rule == "none":
        return np.broadcast_to(valid_cols, (n_rows, valid_cols.size)).copy()
    direction, quantile_text = rule.split("_", 1)
    quantile = float(quantile_text)
    dummy = np.zeros((n_rows, 1), dtype=np.float32)
    ranks = np.argsort(np.argsort(dummy, axis=0), axis=0).astype(np.float32)
    rank_norm = ranks / (np.float32(n_rows - 1.0) + np.float32(EPS))
    if direction == "high":
        row_mask = rank_norm >= np.float32(1.0 - quantile)
    elif direction == "low":
        row_mask = rank_norm <= np.float32(quantile)
    else:
        raise ValueError(f"unsupported mask rule: {rule!r}")
    return row_mask & valid_cols[None, :]


def _group_dispersion_array(a_values: np.ndarray, mask: np.ndarray, group_count: int) -> np.ndarray:
    group_means = []
    for start, end in _group_bounds(a_values.shape[0], group_count):
        window = a_values[start:end]
        valid = mask[start:end] & np.isfinite(window)
        count = valid.sum(axis=0)
        total = np.where(valid, window, np.float32(0.0)).sum(axis=0, dtype=np.float32)
        group_means.append(np.where(count > 0, total / (count + EPS), np.nan))
    means = np.stack(group_means, axis=0).astype(np.float32, copy=False)
    n_valid = np.isfinite(means).sum(axis=0)
    out = np.full(means.shape[1], np.nan, dtype=np.float32)
    valid_cols = n_valid >= 2
    if valid_cols.any():
        out[valid_cols] = np.nanstd(means[:, valid_cols].astype(np.float64, copy=False), axis=0, ddof=1).astype(np.float32, copy=False)
    return out



def _mask_from_rule_array(values: np.ndarray, rule: str) -> np.ndarray:
    """Array version of _mask_from_rule; keeps the same ranking rule but avoids DataFrame objects."""
    values = values.astype(np.float32, copy=False)
    valid = np.isfinite(values)
    if rule == "none":
        return valid
    direction, quantile_text = rule.split("_", 1)
    quantile = float(quantile_text)
    fill_value = np.float32(-1e18) if direction == "high" else np.float32(1e18)
    filled = np.where(valid, values, fill_value)
    ranks = np.argsort(np.argsort(filled, axis=0), axis=0).astype(np.float32)
    n_valid = valid.sum(axis=0, keepdims=True).astype(np.float32)
    rank_norm = ranks / (n_valid - np.float32(1.0) + np.float32(EPS))
    if direction == "high":
        mask = rank_norm >= np.float32(1.0 - quantile)
    elif direction == "low":
        mask = rank_norm <= np.float32(quantile)
    else:
        raise ValueError(f"unsupported mask rule: {rule!r}")
    return mask & valid


def _return_abs_window_from_close_day_array(close_day_values: np.ndarray, start: int, end: int) -> np.ndarray:
    """Replicates _intraday_return_window(close_day).iloc[start:end].abs() in ndarray form."""
    curr = close_day_values[start:end].astype(np.float32, copy=False)
    ret = np.empty(curr.shape, dtype=np.float32)
    if curr.shape[0] == 0:
        return ret
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if start == 0:
            ret[0, :] = np.float32(0.0)
            if curr.shape[0] > 1:
                ret[1:, :] = curr[1:, :] / close_day_values[0:end - 1].astype(np.float32, copy=False) - np.float32(1.0)
        else:
            ret[:, :] = curr / close_day_values[start - 1:end - 1].astype(np.float32, copy=False) - np.float32(1.0)
    np.clip(ret, np.float32(-0.5), np.float32(5.0), out=ret)
    np.abs(ret, out=ret)
    return ret


def _calc_group_dispersion_money_flow_return_abs(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    """
    Fast path for the current factor:
      a = money_flow, mask = return_abs, op = group_dispersion.

    It avoids constructing per-day pandas DataFrames for a/b/mask and never materializes
    full-history numpy copies, so peak memory stays at roughly one day/window × chunk_size.
    """
    close = data_ctx["close"]
    columns = close.columns
    day_values, day_groups = _day_groups(close.index)
    daily_out = np.full((len(day_values), len(columns)), np.nan, dtype=np.float32)
    base = config["base"]
    group_count = int(base["group_count"])
    mask_rule = base["mask_rule"]

    high_df = data_ctx["high"].reindex(columns=columns)
    low_df = data_ctx["low"].reindex(columns=columns)
    close_df = close.reindex(columns=columns)
    vol_df = data_ctx["volume"].reindex(columns=columns)

    for day_i, positions in enumerate(day_groups):
        start, end = _window_bounds(len(positions), base["window"], base["slice_value"])
        if end <= start:
            continue
        row_pos = positions[start:end]

        # Pull only this day's arrays. This is much faster than building pandas
        # windows per chunk, while still avoiding full-history copies.
        close_day_all = close_df.iloc[positions].to_numpy(dtype=np.float32, copy=False)
        close_window_all = close_day_all[start:end]
        high_window_all = high_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)
        low_window_all = low_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)
        volume_window_all = vol_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)

        for col_start in range(0, len(columns), CHUNK_SIZE):
            col_end = min(col_start + CHUNK_SIZE, len(columns))
            close_day = close_day_all[:, col_start:col_end]
            close_window = close_window_all[:, col_start:col_end]
            high_window = high_window_all[:, col_start:col_end]
            low_window = low_window_all[:, col_start:col_end]
            volume_window = volume_window_all[:, col_start:col_end]

            typical = (high_window + low_window + close_window) / np.float32(3.0)
            money_flow = typical * volume_window
            mask_values = _return_abs_window_from_close_day_array(close_day, start, end)
            mask = _mask_from_rule_array(mask_values, mask_rule)
            daily_out[day_i, col_start:col_end] = _group_dispersion_array(money_flow, mask, group_count)

            del close_day, close_window, high_window, low_window, volume_window, typical, money_flow, mask_values, mask
        del close_day_all, close_window_all, high_window_all, low_window_all, volume_window_all
        if day_i % 5 == 0:
            gc.collect()

    return pd.DataFrame(daily_out, index=day_values, columns=columns, dtype=np.float32)


def _calc_group_dispersion_dollar_rank(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    columns = close.columns
    day_values, day_groups = _day_groups(close.index)
    daily_rank = _daily_dollar_volume_rank(data_ctx)
    daily_out = np.full((len(day_values), len(columns)), np.nan, dtype=np.float32)
    col_positions = {col: i for i, col in enumerate(columns)}
    base = config["base"]

    # 不再用 copy=True 一次性整表复制（此前 4 份全量 numpy 常驻是内存爆掉的主因）。
    # 改为每天只用 .iloc 切出当日窗口的行（window_rows × n_cols），峰值内存与单日窗口同阶。
    high_df = data_ctx["high"]
    low_df = data_ctx["low"]
    close_df = close
    vol_df = data_ctx["volume"]

    for day_i, (day, positions) in enumerate(zip(day_values, day_groups)):
        start, end = _window_bounds(len(positions), base["window"], base["slice_value"])
        if end <= start or day not in daily_rank.index:
            continue
        row_pos = positions[start:end]
        rank_row = daily_rank.loc[day]

        high_window = high_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)
        low_window = low_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)
        close_window = close_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)
        volume_window = vol_df.iloc[row_pos].to_numpy(dtype=np.float32, copy=False)

        for cols in _chunk_columns(columns):
            out_idx = [col_positions[col] for col in cols]
            col_pos = np.array(out_idx, dtype=np.int64)
            high_values = high_window[:, col_pos]
            low_values = low_window[:, col_pos]
            close_values = close_window[:, col_pos]
            volume_values = volume_window[:, col_pos]
            typical = (high_values + low_values + close_values) / np.float32(3.0)
            money_flow = typical * volume_values
            mask = _constant_window_mask_from_rule(rank_row.loc[cols], money_flow.shape[0], base["mask_rule"])
            daily_out[day_i, out_idx] = _group_dispersion_array(money_flow, mask, int(base["group_count"]))
            del high_values, low_values, close_values, volume_values, typical, money_flow, mask
        del high_window, low_window, close_window, volume_window, rank_row
        if day_i % 3 == 0:
            gc.collect()

    return pd.DataFrame(daily_out, index=day_values, columns=columns, dtype=np.float32)


def _group_early_late_diff(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame, group_count: int) -> pd.Series:
    values = []
    for start, end in _group_bounds(a.shape[0], group_count):
        valid = mask.iloc[start:end] & np.isfinite(a.iloc[start:end])
        count = valid.sum(axis=0)
        total = a.iloc[start:end].where(valid).sum(axis=0, skipna=True)
        values.append((total / (count + EPS)).where(count > 0))
    group_means = pd.DataFrame(values, columns=a.columns, dtype=np.float32)
    n_groups = len(group_means)
    mid = max(1, n_groups // 2)
    early = group_means.iloc[:mid]
    late = group_means.iloc[mid:]
    n_early = early.notna().sum(axis=0)
    n_late = late.notna().sum(axis=0)
    return late.mean(axis=0, skipna=True).sub(early.mean(axis=0, skipna=True)).where((n_early > 0) & (n_late > 0))


def _group_first_last_diff(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame, group_count: int) -> pd.Series:
    values = []
    for start, end in _group_bounds(a.shape[0], group_count):
        valid = mask.iloc[start:end] & np.isfinite(a.iloc[start:end])
        count = valid.sum(axis=0)
        total = a.iloc[start:end].where(valid).sum(axis=0, skipna=True)
        values.append((total / (count + EPS)).where(count > 0))
    group_means = pd.DataFrame(values, columns=a.columns, dtype=np.float32)
    first = group_means.iloc[0]
    last = group_means.iloc[-1]
    return last.sub(first).where(first.notna() & last.notna())


def _group_skew(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame, group_count: int) -> pd.Series:
    values = []
    for col in a.columns:
        a_values = a[col].to_numpy(dtype=np.float32, copy=False)
        b_values = b[col].to_numpy(dtype=np.float32, copy=False)
        valid = mask[col].to_numpy(dtype=bool, copy=False) & np.isfinite(a_values) & np.isfinite(b_values)
        if valid.sum() < 3:
            values.append(np.nan)
            continue
        a_valid = a_values[valid]
        b_valid = b_values[valid]
        tie_break = np.arange(len(b_valid), dtype=np.float32) * np.float32(1e-6)
        order = np.argsort(b_valid + tie_break, kind="mergesort")
        a_sorted = a_valid[order]
        group_means = []
        for start, end in _group_bounds(len(a_sorted), group_count):
            if end > start:
                group_means.append(float(np.nanmean(a_sorted[start:end])))
        means = np.asarray(group_means, dtype=np.float32)
        means = means[np.isfinite(means)]
        if means.size < 3:
            values.append(np.nan)
            continue
        centered = means - means.mean(dtype=np.float64)
        m2 = np.mean(centered.astype(np.float64) ** 2)
        m3 = np.mean(centered.astype(np.float64) ** 3)
        values.append(m3 / (m2 ** 1.5 + EPS) if m2 > EPS else np.nan)
    return pd.Series(values, index=a.columns, dtype=np.float32)


OP_DISPATCH = {
    "ratio_mean": _ratio_mean,
    "ratio_std": _ratio_std,
    "cov": _cov,
    "slope": _slope,
    "group_dispersion": _group_dispersion,
    "group_early_late_diff": _group_early_late_diff,
    "group_first_last_diff": _group_first_last_diff,
    "group_skew": _group_skew,
}


def _cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.mean(axis=1, skipna=True)
    std = frame.std(axis=1, skipna=True, ddof=0).replace(0.0, np.nan)
    return frame.sub(mean, axis=0).div(std, axis=0)


def _ts_decay(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float32, copy=False)
    out = np.full(values.shape, np.nan, dtype=np.float32)
    if values.shape[0] == 0:
        return frame.copy()
    alpha = np.float32(2.0 / (float(window) + 1.0))
    ema = values[0].astype(np.float32, copy=True)
    out[0] = ema
    for i in range(1, values.shape[0]):
        valid = np.isfinite(values[i])
        ema_valid = np.isfinite(ema)
        ema = np.where(valid, np.where(ema_valid, alpha * values[i] + (1.0 - alpha) * ema, values[i]), ema)
        out[i] = ema
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def _frame_like(value: pd.Series, index: pd.Index) -> pd.DataFrame:
    arr = np.broadcast_to(value.to_numpy(dtype=np.float32, copy=False), (len(index), len(value)))
    return pd.DataFrame(arr, index=index, columns=value.index)


def _cross_section_rank_2d(frame: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float32, copy=False)
    out = np.full(values.shape, np.nan, dtype=np.float32)
    if mask is None:
        valid_base = np.ones(values.shape, dtype=bool)
    else:
        valid_base = mask.reindex(index=frame.index, columns=frame.columns).fillna(False).to_numpy(dtype=bool)
    for i in range(values.shape[0]):
        idx = np.flatnonzero(valid_base[i] & np.isfinite(values[i]))
        if idx.size < 2:
            continue
        order = np.argsort(values[i, idx], kind="mergesort")
        ranks = np.empty(idx.size, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, idx.size, dtype=np.float32)
        out[i, idx] = ranks
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def _daily_tradable_mask(
    data_ctx: dict[str, pd.DataFrame],
    day_groups: list[np.ndarray],
    day_values: pd.Index,
    columns: pd.Index,
) -> pd.DataFrame | None:
    if "tradable_mask" not in data_ctx:
        return None
    base_mask = _daily_last_bool_chunked(data_ctx["tradable_mask"].reindex(columns=columns), day_groups, day_values, columns)
    period_volume = _daily_sum_chunked(data_ctx["volume"].reindex(columns=columns), day_groups, day_values, columns).fillna(0.0)
    rolling_volume = period_volume.rolling(7, min_periods=1).sum()
    liquidity_mask = pd.DataFrame(False, index=base_mask.index, columns=base_mask.columns)
    rolling_values = rolling_volume.to_numpy(dtype=np.float32, copy=False)
    base_values = base_mask.to_numpy(dtype=bool, copy=False)
    out_values = liquidity_mask.to_numpy(dtype=bool, copy=False)
    for i in range(len(base_mask.index)):
        active = base_values[i]
        if not active.any():
            continue
        active_volume = rolling_values[i, active]
        if active_volume.size <= 10:
            out_values[i, active] = True
            continue
        threshold = np.nanquantile(active_volume, 0.1)
        out_values[i] = active & (rolling_values[i] >= threshold)
    return liquidity_mask


def _daily_dollar_volume_rank(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    columns = close.columns
    day_values, groups = _day_groups(close.index)
    if "turnover" in data_ctx:
        dollar_volume = _daily_sum_chunked(data_ctx["turnover"].reindex(columns=columns), groups, day_values, columns)
    else:
        # 按天逐日计算 close * volume 并聚合，避免生成 N x M 的全量 dollar_vals 数组。
        # 峰值内存从 N x M 降到 day_minutes x M。
        volume = data_ctx["volume"].reindex(columns=columns)
        out = np.empty((len(groups), len(columns)), dtype=np.float32)
        for i, pos in enumerate(groups):
            close_day = close.iloc[pos].to_numpy(dtype=np.float32, copy=False)
            vol_day = volume.iloc[pos].to_numpy(dtype=np.float32, copy=False)
            dollar = close_day * vol_day
            finite = np.isfinite(dollar)
            sums = np.where(finite, dollar, np.float32(0.0)).sum(axis=0, dtype=np.float32)
            counts = finite.sum(axis=0)
            out[i] = np.where(counts > 0, sums, np.float32(np.nan))
            del close_day, vol_day, dollar, finite, sums, counts
            if i % 5 == 0:
                gc.collect()
        dollar_volume = pd.DataFrame(out, index=day_values, columns=columns, dtype=np.float32)
    turnover_lag1 = dollar_volume.shift(1)
    turnover_lookback30 = turnover_lag1.rolling(30, min_periods=1).mean()
    log_dollar_volume = np.log1p(turnover_lookback30.where(turnover_lookback30 > 0.0))
    tradable_mask = _daily_tradable_mask(data_ctx, groups, day_values, columns)
    return _cross_section_rank_2d(log_dollar_volume, mask=tradable_mask)


def _window_field(
    name: str,
    *,
    data_ctx: dict[str, pd.DataFrame],
    day: pd.Timestamp,
    full_day_index: pd.Index,
    index: pd.Index,
    daily_cache: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    close_day = data_ctx["close"].loc[full_day_index]
    if name in data_ctx:
        return data_ctx[name].loc[index].reindex(columns=close_day.columns)
    if name == "price_range_pct":
        return (data_ctx["high"].loc[index] - data_ctx["low"].loc[index]) / (data_ctx["open"].loc[index] + EPS)
    if name == "returns":
        return _intraday_return_window(close_day).loc[index]
    if name == "return_abs":
        return _intraday_return_window(close_day).loc[index].abs()
    if name == "money_flow":
        typical = (data_ctx["high"].loc[index] + data_ctx["low"].loc[index] + data_ctx["close"].loc[index]) / 3.0
        return typical * data_ctx["volume"].loc[index]
    if name == "volume_intensity":
        volume_day = data_ctx["volume"].loc[full_day_index]
        daily_mean = volume_day.mean(axis=0, skipna=True)
        return data_ctx["volume"].loc[index] / (daily_mean + EPS)
    if name == "market_vol_intensity":
        ret_day = _intraday_return_window(close_day).abs()
        market_vol = ret_day.mean(axis=1, skipna=True).loc[index]
        return pd.DataFrame(
            np.repeat(market_vol.to_numpy(dtype=np.float32)[:, None], close_day.shape[1], axis=1),
            index=index,
            columns=close_day.columns,
        )
    if name == "rv_20d":
        rv20 = daily_cache.setdefault("rv_20d", _daily_rv20(data_ctx["close"]))
        return _frame_like(rv20.loc[day], index)
    if name == "path_efficiency":
        path_eff = daily_cache.setdefault("path_efficiency", _daily_path_efficiency(data_ctx["close"]))
        return _frame_like(path_eff.loc[day], index)
    if name == "dollar_volume_rank":
        dollar_rank = daily_cache.setdefault("dollar_volume_rank", _daily_dollar_volume_rank(data_ctx))
        return _frame_like(dollar_rank.loc[day], index)
    if name == "relative_strength_btc_5d":
        rel_strength = daily_cache.setdefault("relative_strength_btc_5d", _daily_relative_strength_btc_5d(data_ctx["close"]))
        return _frame_like(rel_strength.loc[day], index)
    raise KeyError(name)


def _calc_daily_base(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    base = config["base"]
    if base.get("op_name") == "group_dispersion" and base.get("a_name") == "money_flow" and int(base.get("lag", 0)) == 0:
        if base.get("mask_name") == "return_abs":
            return _calc_group_dispersion_money_flow_return_abs(data_ctx, config)
        if base.get("mask_name") == "dollar_volume_rank":
            return _calc_group_dispersion_dollar_rank(data_ctx, config)

    close = data_ctx["close"]
    day_index = close.index.normalize()
    op = OP_DISPATCH[base["op_name"]]
    daily_cache: dict[str, pd.DataFrame] = {}
    rows = []
    dates = []

    positions_by_day = pd.Series(np.arange(len(close.index)), index=close.index).groupby(day_index, sort=True)
    for day, positions in positions_by_day:
        full_day_index = close.index[positions.to_numpy()]
        start, end = _window_bounds(len(full_day_index), base["window"], base["slice_value"])
        if end <= start:
            continue
        idx = full_day_index[start:end]
        a = _window_field(base["a_name"], data_ctx=data_ctx, day=day, full_day_index=full_day_index, index=idx, daily_cache=daily_cache)
        group_ops = {"group_dispersion", "group_early_late_diff", "group_first_last_diff", "group_skew"}
        if base["op_name"] in group_ops:
            if base["op_name"] == "group_skew":
                b = _window_field(base["b_name"], data_ctx=data_ctx, day=day, full_day_index=full_day_index, index=idx, daily_cache=daily_cache)
                lag = int(base["lag"])
                if lag:
                    b = b.shift(lag)
            else:
                # 这些 group 算子只依赖 a 和 mask；b 仍保留在配置里以兼容现有 schema。
                b = None
        else:
            b = _window_field(base["b_name"], data_ctx=data_ctx, day=day, full_day_index=full_day_index, index=idx, daily_cache=daily_cache)
            lag = int(base["lag"])
            if lag:
                b = b.shift(lag)
        if base["mask_rule"] == "none":
            mask = pd.DataFrame(True, index=idx, columns=a.columns)
        else:
            mask_field = _window_field(base["mask_name"], data_ctx=data_ctx, day=day, full_day_index=full_day_index, index=idx, daily_cache=daily_cache)
            mask = _mask_from_rule(mask_field, base["mask_rule"])
        if base["op_name"] in group_ops:
            rows.append(op(a, b, mask, int(base["group_count"])))
        else:
            rows.append(op(a, b, mask))
        dates.append(day)

    if not rows:
        return pd.DataFrame(index=pd.Index([], name=close.index.name), columns=close.columns, dtype=np.float32)
    return pd.DataFrame(rows, index=pd.Index(dates), columns=close.columns, dtype=np.float32)


def calc_gp_barra_factor(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    daily = _calc_daily_base(data_ctx, config)

    if config.get("cs") == "cs_zscore":
        daily = _cs_zscore(daily)
    elif config.get("cs") not in (None, "none"):
        raise ValueError(f"unsupported cs op: {config.get('cs')!r}")

    ts = config.get("ts")
    if ts and ts.get("op") == "ts_decay":
        daily = _ts_decay(daily, int(ts["window"]))
    elif ts and ts.get("op") not in (None, "none"):
        raise ValueError(f"unsupported ts op: {ts.get('op')!r}")

    if float(config.get("direction", 1.0)) < 0.0:
        daily = -daily

    shifted = daily.shift(1)
    day_pos = shifted.index.get_indexer(close.index.normalize())
    daily_values = shifted.to_numpy(dtype=np.float32, copy=False)
    n_rows, n_cols = len(close.index), len(close.columns)
    if daily_values.shape[0] == 0:
        out = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    else:
        # 用 clip 后的索引一次性 gather 直接得到输出数组，再把无效行置 NaN，
        # 省掉 out[valid] = daily_values[day_pos[valid]] 那份 ≈ 整张输出的临时数组。
        clipped = np.where(day_pos >= 0, day_pos, 0)
        out = daily_values[clipped]
        invalid = day_pos < 0
        if invalid.any():
            out[invalid] = np.float32(np.nan)
    del daily, shifted, daily_values
    np.nan_to_num(out, copy=False, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def calc_factor(data_ctx):
    return calc_gp_barra_factor(data_ctx, CONFIG)
