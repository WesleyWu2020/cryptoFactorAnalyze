from __future__ import annotations

import gc

import numpy as np
import pandas as pd


EPS = 1e-8
CHUNK_SIZE = 64

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_barra_003",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "gp_barra_003_money_flow_turnover_rv20_slope",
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
        "b_name": "turnover",
        "op_name": "group_slope",
        "window": 120,
        "slice_value": 0.3,
        "mask_name": "rv_20d",
        "mask_rule": "high_0.8",
        "lag": 0,
        "group_count": 4,
    },
    "cs": "cs_zscore",
    "ts": {"op": "ts_decay", "window": 20},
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


def _group_slope(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame, group_count: int) -> pd.Series:
    values = []
    for col in a.columns:
        valid = mask[col].to_numpy(dtype=bool, copy=False)
        av = a[col].to_numpy(dtype=np.float32, copy=False)
        bv = b[col].to_numpy(dtype=np.float32, copy=False)
        valid = valid & np.isfinite(av) & np.isfinite(bv)
        if int(valid.sum()) < 2:
            values.append(np.float32(np.nan))
            continue
        order = np.argsort(bv[valid], kind="mergesort")
        sorted_a = av[valid][order]
        group_means = []
        n = sorted_a.size
        g = max(1, min(int(group_count), int(n)))
        for gi in range(g):
            start = gi * n // g
            end = (gi + 1) * n // g
            if end > start:
                group_means.append(np.nanmean(sorted_a[start:end], dtype=np.float32))
        gm = np.asarray(group_means, dtype=np.float32)
        finite = np.isfinite(gm)
        if finite.sum() < 2:
            values.append(np.float32(np.nan))
            continue
        x = np.arange(gm.size, dtype=np.float32)[finite]
        y = gm[finite]
        dx = x - x.mean(dtype=np.float32)
        dy = y - y.mean(dtype=np.float32)
        denom = (dx * dx).sum(dtype=np.float32)
        values.append(np.float32((dx * dy).sum(dtype=np.float32) / (denom + np.float32(EPS))))
    return pd.Series(values, index=a.columns, dtype=np.float32)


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
        count = valid.sum(axis=0).astype(np.float32)
        total = np.where(valid, window, np.float32(0.0)).sum(axis=0, dtype=np.float32)
        group_means.append(np.where(count > 0, total / (count + np.float32(EPS)), np.float32(np.nan)))
    means = np.stack(group_means, axis=0).astype(np.float32, copy=False)
    n_valid = np.isfinite(means).sum(axis=0)
    out = np.full(means.shape[1], np.nan, dtype=np.float32)
    valid_cols = n_valid >= 2
    if valid_cols.any():
        out[valid_cols] = np.nanstd(means[:, valid_cols], axis=0, ddof=1).astype(np.float32, copy=False)
    return out


def _group_slope_array(a_values: np.ndarray, b_values: np.ndarray, mask: np.ndarray, group_count: int) -> np.ndarray:
    out = np.full(a_values.shape[1], np.nan, dtype=np.float32)
    g_requested = max(1, int(group_count))
    for j in range(a_values.shape[1]):
        valid = mask[:, j] & np.isfinite(a_values[:, j]) & np.isfinite(b_values[:, j])
        n = int(valid.sum())
        if n < 2:
            continue
        av = a_values[valid, j]
        bv = b_values[valid, j]
        order = np.argsort(bv, kind="mergesort")
        sorted_a = av[order]
        g = min(g_requested, n)
        means = np.empty(g, dtype=np.float32)
        for gi in range(g):
            start = gi * n // g
            end = (gi + 1) * n // g
            means[gi] = np.nanmean(sorted_a[start:end], dtype=np.float32) if end > start else np.float32(np.nan)
        finite = np.isfinite(means)
        if finite.sum() < 2:
            continue
        x = np.arange(g, dtype=np.float32)[finite]
        y = means[finite]
        dx = x - x.mean(dtype=np.float32)
        dy = y - y.mean(dtype=np.float32)
        denom = (dx * dx).sum(dtype=np.float32)
        out[j] = np.float32((dx * dy).sum(dtype=np.float32) / (denom + np.float32(EPS)))
    return out


def _calc_group_slope_money_flow_turnover_rv20(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    columns = close.columns
    day_values, day_groups = _day_groups(close.index)
    rv20 = _daily_rv20(close)
    daily_out = np.full((len(day_values), len(columns)), np.nan, dtype=np.float32)
    col_positions = {col: i for i, col in enumerate(columns)}
    base = config["base"]

    high_df = data_ctx["high"]
    low_df = data_ctx["low"]
    close_df = close
    vol_df = data_ctx["volume"]
    turnover_df = data_ctx["turnover"]

    for day_i, (day, positions) in enumerate(zip(day_values, day_groups)):
        start, end = _window_bounds(len(positions), base["window"], base["slice_value"])
        if end <= start or day not in rv20.index:
            continue
        row_pos = positions[start:end]
        rv_row = rv20.loc[day]
        for cols in _chunk_columns(columns):
            out_idx = [col_positions[col] for col in cols]
            col_pos = np.asarray(out_idx, dtype=np.int64)
            high_values = high_df.iloc[row_pos, col_pos].to_numpy(dtype=np.float32, copy=False)
            low_values = low_df.iloc[row_pos, col_pos].to_numpy(dtype=np.float32, copy=False)
            close_values = close_df.iloc[row_pos, col_pos].to_numpy(dtype=np.float32, copy=False)
            volume_values = vol_df.iloc[row_pos, col_pos].to_numpy(dtype=np.float32, copy=False)
            turnover_values = turnover_df.iloc[row_pos, col_pos].to_numpy(dtype=np.float32, copy=False)
            typical = (high_values + low_values + close_values) / np.float32(3.0)
            money_flow = typical * volume_values
            mask = _constant_window_mask_from_rule(rv_row.loc[cols], money_flow.shape[0], base["mask_rule"])
            daily_out[day_i, out_idx] = _group_slope_array(
                money_flow,
                turnover_values,
                mask,
                int(base["group_count"]),
            )
            del high_values, low_values, close_values, volume_values, turnover_values, typical, money_flow, mask
        del rv_row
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

OP_DISPATCH = {
    "ratio_mean": _ratio_mean,
    "ratio_std": _ratio_std,
    "cov": _cov,
    "slope": _slope,
    "group_dispersion": _group_dispersion,
    "group_slope": _group_slope,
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
    raise KeyError(name)


def _calc_daily_base_generic(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    base = config["base"]
    if (
        base.get("op_name") == "group_dispersion"
        and base.get("a_name") == "money_flow"
        and base.get("mask_name") == "dollar_volume_rank"
        and int(base.get("lag", 0)) == 0
    ):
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
        b = _window_field(base["b_name"], data_ctx=data_ctx, day=day, full_day_index=full_day_index, index=idx, daily_cache=daily_cache)
        lag = int(base["lag"])
        if lag:
            b = b.shift(lag)
        if base["mask_rule"] == "none":
            mask = pd.DataFrame(True, index=idx, columns=a.columns)
        else:
            mask_field = _window_field(base["mask_name"], data_ctx=data_ctx, day=day, full_day_index=full_day_index, index=idx, daily_cache=daily_cache)
            mask = _mask_from_rule(mask_field, base["mask_rule"])
        if base["op_name"] in ("group_dispersion", "group_slope"):
            rows.append(op(a, b, mask, int(base["group_count"])))
        else:
            rows.append(op(a, b, mask))
        dates.append(day)

    if not rows:
        return pd.DataFrame(index=pd.Index([], name=close.index.name), columns=close.columns, dtype=np.float32)
    return pd.DataFrame(rows, index=pd.Index(dates), columns=close.columns, dtype=np.float32)




def _calc_daily_base(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    base = config["base"]
    if (
        base.get("op_name") == "group_slope"
        and base.get("a_name") == "money_flow"
        and base.get("b_name") == "turnover"
        and base.get("mask_name") == "rv_20d"
        and base.get("mask_rule") == "high_0.8"
        and int(base.get("lag", 0)) == 0
    ):
        return _calc_group_slope_money_flow_turnover_rv20(data_ctx, config)
    return _calc_daily_base_generic(data_ctx, config)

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
