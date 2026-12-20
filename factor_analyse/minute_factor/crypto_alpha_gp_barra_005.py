"""crypto_alpha_gp_barra_005 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_gp_barra_005.py（原 1 分钟线 GP-barra DSL 版本）。
公式: 每日以 slice_value=0.3 为中心取 120 分钟窗口（5m 口径 24 根 bar，约
      06:10–08:05 UTC），在窗口内按 price_range_pct 的 high_0.7 分位掩码筛选
      bar，按 relative_strength_btc_5d（个股 5 日收益和 − BTC 5 日收益和，日度
      常量）排序有效样本并等分 4 组，对 a=return_abs 求各组均值，输出
      |gm[-1]-gm[0]| / sum(|diff(gm)|)（group_path_length），再做 20 日
      ts_decay(EMA)。方向为正（原版 direction=1.0）。
可得性: 日 D 指标只用 <= 日 D 的数据（relative_strength_btc_5d 由日频收盘
      序列滚动 5 日求和，含日 D）；输出日期即日 D；原版末尾 daily.shift(1)
      广播到分钟是分钟级回测的可用性写法，本框架 D+1 开盘执行天然覆盖，故去除
      shift。BTC 列缺失时输出全 NaN（保留原版语义）。
字段映射: open/high/low/close 直接使用本地 5m klines 同名字段；
      price_range_pct=(high-low)/(open+eps) 与 return_abs 内联；tradable_mask
      不涉及。
已知差异 vs 原版: (1) 分钟窗口 120→24 根 5m bar（÷5），窗口起止最多 1 根
      bar 取整差；(2) relative_strength_btc_5d 在日度窗口内为常量，b 排序按
      时间次序 tie-break（与原版一致，复刻 b + position*1e-6 的 float32 键）；
      (3) 日度收盘取日 D 最后一根 5m bar（23:55），与 1m 的 23:59 口径微差。
warmup 推算: 原 30*1440 分钟 = 30 自然日 → ceil(30)+2 = 32 天；最长链
      relative_strength_btc_5d = 日收益 pct_change + 5 日滚动（min_periods=3）
      仅需 6 天，32 天充足。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-8

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_barra_005",
    "author": "wesleywu",
    "level": "daily",
    "category": "gp_barra",
    "description": "morning-window group_path_length of return_abs ordered by "
                   "relative_strength_btc_5d (4 groups), masked by high "
                   "price_range_pct bars, 20d ts_decay, from 5m bars",
}

SETTING = {
    "data_needed": ["open", "high", "low", "close"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 32,
    "preprocessing": "none",
    "params": {
        "a_name": "return_abs",
        "b_name": "relative_strength_btc_5d",
        "op_name": "group_path_length",
        "window_bars": 24,  # 120 min / 5
        "slice_value": 0.3,
        "mask_name": "price_range_pct",
        "mask_rule": "high_0.7",
        "lag_bars": 0,
        "group_count": 4,
        "cs": "none",
        "ts_decay_window_days": 20,
        "direction": 1.0,
    },
    "factor_direction": 1,
}


def _replace_inf(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], np.nan)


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


def _daily_relative_strength_btc_5d(close: pd.DataFrame) -> pd.DataFrame:
    """Daily relative strength vs BTC over 5 days: sum(asset_ret_5d) - sum(btc_ret_5d)."""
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
    valid = np.isfinite(mask_data)
    if rule == "none":
        return valid
    direction, quantile_text = rule.split("_", 1)
    quantile = float(quantile_text)
    ranks = mask_data.rank(axis=0, method="first", pct=False, na_option="bottom")
    n_valid = valid.sum(axis=0).replace(0, np.nan)
    rank_norm = (ranks - 1.0).div(n_valid - 1.0 + EPS, axis=1)
    if direction == "high":
        mask = rank_norm >= (1.0 - quantile)
    elif direction == "low":
        mask = rank_norm <= quantile
    else:
        raise ValueError(f"unsupported mask rule: {rule!r}")
    return mask & valid


def _group_path_length(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame, group_count: int) -> pd.Series:
    """Sort each column's valid samples by B, split into equal-count buckets,
    compute mean of A within each bucket, then return |net displacement| / total path length.

    Mirrors the GP ``group_path_length`` operator:
    group_path_length(A=return_abs, B=relative_strength_btc_5d, w=120, groups=4, ...).
    """
    a_values = a.to_numpy(dtype=np.float32, copy=False)
    b_values = b.to_numpy(dtype=np.float32, copy=False)
    mask_arr = mask.to_numpy(dtype=bool, copy=False)
    path_lengths = _group_path_length_array(a_values, b_values, mask_arr, int(group_count))
    return pd.Series(path_lengths, index=a.columns, dtype=np.float32)


def _group_path_length_array(a_values: np.ndarray, b_values: np.ndarray, mask: np.ndarray, group_count: int) -> np.ndarray:
    T, N = a_values.shape
    out = np.full(N, np.nan, dtype=np.float32)
    g = max(1, min(int(group_count), T))
    if g < 2:
        return out

    positions = np.arange(T, dtype=np.float32)

    for j in range(N):
        valid = mask[:, j] & np.isfinite(a_values[:, j]) & np.isfinite(b_values[:, j])
        counts = int(valid.sum())
        if counts < 2:
            continue

        # Preserve time order on B ties while keeping B as the dominant sort key.
        key = np.where(valid, b_values[:, j] + positions * np.float32(1e-6), np.float32(np.inf))
        order = np.argsort(key, kind="mergesort")
        a_sorted = a_values[:, j][order]

        group_means = []
        for gi in range(g):
            start = (counts * gi) // g
            end = (counts * (gi + 1)) // g
            if end <= start:
                group_means.append(np.nan)
                continue
            group_means.append(a_sorted[start:end].mean())

        gm = np.array(group_means, dtype=np.float32)
        if not (np.isfinite(gm[0]) and np.isfinite(gm[-1])):
            continue

        net_displacement = np.abs(gm[-1] - gm[0])
        path_length = np.float32(0.0)
        for i in range(1, g):
            if np.isfinite(gm[i]) and np.isfinite(gm[i - 1]):
                path_length += np.abs(gm[i] - gm[i - 1])

        if path_length > EPS:
            out[j] = net_displacement / path_length

    return out


OP_DISPATCH = {
    "group_path_length": _group_path_length,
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
    if name == "returns":
        return _intraday_return_window(close_day).loc[index]
    if name == "return_abs":
        return _intraday_return_window(close_day).loc[index].abs()
    if name == "price_range_pct":
        return (data_ctx["high"].loc[index] - data_ctx["low"].loc[index]) / (data_ctx["open"].loc[index] + EPS)
    if name == "relative_strength_btc_5d":
        rel_strength = daily_cache.setdefault("relative_strength_btc_5d", _daily_relative_strength_btc_5d(data_ctx["close"]))
        return _frame_like(rel_strength.loc[day], index)
    raise KeyError(name)


def _calc_daily_base(data_ctx: dict[str, pd.DataFrame], config: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    day_index = close.index.normalize()
    base = config["base"]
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
        rows.append(op(a, b, mask, int(base["group_count"])))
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

    # 日频框架在 D+1 开盘执行：信号日 = 最后数据日，移除原版的 daily.shift(1)。
    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return _replace_inf(factor)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    config = {
        "base": {
            "a_name": p["a_name"],
            "b_name": p["b_name"],
            "op_name": p["op_name"],
            "window": p["window_bars"],
            "slice_value": p["slice_value"],
            "mask_name": p["mask_name"],
            "mask_rule": p["mask_rule"],
            "lag": p["lag_bars"],
            "group_count": p["group_count"],
        },
        "cs": p["cs"],
        "ts": {"op": "ts_decay", "window": p["ts_decay_window_days"]},
        "direction": p["direction"],
    }
    return calc_gp_barra_factor(data_ctx, config)
