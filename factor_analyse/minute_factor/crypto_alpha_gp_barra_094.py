"""crypto_alpha_gp_barra_094 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_gp_barra_094.py（原 1 分钟线 GP-barra DSL 版本，
      引擎与 gp_barra_001 完全相同，仅 CONFIG 不同）。
公式: 每日以 slice_value=0.3 为中心取 120 分钟窗口（5m 口径 24 根 bar，约
      06:10–08:05 UTC），在窗口内按 funding 的 high_0.3 分位掩码筛选 bar，
      计算 ratio_mean = mean(money_flow) / mean(path_efficiency)，再逐日截面
      cs_zscore，20 日 ts_decay(EMA)，最后取负。
      money_flow = typical_price * volume，typical_price=(high+low+close)/3；
      path_efficiency = |日收益| / 当日 |bar 收益| 路径长（日度常量，广播进窗口）。
可得性: funding 为日级信息，由框架按 UTC 日广播到 5m 网格（日 D 的 bar 携带
      日 D 值），仅聚合进日 D 输出；日 D 指标只用日 D 当天数据，输出日期即日 D；
      原版末尾 daily.shift(1) 广播到分钟是分钟级回测的可用性写法，本框架 D+1
      开盘执行天然覆盖，故去除 shift。
字段映射: funding→本地 5m 模式同名日度广播字段；money_flow/path_efficiency 内联；
      tradable_mask 不涉及。
已知差异 vs 原版: (1) 分钟窗口 120→24 根 5m bar（÷5），窗口起止最多 1 根 bar
      取整差；(2) funding 在窗口内为日度常量，掩码对常数列按 method="first" 退化为
      位置秩：high_0.3 等价于保留窗口最后 30% 的 bar（funding 当日有限的列），
      原库若 funding 为事件级分钟序列则秩口径略有不同；(3) 日内收益以 5m bar 计。
warmup 推算: 原 30*1440 分钟 = 30 自然日 → ceil(30)+2 = 32 天；最长链为窗口内
      计算（当日）+ ts_decay(EMA)，32 天充足。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-8

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_barra_094",
    "author": "wesleywu",
    "level": "daily",
    "category": "gp_barra",
    "description": "negative cs_zscore of morning-window ratio_mean(money_flow, "
                   "path_efficiency) masked by high funding bars, 20d ts_decay, "
                   "from 5m bars with daily-broadcast funding",
}

SETTING = {
    "data_needed": ["high", "low", "close", "volume", "funding"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 32,
    "preprocessing": "none",
    "params": {
        "a_name": "money_flow",
        "b_name": "path_efficiency",
        "op_name": "ratio_mean",
        "window_bars": 24,  # 120 min / 5
        "slice_value": 0.3,
        "mask_name": "funding",
        "mask_rule": "high_0.3",
        "lag_bars": 0,
        "cs": "cs_zscore",
        "ts_decay_window_days": 20,
        "direction": -1.0,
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


OP_DISPATCH = {
    "ratio_mean": _ratio_mean,
    "ratio_std": _ratio_std,
    "cov": _cov,
    "slope": _slope,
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
        },
        "cs": p["cs"],
        "ts": {"op": "ts_decay", "window": p["ts_decay_window_days"]},
        "direction": p["direction"],
    }
    return calc_gp_barra_factor(data_ctx, config)
