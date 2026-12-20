"""crypto_alpha_ppo_6_123_20260706165517 — 本地 5m 数据版。

来源: reference/unsubmit/crypto_alpha_ppo_6_123_20260706165517.py
      （PPO v17 seed123 参考池等权集成，ensemble direction +1，原
      level="minutes" 为日度指标广播到分钟）。
公式: factor = 0.01 * (price_range_pct + EMA40(volume_energy_divergence_20d)
      + cum_return + volume_energy_divergence_20d
      + realized_skew_liquidity_gated_20d + price_peak_minutes_120d
      + cum_return*rv_20d_resid_style + zscore(us_asia_spread_20d.shift(40))
      + 5.0*us_asia_mom_reversal_spread_20d)；各子因子口径逐行复刻原版
      （日收益 clip[-0.5,5] 累乘、日内振幅突增孤立 bar 计数 120 日滚动和
      min60 取负、成交量加权 rel-vwap 排序积分差 20 日均值、美东
      09:30-16:00 与 19:00-03:00 session 对数收益差 20 日均值、rv_20d 对
      [dollar_volume_rank, rv_ratio_5_20] 截面残差、dollar-volume 多窗收敛
      门控的偏度 zscore）。
可得性: 日 D 指标用日 D 全天 5m 数据，输出日 = 数据最后一日 D；框架 D+1
      开盘执行。原版所有日度分量末尾统一的 shift(1)（含 turnover_lag1）是
      分钟级回测的可用性写法，日频框架下由执行延迟天然覆盖，统一去除
      （README 规则 1，与 factor_analyse/unsubmit/ppo_8 的既定改写一致）；
      公式内部的 us_asia_spread shift(40) 为刻意滞后参考，予以保留。
      原版"日度值广播回分钟索引"按 README 规则 1-2 收敛为直接输出日频宽表。
      日内回看（峰值检测、session 首末收盘价）用 numpy 切片实现，日 D 出值、
      D+1 执行，不构成未来函数。
字段映射: open/high/low/close/volume 直接使用本地 5m klines 同名字段；
      turnover → quote_volume（dollar_volume_rank 的 30 日成交额均值）；
      dollar_volume_convergence 分量沿用原版行内 close*volume 口径；
      tradable_mask 删除，掩码退化为"当日 last close 非 NaN"（原版
      tradable_mask 缺失时的回退口径 ref.notna()）。
已知差异: 日内统计基于 288 根 5m bar（原版 1440 根 1m bar），峰值计数、
      vwap 积分与 session 首末点粒度变粗；美东 session 判定沿用原时区与边界；
      输出 dtype 为 float64（原版 float32）。
warmup 计算: 原 WARMUP_DAYS=180 → ceil(180*1440/1440) + 2 = 182 自然日；
      最长链路 price_peak_minutes_120d 需 120 日（min60 第 59 天起有值），
      us_asia shift(40) 叠加 20 日均值于第 59 天起有值，182 日充足。
"""
import numpy as np
import pandas as pd

TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_ppo_6_123_20260706165517",
    "author": "wesleywu",
    "level": "daily",
    "category": "ensemble",
    "description": "PPO v17 seed123 equal-weight (0.01) ensemble of cum_return, "
                   "price_range, volume-energy-divergence, liquidity-gated skew, "
                   "price-peak-minutes-120d, rv-style-residual and US-Asia "
                   "spread terms, daily aggregates from 5m bars",
}

SETTING = {
    "data_needed": ["open", "high", "low", "close", "volume", "quote_volume"],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 182,
    "preprocessing": "none",
    "params": {
        "eps": 1e-12,
        "ret_clip": (-0.5, 5.0),
        "rv_short_window": 5,
        "rv_short_min_periods": 3,
        "rv_long_window": 20,
        "rv_long_min_periods": 8,
        "turnover_mean_window": 30,
        "peak_window_days": 120,
        "peak_min_periods": 60,
        "volume_energy_window_days": 20,
        "us_asia_window_days": 20,
        "convergence_windows": (1, 5, 20),
        "convergence_decay": 0.3,
        "skew_window": 20,
        "skew_min_periods": 10,
        "volume_energy_ema_window": 40,
        "us_asia_ref_lag_days": 40,
        "ensemble_scale": 0.01,
        "us_asia_weight": 5.0,
    },
    "factor_direction": 1,
}


def _to_new_york_index(index: pd.Index) -> pd.DatetimeIndex:
    dt_index = pd.DatetimeIndex(index)
    if dt_index.tz is None:
        dt_index = dt_index.tz_localize("UTC")
    else:
        dt_index = dt_index.tz_convert("UTC")
    return dt_index.tz_convert("America/New_York")


def _day_groups(index: pd.Index) -> list[tuple[pd.Timestamp, np.ndarray]]:
    dt_index = pd.DatetimeIndex(index)
    day_index = dt_index.normalize()
    positions = pd.Series(np.arange(len(dt_index), dtype=np.int64), index=dt_index)
    return [
        (day, group.to_numpy(dtype=np.int64, copy=False))
        for day, group in positions.groupby(day_index, sort=True)
    ]


def _day_first(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(pd.DatetimeIndex(frame.index).normalize()).first()


def _day_last(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(pd.DatetimeIndex(frame.index).normalize()).last()


def _day_sum(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(pd.DatetimeIndex(frame.index).normalize()).sum(min_count=1)


def _day_max(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(pd.DatetimeIndex(frame.index).normalize()).max()


def _day_min(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(pd.DatetimeIndex(frame.index).normalize()).min()


def _cross_section_rank(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64, copy=False)
    mask_arr = mask.reindex(index=frame.index, columns=frame.columns).fillna(False).to_numpy(dtype=bool, copy=False)
    out = np.full(values.shape, np.nan, dtype=np.float64)

    for row in range(values.shape[0]):
        valid = mask_arr[row] & np.isfinite(values[row])
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        order = np.argsort(values[row, idx], kind="mergesort")
        ranks = np.empty(idx.size, dtype=np.float64)
        ranks[order] = (np.arange(idx.size, dtype=np.float64) + 1.0) / float(idx.size)
        out[row, idx] = ranks

    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def _cross_section_zscore(frame: pd.DataFrame, mask: pd.DataFrame, eps: float) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64, copy=False)
    mask_arr = mask.reindex(index=frame.index, columns=frame.columns).fillna(False).to_numpy(dtype=bool, copy=False)
    out = np.full(values.shape, np.nan, dtype=np.float64)

    for row in range(values.shape[0]):
        valid = mask_arr[row] & np.isfinite(values[row])
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        row_values = values[row, idx]
        std = float(np.std(row_values))
        if std <= eps:
            continue
        mean = float(np.mean(row_values))
        out[row, idx] = (row_values - mean) / std

    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def _style_residualize(
    values: pd.DataFrame,
    controls: list[pd.DataFrame],
    mask: pd.DataFrame,
) -> pd.DataFrame:
    if not controls:
        return pd.DataFrame(np.nan, index=values.index, columns=values.columns, dtype=np.float64)

    y_arr = values.to_numpy(dtype=np.float64, copy=False)
    control_arrs = [
        control.reindex(index=values.index, columns=values.columns).to_numpy(dtype=np.float64, copy=False)
        for control in controls
    ]
    mask_arr = mask.reindex(index=values.index, columns=values.columns).fillna(False).to_numpy(dtype=bool, copy=False)
    # DataFrame.to_numpy(copy=False) may expose a read-only view under pandas
    # copy-on-write. Residual values are filled in place, so own the array.
    out_arr = np.full(y_arr.shape, np.nan, dtype=np.float64)

    for row in range(len(values.index)):
        valid = mask_arr[row] & np.isfinite(y_arr[row])
        for control_arr in control_arrs:
            valid &= np.isfinite(control_arr[row])
        idx = np.flatnonzero(valid)
        if idx.size < len(control_arrs) + 2:
            continue

        x = np.column_stack(
            [
                np.ones(idx.size, dtype=np.float64),
                *[control_arr[row, idx] for control_arr in control_arrs],
            ]
        )
        beta, *_ = np.linalg.lstsq(x, y_arr[row, idx], rcond=None)
        out_arr[row, idx] = y_arr[row, idx] - x @ beta

    return pd.DataFrame(out_arr, index=values.index, columns=values.columns)


def _rolling_skew(values: pd.DataFrame, window: int, min_periods: int, eps: float) -> pd.DataFrame:
    arr = values.to_numpy(dtype=np.float64, copy=False)
    out = np.full(arr.shape, np.nan, dtype=np.float64)

    for row in range(arr.shape[0]):
        start = max(0, row - int(window) + 1)
        block = arr[start:row + 1]
        valid = np.isfinite(block)
        n = valid.sum(axis=0)
        enough = n >= int(min_periods)
        if not np.any(enough):
            continue
        safe = np.where(valid, block, 0.0)
        mean = safe.sum(axis=0) / np.maximum(n, 1)
        centered = np.where(valid, block - mean, 0.0)
        m2 = (centered * centered).sum(axis=0) / np.maximum(n, 1)
        m3 = (centered ** 3).sum(axis=0) / np.maximum(n, 1)
        std3 = m2 ** 1.5
        ok = enough & (std3 > eps)
        out[row, ok] = m3[ok] / std3[ok]

    return pd.DataFrame(out, index=values.index, columns=values.columns)


def _rolling_convergence(values: pd.DataFrame, windows: tuple, decay: float) -> pd.DataFrame:
    df = pd.DataFrame(values.to_numpy(dtype=np.float64, copy=False), index=values.index, columns=values.columns)
    weights = np.array([np.exp(-decay * i) for i in range(len(windows))], dtype=np.float64)
    weights /= weights.sum()
    mas = [
        df.rolling(window, min_periods=window).mean().to_numpy(dtype=np.float64, copy=False)
        for window in windows
    ]
    stack = np.stack(mas, axis=0)
    valid = np.isfinite(stack)
    w = weights[:, None, None]
    valid_w_sum = np.where(valid, w, 0.0).sum(axis=0)
    weighted_sum = np.where(valid, stack * w, 0.0).sum(axis=0)
    mean = np.divide(
        weighted_sum,
        valid_w_sum,
        out=np.full(valid_w_sum.shape, np.nan, dtype=np.float64),
        where=valid_w_sum > 0,
    )
    sq_diff = np.where(valid, (stack - mean) ** 2, 0.0)
    weighted_var = np.divide(
        (sq_diff * w).sum(axis=0),
        valid_w_sum,
        out=np.full(valid_w_sum.shape, np.nan, dtype=np.float64),
        where=valid_w_sum > 0,
    )
    weighted_std = np.sqrt(weighted_var)
    out = np.where(valid.all(axis=0), -np.log1p(weighted_std), np.nan)
    return pd.DataFrame(out, index=values.index, columns=values.columns)


def _rolling_ema_operator(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    window = int(window)
    alpha = 1.0 - 2.0 / (1.0 + window)
    weights = alpha ** np.arange(window, 0, -1, dtype=np.float64)
    weights /= weights.sum()

    arr = frame.to_numpy(dtype=np.float64, copy=False)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    for row in range(window - 1, arr.shape[0]):
        block = arr[row - window + 1:row + 1]
        valid = np.isfinite(block).all(axis=0)
        if np.any(valid):
            out[row, valid] = (block[:, valid] * weights[:, None]).sum(axis=0)
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def _rowwise_price_peak_minutes(
    minute_high: np.ndarray,
    minute_low: np.ndarray,
    minute_close: np.ndarray,
    eps: float,
) -> np.ndarray:
    amplitude = (minute_high - minute_low) / (minute_close + eps)
    valid = (
        np.isfinite(amplitude)
        & np.isfinite(minute_close)
        & (minute_close > 0.0)
        & (minute_high >= minute_low)
    )
    amplitude = np.where(valid, amplitude, np.nan)
    amp_valid = np.isfinite(amplitude)
    count = amp_valid.sum(axis=0)
    safe = np.where(amp_valid, amplitude, 0.0)
    mean = safe.sum(axis=0) / np.maximum(count, 1)
    centered = np.where(amp_valid, amplitude - mean, 0.0)
    std = np.sqrt((centered * centered).sum(axis=0) / np.maximum(count, 1))
    jump = amplitude > std[None, :]
    prev_jump = np.zeros_like(jump, dtype=bool)
    next_jump = np.zeros_like(jump, dtype=bool)
    prev_jump[1:] = jump[:-1]
    next_jump[:-1] = jump[1:]
    peak = jump & ~(prev_jump & next_jump)
    peak = np.where(amp_valid, peak, False)
    return peak.astype(np.float64).sum(axis=0)


def _rowwise_volume_energy_divergence(
    minute_close: np.ndarray,
    minute_volume: np.ndarray,
    eps: float,
) -> np.ndarray:
    turnover = minute_close * minute_volume
    valid_close = np.isfinite(minute_close) & (minute_close > 0.0)
    has_close = valid_close.any(axis=0)
    last_idx = minute_close.shape[0] - 1 - np.argmax(valid_close[::-1], axis=0)
    daily_close = np.full(minute_close.shape[1], np.nan, dtype=np.float64)
    cols = np.arange(minute_close.shape[1])
    daily_close[has_close] = minute_close[last_idx[has_close], cols[has_close]]

    valid = (
        np.isfinite(minute_volume)
        & (minute_volume > 0.0)
        & np.isfinite(turnover)
        & (turnover > 0.0)
        & np.isfinite(daily_close)[None, :]
        & (daily_close[None, :] > 0.0)
    )
    weight_sum = np.where(valid, minute_volume, 0.0).sum(axis=0)
    count = valid.sum(axis=0)
    out = np.full(minute_close.shape[1], np.nan, dtype=np.float64)
    enough = has_close & (count >= 2) & (weight_sum > 0.0)
    if not np.any(enough):
        return out

    vwap = np.where(valid, turnover / (minute_volume + eps), np.nan)
    rel = np.where(valid, vwap / (daily_close[None, :] + eps) - 1.0, np.nan)
    weights = np.where(valid, minute_volume / (weight_sum[None, :] + eps), 0.0)
    asc_order = np.argsort(np.where(valid, rel, np.inf), axis=0, kind="mergesort")
    asc_weights = np.take_along_axis(weights, asc_order, axis=0)
    desc_weights = asc_weights[::-1]
    positive_integral = np.cumsum(asc_weights, axis=0).sum(axis=0)
    negative_integral = np.cumsum(desc_weights, axis=0).sum(axis=0)
    out[enough] = positive_integral[enough] - negative_integral[enough]
    out[~np.isfinite(out)] = np.nan
    return out


def _rowwise_us_asia_spread(
    minute_close: np.ndarray,
    minute_index: pd.Index,
) -> np.ndarray:
    timestamps = _to_new_york_index(minute_index)
    minute_of_day = timestamps.hour * 60 + timestamps.minute
    us_mask = np.asarray((minute_of_day >= 9 * 60 + 30) & (minute_of_day <= 16 * 60), dtype=bool)
    asia_mask = np.asarray((minute_of_day >= 19 * 60) | (minute_of_day <= 3 * 60), dtype=bool)
    valid_close = np.isfinite(minute_close) & (minute_close > 0.0)
    out = np.full(minute_close.shape[1], np.nan, dtype=np.float64)

    for col in range(minute_close.shape[1]):
        us_valid = np.flatnonzero(us_mask & valid_close[:, col])
        asia_valid = np.flatnonzero(asia_mask & valid_close[:, col])
        if us_valid.size == 0 or asia_valid.size == 0:
            continue
        us_ret = np.log(minute_close[us_valid[-1], col] / minute_close[us_valid[0], col])
        asia_ret = np.log(minute_close[asia_valid[-1], col] / minute_close[asia_valid[0], col])
        spread = us_ret - asia_ret
        if np.isfinite(spread):
            out[col] = spread

    return out


def _daily_intraday_raw(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    eps: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = _day_groups(close.index)
    days = [day for day, _ in groups]
    columns = close.columns
    peak = np.full((len(groups), len(columns)), np.nan, dtype=np.float64)
    volume_energy = np.full_like(peak, np.nan)
    us_asia = np.full_like(peak, np.nan)

    for row, (_, positions) in enumerate(groups):
        close_block = close.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        high_block = high.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        low_block = low.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        volume_block = volume.iloc[positions].to_numpy(dtype=np.float64, copy=False)

        peak[row] = _rowwise_price_peak_minutes(high_block, low_block, close_block, eps)
        volume_energy[row] = _rowwise_volume_energy_divergence(close_block, volume_block, eps)
        us_asia[row] = _rowwise_us_asia_spread(close_block, close.index[positions])

    day_index = pd.Index(days)
    return (
        pd.DataFrame(peak, index=day_index, columns=columns),
        pd.DataFrame(volume_energy, index=day_index, columns=columns),
        pd.DataFrame(us_asia, index=day_index, columns=columns),
    )


def _daily_components(data_ctx: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    p = SETTING["params"]
    eps = p["eps"]
    close = data_ctx["close"].astype("float64")
    open_ = data_ctx["open"].astype("float64")
    high = data_ctx["high"].astype("float64")
    low = data_ctx["low"].astype("float64")
    volume = data_ctx["volume"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")

    daily_open = _day_first(open_)
    daily_close = _day_last(close)
    daily_high = _day_max(high)
    daily_low = _day_min(low)
    daily_turnover = _day_sum(quote_volume)
    daily_dollar_volume = _day_sum(close * volume).reindex(index=daily_close.index, columns=daily_close.columns)
    # tradable_mask dropped: NaN-only mask (original's no-tradable fallback).
    daily_valid_mask = daily_close.notna()

    daily_ret = daily_close / (daily_close.shift(1) + eps) - 1.0
    daily_ret.iloc[0, :] = np.nan
    daily_ret = daily_ret.clip(lower=p["ret_clip"][0], upper=p["ret_clip"][1])

    ret_arr = daily_ret.to_numpy(dtype=np.float64, copy=False)
    cum_return = np.cumprod(np.where(np.isfinite(ret_arr), 1.0 + ret_arr, 1.0), axis=0)
    cum_return = pd.DataFrame(cum_return, index=daily_close.index, columns=daily_close.columns)

    price_range_pct = (daily_high - daily_low) / (daily_open + eps)
    price_range_pct = price_range_pct.replace([np.inf, -np.inf], np.nan)

    rv_5d = daily_ret.rolling(p["rv_short_window"], min_periods=p["rv_short_min_periods"]).std(ddof=0)
    rv_20d = daily_ret.rolling(p["rv_long_window"], min_periods=p["rv_long_min_periods"]).std(ddof=0)
    rv_ratio_5_20 = rv_5d / (rv_20d + eps)

    # Availability shift(1) on the turnover mean removed (executes at D+1 open).
    turnover_mean30 = daily_turnover.rolling(p["turnover_mean_window"], min_periods=1).mean()
    dollar_volume_rank = _cross_section_rank(
        np.log1p(turnover_mean30.where(turnover_mean30 > 0.0)),
        daily_valid_mask,
    )
    rv_20d_resid_style = _style_residualize(
        rv_20d.replace([np.inf, -np.inf], np.nan),
        [dollar_volume_rank, rv_ratio_5_20.replace([np.inf, -np.inf], np.nan)],
        daily_valid_mask,
    )

    peak_raw, volume_energy_raw, us_asia_raw = _daily_intraday_raw(high, low, close, volume, eps)
    # Trailing availability shift(1) removed on all daily sub-features.
    price_peak_minutes_120d = -peak_raw.rolling(p["peak_window_days"], min_periods=p["peak_min_periods"]).sum()
    volume_energy_divergence_20d = volume_energy_raw.rolling(
        p["volume_energy_window_days"], min_periods=p["volume_energy_window_days"]
    ).mean()
    us_asia_mom_reversal_spread_20d = us_asia_raw.rolling(
        p["us_asia_window_days"], min_periods=p["us_asia_window_days"]
    ).mean()

    dollar_volume_convergence_20d = _rolling_convergence(
        daily_dollar_volume, p["convergence_windows"], p["convergence_decay"]
    )
    skew_20d = _rolling_skew(daily_ret, p["skew_window"], p["skew_min_periods"], eps)
    convergence_gate = 0.5 + 0.5 * dollar_volume_convergence_20d.rank(axis=1, pct=True)
    realized_skew_liquidity_gated_20d = _cross_section_zscore(skew_20d, daily_valid_mask, eps) * convergence_gate

    return {
        "cum_return": cum_return,
        "price_range_pct": price_range_pct.reindex(index=daily_close.index, columns=daily_close.columns),
        "realized_skew_liquidity_gated_20d": realized_skew_liquidity_gated_20d.reindex(
            index=daily_close.index,
            columns=daily_close.columns,
        ),
        "price_peak_minutes_120d": price_peak_minutes_120d.reindex(index=daily_close.index, columns=daily_close.columns),
        "rv_20d_resid_style": rv_20d_resid_style.reindex(index=daily_close.index, columns=daily_close.columns),
        "volume_energy_divergence_20d": volume_energy_divergence_20d.reindex(
            index=daily_close.index, columns=daily_close.columns
        ),
        "us_asia_mom_reversal_spread_20d": us_asia_mom_reversal_spread_20d.reindex(
            index=daily_close.index,
            columns=daily_close.columns,
        ),
        "daily_valid_mask": daily_valid_mask,
    }


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    components = _daily_components(data_ctx)
    mask = components["daily_valid_mask"]

    volume_energy_ema40 = _rolling_ema_operator(
        components["volume_energy_divergence_20d"], p["volume_energy_ema_window"]
    )
    # Formula-level 40-day lagged reference (not an availability shift): kept.
    ref_us_asia40 = components["us_asia_mom_reversal_spread_20d"].shift(p["us_asia_ref_lag_days"])

    # Reference pool from v17 seed=123, equal weights 0.01 and ensemble direction +1.
    factor_daily = p["ensemble_scale"] * (
        components["price_range_pct"]
        + volume_energy_ema40
        + components["cum_return"]
        + components["volume_energy_divergence_20d"]
        + components["realized_skew_liquidity_gated_20d"]
        + components["price_peak_minutes_120d"]
        + components["cum_return"] * components["rv_20d_resid_style"]
        + _cross_section_zscore(ref_us_asia40, mask, p["eps"])
        + p["us_asia_weight"] * components["us_asia_mom_reversal_spread_20d"]
    )
    factor_daily = factor_daily.where(mask).replace([np.inf, -np.inf], np.nan)

    days = pd.DatetimeIndex(close.index.normalize().unique(), name="date")
    factor = factor_daily.reindex(days)
    factor.index.name, factor.columns.name = "date", None
    return factor.replace([np.inf, -np.inf], np.nan)
