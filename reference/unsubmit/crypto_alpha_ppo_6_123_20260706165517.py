import numpy as np
import pandas as pd
from typing import Optional


TYPE = "regular"

EPS = 1e-12
MINUTES_PER_DAY = 1440
WARMUP_DAYS = 180
WARMUP_BARS = WARMUP_DAYS * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_ppo_6_123_20260706165517",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "ppo_v17_seed123_reference",
    "category": "ensemble",
}

SETTING = {
    "data_needed": [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "turnover",
        "tradable_mask",
    ],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _align_frame(frame: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    if frame.index.equals(ref.index) and frame.columns.equals(ref.columns):
        return frame
    return frame.reindex(index=ref.index, columns=ref.columns)


def _optional_frame(
    data_ctx: dict[str, pd.DataFrame],
    ref: pd.DataFrame,
    *names: str,
) -> Optional[pd.DataFrame]:
    for name in names:
        frame = data_ctx.get(name)
        if frame is not None:
            return _align_frame(frame, ref)
    return None


def _utc_index(index: pd.Index) -> pd.DatetimeIndex:
    dt_index = pd.DatetimeIndex(index)
    if dt_index.tz is None:
        return dt_index.tz_localize("UTC")
    return dt_index.tz_convert("UTC")


def _to_new_york_index(index: pd.Index) -> pd.DatetimeIndex:
    return _utc_index(index).tz_convert("America/New_York")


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


def _daily_tradable_mask(data_ctx: dict[str, pd.DataFrame], ref: pd.DataFrame) -> pd.DataFrame:
    close = data_ctx["close"]
    tradable = _optional_frame(data_ctx, close, "tradable_mask", "tradables", "listed_mask")
    if tradable is None:
        return ref.notna()
    daily = _day_last(tradable).reindex(index=ref.index, columns=ref.columns)
    return daily.fillna(False).astype(bool) & ref.notna()


def _cross_section_rank(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64, copy=False)
    mask_arr = mask.reindex(index=frame.index, columns=frame.columns).fillna(False).to_numpy(dtype=bool, copy=False)
    out = np.full(values.shape, np.nan, dtype=np.float32)

    for row in range(values.shape[0]):
        valid = mask_arr[row] & np.isfinite(values[row])
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        order = np.argsort(values[row, idx], kind="mergesort")
        ranks = np.empty(idx.size, dtype=np.float32)
        ranks[order] = (np.arange(idx.size, dtype=np.float32) + 1.0) / float(idx.size)
        out[row, idx] = ranks

    return pd.DataFrame(out, index=frame.index, columns=frame.columns, dtype=np.float32)


def _cross_section_zscore(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64, copy=False)
    mask_arr = mask.reindex(index=frame.index, columns=frame.columns).fillna(False).to_numpy(dtype=bool, copy=False)
    out = np.full(values.shape, np.nan, dtype=np.float32)

    for row in range(values.shape[0]):
        valid = mask_arr[row] & np.isfinite(values[row])
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        row_values = values[row, idx]
        std = float(np.std(row_values))
        if std <= EPS:
            continue
        mean = float(np.mean(row_values))
        out[row, idx] = ((row_values - mean) / std).astype(np.float32)

    return pd.DataFrame(out, index=frame.index, columns=frame.columns, dtype=np.float32)


def _style_residualize(
    values: pd.DataFrame,
    controls: list[pd.DataFrame],
    mask: pd.DataFrame,
) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=values.index, columns=values.columns, dtype=np.float32)
    if not controls:
        return out

    y_arr = values.to_numpy(dtype=np.float64, copy=False)
    control_arrs = [
        control.reindex(index=values.index, columns=values.columns).to_numpy(dtype=np.float64, copy=False)
        for control in controls
    ]
    mask_arr = mask.reindex(index=values.index, columns=values.columns).fillna(False).to_numpy(dtype=bool, copy=False)
    out_arr = out.to_numpy(dtype=np.float32, copy=False)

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
        out_arr[row, idx] = (y_arr[row, idx] - x @ beta).astype(np.float32)

    return out


def _rolling_skew(values: pd.DataFrame, window: int, min_periods: int) -> pd.DataFrame:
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
        ok = enough & (std3 > EPS)
        out[row, ok] = m3[ok] / std3[ok]

    return pd.DataFrame(out, index=values.index, columns=values.columns, dtype=np.float32)


def _rolling_convergence(values: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(values.to_numpy(dtype=np.float64, copy=False), index=values.index, columns=values.columns)
    windows = (1, 5, 20)
    weights = np.array([np.exp(-0.3 * i) for i in range(len(windows))], dtype=np.float64)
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
    return pd.DataFrame(out, index=values.index, columns=values.columns, dtype=np.float32)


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
    return pd.DataFrame(out, index=frame.index, columns=frame.columns, dtype=np.float32)


def _rowwise_price_peak_minutes(
    minute_high: np.ndarray,
    minute_low: np.ndarray,
    minute_close: np.ndarray,
) -> np.ndarray:
    amplitude = (minute_high - minute_low) / (minute_close + EPS)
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
    return peak.astype(np.float32).sum(axis=0).astype(np.float64)


def _rowwise_volume_energy_divergence(
    minute_close: np.ndarray,
    minute_volume: np.ndarray,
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

    vwap = np.where(valid, turnover / (minute_volume + EPS), np.nan)
    rel = np.where(valid, vwap / (daily_close[None, :] + EPS) - 1.0, np.nan)
    weights = np.where(valid, minute_volume / (weight_sum[None, :] + EPS), 0.0)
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = _day_groups(close.index)
    days = [day for day, _ in groups]
    columns = close.columns
    peak = np.full((len(groups), len(columns)), np.nan, dtype=np.float64)
    volume_energy = np.full_like(peak, np.nan)
    us_asia = np.full_like(peak, np.nan)

    for row, (day, positions) in enumerate(groups):
        close_block = close.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        high_block = high.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        low_block = low.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        volume_block = volume.iloc[positions].to_numpy(dtype=np.float64, copy=False)

        peak[row] = _rowwise_price_peak_minutes(high_block, low_block, close_block)
        volume_energy[row] = _rowwise_volume_energy_divergence(close_block, volume_block)
        us_asia[row] = _rowwise_us_asia_spread(close_block, close.index[positions])

    day_index = pd.Index(days)
    return (
        pd.DataFrame(peak, index=day_index, columns=columns, dtype=np.float32),
        pd.DataFrame(volume_energy, index=day_index, columns=columns, dtype=np.float32),
        pd.DataFrame(us_asia, index=day_index, columns=columns, dtype=np.float32),
    )


def _daily_components(data_ctx: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = data_ctx["close"]
    open_ = _optional_frame(data_ctx, close, "open")
    if open_ is None:
        open_ = close
    high = _align_frame(data_ctx["high"], close)
    low = _align_frame(data_ctx["low"], close)
    volume = _align_frame(data_ctx["volume"], close)
    turnover = _optional_frame(data_ctx, close, "turnover", "dollar_volume")
    if turnover is None:
        turnover = close * volume

    daily_open = _day_first(open_)
    daily_close = _day_last(close)
    daily_high = _day_max(high)
    daily_low = _day_min(low)
    daily_turnover = _day_sum(turnover)
    daily_dollar_volume = _day_sum(close * volume).reindex(index=daily_close.index, columns=daily_close.columns)
    daily_valid_mask = _daily_tradable_mask(data_ctx, daily_close)

    daily_ret = daily_close / (daily_close.shift(1) + EPS) - 1.0
    daily_ret.iloc[0, :] = np.nan
    daily_ret = daily_ret.clip(lower=-0.5, upper=5.0)

    cum_return = np.cumprod(
        np.where(np.isfinite(daily_ret.to_numpy(dtype=np.float64, copy=False)), 1.0 + daily_ret, 1.0),
        axis=0,
    )
    cum_return = pd.DataFrame(cum_return, index=daily_close.index, columns=daily_close.columns, dtype=np.float32)

    price_range_pct = (daily_high - daily_low) / (daily_open + EPS)
    price_range_pct = price_range_pct.replace([np.inf, -np.inf], np.nan).astype(np.float32)

    rv_5d = daily_ret.rolling(5, min_periods=3).std(ddof=0)
    rv_20d = daily_ret.rolling(20, min_periods=8).std(ddof=0)
    rv_ratio_5_20 = rv_5d / (rv_20d + EPS)

    turnover_lag1 = daily_turnover.shift(1)
    turnover_mean30 = turnover_lag1.rolling(30, min_periods=1).mean()
    dollar_volume_rank = _cross_section_rank(
        np.log1p(turnover_mean30.where(turnover_mean30 > 0.0)),
        daily_valid_mask,
    )
    rv_20d_resid_style = _style_residualize(
        rv_20d.replace([np.inf, -np.inf], np.nan),
        [dollar_volume_rank, rv_ratio_5_20.replace([np.inf, -np.inf], np.nan)],
        daily_valid_mask,
    )

    peak_raw, volume_energy_raw, us_asia_raw = _daily_intraday_raw(high, low, close, volume)
    price_peak_minutes_120d = -peak_raw.rolling(120, min_periods=60).sum().shift(1)
    volume_energy_divergence_20d = volume_energy_raw.rolling(20, min_periods=20).mean().shift(1)
    us_asia_mom_reversal_spread_20d = us_asia_raw.rolling(20, min_periods=20).mean().shift(1)

    dollar_volume_convergence_20d = _rolling_convergence(daily_dollar_volume).shift(1)
    skew_20d = _rolling_skew(daily_ret, 20, min_periods=10).shift(1)
    convergence_gate = 0.5 + 0.5 * dollar_volume_convergence_20d.rank(axis=1, pct=True)
    realized_skew_liquidity_gated_20d = _cross_section_zscore(skew_20d, daily_valid_mask) * convergence_gate

    return {
        "cum_return": cum_return,
        "price_range_pct": price_range_pct.reindex(index=daily_close.index, columns=daily_close.columns),
        "realized_skew_liquidity_gated_20d": realized_skew_liquidity_gated_20d.reindex(
            index=daily_close.index,
            columns=daily_close.columns,
        ),
        "price_peak_minutes_120d": price_peak_minutes_120d.reindex(index=daily_close.index, columns=daily_close.columns),
        "rv_20d_resid_style": rv_20d_resid_style.reindex(index=daily_close.index, columns=daily_close.columns),
        "volume_energy_divergence_20d": volume_energy_divergence_20d.reindex(index=daily_close.index, columns=daily_close.columns),
        "us_asia_mom_reversal_spread_20d": us_asia_mom_reversal_spread_20d.reindex(
            index=daily_close.index,
            columns=daily_close.columns,
        ),
        "daily_valid_mask": daily_valid_mask,
    }


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    components = _daily_components(data_ctx)
    mask = components["daily_valid_mask"]

    volume_energy_ema40 = _rolling_ema_operator(components["volume_energy_divergence_20d"], 40)
    ref_us_asia40 = components["us_asia_mom_reversal_spread_20d"].shift(40)

    # Reference pool from v17 seed=123, equal weights 0.01 and ensemble direction +1.
    factor_daily = 0.01 * (
        components["price_range_pct"]
        + volume_energy_ema40
        + components["cum_return"]
        + components["volume_energy_divergence_20d"]
        + components["realized_skew_liquidity_gated_20d"]
        + components["price_peak_minutes_120d"]
        + components["cum_return"] * components["rv_20d_resid_style"]
        + _cross_section_zscore(ref_us_asia40, mask)
        + 5.0 * components["us_asia_mom_reversal_spread_20d"]
    )
    factor_daily = factor_daily.where(mask).replace([np.inf, -np.inf], np.nan)

    factor = factor_daily.reindex(pd.DatetimeIndex(close.index).normalize())
    factor.index = close.index
    factor = factor.reindex(columns=close.columns)
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)
