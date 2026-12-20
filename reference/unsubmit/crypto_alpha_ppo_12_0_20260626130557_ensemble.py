import numpy as np
import pandas as pd


TYPE = "regular"

EPS = 1e-12
MINUTES_PER_DAY = 1440
LOGVOLUME_WINDOW_DAYS = 20
PRICE_PEAK_WINDOW_DAYS = 30
WARMUP_BARS = (PRICE_PEAK_WINDOW_DAYS + 1) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_ppo_12_0_20260626130557_ensemble",
    "author": "wesleywu",
    "level": "days",
    "tag": "ppo_12_0_20260626130557_ensemble",
    "category": "ensemble",
}

SETTING = {
    "data_needed": ["close", "high", "low", "volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _daily_tradable_mask(data_ctx: dict[str, pd.DataFrame], ref: pd.DataFrame) -> pd.DataFrame:
    tradable = data_ctx.get("tradable_mask")
    if tradable is None:
        return pd.DataFrame(True, index=ref.index, columns=ref.columns)
    return tradable.groupby(tradable.index.normalize()).last().reindex(index=ref.index, columns=ref.columns).fillna(False)


def _calc_daily_cum_return(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    daily_close = close.groupby(close.index.normalize()).last()
    daily_ret = daily_close / daily_close.shift(1) - 1.0
    daily_ret = daily_ret.clip(lower=-0.5, upper=5.0)
    cum_return = np.cumprod(
        np.where(np.isfinite(daily_ret.to_numpy(dtype=np.float64, copy=False)), 1.0 + daily_ret.to_numpy(dtype=np.float64, copy=False), 1.0),
        axis=0,
    )
    return pd.DataFrame(cum_return, index=daily_close.index, columns=daily_close.columns, dtype=np.float32)


def _calc_daily_logvolume_intraday_std_20d(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    volume = data_ctx["volume"]
    log_volume = np.log(volume.where(volume > 0.0))
    day = volume.index.normalize()
    intraday_std = log_volume.groupby(day).std(ddof=0)
    factor = intraday_std.rolling(LOGVOLUME_WINDOW_DAYS, min_periods=LOGVOLUME_WINDOW_DAYS).mean().shift(1)
    return factor.astype(np.float32)


def _rowwise_price_peak_minutes(high_block: np.ndarray, low_block: np.ndarray, close_block: np.ndarray) -> np.ndarray:
    amplitude = (high_block - low_block) / (close_block + EPS)
    valid = np.isfinite(amplitude) & np.isfinite(close_block) & (close_block > 0.0) & (high_block >= low_block)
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


def _calc_daily_price_peak_minutes_30d(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high = data_ctx["high"]
    low = data_ctx["low"]
    close = data_ctx["close"]
    day = close.index.normalize()
    unique_days = pd.Index(day.unique())

    daily_counts = []
    for current_day in unique_days:
        mask = day == current_day
        high_block = high.loc[mask].to_numpy(dtype=np.float64, copy=False)
        low_block = low.loc[mask].to_numpy(dtype=np.float64, copy=False)
        close_block = close.loc[mask].to_numpy(dtype=np.float64, copy=False)
        daily_counts.append(_rowwise_price_peak_minutes(high_block, low_block, close_block))

    daily_counts = pd.DataFrame(daily_counts, index=unique_days, columns=close.columns, dtype=np.float32)
    factor = -daily_counts.rolling(PRICE_PEAK_WINDOW_DAYS, min_periods=PRICE_PEAK_WINDOW_DAYS).sum().shift(1)
    return factor.astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cum_return = _calc_daily_cum_return(data_ctx)
    logvolume_intraday_std_20d = _calc_daily_logvolume_intraday_std_20d(data_ctx)
    price_peak_minutes_30d = _calc_daily_price_peak_minutes_30d(data_ctx)

    daily_index = cum_return.index
    columns = cum_return.columns
    logvolume_intraday_std_20d = logvolume_intraday_std_20d.reindex(index=daily_index, columns=columns)
    price_peak_minutes_30d = price_peak_minutes_30d.reindex(index=daily_index, columns=columns)

    factor = 0.5 * cum_return - 0.5 * logvolume_intraday_std_20d + 0.25 * price_peak_minutes_30d
    factor = factor.where(_daily_tradable_mask(data_ctx, factor))
    factor = factor.replace([np.inf, -np.inf], np.nan)
    return factor.astype(np.float32, copy=False)
