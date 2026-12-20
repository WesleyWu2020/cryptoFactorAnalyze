import numpy as np
import pandas as pd
from typing import Optional


TYPE = "regular"

EPS = 1e-12
MINUTES_PER_DAY = 1440
WARMUP_DAYS = 180
WARMUP_BARS = WARMUP_DAYS * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_ppo_3_123_20260709150104",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "ppo_v18_seed123_run_20260709150104_single_ema_peak",
    "category": "single",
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


def _day_groups(index: pd.Index) -> list[tuple[pd.Timestamp, np.ndarray]]:
    dt_index = pd.DatetimeIndex(index)
    day_index = dt_index.normalize()
    positions = pd.Series(np.arange(len(dt_index), dtype=np.int64), index=dt_index)
    return [
        (day, group.to_numpy(dtype=np.int64, copy=False))
        for day, group in positions.groupby(day_index, sort=True)
    ]


def _daily_tradable_mask(data_ctx: dict[str, pd.DataFrame], ref: pd.DataFrame) -> pd.DataFrame:
    close = data_ctx["close"]
    tradable = _optional_frame(data_ctx, close, "tradable_mask", "tradables", "listed_mask")
    if tradable is None:
        return ref.notna()
    daily = tradable.groupby(pd.DatetimeIndex(tradable.index).normalize()).last()
    daily = daily.reindex(index=ref.index, columns=ref.columns)
    return daily.fillna(False).astype(bool) & ref.notna()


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


def _daily_price_peak_minutes(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    groups = _day_groups(close.index)
    days = [day for day, _ in groups]
    columns = close.columns
    peak = np.full((len(groups), len(columns)), np.nan, dtype=np.float64)

    for row, (day, positions) in enumerate(groups):
        close_block = close.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        high_block = high.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        low_block = low.iloc[positions].to_numpy(dtype=np.float64, copy=False)
        peak[row] = _rowwise_price_peak_minutes(high_block, low_block, close_block)

    return pd.DataFrame(peak, index=pd.Index(days), columns=columns, dtype=np.float32)


def _rolling_ema(frame: pd.DataFrame, window: int) -> pd.DataFrame:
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


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Implement the single PPO shadow candidate: EMA($price_peak_minutes_120d, 20d).

    The referenced PPO run produced an empty accepted pool; the best-scoring
    rejected candidate was EMA($price_peak_minutes_120d,20d) with score 0.070471.
    This module implements that candidate as a standalone factor.

    Note: the original PPO candidate was rejected for
    "train_rankic_spread_sign_mismatch", so it should be validated before any
    production use. The sign/direction here follows the literal expression:
    EMA applied to the 120-day rolling sum of intraday price-peak minutes.
    """
    close = data_ctx["close"]
    high = _align_frame(data_ctx["high"], close)
    low = _align_frame(data_ctx["low"], close)

    # 1) Daily intraday price-peak minutes.
    peak_daily = _daily_price_peak_minutes(high, low, close)

    # 2) 120-day rolling sum, lagged by 1 day (matches the template's
    #    price_peak_minutes_120d definition).
    price_peak_minutes_120d = -peak_daily.rolling(120, min_periods=60).sum().shift(1)

    # 3) 20-day EMA of the 120-day peak-minutes feature.
    factor_daily = _rolling_ema(price_peak_minutes_120d, 20)

    # 4) Broadcast daily factor back to the original minute index and mask.
    mask = _daily_tradable_mask(data_ctx, close)
    factor = factor_daily.reindex(pd.DatetimeIndex(close.index).normalize())
    factor.index = close.index
    factor = factor.reindex(columns=close.columns)
    factor = factor.where(mask).replace([np.inf, -np.inf], np.nan)
    return factor.astype(np.float32)
