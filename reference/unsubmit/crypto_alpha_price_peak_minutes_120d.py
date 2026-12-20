import numpy as np
import pandas as pd


TYPE = "regular"

WINDOW_DAYS = 120
MINUTES_PER_DAY = 1440
JUMP_STD_MULT = 0.8
CHUNK_SIZE = 8
WARMUP_BARS = (WINDOW_DAYS + 3) * MINUTES_PER_DAY

META = {
    "factor_name": "crypto_alpha_price_peak_minutes_120d",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "price_peak_minutes_10d",
    "category": "price_path",
}

SETTING = {
    "data_needed": ["high", "low", "close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _align_frame(frame: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    if frame.index.equals(ref.index) and frame.columns.equals(ref.columns):
        return frame
    return frame.reindex(index=ref.index, columns=ref.columns)


def _chunk_columns(columns: pd.Index):
    chunk_size = max(int(CHUNK_SIZE), 1)
    for start in range(0, len(columns), chunk_size):
        yield columns[start:start + chunk_size]


def _valid_ohlc(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    return (
        high.notna()
        & low.notna()
        & close.notna()
        & np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(close)
        & (high > 0.0)
        & (low > 0.0)
        & (close > 0.0)
        & (high >= low)
    )


def _same_day_masks(index: pd.Index):
    day = pd.Series(pd.DatetimeIndex(index).normalize(), index=index)
    prev_same_day = day.eq(day.shift(1))
    next_same_day = day.eq(day.shift(-1))
    return prev_same_day, next_same_day


def _calc_daily_peak_count_chunk(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    high = high.astype(np.float32, copy=False)
    low = low.astype(np.float32, copy=False)
    close = close.astype(np.float32, copy=False)

    valid = _valid_ohlc(high, low, close)
    amplitude = ((high - low) / close).where(valid)
    amplitude = amplitude.replace([np.inf, -np.inf], np.nan)

    day_index = pd.DatetimeIndex(close.index).normalize()
    amp_std = amplitude.groupby(day_index).transform("std")
    jump = amplitude.gt(amp_std * JUMP_STD_MULT).fillna(False)

    prev_same_day, next_same_day = _same_day_masks(close.index)

    prev_jump = jump.shift(1, fill_value=False)
    next_jump = jump.shift(-1, fill_value=False)
    prev_jump.loc[~prev_same_day, :] = False
    next_jump.loc[~next_same_day, :] = False

    prev_valid = valid.shift(1, fill_value=False)
    next_valid = valid.shift(-1, fill_value=False)
    prev_valid.loc[~prev_same_day, :] = False
    next_valid.loc[~next_same_day, :] = False

    prev_low = low.shift(1)
    prev_high = high.shift(1)
    next_low = low.shift(-1)
    next_high = high.shift(-1)
    prev_low.loc[~prev_same_day, :] = np.nan
    prev_high.loc[~prev_same_day, :] = np.nan
    next_low.loc[~next_same_day, :] = np.nan
    next_high.loc[~next_same_day, :] = np.nan

    no_gap = (
        prev_valid
        & next_valid
        & prev_low.le(next_high)
        & next_low.le(prev_high)
    ).fillna(False)

    local_euphoria = prev_jump & next_jump
    price_peak = jump & ~local_euphoria & no_gap

    daily_peak_count = price_peak.astype(np.float32).groupby(day_index).sum(min_count=1)
    daily_valid_count = valid.groupby(day_index).sum()
    return daily_peak_count.where(daily_valid_count > 0)


def _calc_chunk(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    daily_peak_count = _calc_daily_peak_count_chunk(high, low, close)
    return -daily_peak_count.rolling(WINDOW_DAYS, min_periods=WINDOW_DAYS).sum()


def calc_factor(data_ctx: dict) -> pd.DataFrame:
    close = data_ctx["close"]
    high = _align_frame(data_ctx["high"], close)
    low = _align_frame(data_ctx["low"], close)

    daily_parts = []
    for cols in _chunk_columns(close.columns):
        daily_parts.append(
            _calc_chunk(
                high.loc[:, cols],
                low.loc[:, cols],
                close.loc[:, cols],
            )
        )

    daily = pd.concat(daily_parts, axis=1).reindex(columns=close.columns)
    factor = daily.reindex(pd.DatetimeIndex(close.index).normalize())
    factor.index = close.index
    factor = factor.reindex(columns=close.columns)
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)
