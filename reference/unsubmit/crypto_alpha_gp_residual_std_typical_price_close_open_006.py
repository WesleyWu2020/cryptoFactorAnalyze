import gc
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from alphas.unsubmit._crypto_gp_derived_fields import add_derived_fields


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_residual_std_typical_price_close_open_006",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "gp_residual_std_typical_price_close_open_liquidity_neutralized",
    "category": "gp",
    "formula": "cs_neutralize_liquidity(residual_std(A=typical_price, B=close, w=240, sl=0.3, mask=open:none, lag=0))",
}

SETTING = {
    "data_needed": ["close", "high", "low", "open", "volume", "turnover"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 30 * 1440,
}

EPS = 1e-8
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "4"))


def _replace_inf(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], np.nan)


def _chunk_columns(columns: pd.Index, chunk_size: int = CHUNK_SIZE):
    size = max(int(chunk_size), 1)
    for start in range(0, len(columns), size):
        yield columns[start:start + size]


def _align_to_utc_frame(frame: pd.DataFrame) -> pd.DataFrame:
    aligned = frame.copy()
    aligned.index = pd.DatetimeIndex(
        pd.to_datetime(aligned.index, utc=True, errors="raise")
    ).tz_convert(None)
    return aligned


def _window_bounds(n_rows: int, window: int, slice_value: Optional[float]) -> Tuple[int, int]:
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


def _residual_std(a: pd.DataFrame, b: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    a_values = a.to_numpy(dtype=np.float64, copy=False)
    b_values = b.to_numpy(dtype=np.float64, copy=False)
    mask_values = mask.to_numpy(dtype=bool, copy=False)
    result = np.full(a_values.shape[1], np.nan, dtype=np.float32)
    for column in range(a_values.shape[1]):
        valid = mask_values[:, column] & np.isfinite(a_values[:, column]) & np.isfinite(b_values[:, column])
        if valid.sum() < 2:
            continue
        x = b_values[valid, column]
        y = a_values[valid, column]
        design = np.column_stack((np.ones(x.size), x))
        coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coefficients
        result[column] = np.float32(np.std(residual, ddof=0))
    return pd.Series(result, index=a.columns, dtype=np.float32)


def cs_neutralize_liquidity(raw: pd.DataFrame, liquidity: pd.DataFrame) -> pd.DataFrame:
    """Residualize each factor cross-section against dollar_volume_rank."""
    raw_values = raw.to_numpy(dtype=np.float64, copy=False)
    liquidity_values = liquidity.reindex(index=raw.index, columns=raw.columns).to_numpy(dtype=np.float64, copy=False)
    result = np.full(raw_values.shape, np.nan, dtype=np.float32)
    for row in range(raw_values.shape[0]):
        y = raw_values[row]
        x = liquidity_values[row]
        paired = np.isfinite(y) & np.isfinite(x)
        if paired.sum() >= 2:
            design = np.column_stack((np.ones(paired.sum()), x[paired]))
            coefficients, _, _, _ = np.linalg.lstsq(design, y[paired], rcond=None)
            result[row, paired] = (y[paired] - design @ coefficients).astype(np.float32)
        elif np.isfinite(y).any():
            result[row, np.isfinite(y)] = (y[np.isfinite(y)] - np.nanmean(y)).astype(np.float32)
    return pd.DataFrame(result, index=raw.index, columns=raw.columns)


def calc_factor(data_ctx: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw_typical_price = data_ctx.get("typical_price", data_ctx["close"])
    columns = raw_typical_price.columns
    source_index = pd.DatetimeIndex(pd.to_datetime(raw_typical_price.index, utc=True, errors="raise")).tz_convert(None)
    daily_index = source_index.normalize().unique() + pd.Timedelta(hours=23, minutes=59)
    daily_raw = pd.DataFrame(np.nan, index=daily_index, columns=columns, dtype=np.float32)
    daily_control = pd.DataFrame(np.nan, index=daily_index, columns=columns, dtype=np.float32)
    cache = {}
    for cols in _chunk_columns(columns):
        chunk_ctx = add_derived_fields(data_ctx, columns=cols, include_typical_price=True, cache=cache)
        typical_price = _align_to_utc_frame(chunk_ctx["typical_price"])
        close = _align_to_utc_frame(chunk_ctx["close"])
        open_price = _align_to_utc_frame(chunk_ctx["open"])
        dollar_volume_rank = _align_to_utc_frame(chunk_ctx["dollar_volume_rank"])
        rows, dates = [], []
        positions_by_day = pd.Series(np.arange(len(typical_price.index)), index=typical_price.index).groupby(typical_price.index.normalize(), sort=True)
        for day, positions in positions_by_day:
            day_index = typical_price.index[positions.to_numpy()]
            start, end = _window_bounds(len(day_index), window=240, slice_value=0.3)
            if end <= start:
                continue
            window_index = day_index[start:end]
            rows.append(_residual_std(typical_price.loc[window_index], close.loc[window_index], _mask_from_rule(open_price.loc[window_index], "none")))
            dates.append(day + pd.Timedelta(hours=23, minutes=59))
        chunk_raw = pd.DataFrame(rows, index=pd.Index(dates), columns=cols, dtype=np.float32)
        chunk_control = dollar_volume_rank.reindex(chunk_raw.index)
        daily_raw.loc[chunk_raw.index, cols] = chunk_raw
        daily_control.loc[chunk_control.index, cols] = chunk_control
        del chunk_ctx, chunk_raw, chunk_control
        gc.collect()
    daily_factor = cs_neutralize_liquidity(daily_raw, daily_control)
    output = np.full(raw_typical_price.shape, np.nan, dtype=np.float32)
    start = 0
    for cols in _chunk_columns(columns):
        width = len(cols)
        output[:, start:start + width] = daily_factor.loc[:, cols].reindex(source_index).to_numpy(dtype=np.float32, copy=False)
        start += width
    return _replace_inf(pd.DataFrame(output, index=raw_typical_price.index, columns=columns)).astype(np.float32)
