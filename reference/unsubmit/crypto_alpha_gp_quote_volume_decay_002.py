from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_quote_volume_decay_002",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "gp_quote_volume_mean_decay_mvi_high",
    "category": "gp",
    "formula": "-(ts_decay(mean(A=quote_volume, w=90, sl=0.3, mask=market_vol_intensity:high_0.8), w=10))",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": 20 * 1440,
}

EPS = 1e-8


def _replace_inf(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace([np.inf, -np.inf], np.nan)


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


def _market_vol_intensity(close: pd.DataFrame) -> pd.DataFrame:
    ret = close.pct_change(fill_method=None)
    mvi = ret.abs().mean(axis=1)
    return pd.DataFrame(
        np.broadcast_to(mvi.values[:, None], close.shape),
        index=close.index,
        columns=close.columns,
        dtype=np.float32,
    )


def _intraday_window_mean(
    quote_volume: pd.DataFrame,
    market_vol_intensity: pd.DataFrame,
    window: int,
    slice_value: Optional[float],
    mask_rule: str,
) -> pd.DataFrame:
    day_index = quote_volume.index.normalize()
    rows = []
    dates = []

    positions_by_day = pd.Series(np.arange(len(quote_volume.index)), index=quote_volume.index).groupby(day_index, sort=True)
    for day, positions in positions_by_day:
        full_day_index = quote_volume.index[positions.to_numpy()]
        start, end = _window_bounds(len(full_day_index), window, slice_value)
        if end <= start:
            continue
        idx = full_day_index[start:end]
        window_quote = quote_volume.loc[idx]
        window_mask_field = market_vol_intensity.loc[idx]
        mask = _mask_from_rule(window_mask_field, mask_rule)
        rows.append(window_quote.where(mask).mean(axis=0, skipna=True))
        dates.append(day + pd.Timedelta(hours=23, minutes=59))

    if not rows:
        return pd.DataFrame(index=pd.Index([], name=quote_volume.index.name), columns=quote_volume.columns, dtype=np.float32)
    return pd.DataFrame(rows, index=pd.Index(dates), columns=quote_volume.columns, dtype=np.float32)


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
        ema = np.where(
            valid,
            np.where(ema_valid, alpha * values[i] + (1.0 - alpha) * ema, values[i]),
            ema,
        )
        out[i] = ema
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def calc_factor(data_ctx: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw_close = data_ctx["close"]
    raw_quote_volume = data_ctx["quote_volume"]

    close = _align_to_utc_frame(raw_close)
    quote_volume = _align_to_utc_frame(raw_quote_volume)

    market_vol_intensity = _market_vol_intensity(close)

    # mean(A=quote_volume, w=90, sl=0.3, mask=market_vol_intensity:high_0.8)
    daily_mean = _intraday_window_mean(
        quote_volume,
        market_vol_intensity,
        window=90,
        slice_value=0.3,
        mask_rule="high_0.8",
    )

    # -(ts_decay(..., w=10)); publish on the same day's 23:59 decision bar.
    daily_factor = -_ts_decay(daily_mean, window=10)
    factor = daily_factor.reindex(quote_volume.index)
    factor.index = raw_quote_volume.index
    factor = factor.reindex(columns=raw_quote_volume.columns)
    return _replace_inf(factor).astype(np.float32)
