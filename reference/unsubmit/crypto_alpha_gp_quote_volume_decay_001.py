from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


TYPE = "regular"

META = {
    "factor_name": "crypto_alpha_gp_quote_volume_decay_001",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "gp_quote_volume_mean_decay",
    "category": "gp",
    "formula": "-(ts_decay(mean(A=quote_volume, w=60, sl=0.5, mask=open:none), w=10))",
}

SETTING = {
    "data_needed": ["close", "open", "quote_volume"],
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


def _intraday_window_mean(frame: pd.DataFrame, window: int, slice_value: Optional[float]) -> pd.DataFrame:
    day_index = frame.index.normalize()
    rows = []
    dates = []

    positions_by_day = pd.Series(np.arange(len(frame.index)), index=frame.index).groupby(day_index, sort=True)
    for day, positions in positions_by_day:
        full_day_index = frame.index[positions.to_numpy()]
        start, end = _window_bounds(len(full_day_index), window, slice_value)
        if end <= start:
            continue
        window_frame = frame.loc[full_day_index[start:end]]
        rows.append(window_frame.mean(axis=0, skipna=True))
        dates.append(day)

    if not rows:
        return pd.DataFrame(index=pd.Index([], name=frame.index.name), columns=frame.columns, dtype=np.float32)
    return pd.DataFrame(rows, index=pd.Index(dates), columns=frame.columns, dtype=np.float32)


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
    quote_volume = _align_to_utc_frame(data_ctx["quote_volume"])

    # mean(A=quote_volume, w=60, sl=0.5, mask=open:none)
    daily_mean = _intraday_window_mean(quote_volume, window=60, slice_value=0.5)

    # -(ts_decay(..., w=10)); shift one day before expanding back to minute bars.
    daily_factor = -_ts_decay(daily_mean, window=10)
    factor = daily_factor.shift(1).reindex(quote_volume.index.normalize())
    factor.index = quote_volume.index
    return _replace_inf(factor).astype(np.float32)
