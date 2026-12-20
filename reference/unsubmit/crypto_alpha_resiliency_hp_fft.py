import os

import numpy as np
import pandas as pd


TYPE = "regular"

# Report setting: monthly rebalance, HP decomposition + 36-month rolling FFT.
# Crypto adaptation:
# - minute close is converted to daily close by calendar day.
# - default day boundary is UTC because crypto trades 24/7.
# - output is mapped back to the original minute index.
WINDOW_DAYS = int(os.getenv("FACTOR_WINDOW_DAYS", "240"))  # approx. 36 months
MIN_OBS_DAYS = int(os.getenv("FACTOR_MIN_OBS_DAYS", "90"))
HP_LAMBDA = float(os.getenv("FACTOR_HP_LAMBDA", "40000"))
MINUTES_PER_DAY = 1440
WARMUP_BARS = (WINDOW_DAYS + 2) * MINUTES_PER_DAY

CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
TARGET_TZ = os.getenv("FACTOR_TARGET_TZ", "UTC")

# To avoid look-ahead bias in minute-level backtests, the factor used on day T
# is, by default, the value calculated after day T-1 closes.
USE_PREVIOUS_DAY = os.getenv("FACTOR_USE_PREVIOUS_DAY", "1") == "1"

# The raw resiliency measure is "recovery speed". In the report, smaller
# resiliency portfolios perform better, so the delivered alpha is -resiliency:
# larger factor value means stronger long preference.
OUTPUT_ALPHA_DIRECTION = os.getenv("FACTOR_OUTPUT_ALPHA_DIRECTION", "long")  # long or raw

META = {
    "factor_name": "crypto_alpha_resiliency_hp_fft",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "resiliency_hp_fft",
    "category": "liquidity",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def _to_target_tz(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.tz is None:
        return frame.tz_localize("UTC").tz_convert(TARGET_TZ)
    return frame.tz_convert(TARGET_TZ)


def _safe_daily_close(close: pd.DataFrame) -> pd.DataFrame:
    close = close.replace([np.inf, -np.inf], np.nan)
    close = close.where(close > 0)
    return close.resample(
        "1D",
        origin="epoch",
        label="left",
        closed="left",
    ).last()


def _hp_cycle(y: np.ndarray, lamb: float) -> np.ndarray:
    """
    Hodrick-Prescott decomposition for a one-dimensional price series.

    Returns the temporary component z_t = p_t - q_t, where q_t is the HP trend.
    Uses a banded SPD solver when scipy is available, with a dense numpy fallback.
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size

    if n == 0:
        return y
    if n < 3 or not np.isfinite(lamb) or lamb <= 0:
        return y - np.nanmean(y)

    if n == 3:
        diag0 = np.ones(n, dtype=np.float64) + lamb * np.array([1.0, 4.0, 1.0])
        off1 = lamb * np.array([-2.0, -2.0], dtype=np.float64)
    else:
        diag0 = np.ones(n, dtype=np.float64) + lamb * np.r_[
            1.0,
            5.0,
            np.repeat(6.0, n - 4),
            5.0,
            1.0,
        ]
        off1 = lamb * np.r_[
            -2.0,
            np.repeat(-4.0, n - 3),
            -2.0,
        ]

    off2 = lamb * np.ones(n - 2, dtype=np.float64)

    try:
        from scipy.linalg import solveh_banded

        # Upper-banded form for A = I + lambda * K'K.
        # ab[2] is the main diagonal, ab[1] the first upper diagonal,
        # and ab[0] the second upper diagonal.
        ab = np.zeros((3, n), dtype=np.float64)
        ab[2, :] = diag0
        ab[1, 1:] = off1
        ab[0, 2:] = off2
        trend = solveh_banded(ab, y, lower=False, check_finite=False)
    except Exception:
        a = np.diag(diag0)
        a += np.diag(off1, k=1) + np.diag(off1, k=-1)
        a += np.diag(off2, k=2) + np.diag(off2, k=-2)
        trend = np.linalg.solve(a, y)

    return y - trend


def _resiliency_from_cycle(cycle: np.ndarray) -> float:
    """
    Raw resiliency:
        mean_{k=1..floor(D/2)} 2 * |Z_k / D| * (k / D)

    The temporary price component is transformed to the frequency domain.
    Higher value means temporary deviations are concentrated in faster
    recovery frequencies.
    """
    x = np.asarray(cycle, dtype=np.float64)
    x = x[np.isfinite(x)]

    d = x.size
    half = d // 2
    if half < 1:
        return np.nan

    x = x - np.mean(x)
    spectrum = np.fft.fft(x) / d
    k = np.arange(1, half + 1, dtype=np.float64)
    amplitude = np.abs(spectrum[1:half + 1])
    frequency = k / d

    return float(np.mean(2.0 * amplitude * frequency))


def _rolling_resiliency(log_price: pd.Series) -> pd.Series:
    """
    Causal rolling implementation.

    For each day T, use only prices available through T:
    1. HP-decompose the rolling log-price window.
    2. Calculate average recovery speed of the temporary price component by FFT.
    """
    out = pd.Series(np.nan, index=log_price.index, dtype=np.float64)

    s = log_price.replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty or len(s) < MIN_OBS_DAYS:
        return out

    values = s.to_numpy(dtype=np.float64)
    idx = s.index

    for end in range(MIN_OBS_DAYS - 1, len(values)):
        start = max(0, end + 1 - WINDOW_DAYS)
        if end - start + 1 < MIN_OBS_DAYS:
            continue

        window = values[start:end + 1]
        if not np.all(np.isfinite(window)):
            continue

        cycle = _hp_cycle(window, HP_LAMBDA)
        out.loc[idx[end]] = _resiliency_from_cycle(cycle)

    return out


def _calc_chunk(close: pd.DataFrame) -> pd.DataFrame:
    close_tz = _to_target_tz(close)
    daily_close = _safe_daily_close(close_tz)

    raw_daily = pd.DataFrame(
        index=daily_close.index,
        columns=daily_close.columns,
        dtype=np.float64,
    )

    for col in daily_close.columns:
        log_price = np.log(daily_close[col])
        raw_daily.loc[:, col] = _rolling_resiliency(log_price)

    if OUTPUT_ALPHA_DIRECTION.lower() == "raw":
        factor_daily = raw_daily
    else:
        factor_daily = -raw_daily

    if USE_PREVIOUS_DAY:
        factor_daily = factor_daily.shift(1)

    factor = factor_daily.reindex(close_tz.index.normalize())
    factor.index = close.index

    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx.get("close")
    if close is None:
        close = data_ctx.get("closes")
    if close is None:
        raise KeyError("calc_factor requires data_ctx['close'] or data_ctx['closes'].")

    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)

    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        factor.loc[:, cols] = _calc_chunk(close.loc[:, cols])

    return factor
