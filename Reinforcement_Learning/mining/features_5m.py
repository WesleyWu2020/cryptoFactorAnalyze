"""Nine point-in-time intraday features aggregated from 5-minute klines.

Point-in-time contract (tested in ``tests/test_dfq_mining_upgrade.py``):
feature values for UTC day ``D`` use only bars whose open time lies in
``[D 00:00, D+1 00:00)``. The signal is executed at the open of ``D+1``, so a
full-day aggregate is PIT-safe by construction; no bar at or after ``D+1``
00:00 may enter the computation. ``day_features(..., cutoff=D)`` reproduces
the same values for every day ``<= D`` from truncated input.

Definitions (see ``PLAN.md`` §5):

``rv_5m``                   ``sqrt(sum_t r_t^2)`` of 5m log returns.
``bpv_ratio``               ``sum r_t^2 / BPV`` with
                            ``BPV = (pi/2) * sum |r_t| |r_{t-1}|``. Both
                            terms are variance estimators, so the ratio is
                            dimensionless and falls towards 0 when the day is
                            dominated by jumps.
``jump_count``              number of bars with ``|r_t| > 4 * sqrt(mean r^2)``
                            (same-day scale, fully observed before the signal).
``intraday_skew``           population skewness of the day's 5m returns.
``vol_concentration``       quote volume in 00:00-06:00 UTC / total day quote
                            volume.
``taker_imbalance_autocorr``lag-1 autocorrelation of the 5m taker-buy share
                            (``taker_buy_quote_volume / quote_volume``).
``intraday_drawdown``       max drawdown of the intraday log-price path, as a
                            positive magnitude.
``overnight_gap``           ``|log(first open_D / last close_{D-1})|``; uses only
                            the previous calendar day's last bar, which is known
                            before ``D`` starts. NaN when ``D-1`` is missing.
``amihud_intraday``         ``mean_t(|r_t| / quote_volume_t)``. Its scale
                            depends on quote-volume units, so it is meant to be
                            used through ``Rank``/``CsZ`` like the daily
                            ``amihud`` feature.

``r_t`` is ``log(close_t / close_{t-1})`` inside the day; the first bar of a
day uses ``log(close/open)`` so no return spans the overnight boundary (that
discontinuity is measured separately by ``overnight_gap``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_NAMES = (
    "rv_5m",
    "bpv_ratio",
    "jump_count",
    "intraday_skew",
    "vol_concentration",
    "taker_imbalance_autocorr",
    "intraday_drawdown",
    "overnight_gap",
    "amihud_intraday",
)

BAR_COLUMNS = ("date", "symbol", "open", "high", "low", "close", "volume",
               "quote_volume", "trade_count", "taker_buy_quote_volume")


def day_features(bars: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """Aggregate one symbol's 5m bars into the nine daily features.

    ``bars`` holds a single symbol with UTC-naive bar open times. ``cutoff``
    (inclusive UTC day) truncates the input *before* any arithmetic, which is
    what the truncation proof compares against the full computation.
    """
    empty = pd.DataFrame(columns=list(FEATURE_NAMES), dtype=float)
    if bars.empty:
        return empty
    frame = bars.loc[:, [c for c in BAR_COLUMNS if c in bars.columns]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if cutoff is not None:
        frame = frame[frame["date"].dt.normalize() <= pd.Timestamp(cutoff).normalize()]
    if frame.empty:
        return empty
    frame = frame.sort_values("date").reset_index(drop=True)

    day = frame["date"].dt.normalize()
    key = day.to_numpy()
    close = frame["close"].astype(float)
    open_ = frame["open"].astype(float)
    quote = frame["quote_volume"].astype(float)
    taker = frame["taker_buy_quote_volume"].astype(float)

    logc = np.log(close.where(close > 0))
    first_bar = day.ne(day.shift(1))
    ret = logc.diff()
    ret = ret.where(~first_bar, np.log((close / open_).where((close > 0) & (open_ > 0))))
    ret = ret.where(np.isfinite(ret))

    sq = ret**2
    lag_product = (ret.abs() * ret.abs().shift(1)).where(~first_bar)

    index = pd.DatetimeIndex(sorted(pd.unique(key), ), name="date")
    out = pd.DataFrame(index=index)

    variance = sq.groupby(key).sum()
    out["rv_5m"] = np.sqrt(variance)

    bpv = (np.pi / 2.0) * lag_product.groupby(key).sum()
    out["bpv_ratio"] = (variance / bpv).where(bpv > 0)

    mean_sq = sq.groupby(key).mean()
    threshold = (4.0 * np.sqrt(mean_sq)).reindex(pd.Index(key)).to_numpy(dtype=float)
    jumps = np.isfinite(threshold) & (ret.abs().to_numpy() > threshold)
    out["jump_count"] = pd.Series(jumps.astype(float)).groupby(key).sum()

    count = sq.groupby(key).count()
    m3 = (ret**3).groupby(key).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["intraday_skew"] = (m3 / mean_sq**1.5).where((mean_sq > 0) & (count >= 3))

    early = quote.where(frame["date"].dt.hour < 6, 0.0)
    total_quote = quote.groupby(key).sum()
    out["vol_concentration"] = (early.groupby(key).sum() / total_quote).where(total_quote > 0)

    share = (taker / quote).where((quote > 0) & np.isfinite(taker))
    share_lag = share.shift(1).where(~first_bar)
    joint = pd.DataFrame({"x": share, "y": share_lag, "key": key}).dropna()
    grouped = joint.groupby("key")
    n = grouped["x"].count().astype(float)
    sx, sy = grouped["x"].sum(), grouped["y"].sum()
    sxx = (joint["x"] ** 2).groupby(joint["key"]).sum()
    syy = (joint["y"] ** 2).groupby(joint["key"]).sum()
    sxy = (joint["x"] * joint["y"]).groupby(joint["key"]).sum()
    numerator = n * sxy - sx * sy
    denominator = np.sqrt((n * sxx - sx**2) * (n * syy - sy**2))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["taker_imbalance_autocorr"] = (numerator / denominator).where((n >= 3) & (denominator > 0))

    running_max = logc.groupby(key).cummax()
    drawdown = running_max - logc
    out["intraday_drawdown"] = drawdown.groupby(key).max().reindex(out.index)

    first_open = open_.groupby(key).first().reindex(out.index)
    last_close = close.groupby(key).last().reindex(out.index)
    previous_close = last_close.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["overnight_gap"] = np.abs(np.log((first_open / previous_close).where(
            (first_open > 0) & (previous_close > 0))))

    amihud = ret.abs() / quote.where(quote > 0)
    out["amihud_intraday"] = amihud.groupby(key).mean().reindex(out.index)

    out = out.reindex(columns=list(FEATURE_NAMES))
    return out.replace([np.inf, -np.inf], np.nan)


def load_bars(root: Path, symbol: str, start=None, end=None) -> pd.DataFrame:
    """Read a symbol's monthly 5m partitions overlapping ``[start, end]``."""
    folder = Path(root) / symbol
    if not folder.is_dir():
        return pd.DataFrame(columns=BAR_COLUMNS)
    start = pd.Timestamp(start).normalize() if start is not None else None
    end = pd.Timestamp(end).normalize() if end is not None else None
    frames = []
    for path in sorted(folder.glob("*.parquet")):
        month_start = pd.Timestamp(path.stem + "-01")
        month_end = month_start + pd.offsets.MonthEnd(0)
        if end is not None and month_start > end:
            continue
        if start is not None and month_end < start:
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=BAR_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def excluded_days(path: Path) -> set:
    """Quality exclusions published with the 5m archive (read-only)."""
    if not Path(path).is_file():
        return set()
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {(row["symbol"], pd.Timestamp(row["date"])) for row in rows}
