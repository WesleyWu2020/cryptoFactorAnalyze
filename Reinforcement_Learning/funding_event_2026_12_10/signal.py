"""The registered event-level funding score and its daily-basis control.

Two constructions exist here and nothing else:

``event_score``
    For one instrument and one signal date ``D`` take every settlement event with
    ``D-1 23:50 < funding_time <= D 23:50`` UTC. ``score = mean(earlier) - last``
    with every rate rescaled to a per-24h basis by ``24 / h``, where ``h`` is the
    settlement interval of that event, measured as the gap to the previous
    observed event of the same instrument. Higher score = the most recent
    settlement turned more negative than the coin's own earlier settlements in
    the same window.

``daily_mean``
    The cutoff-aligned control: the plain mean of the raw rates of the same
    window. Used with direction ``-1`` so that a more negative day ranks higher,
    which is the comparison the event score has to beat.

Every quantity is computed from events at or before the cutoff only. Nothing
here reads a price, a label or a return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common


def load_events(path=common.DATA) -> pd.DataFrame:
    """Raw settlement events exactly as stored, renamed to the panel vocabulary."""
    frame = pd.read_hdf(path, "funding_events")
    frame = frame.loc[:, ["funding_time", "symbol", "funding_rate", "rate_type"]].copy()
    frame = frame.rename(columns={"symbol": "instrument"})
    frame["funding_time"] = pd.to_datetime(frame["funding_time"], utc=True)
    return frame


def _trusted_gap(gap_hours: pd.Series) -> np.ndarray:
    ok = np.zeros(len(gap_hours), dtype=bool)
    values = gap_hours.to_numpy(dtype=float)
    tolerance = common.INTERVAL_TOLERANCE_S / 3600.0
    for hours in common.TRUSTED_INTERVALS_HOURS:
        ok |= np.isfinite(values) & (np.abs(values - hours) <= tolerance)
    return ok


def prepare(events: pd.DataFrame) -> pd.DataFrame:
    """Attach the settlement interval, its trust flag and the per-24h rate.

    ``gap_hours`` is the gap to the *previous observed* event, which is knowable
    at the event's own timestamp. The gap to the *next* event is never used: it
    would make an interval known only after the signal.
    """
    frame = events.sort_values(["instrument", "funding_time"], kind="mergesort").reset_index(drop=True)
    frame = frame.copy()
    previous = frame.groupby("instrument", sort=False)["funding_time"].shift(1)
    frame["gap_hours"] = (frame["funding_time"] - previous).dt.total_seconds() / 3600.0
    frame["interval_ok"] = _trusted_gap(frame["gap_hours"])
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["rate_daily"] = frame["funding_rate"] * common.SCALE_HOURS / frame["gap_hours"]
    frame["regular"] = frame["rate_type"].eq("Regular")
    return frame


def _prefix(values: np.ndarray) -> np.ndarray:
    out = np.zeros(len(values) + 1, dtype=float)
    np.cumsum(values, out=out[1:])
    return out


def _count_prefix(flags: np.ndarray) -> np.ndarray:
    out = np.zeros(len(flags) + 1, dtype=np.int64)
    np.cumsum(flags.astype(np.int64), out=out[1:])
    return out


def window_matrices(prepared: pd.DataFrame, dates, symbols) -> dict[str, pd.DataFrame]:
    """Window aggregates for every ``(symbol, date)`` cell.

    Returns wide frames: ``count``, ``score``, ``daily_mean``, ``daily_total``,
    ``last_rate``, ``bad_interval``, ``nonfinite``, ``nonregular``. ``score`` is
    NaN wherever the registered gate fails, never filled.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    columns = [str(s) for s in symbols]
    # ``asi8`` is nanoseconds on both sides regardless of the frame's timezone.
    cutoff_ns = pd.DatetimeIndex(dates + pd.Timedelta(common.CUTOFF)).as_unit("ns").asi8
    span_ns = int(common.WINDOW_HOURS * 3600 * 1_000_000_000)
    start_ns = cutoff_ns - span_ns

    shape = (len(dates), len(columns))
    count = np.zeros(shape, dtype=np.int64)
    score = np.full(shape, np.nan)
    daily_mean = np.full(shape, np.nan)
    daily_total = np.full(shape, np.nan)
    last_rate = np.full(shape, np.nan)
    bad_interval = np.zeros(shape, dtype=np.int64)
    nonfinite = np.zeros(shape, dtype=np.int64)
    nonregular = np.zeros(shape, dtype=np.int64)

    grouped = prepared.groupby("instrument", sort=False)
    available = set(grouped.groups)
    for position, symbol in enumerate(columns):
        if symbol not in available:
            continue
        block = grouped.get_group(symbol)
        times = pd.DatetimeIndex(
            block["funding_time"].dt.tz_convert("UTC").dt.tz_localize(None)).as_unit("ns").asi8
        raw = block["funding_rate"].to_numpy(dtype=float)
        daily = block["rate_daily"].to_numpy(dtype=float)
        interval_ok = block["interval_ok"].to_numpy(dtype=bool)
        regular = block["regular"].to_numpy(dtype=bool)

        upper = np.searchsorted(times, cutoff_ns, side="right")
        lower = np.searchsorted(times, start_ns, side="right")
        n = upper - lower

        raw_prefix = _prefix(np.where(np.isfinite(raw), raw, 0.0))
        daily_prefix = _prefix(np.where(np.isfinite(daily), daily, 0.0))
        bad_prefix = _count_prefix(~interval_ok)
        nonfinite_prefix = _count_prefix(~np.isfinite(raw) | ~np.isfinite(daily))
        nonregular_prefix = _count_prefix(~regular)

        has = n > 0
        count[:, position] = n
        bad_interval[:, position] = bad_prefix[upper] - bad_prefix[lower]
        nonfinite[:, position] = nonfinite_prefix[upper] - nonfinite_prefix[lower]
        nonregular[:, position] = nonregular_prefix[upper] - nonregular_prefix[lower]
        daily_total[has, position] = (daily_prefix[upper] - daily_prefix[lower])[has]
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_mean[has, position] = ((raw_prefix[upper] - raw_prefix[lower]) / n)[has]
        last_position = upper - 1
        last_rate[has, position] = raw[last_position][has]
        earlier = upper - 1 - lower
        with np.errstate(divide="ignore", invalid="ignore"):
            earlier_mean = (daily_prefix[upper - 1] - daily_prefix[lower]) / earlier
            last_daily = daily[last_position]
            score[:, position] = np.where(has, earlier_mean - last_daily, np.nan)

    gate = (
        (count >= common.MIN_EVENTS)
        & (bad_interval == 0)
        & (nonfinite == 0)
        & (nonregular == 0)
        & np.isfinite(score)
        & np.isfinite(daily_mean)
    )
    score = np.where(gate, score, np.nan)
    daily_mean = np.where(gate, daily_mean, np.nan)
    daily_total = np.where(gate, daily_total, np.nan)
    last_rate = np.where(gate, last_rate, np.nan)

    index = dates
    frame = lambda array, dtype=None: pd.DataFrame(  # noqa: E731 - local helper
        np.asarray(array, dtype=dtype) if dtype is not None else array,
        index=index, columns=columns)
    return {
        "count": frame(count),
        "score": frame(score),
        "daily_mean": frame(daily_mean),
        "daily_total": frame(daily_total),
        "last_rate": frame(last_rate),
        "bad_interval": frame(bad_interval),
        "nonfinite": frame(nonfinite),
        "nonregular": frame(nonregular),
        "gate": frame(gate, dtype=bool),
    }


def event_score(prepared: pd.DataFrame, dates, symbols) -> pd.DataFrame:
    return window_matrices(prepared, dates, symbols)["score"]


def daily_control(prepared: pd.DataFrame, dates, symbols) -> pd.DataFrame:
    """``-daily_mean``: the same window, the plain mean, the registered direction."""
    return -window_matrices(prepared, dates, symbols)["daily_mean"]


def overlay(base: pd.DataFrame, candidate: pd.DataFrame, eligible: pd.DataFrame,
            *, weight: float = common.WEIGHT) -> pd.DataFrame:
    """``(1-w) * base + w * z(candidate)``, renormalised, NaN candidate = zero.

    A coin with no candidate value keeps its base score at full ``(1-w)`` weight
    instead of being erased to the cross-sectional mean, which is the defect the
    5m recheck repaired. With ``weight == 0`` the base is returned untouched.
    """
    from Reinforcement_Learning.pool import normalize

    if weight == 0.0:
        return base.copy()
    eligible_arr = eligible.to_numpy(dtype=bool)
    raw = candidate.reindex(index=base.index, columns=base.columns).to_numpy(dtype=float)
    z = normalize(raw, eligible_arr, fill=False)
    contribution = np.where(np.isfinite(z), z, 0.0)
    mixed = (1.0 - weight) * base.to_numpy(dtype=float) + weight * contribution
    values = normalize(mixed, eligible_arr, fill=True)
    return pd.DataFrame(values, index=base.index, columns=base.columns)
