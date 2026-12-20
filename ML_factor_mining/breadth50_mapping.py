"""Mapping-layer λ-shrinkage and δ-buffer for the breadth-50 experiment.

``residual_targets.map_pool_targets`` re-picks each baseline leg inside its 40%
candidate pool with a *fixed* blend of baseline and model ranking::

    key = 0.5 * percentile(base inside the pool)
        + 0.5 * percentile(model inside its baseline group)

That weight is the single parameter this module exposes.  Nothing else about
the mapping changes: the candidate pools, the slot counts, the per-name weight
magnitudes, the 40% pool share, the five baseline groups and the tie-breaking
are all inherited from the frozen implementation.  ``λ = 0`` must reproduce the
baseline legs exactly and ``λ = 0.5`` must reproduce ``map_pool_targets``
exactly; both are asserted by the caller.

The optional ``δ`` buffer keeps an incumbent name unless a challenger's key
exceeds the incumbent it would displace by at least ``δ``.  The buffer is state
carrying, so it only advances on dates whose target is actually executed (the
day before a scheduled execution open); every other date receives the
unbuffered selection because it never trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .residual_targets import _percentile

DEFAULT_LAMBDA = 0.5
POOL_SHARE = 0.4


def pool_key(base_score: pd.Series, increment: pd.Series, groups: pd.Series,
             pool: list, direction: int, lam: float) -> tuple[list, pd.Series]:
    """Rank one 40% pool by the λ-blended key; return ``(names, key)``.

    ``direction`` flips both percentile terms (short legs rank on the negated
    score).  A missing ``increment`` becomes a neutral 0.5 percentile, i.e. a
    fallback to the baseline ordering rather than removal from the pool.  The
    final sort is a stable mergesort on the key, so ties keep the pool order.
    """
    if isinstance(lam, bool) or not isinstance(lam, (int, float)):
        raise TypeError("lambda must be a number")
    if not 0.0 <= float(lam) <= 1.0:
        raise ValueError("lambda must lie in [0, 1]")
    lam = float(lam)
    names = [name for name in pool
             if np.isfinite(base_score.get(name, np.nan))
             and np.isfinite(groups.get(name, np.nan))]
    if not names:
        return [], pd.Series(dtype="float64")
    base = pd.Series({name: float(base_score[name]) for name in names})
    if direction < 0:
        base = -base
    base_percentile = _percentile(base)

    group_values = pd.Series({name: float(groups[name]) for name in names})
    increments = pd.Series({name: float(increment.get(name, np.nan)) for name in names})
    increment_percentile = pd.Series(0.5, index=names)
    for group_id in sorted(group_values.unique()):
        members = group_values.index[group_values.eq(group_id)]
        present = increments.loc[members].dropna()
        if present.empty:
            continue
        values = present if direction > 0 else -present
        increment_percentile.loc[present.index] = _percentile(values)
    key = (1.0 - lam) * base_percentile + lam * increment_percentile.reindex(names)
    ordered = key.sort_values(ascending=False, kind="mergesort")
    return list(ordered.index), key


def _select_with_buffer(date, side, order, key, incumbents, members, slots, delta):
    """Apply the δ band to one leg; return ``(chosen, blocked_rows, forced_rows)``.

    ``members`` is the set of names that are tradable *and* inside the pool;
    ``order`` is the unbuffered ranking.  An incumbent outside ``members`` is
    removed unconditionally (pool exit or untradable) and recorded as forced.
    """
    rank = {name: index for index, name in enumerate(order)}
    incumbent_set = set(incumbents)
    forced, blocked = [], []

    def position(name):
        return rank.get(name, len(order))

    kept_candidates, evicted = [], []
    for name in incumbents:
        if name in members:
            kept_candidates.append(name)
        else:
            forced.append({"date": date, "side": side, "instrument": name,
                           "reason": "pool_exit"})
    desired = order[:slots]
    keep = [name for name in desired if name in incumbent_set]
    dropped = [name for name in kept_candidates if name not in desired]
    inflow = [name for name in desired if name not in incumbent_set]
    result = list(keep)
    remaining = slots - len(result)
    retained = sorted(dropped, key=lambda name: (-key[name], position(name)))
    queue = sorted(inflow, key=lambda name: (-key[name], position(name)))
    if not incumbents:
        forced.append({"date": date, "side": side, "instrument": "-",
                       "reason": "initial_build"})
    while remaining > 0:
        if not queue and not retained:
            break
        if not retained:
            result.append(queue.pop(0))
            remaining -= 1
            continue
        if not queue:
            result.append(retained.pop())
            remaining -= 1
            continue
        worst = retained[-1]
        best = queue[0]
        margin = float(key[best] - key[worst])
        if margin >= delta:
            retained.pop()
            result.append(queue.pop(0))
            remaining -= 1
        else:
            retained.pop()
            result.append(worst)
            remaining -= 1
            blocked.append({"date": date, "side": side, "instrument": worst,
                            "candidate": best, "margin": margin, "delta": float(delta)})
    for name in retained:
        forced.append({"date": date, "side": side, "instrument": name,
                       "reason": "slot_shrink"})
    evicted.extend(name for name in retained)
    return result, blocked, forced


def _pools(base, group_row, share=POOL_SHARE):
    valid = base.notna() & group_row.notna()
    ranked = base[valid].sort_values(kind="mergesort")
    pool_size = max(1, int(np.ceil(share * len(ranked))))
    return list(ranked.index[-pool_size:]), list(ranked.index[:pool_size]), ranked


def _increment_row(increment, date, base):
    if increment is None or date not in increment.index:
        return pd.Series(np.nan, index=base.index)
    return increment.loc[date].reindex(base.index)


def map_targets(base_targets: pd.DataFrame, base_score: pd.DataFrame,
                increment: pd.DataFrame, groups: pd.DataFrame,
                lam: float = DEFAULT_LAMBDA) -> pd.DataFrame:
    """λ-generalised ``map_pool_targets``; λ=0 → baseline, λ=0.5 → frozen rule."""
    if not base_targets.index.equals(base_score.index):
        raise ValueError("baseline targets and scores must share dates")
    out = pd.DataFrame(0.0, index=base_targets.index, columns=base_targets.columns)
    for date in base_targets.index:
        weights = base_targets.loc[date]
        long_slots = weights[weights > 0]
        short_slots = weights[weights < 0]
        if long_slots.empty and short_slots.empty:
            continue
        base = base_score.loc[date]
        group_row = groups.loc[date]
        if not np.isfinite(base.to_numpy(dtype="float64")).any():
            out.loc[date] = weights.fillna(0.0)
            continue
        inc = _increment_row(increment, date, base)
        long_pool, short_pool, _ = _pools(base, group_row)
        if not long_slots.empty:
            magnitude = float(long_slots.abs().iloc[0])
            names, _key = pool_key(base, inc, group_row, long_pool, +1, lam)
            chosen = names[:len(long_slots)]
            if chosen:
                out.loc[date, chosen] = magnitude
        if not short_slots.empty:
            magnitude = float(short_slots.abs().iloc[0])
            names, _key = pool_key(base, inc, group_row, short_pool, -1, lam)
            chosen = names[:len(short_slots)]
            if chosen:
                out.loc[date, chosen] = -magnitude
    return out


def map_targets_buffered(base_targets: pd.DataFrame, base_score: pd.DataFrame,
                         increment: pd.DataFrame, groups: pd.DataFrame,
                         *, lam: float = DEFAULT_LAMBDA, delta: float = 0.05,
                         signal_dates=None):
    """λ mapping plus an incumbent-retention band of width ``delta``.

    ``signal_dates`` are the dates whose target the executor actually sees (the
    day before a scheduled execution open).  The buffer state advances only on
    those dates, so the incumbents are the names the account really holds.
    Dates outside the set receive the unbuffered λ selection; they never trade.

    Returns ``(targets, blocked, forced)`` where the two frames record every
    replacement the band prevented and every incumbent removed for a reason
    other than the band.
    """
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or delta < 0:
        raise ValueError("delta must be a nonnegative number")
    if not base_targets.index.equals(base_score.index):
        raise ValueError("baseline targets and scores must share dates")
    signals = None if signal_dates is None else {pd.Timestamp(day) for day in signal_dates}
    state = {"long": [], "short": []}
    out = pd.DataFrame(0.0, index=base_targets.index, columns=base_targets.columns)
    blocked_rows, forced_rows = [], []
    for date in base_targets.index:
        weights = base_targets.loc[date]
        long_slots = weights[weights > 0]
        short_slots = weights[weights < 0]
        if long_slots.empty and short_slots.empty:
            state = {"long": [], "short": []}
            continue
        base = base_score.loc[date]
        group_row = groups.loc[date]
        if not np.isfinite(base.to_numpy(dtype="float64")).any():
            out.loc[date] = weights.fillna(0.0)
            state = {"long": [], "short": []}
            continue
        inc = _increment_row(increment, date, base)
        long_pool, short_pool, _ = _pools(base, group_row)
        active = signals is None or date in signals
        legs = (("long", long_slots, long_pool, +1), ("short", short_slots, short_pool, -1))
        for side, slots, pool, direction in legs:
            if slots.empty:
                if active:
                    state[side] = []
                continue
            magnitude = float(slots.abs().iloc[0])
            names, key = pool_key(base, inc, group_row, pool, direction, lam)
            if not active:
                chosen = names[:len(slots)]
            else:
                chosen, blocked, forced = _select_with_buffer(
                    date, side, names, key, state[side], set(pool),
                    len(slots), float(delta))
                blocked_rows.extend(blocked)
                forced_rows.extend(forced)
                state[side] = list(chosen)
            if chosen:
                out.loc[date, chosen] = magnitude * direction
    blocked_frame = pd.DataFrame(blocked_rows, columns=("date", "side", "instrument",
                                                        "candidate", "margin", "delta"))
    forced_frame = pd.DataFrame(forced_rows, columns=("date", "side", "instrument", "reason"))
    return out, blocked_frame, forced_frame


def execution_signal_dates(index, anchor="2024-01-01", rebalance_days: int = 3,
                           signal_start="2024-12-31", signal_end="2026-09-30"):
    """Dates whose target is used by an execution open, mirroring the engine.

    The backtest executes on ``day`` when ``(day - anchor).days % 3 == 0`` and
    ``day - 1`` carries a non-NaN target inside the signal window, so the
    executed target always comes from ``day - 1``.
    """
    dates = pd.DatetimeIndex(index)
    anchor = pd.Timestamp(anchor)
    start, end = pd.Timestamp(signal_start), pd.Timestamp(signal_end)
    present = set(dates)
    scheduled = {day for day in dates if (day - anchor).days % rebalance_days == 0}
    signals = []
    for day in sorted(scheduled):
        signal = day - pd.Timedelta(days=1)
        if signal not in present or not start <= signal <= end:
            continue
        signals.append(signal)
    return signals


__all__ = ["DEFAULT_LAMBDA", "POOL_SHARE", "execution_signal_dates", "map_targets",
           "map_targets_buffered", "pool_key"]
