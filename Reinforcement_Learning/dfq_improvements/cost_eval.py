"""Cost-layer evaluation: holding-period and turnover-control variants.

The A2 combined score produces a long-short target on the 5-day rebalance grid.
This module changes only the *target path* handed to the existing full-cost
ledger, leaving the signal and the A2 weights untouched:

``base``
    current rule, target refreshed on every 5-day grid date.
``hold10`` / ``hold20``
    refresh the target every 2 / 4 grid dates and hold it in between, i.e. a
    10-day / 20-day holding period instead of 5 days.
``partial50``
    convex partial adjustment ``w_t = 0.5 w_{t-1} + 0.5 target_t``.
``band02``
    per-name no-trade band of 2% NAV: a name is only moved when its target
    differs from the held weight by more than the band.
``smooth5_hold10``
    causal 5-day trailing mean of the raw signal before the A2 combination,
    then a 10-day holding period.

Every variant is paired with the base A2 account under the *same* target rule,
so the reported difference is the candidate's incremental net bp/day net of the
cost regime, not a comparison against the unadjusted base.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements import source_panels
from Reinforcement_Learning.dfq_robustness import common, selection
from Reinforcement_Learning.pool import normalize

VARIANTS = ("base", "hold10", "hold20", "partial50", "band02", "smooth5_hold10")
SMOOTH = {"smooth5_hold10": (5, 2)}  # window days, holding in grid steps
HOLD = {"hold10": 2, "hold20": 4}
PARTIAL = {"partial50": 0.5}
BAND = {"band02": 0.02}
COLS = ("net_bp", "price_pnl_bp", "funding_bp", "fee_bp", "slip_bp", "turnover")


# --------------------------------------------------------------------- target rules
def hold_targets(targets, every):
    """Refresh the row every ``every`` grid dates and hold it otherwise."""
    if type(every) is not int or every < 1:
        raise ValueError("every must be a positive integer")
    if every == 1:
        return targets.copy()
    keep = np.arange(len(targets)) % every == 0
    masked = targets.where(pd.Series(keep, index=targets.index), axis=0)
    return masked.ffill().fillna(0.0)


def partial_targets(targets, alpha):
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    values = targets.to_numpy(dtype=float)
    out = np.empty_like(values)
    state = np.zeros(values.shape[1])
    for index, row in enumerate(values):
        state = state + alpha * (row - state)
        out[index] = state
    return pd.DataFrame(out, index=targets.index, columns=targets.columns)


def band_targets(targets, band):
    if band < 0:
        raise ValueError("band must be non-negative")
    values = targets.to_numpy(dtype=float)
    out = np.empty_like(values)
    state = np.zeros(values.shape[1])
    for index, row in enumerate(values):
        move = np.abs(row - state) > band
        state = np.where(move, row, state)
        gross = np.abs(state).sum()
        if gross > 1.0 + 1e-12:
            state = state / gross
        out[index] = state
    return pd.DataFrame(out, index=targets.index, columns=targets.columns)


def _repair_mandate(values):
    """Zero-sum and gross<=1 repair after dropping names outside the universe."""
    sums = values.sum(axis=1)
    bad = np.abs(sums) > 1e-12
    if bad.any():
        gross = np.maximum(np.abs(values[bad]).sum(axis=1), 1e-12)
        values[bad] -= sums[bad, None] * np.abs(values[bad]) / gross[:, None]
    gross = np.abs(values).sum(axis=1)
    over = gross > 1.0 + 1e-12
    if over.any():
        values[over] /= gross[over, None]
    return values


def _restrict(targets, tradable):
    """A held/decayed weight cannot survive outside the eligible universe."""
    if tradable is None:
        return targets
    mask = tradable.reindex(index=targets.index, columns=targets.columns).fillna(False).to_numpy()
    values = targets.to_numpy(dtype=float).copy()
    values[~mask] = 0.0
    values = _repair_mandate(values)
    return pd.DataFrame(values, index=targets.index, columns=targets.columns)


def apply_variant(targets, variant, tradable=None):
    """Map a target panel through the named cost rule (base returns a copy).

    ``tradable`` is the boolean universe mask on the account grid.  Base
    targets already carry zero weight for ineligible names; carried-forward
    targets of the holding/band variants must enforce the same rule so a
    stale position cannot be held through a delisting or unknown funding day.
    """
    if variant == "base":
        out = targets.copy()
    elif variant in HOLD:
        out = hold_targets(targets, HOLD[variant])
    elif variant in PARTIAL:
        out = partial_targets(targets, PARTIAL[variant])
    elif variant in BAND:
        out = band_targets(targets, BAND[variant])
    elif variant in SMOOTH:
        _, every = SMOOTH[variant]
        out = hold_targets(targets, every)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return _restrict(out, tradable)


# --------------------------------------------------------------------- statistics
def block_stats(series, *, block=10, draws=4000, seed=20261215):
    values = np.asarray(pd.Series(series).dropna(), dtype=float)
    count = len(values)
    if count < 20:
        mean = float(values.mean()) if count else None
        return {"days": count, "mean": mean, "low90": None, "high90": None, "se": None, "t": None}
    rng = np.random.default_rng(seed)
    starts = rng.integers(count, size=(draws, (count + block - 1) // block))
    ids = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :count] % count
    boot = values[ids].mean(axis=1)
    mean = float(values.mean())
    se = float(boot.std(ddof=1))
    low, high = np.quantile(boot, [0.05, 0.95])
    return {"days": count, "mean": mean, "low90": float(low), "high90": float(high),
            "se": se, "t": mean / se if se > 0 else None}


def _book_stats(book, base_book=None):
    out = {}
    for column in COLS:
        value = float(book[column].mean())
        if base_book is not None:
            value -= float(base_book[column].mean())
        out[column] = value
    return out


# --------------------------------------------------------------------- worker
_WORK: dict = {}


def _init_worker(role, start, end, base_members, magnitude, variants):
    market = source_panels.data_market(role)
    parser = source_panels.parser_for(market)
    eligible = market.eligible
    eligible_np = eligible.to_numpy()
    base_scores = None
    for member in base_members:
        panel = normalize(source_panels.values(market, member).to_numpy(), eligible_np, fill=True)
        base_scores = member["weight"] * panel if base_scores is None else base_scores + member["weight"] * panel
    base_scores = pd.DataFrame(base_scores, index=market.eligible.index, columns=market.eligible.columns)
    account = common.Account(market, pd.Timestamp(start), pd.Timestamp(end))
    tradable = market.eligible.reindex(account.days)
    base_targets = account.targets(base_scores)
    base_books = {}
    for variant in variants:
        if variant == "standalone":
            continue
        transformed = apply_variant(base_targets, variant, tradable)
        base_books[variant] = account.run(transformed)
    _WORK.clear()
    _WORK.update(market=market, parser=parser, eligible=eligible, eligible_np=eligible_np,
                 base_scores=base_scores, account=account, base_targets=base_targets,
                 tradable=tradable, base_books=base_books, magnitude=float(magnitude))


def _evaluate_basket(row, variants, save_daily):
    """Equal-weight basket of signed members through the same target variants."""
    market = _WORK["market"]
    account = _WORK["account"]
    eligible = _WORK["eligible"]
    eligible_np = _WORK["eligible_np"]
    members = row["basket"]
    zdfs, signed = {}, []
    for member in members:
        raw = source_panels.values(market, member)
        zdfs[member["key"]] = pd.DataFrame(
            normalize(raw.to_numpy(), eligible_np, fill=True),
            index=eligible.index, columns=eligible.columns)
        signed.append(selection.Candidate(member, member["key"], member.get("arm", row["arm"]), 0))
    combined = selection.combine(_WORK["base_scores"], signed, zdfs, eligible, _WORK["magnitude"])
    record = {"key": row["key"], "arm": row["arm"], "formula": row["formula"],
              "family": None, "lead": None, "skeleton": None, "direction": None,
              "status": "ok", "variants": {}}
    daily = {}
    try:
        for variant in variants:
            if variant == "standalone" or variant in SMOOTH:
                continue
            targets = apply_variant(account.targets(combined), variant, _WORK["tradable"])
            book = account.run(targets)
            diff = book.net_bp - _WORK["base_books"][variant].net_bp
            stats = _book_stats(book, _WORK["base_books"][variant])
            stats["mean_bp"] = float(diff.mean())
            record["variants"][variant] = stats
            if save_daily:
                daily[variant] = diff.astype(float).to_numpy()
    except Exception as error:  # noqa: BLE001
        record["status"] = f"account_error:{type(error).__name__}:{error}"
    return record, daily


def _evaluate_one(row, variants, save_daily):
    if row.get("basket"):
        return _evaluate_basket(row, variants, save_daily)
    market = _WORK["market"]
    account = _WORK["account"]
    eligible = _WORK["eligible"]
    eligible_np = _WORK["eligible_np"]
    member = {"name": f"{row['arm']}_{row['key'][:8]}", "formula": row["formula"],
              "ast": row["ast"], "rpn": row["rpn"],
              "weight": float(np.sign(row["direction"]) * 0.1)}
    try:
        raw = source_panels.values(market, member)
    except Exception as error:  # noqa: BLE001
        return {"key": row["key"], "arm": row["arm"], "formula": row["formula"],
                "status": f"value_error:{type(error).__name__}:{error}"}, {}
    zdf = pd.DataFrame(normalize(raw.to_numpy(), eligible_np, fill=True),
                       index=eligible.index, columns=eligible.columns)
    signed = selection.Candidate(member, row["key"], row["arm"], 0)
    record = {"key": row["key"], "arm": row["arm"], "formula": row["formula"],
              "family": row.get("family"), "lead": row.get("lead"),
              "skeleton": row.get("skeleton"), "direction": int(row["direction"]),
              "status": "ok", "variants": {}}
    daily = {}
    try:
        for variant in variants:
            if variant == "standalone":
                signal = pd.DataFrame(
                    normalize(raw.to_numpy(), eligible_np, fill=False) * row["direction"],
                    index=eligible.index, columns=eligible.columns)
                book = account.run(account.targets(signal))
                record["standalone"] = _book_stats(book)
                if save_daily:
                    daily["standalone"] = book.net_bp.astype(float).to_numpy()
                continue
            if variant in SMOOTH:
                window, _ = SMOOTH[variant]
                smoothed = raw.rolling(int(window), min_periods=1).mean()
                zs = pd.DataFrame(normalize(smoothed.to_numpy(), eligible_np, fill=True),
                                  index=eligible.index, columns=eligible.columns)
                combined = selection.combine(_WORK["base_scores"], [signed],
                                             {row["key"]: zs}, eligible, _WORK["magnitude"])
            else:
                combined = selection.combine(_WORK["base_scores"], [signed],
                                             {row["key"]: zdf}, eligible, _WORK["magnitude"])
            targets = apply_variant(account.targets(combined), variant, _WORK["tradable"])
            book = account.run(targets)
            diff = book.net_bp - _WORK["base_books"][variant].net_bp
            stats = _book_stats(book, _WORK["base_books"][variant])
            stats["mean_bp"] = float(diff.mean())
            record["variants"][variant] = stats
            if save_daily:
                daily[variant] = diff.astype(float).to_numpy()
    except Exception as error:  # noqa: BLE001
        record["status"] = f"account_error:{type(error).__name__}:{error}"
    return record, daily


def _chunk(task):
    rows, variants, save_daily = task
    records, series = [], {}
    for row in rows:
        record, daily = _evaluate_one(row, variants, save_daily)
        records.append(record)
        if daily:
            series[row["key"]] = daily
    calendar = None
    if save_daily and _WORK.get("account") is not None:
        calendar = [str(date.date()) for date in _WORK["account"].calendar]
    return records, series, calendar


def run_candidates(role, start, end, rows, base_members, magnitude, *,
                   variants=VARIANTS, workers=4, save_daily=False, chunk=1, label=""):
    """Evaluate candidate rows under the requested target variants."""
    rows = list(rows)
    if not rows:
        return {}, {}, []
    tasks = [([row for row in rows[index:index + chunk]], tuple(variants), bool(save_daily))
             for index in range(0, len(rows), chunk)]
    records, daily, calendar = {}, {}, []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                             mp_context=get_context("spawn"), initializer=_init_worker,
                             initargs=(role, str(start), str(end),
                                       [dict(member) for member in base_members],
                                       float(magnitude), tuple(variants))) as pool:
        for index, (part, series, cal) in enumerate(pool.map(_chunk, tasks), 1):
            for record in part:
                records[record["key"]] = record
            for key, values in series.items():
                daily[key] = values
            if cal and not calendar:
                calendar = cal
            if index % 5 == 0 or index == len(tasks):
                print(f"{label or role}: {len(records)}/{len(rows)} "
                      f"({time.perf_counter() - started:.1f}s)", flush=True)
    return records, daily, calendar


def records_frame(records):
    rows = []
    for key, record in records.items():
        flat = {name: record.get(name) for name in
                ("key", "arm", "formula", "family", "lead", "skeleton", "direction", "status")}
        if "standalone" in record:
            for name, value in record["standalone"].items():
                flat[f"standalone_{name}"] = value
        for variant, block in (record.get("variants") or {}).items():
            for name, value in block.items():
                flat[f"{variant}_{name}"] = value
        rows.append(flat)
    return pd.DataFrame(rows)
