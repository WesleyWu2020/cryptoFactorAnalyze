"""Full-cost account evaluations shared by DFQ v3 diagnostics and validation.

The expensive operation is ``common.Account.run`` (a full daily ledger over the
cross-section).  This module keeps a market/account per worker so that batches
of candidate modes can be evaluated without reloading data.

Modes
-----
standalone
    Long-short account from the candidate signal alone (direction frozen).
overlay_new / overlay_old
    A2 anchor: ``base_scores + magnitude * sign * z`` for a supplied magnitude.
smooth_<window>
    Same overlay after a trailing rolling mean of the raw signal (causal).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import joint_head
from Reinforcement_Learning.dfq_robustness import common, evaluate, selection
from Reinforcement_Learning.pool import normalize

COLS = ("net_bp", "price_pnl_bp", "funding_bp", "fee_bp", "slip_bp", "turnover")
_WORK: dict = {}


def magnitude_stats(base_members):
    """A2 score weights in the old (mean) and corrected (gross) conventions."""
    mean = 0.1 * float(np.mean([abs(float(m["weight"])) for m in base_members]))
    gross = 0.1 * float(np.sum([abs(float(m["weight"])) for m in base_members]))
    return {"old": mean, "new": gross,
            "base_mean_abs": float(np.mean([abs(float(m["weight"])) for m in base_members])),
            "base_sum_abs": float(np.sum([abs(float(m["weight"])) for m in base_members]))}


def _member(row):
    return {"name": f"{row['arm']}_{row['key'][:8]}", "formula": row["formula"],
            "ast": row["ast"], "rpn": row["rpn"],
            "weight": float(np.sign(row["direction"]) * 0.1)}


def _summary(book, base_book=None):
    out = {}
    for col in COLS:
        value = float(book[col].mean())
        if base_book is not None:
            value -= float(base_book[col].mean())
        out[col] = value
    return out


def _init_worker(role, base, start, end, need_base):
    market = joint_head.data_market(role)
    generated = {"cutoff": str(joint_head.TRAIN_END.date()), "base": base, "banks": []}
    _, base_scores = evaluate.basis(market, generated)
    account = common.Account(market, pd.Timestamp(start), pd.Timestamp(end))
    base_book = account.run(account.targets(base_scores)) if need_base else None
    _WORK.clear()
    _WORK.update(market=market, base_scores=base_scores, account=account,
                 eligible=market.eligible, base_book=base_book)


def _evaluate_one(row, modes, magnitudes, windows, save_daily):
    market = _WORK["market"]
    account = _WORK["account"]
    eligible = _WORK["eligible"]
    eligible_np = eligible.to_numpy()
    member = _member(row)
    try:
        raw = common.values(market, member)
    except Exception as error:  # noqa: BLE001 - diagnostics record failures per candidate
        return {"key": row["key"], "arm": row["arm"], "formula": row["formula"],
                "status": f"value_error:{type(error).__name__}:{error}"}, {}
    zdf = pd.DataFrame(normalize(raw.to_numpy(), eligible_np, fill=True),
                       index=eligible.index, columns=eligible.columns)
    signed = selection.Candidate(member, row["key"], row["arm"], 0)
    record = {"key": row["key"], "arm": row["arm"], "formula": row["formula"],
              "family": row.get("family"), "lead": row.get("lead"),
              "skeleton": row.get("skeleton"), "direction": int(row["direction"]),
              "status": "ok"}
    daily = {}
    try:
        if "standalone" in modes:
            signal = pd.DataFrame(normalize(raw.to_numpy(), eligible_np, fill=False) * row["direction"],
                                  index=eligible.index, columns=eligible.columns)
            book = account.run(account.targets(signal))
            record["standalone"] = _summary(book)
            if save_daily:
                daily["standalone"] = book.net_bp.astype(float).tolist()
        for label in ("old", "new"):
            mode = f"overlay_{label}"
            if mode not in modes:
                continue
            magnitude = float(magnitudes[label])
            combined = selection.combine(_WORK["base_scores"], [signed], {row["key"]: zdf},
                                         eligible, magnitude)
            book = account.run(account.targets(combined))
            diff = book.net_bp - _WORK["base_book"].net_bp
            record[mode] = {**_summary(book, _WORK["base_book"]), "mean_bp": float(diff.mean())}
            if save_daily:
                daily[mode] = diff.astype(float).tolist()
        if "smooth" in modes:
            magnitude = float(magnitudes["new"])
            for window in windows:
                smoothed = raw.rolling(int(window), min_periods=1).mean()
                zs = pd.DataFrame(normalize(smoothed.to_numpy(), eligible_np, fill=True),
                                  index=eligible.index, columns=eligible.columns)
                combined = selection.combine(_WORK["base_scores"], [signed], {row["key"]: zs},
                                             eligible, magnitude)
                book = account.run(account.targets(combined))
                diff = book.net_bp - _WORK["base_book"].net_bp
                key = f"smooth_{int(window)}"
                record[key] = {**_summary(book, _WORK["base_book"]), "mean_bp": float(diff.mean())}
                if save_daily:
                    daily[key] = diff.astype(float).tolist()
    except Exception as error:  # noqa: BLE001
        record["status"] = f"account_error:{type(error).__name__}:{error}"
    return record, daily


def _chunk(task):
    rows, modes, magnitudes, windows, save_daily = task
    records, series = [], {}
    for row in rows:
        record, daily = _evaluate_one(row, modes, magnitudes, windows, save_daily)
        records.append(record)
        if daily:
            series[row["key"]] = daily
    calendar = None
    if save_daily and _WORK.get("account") is not None:
        calendar = [str(date.date()) for date in _WORK["account"].calendar]
    return records, series, calendar


def run_candidates(role, base, start, end, rows, *, modes=("overlay_new",),
                   magnitudes=None, windows=(), workers=4, need_base=True,
                   chunk=2, save_daily=False, label=""):
    """Evaluate rows in parallel, returning ``(records, daily, calendar)``.

    ``daily`` maps ``key -> {mode: [daily net bp]}`` when ``save_daily`` is true.
    """
    rows = list(rows)
    if not rows:
        return {}, {}, []
    magnitudes = magnitudes or {"old": 0.0, "new": 0.0}
    tasks = [([row for row in rows[index:index + chunk]], tuple(modes), dict(magnitudes),
              tuple(windows), bool(save_daily))
             for index in range(0, len(rows), chunk)]
    records, daily, calendar = {}, {}, []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                             mp_context=get_context("spawn"), initializer=_init_worker,
                             initargs=(role, base, str(start), str(end), bool(need_base))) as pool:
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
    """Flatten worker records into a tidy table with component columns."""
    rows = []
    for key, record in records.items():
        base = {k: record.get(k) for k in ("key", "arm", "formula", "family", "lead",
                                           "skeleton", "direction", "status")}
        for mode in ("standalone", "overlay_old", "overlay_new"):
            block = record.get(mode)
            if block:
                for column, value in block.items():
                    base[f"{mode}_{column}"] = value
        for mode, block in record.items():
            if mode.startswith("smooth_") and isinstance(block, dict):
                base[f"{mode}_mean_bp"] = block.get("mean_bp")
        rows.append(base)
    return pd.DataFrame(rows)
