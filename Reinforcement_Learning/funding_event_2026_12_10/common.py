"""Event-level funding research round — paths, frozen registration, fingerprints.

Registered before the first read of any candidate return
-------------------------------------------------------
Everything in ``REGISTRATION`` is frozen: the formula, its direction, the event
availability rule, the missing/coverage gates, the four fold windows, the
comparison family, the economic target and the stop rules. The audit may look at
coverage; it may not look at returns. ``frozen_at`` records the order of
operations, not a wall clock: the registration file is written and hashed before
``ledger`` runs, and ``verify`` re-checks that no registered value moved.

One candidate, one direction, one window
----------------------------------------
No parameter is searched. A failing result is recorded as failing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "crypto_quant.h5"
V3 = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v3_2026-12-09"

RUNS = ROOT / "Reinforcement_Learning" / "runs" / "funding_event_2026-12-10"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "funding_event_2026-12-10"

#: 2024 folds copied verbatim from the frozen v3 variant. Read, never re-derived.
FOLDS = (
    (("2024-01-01", "2024-03-31"), ("2024-04-01", "2024-05-31")),
    (("2024-01-01", "2024-04-30"), ("2024-06-01", "2024-07-31")),
    (("2024-01-01", "2024-06-30"), ("2024-08-01", "2024-09-30")),
    (("2024-01-01", "2024-08-31"), ("2024-10-01", "2024-11-30")),
)
SEGMENTS = tuple(fold[1] for fold in FOLDS)

#: Signal availability. The signal date is ``D``; every funding event used must
#: carry ``funding_time <= D 23:50:00 UTC``. The frozen raw store timestamps are
#: settlement times, so this is a conservative buffer *after* the day's last
#: settlement (Binance settles on the hour, latest 23:00 for hourly contracts).
CUTOFF = "23:50:00"
WINDOW_HOURS = 24.0

#: An event's settlement interval is the gap to the previous observed event of the
#: same instrument. Only these durations are treated as a real cadence; anything
#: else is an unobserved settlement and takes the coin-day to NaN.
TRUSTED_INTERVALS_HOURS = (1.0, 2.0, 4.0, 8.0)
INTERVAL_TOLERANCE_S = 1.0
SCALE_HOURS = 24.0          # rates are rescaled to a per-24h basis
MIN_EVENTS = 3              # at least two "earlier" events plus the last one

WEIGHT = 0.10               # fixed overlay weight, every arm
BLOCK = 5                   # primary block length in UTC days
BLOCKS = (5, 10, 20)        # sensitivity
SEED = 20261210
BAR_BP_PER_DAY = 2.0        # economic target for the primary comparison

#: The one registered candidate. ``score = mean(earlier) - last`` on a per-24h
#: scale; higher score means the last settlement turned more negative than the
#: coin's own recent settlements, so higher score should mean higher forward
#: relative return.
EVENT_DIRECTION = 1
DAILY_DIRECTION = -1        # daily control: more negative funding -> long

REGISTRATION = {
    "candidate": "funding_event_last_vs_earlier_24h",
    "direction": EVENT_DIRECTION,
    "formula": (
        "score = mean(r_i * 24/h_i for earlier events i) - r_last * 24/h_last, "
        "over the events of one instrument with cutoff-24h < funding_time <= cutoff"
    ),
    "cutoff_utc": CUTOFF,
    "window_hours": WINDOW_HOURS,
    "scale_hours": SCALE_HOURS,
    "trusted_intervals_hours": list(TRUSTED_INTERVALS_HOURS),
    "interval_tolerance_seconds": INTERVAL_TOLERANCE_S,
    "min_events": MIN_EVENTS,
    "daily_control": "negative of the cutoff-aligned 24h mean raw funding rate",
    "daily_direction": DAILY_DIRECTION,
    "weight": WEIGHT,
    "folds": [[list(fit), list(score)] for fit, score in FOLDS],
    "comparisons": ["event-base", "daily-base", "daily_event-base", "event-daily"],
    "block_days": BLOCK,
    "sensitivity_blocks": list(BLOCKS),
    "economic_target_bp_per_day": BAR_BP_PER_DAY,
    "min_coverage": 0.60,
    "min_fold_ic_positive": 3,
    "min_marginal_ic": 0.0,
    "stop_rules": [
        "stop before any candidate return is read if PIT coverage of the event rule "
        "falls below min_coverage on any fold",
        "stop if the construction duplicates an existing registered factor or a "
        "rejected construction in the research ledger",
        "record, never re-tune, a failing formula or a failing direction",
    ],
    "sealed": {"2025": "candidate returns stay sealed unless 2024 pass conditions hold",
               "2026": "sealed for this round, no exception"},
}

#: Files whose bytes decide what a number means.
CODE_FILES = (
    "factor_common/backtest.py",
    "factor_common/funding.py",
    "factor_common/grouping.py",
    "factor_common/labels.py",
    "factor_common/metrics.py",
    "factor_common/profiles.py",
    "factor_common/value_engine.py",
    "factor_common/data_provider.py",
    "Reinforcement_Learning/market.py",
    "Reinforcement_Learning/pool.py",
    "Reinforcement_Learning/grammar.py",
    "Reinforcement_Learning/dfq_v2/acceptance.py",
    "Reinforcement_Learning/dfq_v2/grammar2.py",
    "Reinforcement_Learning/dfq_v2/windows.py",
    "Reinforcement_Learning/dfq_v4/power.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def combined(values: dict) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def digests() -> dict:
    out = {}
    for name in CODE_FILES:
        path = ROOT / name
        if path.is_file():
            out[name] = sha256_file(path)
    for path in sorted((ROOT / "Reinforcement_Learning" / "funding_event_2026-12-10").glob("*.py")):
        out[str(path.relative_to(ROOT))] = sha256_file(path)
    return out


def registration_digest() -> str:
    return combined(REGISTRATION)


def data_fingerprint(path: Path = DATA) -> dict:
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "bytes": stat.st_size,
            "sha256": sha256_file(path)}


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def dump(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def load(path: Path):
    return json.loads(Path(path).read_text())
