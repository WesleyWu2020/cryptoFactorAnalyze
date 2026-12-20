"""Read-only access to last round's archived ledgers.

Every matrix built here is a pure function of files already on disk. The fold
segments are imported from the previous package rather than retyped, so the
boundaries used by the correction are the frozen ones by construction.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import common as prior
from Reinforcement_Learning.candspace_2026_12_10 import ledger as prior_ledger

ROOT = prior.ROOT
PRIOR_RUNS = prior.RUNS
PRIOR_FOLD_LEDGERS = PRIOR_RUNS / "fold_ledgers"
PRIOR_SCORING = PRIOR_RUNS / "scoring"

RUNS = ROOT / "Reinforcement_Learning" / "runs" / "candspace_fix_2026-12-10"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "candspace_fix_2026-12-10"

SEGMENTS = tuple(tuple(segment) for segment in prior.SEGMENTS)
CANDIDATE_NAMES = prior.CANDIDATE_NAMES
BLOCKS = prior.BLOCKS
BLOCK = prior.BLOCK
SEED = prior.SEED
TOP_K = prior.TOP_K
BAR_BP_PER_DAY = prior.BAR_BP_PER_DAY
SCORERS = prior.SCORERS

SCENARIOS = ("gross", "trading_net", "all_costs")
BOOKS = ("long_short", "long_only")


@functools.lru_cache(maxsize=None)
def _series(name: str, scenario: str, book: str, fold: int) -> pd.Series:
    series = prior_ledger._read(PRIOR_FOLD_LEDGERS / "ledgers" / f"fold{fold}",
                                name, scenario, book)
    return series.sort_index()


def fold_series(name: str, scenario: str = "all_costs", book: str = "long_short") -> list:
    """The four fold series, in fold order, never concatenated here."""
    return [_series(name, scenario, book, fold) for fold in range(len(SEGMENTS))]


def panel(names, scenario: str = "all_costs", book: str = "long_short") -> pd.DataFrame:
    """``T x N`` on the union of the four folds' dates, in chronological order.

    Concatenation is for *indexing* only. Any resampling must go back through
    :func:`fold_slices`, because a block drawn on this frame's row positions can
    cross a fold seam or jump a real calendar gap.
    """
    parts = [fold_series(name, scenario, book) for name in names]
    frame = pd.DataFrame({name: pd.concat(series) for name, series in zip(names, parts, strict=True)})
    return frame.sort_index()


def paired_panel(scenario: str = "all_costs", book: str = "long_short",
                 names=CANDIDATE_NAMES) -> pd.DataFrame:
    """Daily ``candidate - base``, same scenario, same book, same fold."""
    base = panel(("base",), scenario, book)["base"]
    candidates = panel(names, scenario, book)
    return candidates.sub(base, axis=0)


def fold_slices(frame: pd.DataFrame) -> list:
    """Split a date-indexed frame back into its four fold segments.

    A row belongs to exactly one fold. Membership is decided by the frozen
    segment bounds, and an assertion checks that no date falls in two folds —
    that would silently double-count a day in the pooled statistic.
    """
    parts = []
    seen = []
    for start, end in SEGMENTS:
        mask = (frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))
        part = frame.loc[mask]
        seen.append(part.index)
        parts.append(part)
    joined = pd.Index(np.concatenate([idx.to_numpy() for idx in seen if len(idx)])) if seen else pd.Index([])
    if len(joined) and len(set(joined)) != len(joined):
        raise RuntimeError("a date belongs to more than one fold")
    if len(joined) != len(frame):
        raise RuntimeError("a date in the panel belongs to no fold")
    return parts


def calendar_block_values(frame: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    """Reindex one fold onto its own daily calendar, gaps kept as ``NaN``.

    The span is the fold's *observed* span, matching ``dfq_v4.power._aligned``:
    padding the nominal bounds would move every block start without adding a
    day of information.
    """
    if part.empty:
        return part
    calendar = pd.date_range(part.index.min(), part.index.max(), freq="D")
    return part.reindex(calendar)


def frozen_prereg() -> dict:
    return prior.load(PRIOR_SCORING / "prereg.json")


def frozen_rankings() -> dict:
    return prior.load(PRIOR_SCORING / "rankings.json")


def prior_analysis() -> dict:
    return prior.load(PRIOR_FOLD_LEDGERS / "analysis.json")


def dump(path: Path, payload) -> Path:
    return prior.dump(path, payload)
