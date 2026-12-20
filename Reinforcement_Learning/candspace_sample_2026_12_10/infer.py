"""Pooled-window inference: paired difference, block bootstrap, family correction, power.

One contiguous segment, so there is no seam to cross. Blocks are five consecutive
UTC dates on the real calendar, and a missing day stays missing — the block does
not shrink to the days that happen to exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from Reinforcement_Learning.dfq_v4.power import _aligned, _segment_draws, mde

from . import common

BP = 1e4
ONE_SEGMENT = tuple(common.WINDOW)
Z_ALPHA = norm.ppf(0.95)
Z_POWER = norm.ppf(0.80)


def _read(name: str, ledger_dir, scenario: str = "all_costs", book: str = "long_short") -> pd.Series:
    from .run import _read as read
    return read(ledger_dir, name, scenario, book)


def _block_draws(values: np.ndarray, block: int, draws: int, rng) -> np.ndarray:
    return _segment_draws(values, block, draws, rng)


def _bootstrap(values: np.ndarray, *, block: int, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    draw_matrix = _block_draws(values, block, draws, rng)
    finite = values[np.isfinite(values)]
    point = float(finite.mean()) if len(finite) else None
    usable = draw_matrix[np.isfinite(draw_matrix)]
    if point is None or not len(usable):
        return {"mean_bp": None, "low_bp": None, "high_bp": None, "se_bp": None,
                "days": int(len(finite)), "blocks": 0}
    return {
        "mean_bp": point * BP,
        "low_bp": float(np.percentile(usable, 5.0)) * BP,
        "high_bp": float(np.percentile(usable, 95.0)) * BP,
        "se_bp": float(usable.std(ddof=1)) * BP,
        "days": int(len(finite)),
        "blocks": int(max(1, len(values) // block)),
        # Kept in bp, the same unit as mean_bp and se_bp: the family test below
        # divides a draw by an SE, so mixing return units with bp would collapse
        # the null to a constant (-min t_obs) and hand every candidate a p-value
        # of 1/10001.
        "draws": usable * BP,
    }


def _aligned_series(series: pd.Series) -> np.ndarray:
    return _aligned(series, *ONE_SEGMENT)


def _family_test(primary: dict, names: tuple) -> tuple:
    """Single-step max-t (and max-stat) over the fixed family.

    ``primary[name]["draws"]`` must be in the same unit as ``mean_bp``/``se_bp``
    — the statistic is ``(draw − mean)/se``. A unit mismatch leaves the null
    equal to ``−min(t_obs)`` with no spread, which is why the caller scales the
    draws to bp before they get here.
    """
    draws = np.column_stack([primary[name]["draws"] for name in names])
    observed = np.array([primary[name]["mean_bp"] for name in names], dtype=float)
    se = np.array([primary[name]["se_bp"] for name in names], dtype=float)
    usable = np.isfinite(observed) & np.isfinite(se) & (se > 0)
    centre = np.where(usable, observed, np.nan)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_draws = (draws - centre) / se[None, :]
        t_obs = observed / se
    max_t_null = np.nanmax(np.where(np.isfinite(t_draws), t_draws, -np.inf), axis=1)
    max_t_null = max_t_null[np.isfinite(max_t_null)]
    max_stat_null = np.nanmax(np.where(np.isfinite(draws - centre), draws - centre, -np.inf), axis=1)
    max_stat_null = max_stat_null[np.isfinite(max_stat_null)]
    p_adj = {name: (float((np.sum(max_t_null >= t_obs[index]) + 1) / (len(max_t_null) + 1))
                    if usable[index] else None) for index, name in enumerate(names)}
    family = {
        "max_t_statistic": float(np.max(t_obs[usable])) if usable.any() else None,
        "max_t_p_value": float((np.sum(max_t_null >= np.max(t_obs[usable])) + 1) / (len(max_t_null) + 1))
        if usable.any() else None,
        "max_stat_statistic_bp": float(np.max(observed[usable])) if usable.any() else None,
        "max_stat_p_value": float((np.sum(max_stat_null >= np.max(observed[usable])) + 1)
                                  / (len(max_stat_null) + 1)) if usable.any() else None,
        "max_stat_null_mean_bp": float(np.mean(max_stat_null)) if len(max_stat_null) else None,
        "max_t_null_sd": float(np.std(max_t_null, ddof=1)) if len(max_t_null) > 1 else None,
        "draws": int(len(max_t_null)),
    }
    return family, p_adj, t_obs, usable


def execute(ledger_dir=None) -> dict:
    from . import run
    ledger_dir = ledger_dir or (common.RUNS / "ledger")
    names = common.CANDIDATE_NAMES
    base = _read("base", ledger_dir)
    frame = pd.DataFrame({name: _read(name, ledger_dir) for name in names}).sort_index()
    base = base.reindex(frame.index)
    diff = frame.sub(base, axis=0)

    aligned = {name: _aligned_series(diff[name]) for name in names}
    per_block = {}
    for block in common.BLOCKS:
        per_block[str(block)] = {name: _bootstrap(aligned[name], block=block,
                                                  draws=10000, seed=common.SEED)
                                 for name in names}
    primary = per_block[str(common.BLOCK)]

    family, p_adj, t_obs, usable = _family_test(primary, names)

    quarters = [("2024-01-22", "2024-06-30"), ("2024-07-01", "2024-12-31"),
                ("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-12-31")]
    rows = {}
    for name in names:
        series = diff[name].dropna()
        q = {}
        for start, end in quarters:
            window = series[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]
            q[f"{start}..{end}"] = float(window.mean()) * BP if len(window) else None
        positive = sum(1 for value in q.values() if value is not None and value > 0)
        row = primary[name]
        effect = row["mean_bp"]
        se_bp = row["se_bp"]
        rows[name] = {
            "days": row["days"],
            "mean_bp": effect,
            "low_bp": row["low_bp"],
            "high_bp": row["high_bp"],
            "se_bp": se_bp,
            "mde_bp": mde(se_bp)["mde_bp"] if se_bp else None,
            "p_one_sided": float(1.0 - norm.cdf(effect / se_bp)) if se_bp and effect is not None else None,
            "p_adjusted_max_t": p_adj[name],
            "quarters": q,
            "positive_quarters": positive,
            "sensitivity": {block: {"mean_bp": per_block[block][name]["mean_bp"],
                                    "low_bp": per_block[block][name]["low_bp"]}
                            for block in map(str, common.BLOCKS)},
        }

    quality = [name for name, row in rows.items()
               if row["mean_bp"] is not None and row["mean_bp"] >= common.BAR_BP_PER_DAY
               and row["low_bp"] is not None and row["low_bp"] > 0
               and row["positive_quarters"] >= 3
               and row["p_adjusted_max_t"] is not None and row["p_adjusted_max_t"] < 0.05]
    return {
        "window": list(common.WINDOW),
        "block": common.BLOCK,
        "family_size": len(names),
        "paired_days": int(len(base)),
        "common_dates": int(diff.notna().all(axis=1).sum()),
        "family": family,
        "candidates": rows,
        "candidates_passing_all": quality,
        "candidates_passing_without_family_correction": [
            name for name, row in rows.items()
            if row["mean_bp"] is not None and row["mean_bp"] >= common.BAR_BP_PER_DAY
            and row["low_bp"] is not None and row["low_bp"] > 0],
        "per_block_days": {block: per_block[block][names[0]]["days"] for block in map(str, common.BLOCKS)},
        "per_block_blocks": {block: per_block[block][names[0]]["blocks"] for block in map(str, common.BLOCKS)},
    }
