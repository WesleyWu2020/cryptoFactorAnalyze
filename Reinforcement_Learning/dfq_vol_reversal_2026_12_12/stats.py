"""Paired block bootstrap, MDE and the registered decision rule."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import common

Z_ONE_SIDED = 1.6448536269514722
Z_POWER = 0.8416212335729143


def _block_means(matrix: np.ndarray, block: int, draws: int, seed: int, chunk: int = 500) -> np.ndarray:
    length = len(matrix)
    n_blocks = length // block
    usable = matrix[: n_blocks * block]
    rng = np.random.default_rng(seed)
    means = np.empty((draws, matrix.shape[1]))
    offsets = np.arange(block)
    filled = 0
    while filled < draws:
        size = min(chunk, draws - filled)
        starts = rng.integers(0, n_blocks, size=(size, n_blocks))
        rows = (starts[:, :, None] * block + offsets[None, None, :]).reshape(size, -1)
        means[filled:filled + size] = np.nanmean(usable[rows], axis=1)
        filled += size
    return means


def power_against_zero(effect: float, se: float) -> float | None:
    if not np.isfinite(se) or se <= 0:
        return None
    return float(0.5 * (1 - math.erf((Z_ONE_SIDED - effect / se) / math.sqrt(2))))


def _describe(mean: float, se: float, critical: float) -> dict:
    mde = (Z_ONE_SIDED + Z_POWER) * se
    return {
        "mean_bp_per_day": float(mean),
        "block_se_bp_per_day": float(se),
        "t": float(mean / se) if se > 0 else None,
        "ordinary_lower_90": float(mean - Z_ONE_SIDED * se),
        "simultaneous_lower_90": float(mean - critical * se),
        "mde_bp_per_day": float(mde),
        "power_at_plus_2": power_against_zero(2.0, se),
        "effect_for_80pct_power_to_prove_at_least_2": float(2.0 + (Z_ONE_SIDED + Z_POWER) * se),
    }


def analyse(results: dict) -> dict:
    """Common-date paired statistics on the ``all_costs`` scenario, in bp/day."""
    series = {name: arm["scenarios"]["all_costs"]["return"] * 1e4
              for name, arm in results.items()}
    common_index = None
    for value in series.values():
        common_index = value.index if common_index is None else common_index.intersection(value.index)
    frame = pd.DataFrame({name: value.reindex(common_index) for name, value in series.items()})
    frame = frame.dropna()

    columns, labels = [], []
    for comparison, spec in common.COMPARISONS.items():
        left = frame[spec["left"]]
        right = frame[spec["right"]] if spec["right"] else pd.Series(0.0, index=frame.index)
        columns.append((left - right).to_numpy(dtype=float))
        labels.append(comparison)
    for comparison, (left_name, right_name) in common.DIAGNOSTIC_COMPARISONS.items():
        columns.append((frame[left_name] - frame[right_name]).to_numpy(dtype=float))
        labels.append(comparison)

    matrix = np.column_stack(columns)
    family_rows = list(common.COMPARISONS)
    family = matrix[:, :len(family_rows)]
    observed = family.mean(axis=0)

    def run(block: int) -> dict:
        means = _block_means(family, block, common.BOOTSTRAP, common.SEED)
        se = means.std(axis=0, ddof=1)
        centred = (means - observed) / np.where(se > 0, se, np.nan)
        max_stat = np.nanmax(centred, axis=1)
        critical = float(np.nanpercentile(max_stat, 95))
        all_means = _block_means(matrix, block, common.BOOTSTRAP, common.SEED)
        all_se = all_means.std(axis=0, ddof=1)
        rows = {}
        for index, label in enumerate(labels):
            row = _describe(matrix[:, index].mean(), float(all_se[index]),
                            critical if index < len(family_rows) else Z_ONE_SIDED)
            if index < len(family_rows):
                row["adjusted_p_one_sided"] = float((max_stat >= observed[index] / se[index]).mean())
            rows[label] = row
        return {"block_days": block, "critical_value_95_max_t": critical, "rows": rows}

    primary = run(common.BLOCK)
    arms = {name: _describe(frame[name].mean(),
                            float(_block_means(frame[[name]].to_numpy(dtype=float),
                                               common.BLOCK, common.BOOTSTRAP,
                                               common.SEED).std(axis=0, ddof=1)[0]),
                            Z_ONE_SIDED)
            for name in frame.columns}
    return {
        "common_days": int(len(frame)),
        "blocks_of_5": int(len(frame) // common.BLOCK),
        "scenario": "all_costs (fee 5 bp + slippage 10 bp per side + real funding)",
        "arms": arms,
        "comparisons": primary["rows"],
        "critical_value_95_max_t": primary["critical_value_95_max_t"],
        "sensitivity": {block: run(block)["rows"] for block in common.REGISTRATION["inference"]["sensitivity_blocks"]},
        "units": "bp per ledger day",
    }


def decide(stats: dict) -> dict:
    rows = stats["comparisons"]
    p1 = rows["P1_rv5m_minus_vol20d"]
    p2 = rows["P2_rv5m_minus_absret1"]
    p3 = rows["P3_vol_neutral_against_zero"]
    own = stats["arms"]["rv5m"]
    floor = common.REGISTRATION["thresholds"]["minimum_economic_effect_bp_per_day"]

    def insufficient(row) -> bool:
        target = max(abs(row["mean_bp_per_day"]), floor)
        return bool(row["mde_bp_per_day"] > target) or stats["blocks_of_5"] < 20

    if own["mean_bp_per_day"] <= 0:
        verdict = "NOT_PROFITABLE"
        reason = "the candidate's own all-cost net mean is not positive"
    elif insufficient(p1) or insufficient(p2):
        verdict = "PRECISION_INSUFFICIENT"
        reason = "the paired MDE exceeds the quantity it has to separate from"
    elif p1["simultaneous_lower_90"] <= 0 or p2["simultaneous_lower_90"] <= 0:
        verdict = "VOL_PROXY"
        reason = "rv_5m does not beat both cheap proxies with a family-corrected lower bound"
    elif p3["simultaneous_lower_90"] <= 0:
        verdict = "VOL_CHANNEL_ONLY"
        reason = "the vol-neutral arm does not survive; the effect is the 20-day volatility span"
    else:
        verdict = "CANDIDATE_HOLDS"
        reason = "net positive, beats both proxies and survives vol removal"

    return {
        "verdict": verdict,
        "reason": reason,
        "checks": {
            "own_net_positive": bool(own["mean_bp_per_day"] > 0),
            "own_net_bp_per_day": own["mean_bp_per_day"],
            "own_mde": own["mde_bp_per_day"],
            "P1_mean": p1["mean_bp_per_day"], "P1_simultaneous_lower": p1["simultaneous_lower_90"],
            "P2_mean": p2["mean_bp_per_day"], "P2_simultaneous_lower": p2["simultaneous_lower_90"],
            "P3_mean": p3["mean_bp_per_day"], "P3_simultaneous_lower": p3["simultaneous_lower_90"],
            "P1_precision_ok": not insufficient(p1), "P2_precision_ok": not insufficient(p2),
        },
        "reading": ("a VOL_PROXY verdict closes this family: the intraday build would be the same "
                    "factor at a higher data cost. It is not evidence that volatility is "
                    "uninformative - the controls may themselves be profitable."),
    }
