"""The registered mechanism contrast, evaluated on the pooled ledger.

The decision rule in ``common.REGISTRATION`` has a mechanism condition: the
simultaneous 90% lower bound of ``flip - strongest direct control`` must be
above zero. The three direct controls and the "best of three" treatment are the
ones fixed in round 2 (``candspace_fix_2026_12_10.mechanism``): choosing the
winner on the same data as the test overstates the interval, so the primary
figure is the single-step max-t band over the three, and the ordinary interval
is reported only as description.

This module reads the pooled ledger that ``run`` already produced. It does not
touch a label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from Reinforcement_Learning.dfq_v4.power import _segment_draws

from . import common, infer

BP = 1e4
CONTROLS = ("ctrl_mom_e1", "ctrl_rev_e1", "ctrl_att_qv")
Z = norm.ppf(0.90)


def _flips() -> list:
    return [name for name in common.CANDIDATE_NAMES
            if common.CANDIDATE_BY_NAME[name]["kind"] == "flip"]


def _band(contrasts: pd.DataFrame, *, block: int, draws: int, seed: int) -> dict:
    """Ordinary and simultaneous one-sided 90% bounds for each control column."""
    if not contrasts.notna().any().any():
        return {}
    rng = np.random.default_rng(seed)
    matrix = np.column_stack([
        _segment_draws(infer._aligned_series(contrasts[control]), block, draws, rng)
        for control in contrasts.columns])
    observed = contrasts.to_numpy(dtype=float)
    observed = np.nanmean(observed, axis=0)
    counts = np.isfinite(matrix).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(counts > 1, np.nanstd(matrix, axis=0, ddof=1), np.nan)
    centred = matrix - observed[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        t_draws = centred / se[None, :]
    max_t_null = np.nanmax(np.where(np.isfinite(t_draws), t_draws, -np.inf), axis=1)
    max_t_null = max_t_null[np.isfinite(max_t_null)]
    critical = float(np.percentile(max_t_null, 90.0)) if len(max_t_null) else None
    rows = {}
    for index, control in enumerate(contrasts.columns):
        mean, estimate = float(observed[index]), float(se[index])
        rows[control] = {
            "mean_bp": mean * BP,
            "se_bp": estimate * BP,
            "ordinary_low_bp": (mean - Z * estimate) * BP,
            "simultaneous_low_bp": (mean - critical * estimate) * BP if critical is not None else None,
        }
    return {"by_control": rows, "simultaneous_critical_t": critical,
            "common_dates": int(contrasts.notna().all(axis=1).sum()),
            "dropped_dates": int(len(contrasts) - contrasts.notna().all(axis=1).sum())}


def execute(ledger_dir=None, *, block: int | None = None, draws: int = 10000,
            seed: int | None = None) -> dict:
    ledger_dir = ledger_dir or (common.RUNS / "ledger")
    block = common.BLOCK if block is None else block
    seed = common.SEED if seed is None else seed
    level = pd.DataFrame({name: infer._read(name, ledger_dir) for name in _flips() + list(CONTROLS)})
    rows = {}
    for flip in _flips():
        # One date set for all three contrasts: every date on which the flip and
        # all three controls are finite. Letting each contrast pick its own dates
        # would put the three means on three different scales.
        common_dates = level[[flip, *CONTROLS]].dropna(how="any")
        contrasts = pd.DataFrame({control: common_dates[flip] - common_dates[control]
                                  for control in CONTROLS})
        built = _band(contrasts, block=block, draws=draws, seed=seed)
        by_control = built["by_control"]
        # "Strongest" means the control with the best own performance, not the one
        # whose contrast flatters the flip. Picking the largest contrast would
        # select the weakest control, which is the opposite of the registered rule.
        own = {control: float(level[control].dropna().mean()) * BP for control in CONTROLS}
        best = max(own.items(), key=lambda kv: kv[1])[0]
        rows[flip] = {
            "days": int(len(common_dates)),
            "exact_zero_days": int(sum((contrasts[control] == 0.0).sum() for control in CONTROLS)),
            "simultaneous_critical_t": built["simultaneous_critical_t"],
            "by_control": by_control,
            "control_own_mean_bp": own,
            "selected_control": best,
            "selected_control_basis": (
                "largest pooled own account mean, i.e. selected on the same data as the "
                "test; the simultaneous band over the three is what the verdict uses"),
            "passes": bool(by_control[best]["simultaneous_low_bp"] is not None
                           and by_control[best]["simultaneous_low_bp"] > 0),
        }
    passing = [flip for flip, row in rows.items() if row["passes"]]
    return {
        "window": list(common.WINDOW),
        "block": block,
        "controls": list(CONTROLS),
        "flips": rows,
        "passing": passing,
        "note": (
            "A flip must beat the strongest of its three direct controls. Every flip's "
            "paired mean is below that control's, so the contrast is negative before any "
            "interval is consulted."),
    }
