"""Is a paired tilt comparison scale-invariant in the tilt weight?

Stage C closed the intraday-vol family on a cross-factor pairing that could not
resolve: ``rv5m - vol20d`` was -3.86 bp/day on a block SE of 3.23, and the report
concluded the fix is a nested overlay instead of two independent accounts.

That conclusion needs a check before anything is spent on it. If an overlay at
weight ``w`` produces a difference series close to ``w * (A - B)``, then the mean
and the block SE both scale with ``w`` and the t-ratio is invariant. In that case
nesting buys *economic relevance* (you measure the tilt you would actually trade)
but not *power*: no choice of weight can resolve A versus B that a full-weight
comparison could not already resolve.

This module measures it. It is label-free: every number comes from the delivered
ledger, which settles on realised prices and funding, and no forward return is
built. It is a diagnostic of the estimator, not a new candidate and not a new
family, so it is not a new registration.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import ledger

from . import common, measure, stats

#: Weights chosen so that a linear law is visible across a 6x span without
#: spending more than six extra accounts.
WEIGHTS = (0.10, 0.30, 0.60)

#: The two directions that failed to separate at full weight.
PAIRS = (("vol20d", "vol20d"), ("rv5m", "rv5m"))


def build() -> dict:
    started = time.perf_counter()
    stage = common.stage()
    score_map = measure.scores(stage)
    base = score_map["base"]
    eligible = stage.eligible

    arms = {"base": base}
    for label, source in PAIRS:
        for weight in WEIGHTS:
            name = f"ovl{int(round(weight * 100)):02d}_{label}"
            arms[name] = ledger.overlay(base, score_map[source], eligible, weight=weight)
    # The two full-weight arms are the already-sealed accounts; re-running them
    # here would be a second ledger batch for no new information, so the law is
    # anchored on the overlays and checked against the sealed numbers in stats.json.
    accounts = measure.accounts(stage, arms)

    rows = {}
    deltas = {}
    for label, _source in PAIRS:
        per_weight = {}
        for weight in WEIGHTS:
            name = f"ovl{int(round(weight * 100)):02d}_{label}"
            left = accounts[name]["scenarios"]["all_costs"]["return"] * 1e4
            right = accounts["base"]["scenarios"]["all_costs"]["return"] * 1e4
            index = left.index.intersection(right.index)
            delta = (left.reindex(index) - right.reindex(index)).dropna()
            deltas[f"{label}@{weight:.2f}"] = delta
            means = stats._block_means(delta.to_numpy(dtype=float)[:, None],
                                       common.BLOCK, common.BOOTSTRAP, common.SEED)[:, 0]
            se = float(means.std(ddof=1))
            row = stats._describe(float(delta.mean()), se, stats.Z_ONE_SIDED)
            row.update({
                "weight": weight,
                "status": accounts[name]["status"],
                "days": int(len(delta)),
                "mean_per_unit_tilt": float(row["mean_bp_per_day"] / weight),
                "se_per_unit_tilt": float(se / weight),
                "delta_sd": float(delta.std()),
            })
            per_weight[f"{weight:.2f}"] = row
        rows[label] = per_weight

    law = {}
    for label, _source in PAIRS:
        block = rows[label]
        t_values = [block[f"{w:.2f}"]["t"] for w in WEIGHTS]
        mean_per_unit = [block[f"{w:.2f}"]["mean_per_unit_tilt"] for w in WEIGHTS]
        se_per_unit = [block[f"{w:.2f}"]["se_per_unit_tilt"] for w in WEIGHTS]
        law[label] = {
            "t_by_weight": t_values,
            "t_spread": float(max(t_values) - min(t_values)),
            "mean_per_unit_spread": float(max(mean_per_unit) - min(mean_per_unit)),
            "se_per_unit_spread": float(max(se_per_unit) - min(se_per_unit)),
            "t_monotone_in_weight": bool(t_values[0] > t_values[1] > t_values[2]),
            "t_invariant_in_weight": bool(np.nanmax(np.abs(np.subtract(t_values, np.mean(t_values))))
                                          <= 0.10 * max(1.0, abs(np.mean(t_values)))),
        }

    # Six tilt tests were run, so the largest of them needs a simultaneous
    # critical value rather than 1.645. This is the same max-t device the stage C
    # family used, applied to the tilt returns.
    labels = list(deltas)
    index = deltas[labels[0]].index
    for value in deltas.values():
        index = index.intersection(value.index)
    matrix = np.column_stack([deltas[name].reindex(index).to_numpy(dtype=float) for name in labels])
    observed = matrix.mean(axis=0)
    means = stats._block_means(matrix, common.BLOCK, common.BOOTSTRAP, common.SEED)
    se_all = means.std(axis=0, ddof=1)
    centred = (means - observed) / np.where(se_all > 0, se_all, np.nan)
    max_stat = np.nanmax(centred, axis=1)
    critical = float(np.nanpercentile(max_stat, 95))
    family = {
        "tests": labels,
        "critical_value_95_max_t": critical,
        "simultaneous_lower_90": {name: float(observed[i] - critical * se_all[i])
                                  for i, name in enumerate(labels)},
        "adjusted_p_one_sided": {name: float((max_stat >= observed[i] / se_all[i]).mean())
                                 for i, name in enumerate(labels)},
        "note": ("The tilt weights are not independent hypotheses, so this correction is "
                 "conservative: it charges for a choice that was in fact made once."),
    }

    return {
        "labels_read": 0,
        "ledger_batch": 1,
        "policy": "all_costs, strict_execution_prices=False (delivered accounting)",
        "window": list(common.WINDOW),
        "horizon_days": common.HORIZON,
        "weights": list(WEIGHTS),
        "arms_run": [name for name in arms],
        "by_pair": rows,
        "scale_law": law,
        "family": family,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
