"""How much of ``base`` is actually one member?

Weights are only half the story. ``aggregate_values`` renormalises each member's
z-score and then renormalises the weighted sum per day, so the *nominal* weight
and the *effective* share of the cross-section can differ, and a member whose
weight is small can still explain most of the composite's variance if it is
correlated with the dominant one.

Two numbers are reported, because either alone misleads:

* ``share_of_gross`` - the arithmetic share of the frozen weights.
* ``r_squared_alone`` - the median per-day R2 of the composite on that member
  alone. If one member's R2 is near 1, the composite is that member.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common


def _daily_r2(y: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for row in range(len(y)):
        joint = mask[row] & np.isfinite(y[row]) & np.isfinite(x[row])
        if joint.sum() < 8:
            continue
        left = y[row][joint]
        right = x[row][joint]
        design = np.column_stack([np.ones(int(joint.sum())), right])
        beta, *_ = np.linalg.lstsq(design, left, rcond=None)
        residual = left - design @ beta
        total = ((left - left.mean()) ** 2).sum()
        out[row] = 1.0 - (residual ** 2).sum() / total if total > 0 else np.nan
    return out


def report(stage, members: list, single: dict, base: pd.DataFrame) -> dict:
    eligible = stage.eligible.reindex(index=base.index, columns=base.columns).to_numpy(dtype=bool)
    y = base.to_numpy(dtype=float)
    shares = common.effective_weights(members)

    rows = {}
    for name, values in single.items():
        x = values.reindex(index=base.index, columns=base.columns).to_numpy(dtype=float)
        r2 = _daily_r2(y, x, eligible)
        corr = []
        for row in range(len(y)):
            joint = eligible[row] & np.isfinite(y[row]) & np.isfinite(x[row])
            if joint.sum() < 8:
                corr.append(np.nan)
                continue
            corr.append(float(np.corrcoef(y[row, joint], x[row, joint])[0, 1]))
        corr = np.asarray(corr)
        rows[name] = {
            **shares[name],
            "r_squared_alone_median": float(np.nanmedian(r2)),
            "r_squared_alone_p10": float(np.nanpercentile(r2, 10)),
            "r_squared_alone_p90": float(np.nanpercentile(r2, 90)),
            "correlation_with_composite_median": float(np.nanmedian(corr)),
            "days": int(np.isfinite(r2).sum()),
        }

    order = sorted(rows, key=lambda name: -rows[name]["r_squared_alone_median"])
    return {
        "members": rows,
        "ranked_by_r_squared": order,
        "dominant_member": order[0],
        "dominant_r_squared": rows[order[0]]["r_squared_alone_median"],
        "largest_weight_member": max(rows, key=lambda name: abs(rows[name]["weight"])),
        "note": ("R2 is the median over days of a per-day OLS of the composite on the member, "
                 "on the jointly eligible cross-section, so it is comparable across members."),
    }
