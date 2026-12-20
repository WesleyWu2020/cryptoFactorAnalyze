"""Gate v2: does the *paired increment* survive a realistic redraw of the anchors?

Why the first gate was replaced
------------------------------
Block 0's gate measured how far the **baseline's own ledger** moved when the fit
labels were permuted (sd 12.5 bp/day), and required an estimator that moved less
than 5. Condition A was therefore satisfied by exactly one estimator: ``frozen``,
which is bit-identical to ``delivered`` because this variant never refits the
anchors. A condition that only a tautology can pass is not a condition.

The quantity that decides whether a reported increment can be used is not the
baseline's level, it is the **difference**. Under a redraw of the anchor weights
both legs move together, and most of the movement cancels; what survives is the
contamination that actually reaches the number being reported. So v2 perturbs the
common component the way a relabelled fit would (the 12 permuted anchor fits from
the Block-0 negative control) and recomputes **both** legs under each draw.

Registered statistic
--------------------
For each fold and each draw ``d`` in {real fit, 3 permuted fits}:

    Delta_d = mean over the fold's ledger days of  (arm_d - baseline_d)   [bp/day]

with ``arm`` the registered primary arm (``dfq1024``) and both legs using draw
``d``'s anchor weights. The statistic is the **pooled within-fold standard
deviation** of Delta_d across the four draws, pooled over the four folds
(3 df per fold, 12 total). It passes when it is **<= 1.0 bp/day** — that is, when
the baseline's estimation noise moves the reported increment by less than half of
the +2 bp/day target.

Two things this gate deliberately does not do:

* it does not choose between ``shrink`` and ``equal``. Block 0 showed the arm's
  anchors already equal the step-0 weights, so every estimator is a *level*) shift
  of the baseline, not a repair of a defect. The spread across estimators is
  reported as a sensitivity band, and no estimator is crowned.
* it cannot be passed by ignoring the perturbation: the perturbed weights are
  supplied to both legs, so an estimator that ignores them is simply the frozen
  estimator and is measured on the same footing as any other.
"""
from __future__ import annotations

import numpy as np

from . import baseline, common

GATE_V2 = {
    "name": "dfq_v5_gate_v2",
    "replaces": "gate_S0 of prereg.json (condition A measured the baseline level)",
    "why": ("condition A of the frozen gate was satisfied only by `frozen`, which Block 0 proved is "
            "bit-identical to `delivered`; the statistic must be the paired difference, not the level"),
    "primary_arm": "dfq1024",
    "draws": "real anchor fit + 3 permuted anchor fits per fold (permute.SEEDS)",
    "statistic": ("pooled within-fold sd of Delta_d = mean_d(arm - baseline), both legs under draw d's "
                  "anchor weights, over 4 folds x 4 draws (12 df)"),
    "threshold_bp_per_day": 1.0,
    "power_floor": {"weight_max_abs_diff": 0.01,
                    "why": "if the draws barely move the weights, a small sd is vacuous"},
    "consequences": {
        "pass": "the delivered increment may be compared against 0 and against +2 bp/day",
        "fail": ("the reported increment is dominated by baseline-weight noise; no candidate can be "
                 "accepted or rejected on it, and Block 1 stays closed"),
    },
    "reported_alongside": {
        "estimator_spread_bp": "dfq1024 increment under delivered / shrink0.50 / equal",
        "interval": "5-day block 90% interval of the delivered increment",
        "no_crowning": "the gate chooses no estimator",
    },
}


def increment_drift(records: list[dict], *, arm: str = "dfq1024") -> dict:
    """Pooled within-fold sd of the paired increment across anchor-weight draws."""
    per_fold, pooled_resid, all_values = {}, [], []
    for rec in records:
        block = (rec.get("increment") or {}).get(arm)
        if not block:
            continue
        values = {name: float(entry["delta_bp"]) for name, entry in block.items()
                  if entry.get("delta_bp") is not None}
        if len(values) < 2:
            continue
        series = np.array(list(values.values()), dtype=float)
        mean = float(series.mean())
        per_fold[f"fold{rec['fold']}"] = {
            "draws": len(series), "mean_bp": mean,
            "sd_bp": float(series.std(ddof=1)) if len(series) > 1 else None,
            "min_bp": float(series.min()), "max_bp": float(series.max()),
            "real_bp": values.get("real")}
        pooled_resid.append(series - mean)
        all_values.extend(series.tolist())
    if not pooled_resid:
        return {"draws": 0, "sd_bp": None, "per_fold": {}}
    resid = np.concatenate(pooled_resid)
    df = len(resid) - len(pooled_resid)
    sd = float(np.sqrt((resid**2).sum() / df)) if df > 0 else None
    return {"arm": arm, "draws": len(all_values), "df": df, "sd_bp": sd,
            "mean_bp": float(np.mean(all_values)), "per_fold": per_fold}


def evaluate(perm_records: list[dict], block0: dict, *, arm: str = "dfq1024") -> dict:
    """Apply the registered v2 gate to what is on disk."""
    drift = increment_drift(perm_records, arm=arm)
    moves = [rec["drift"][key]["weight_diff"]["max_abs_diff"]
             for rec in perm_records for key in rec["drift"] if key.endswith("delivered")]
    weight_move = float(max(moves)) if moves else 0.0
    sd = drift.get("sd_bp")
    powered = weight_move >= GATE_V2["power_floor"]["weight_max_abs_diff"]
    passed = bool(powered and sd is not None and sd <= GATE_V2["threshold_bp_per_day"])
    spread = {name: block0["comparisons"][f"{arm}_{name}-baseline"]["primary_5d"]["mean_bp"]
              for name in ("delivered", "shrink0.50", "equal")
              if f"{arm}_{name}-baseline" in block0["comparisons"]}
    primary = block0["comparisons"].get(f"{arm}_delivered-baseline", {}).get("primary_5d", {})
    payload = {
        "gate": GATE_V2["name"], "registered_threshold_bp": GATE_V2["threshold_bp_per_day"],
        "statistic": GATE_V2["statistic"], "arm": arm,
        "increment_drift": drift, "weight_move_max": weight_move, "powered": powered,
        "delivered_increment_bp": primary.get("mean_bp"),
        "delivered_interval_bp": [primary.get("block_low_bp"), primary.get("block_high_bp")],
        "delivered_se_bp": primary.get("se_bp"),
        "estimator_spread_bp": spread,
        "S0_v2": "passed" if passed else "failed",
        "reading": ("increment stable under anchor-weight redraws; the number may be compared "
                    "against 0 and +2 bp/day" if passed else
                    "the reported increment moves with the baseline draw by more than the "
                    "registered tolerance; it cannot carry an accept/reject decision"),
    }
    return payload
