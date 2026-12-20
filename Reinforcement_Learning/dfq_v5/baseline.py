"""Baseline-weight estimators: the only thing v5 is allowed to change.

The delivered ensemble is ``sum_i w_i * z_i`` over the pool's members, where the
five declared ("anchor") formulas and every mined formula are refit jointly by
Adam on the fold's fit window at each insertion. Two consequences of that single
choice were measured in earlier rounds and never repaired:

* **The baseline is a fitted object.** Replacing the fit-window labels with a
  5-day block permutation moved the *same* five formulas' ledger by +1.6 to +22.8
  bp/day (SE 10.9-23.2). A comparison whose baseline can move that much under a
  label reshuffle cannot resolve a +2 bp/day increment.
* **The two legs estimate the baseline differently.** A candidate arm carries
  anchor weights refit *with* the candidates in the pool; the ``initial`` arm
  carries the weights fitted without them. ``recheck5m`` showed this asymmetry
  alone was worth about -0.95 bp/day on a candidate whose true effect was ~0.

`estimate` therefore rewrites **only** the five anchors' weights on a frozen
member list, and leaves every mined member's weight exactly as archived. Applied
to both legs of a comparison it makes the two legs share one weight rule:

``delivered``   the pool's own anchor weights (mode 0 — reproduces v4 exactly)
``equal``       equal magnitude, own sign (loses the fitted magnitudes only)
``shrink``      ``(1 - lam) * own + lam * equal``; a convex path between the two
``frozen``      the step-0 anchor weights — the same numbers for both legs

Note what ``equal`` still keeps: the *sign* of each anchor weight is the fitted
sign, so this family is not label-free. A truly label-free variant would have to
take the five directions from the report, which this round does not do — the
registered question is whether shrinking magnitudes is enough to stabilise the
baseline, not how to remove the labels entirely.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..market import INITIAL_FORMULAS
from ..dfq_v2 import grammar2
from ..dfq_v3 import run3

#: The five declared formulas, in their frozen insertion order.
ANCHORS: tuple[str, ...] = tuple(INITIAL_FORMULAS)

#: Registered shrinkage grid. ``0.0`` is ``delivered`` and ``1.0`` is ``equal``;
#: only the half point is a genuinely new estimator, and 0.25/0.75 were left out
#: on purpose (they interpolate a line already pinned at both ends).
LAMBDA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0)

#: Estimators reported by every Block-0 table, in report order.
ESTIMATORS: tuple[str, ...] = ("delivered", "shrink0.50", "equal", "frozen")

#: The estimator the S0 gate is evaluated on first, and the order the gate walks
#: if it fails. Registered as a rule, not chosen after seeing results.
GATE_ORDER: tuple[str, ...] = ("shrink0.50", "equal", "frozen")


def estimator_name(mode: str, lam: float = 0.0) -> str:
    if mode == "delivered":
        return "delivered"
    if mode == "frozen":
        return "frozen"
    if mode == "equal":
        return "equal"
    if mode == "shrink":
        if not (0.0 <= lam <= 1.0):
            raise ValueError(f"lam must lie in [0, 1], got {lam}")
        return f"shrink{lam:.2f}"
    raise ValueError(f"unknown estimator mode {mode!r}")


def anchor_slots(members) -> dict:
    """Position of each anchor inside a frozen member list.

    A pool that has lost an anchor, or carries one twice, is not a pool this round
    can restate: the whole point is that the same five columns are re-weighted.
    """
    slots = {}
    for index, member in enumerate(members):
        name = member.get("seed_name") or member.get("name")
        if name in ANCHORS:
            if name in slots:
                raise ValueError(f"anchor {name!r} appears twice in the member list")
            slots[name] = index
    missing = [name for name in ANCHORS if name not in slots]
    if missing:
        raise ValueError(f"member list is missing anchors {missing}")
    return slots


def anchor_weights(members) -> dict:
    slots = anchor_slots(members)
    return {name: float(members[position]["weight"]) for name, position in slots.items()}


def equal_magnitude(weights: dict) -> dict:
    """Equal magnitude, own sign. A zero weight stays zero (sign 0 has no direction)."""
    values = np.array([weights[name] for name in ANCHORS], dtype=float)
    size = float(np.abs(values).mean())
    return {name: float(np.sign(values[i]) * size) for i, name in enumerate(ANCHORS)}


def estimate(members, *, mode: str, lam: float = 0.0, reference: dict | None = None) -> list[dict]:
    """Return a copy of ``members`` with the five anchor weights re-estimated.

    Every other member — formula, direction, weight, order — is untouched, so a
    difference between two estimators is a difference in the baseline definition
    and nothing else.
    """
    name = estimator_name(mode, lam)
    if name == "delivered":
        return [dict(member) for member in members]
    own = anchor_weights(members)
    if name == "equal":
        target = equal_magnitude(own)
    elif name.startswith("shrink"):
        target = {key: float((1 - lam) * own[key] + lam * equal_magnitude(own)[key]) for key in ANCHORS}
    else:  # frozen
        if reference is None:
            raise ValueError("the frozen estimator needs a reference weight map")
        missing = [key for key in ANCHORS if key not in reference]
        if missing:
            raise ValueError(f"reference weights are missing anchors {missing}")
        target = {key: float(reference[key]) for key in ANCHORS}

    slots = anchor_slots(members)
    out = [dict(member) for member in members]
    for key, position in slots.items():
        out[position]["weight"] = float(target[key])
    if [m["formula"] for m in out] != [m["formula"] for m in members]:
        raise RuntimeError("estimator changed the member order")
    others = [(i, m["weight"]) for i, m in enumerate(members) if i not in set(slots.values())]
    if any(out[i]["weight"] != w for i, w in others):
        raise RuntimeError("estimator changed a mined member's weight")
    return out


def _with_labels(stage, labels: pd.DataFrame):
    """A shallow view of ``stage`` that reports different labels.

    Only ``build_pool`` reads from it (``evaluator``, ``eligible``, ``labels``,
    ``sample``), and the label panel is the one thing the negative control is
    allowed to swap. Sharing every other frame keeps the permutation from costing
    a second data read, and makes "same features, different labels" literal.
    """
    twin = copy.copy(stage)
    if labels.shape != stage.labels.shape:
        raise ValueError(f"label shape {labels.shape} != stage label shape {stage.labels.shape}")
    twin.labels = labels
    return twin


@dataclass(frozen=True)
class Fit:
    """One anchor fit: the member list, the weights, and what produced it."""

    members: tuple
    weights: dict
    label_source: str
    seed: int | None = None
    meta: dict | None = None

    def as_dict(self) -> dict:
        return {"weights": self.weights, "label_source": self.label_source,
                "seed": self.seed, "members": [dict(m) for m in self.members],
                "meta": self.meta or {}}


def fit_anchors(stage, variant: dict, *, labels: pd.DataFrame | None = None,
                label_source: str = "real", seed: int | None = None,
                meta: dict | None = None) -> Fit:
    """Adam whole-pool refit of the five declared formulas on one fit window.

    This is exactly the v3/v4 initialisation (``run3.build_pool`` then
    ``run3.init_pool``), so the real-label call reproduces the archived
    ``initial_pool.json`` bit for bit — which is what makes a permuted call
    comparable to it.
    """
    scoped = stage if labels is None else _with_labels(stage, labels)
    grammar = grammar2.make_grammar(variant)
    pool = run3.build_pool(scoped, variant)
    run3.init_pool(pool, grammar)
    members = tuple(pool.freeze())
    weights = anchor_weights(members)
    if len(members) != len(ANCHORS):
        raise RuntimeError(f"anchor refit produced {len(members)} members, expected {len(ANCHORS)}")
    return Fit(members=members, weights=weights, label_source=label_source,
               seed=seed, meta=meta)


def permuted_fit(stage, variant: dict, *, seed: int, block: int = 5,
                 label_source: str | None = None) -> Fit:
    """``fit_anchors`` on a 5-day block permutation of the same fit-window labels."""
    from ..dfq_v4.negcontrol import permute_labels

    permuted, meta = permute_labels(stage.labels, stage.sample, block=block, seed=seed)
    return fit_anchors(stage, variant, labels=permuted, seed=seed,
                       label_source=label_source or f"permuted:{seed}", meta=meta)


def compare(a: dict, b: dict) -> dict:
    """Max/mean absolute anchor-weight difference and how many moved at all."""
    keys = list(ANCHORS)
    left = np.array([a[k] for k in keys], dtype=float)
    right = np.array([b[k] for k in keys], dtype=float)
    diff = np.abs(left - right)
    scale = float(np.abs(left).mean()) or 1.0
    return {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "relative_max": float(diff.max() / scale), "moved": int((diff > 0).sum()),
            "n": len(keys)}


#: Registered order for the three-estimator advancement rule. Written here, before
#: any Block-0 number is read, so the order cannot be chosen to fit the result.
ADVANCE_ORDER: tuple[str, ...] = ("spread", "positivity", "lower_bound")
ADVANCE_SPREAD_MAX_BP = 1.0
ADVANCE_ESTIMATORS: tuple[str, ...] = ("delivered", "shrink0.50", "equal")


def advance_decision(results: dict[str, dict], *,
                     spread_max_bp: float = ADVANCE_SPREAD_MAX_BP) -> dict:
    """Decide whether the *old* combination may carry a new return experiment.

    ``results`` maps estimator name -> a ``power.paired`` block (``mean_bp`` plus the
    one-sided 90% interval ``block_low_bp``). The rule and its order are frozen:

    1. **spread** — ``max(mean) - min(mean) <= 1 bp/day``. If it fails, the round
       **pauses**: which baseline estimator to use is an unresolved choice, and a new
       return experiment on top of it would be measuring that choice. The task then
       is to settle the primary baseline on already-exposed data, not to run labels.
    2. **positivity** — all three point estimates strictly positive. If not, the old
       combination **fails**; a negative or zero increment is a result, not a
       measurement problem.
    3. **lower bound** — the worst one-sided 90% lower bound above zero. If not, the
       combination **fails** to demonstrate a positive increment at this sample.

    ``advance`` requires all three. No estimator is crowned by this rule, and an
    estimator that happens to maximise the increment is never selected.
    """
    missing = [name for name in ADVANCE_ESTIMATORS if name not in results]
    if missing:
        return {"outcome": "infeasible", "advanced": None,
                "reason": f"missing estimators {missing}",
                "order": list(ADVANCE_ORDER)}
    means = {name: results[name].get("mean_bp") for name in ADVANCE_ESTIMATORS}
    lows = {name: results[name].get("block_low_bp") for name in ADVANCE_ESTIMATORS}
    if any(value is None or not np.isfinite(value) for value in means.values()):
        return {"outcome": "infeasible", "advanced": None,
                "reason": "a point estimate is missing", "order": list(ADVANCE_ORDER),
                "means_bp": means, "lower_bounds_bp": lows}
    spread = float(max(means.values()) - min(means.values()))
    checks = {
        "spread": {"value_bp": spread, "max_bp": float(spread_max_bp),
                   "pass": bool(spread <= spread_max_bp)},
        "positivity": {"means_bp": means,
                       "pass": bool(all(value > 0 for value in means.values()))},
        "lower_bound": {"lower_bounds_bp": lows,
                        "worst_bp": float(min(lows.values())),
                        "pass": bool(all(value is not None and np.isfinite(value) and value > 0
                                         for value in lows.values()))},
    }
    if not checks["spread"]["pass"]:
        outcome = "pause"
        reason = (f"estimator spread {spread:.3f} bp/day exceeds the registered "
                  f"{spread_max_bp:.1f} bp/day bound: the primary baseline is unresolved, "
                  "so no new return experiment starts on this combination")
    elif not checks["positivity"]["pass"]:
        outcome = "failed"
        reason = "at least one estimator's point estimate is not positive: the old combination fails"
    elif not checks["lower_bound"]["pass"]:
        outcome = "failed"
        reason = ("every point estimate is positive but the worst 90% lower bound is not "
                  "above zero: no demonstrated positive increment")
    else:
        outcome = "advance"
        reason = ("all three point estimates positive, worst 90% lower bound above zero, "
                  "spread within the registered bound")
    return {"outcome": outcome, "advanced": outcome == "advance",
            "order": list(ADVANCE_ORDER), "estimators": list(ADVANCE_ESTIMATORS),
            "checks": checks, "spread_bp": spread, "reason": reason}
