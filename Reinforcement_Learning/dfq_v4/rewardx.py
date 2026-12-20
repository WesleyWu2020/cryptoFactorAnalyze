"""The residual reward, repaired: raw jointly-valid masks and UTC date blocks.

What was wrong in v3
--------------------
``ResidualPool.propose`` normalises the candidate with ``normalize(..., fill=True)``
and freezes the anchors from ``Member.values``, which is the *same* filled panel.
``normalize(fill=True)`` replaces every non-finite factor value inside the
eligible mask with ``0.0``. ``residual_reward`` then builds its mask as
``eligible & isfinite(candidate) & isfinite(anchor)...``, which is therefore
identically ``eligible``: the zero-filled names are treated as genuine
mid-cross-section observations.

Two consequences, both measurable:

* the regression design and the IC sample are the *filled* cross-section, not the
  set of names where the formula and the anchors are actually defined. A formula
  that is undefined on a third of the names is scored as if it were defined
  everywhere with value "average";
* ``sparse_days`` and the ``keep_ratio`` near-duplicate test are computed on a
  panel that has no missing values, so the two rules registered to protect
  against a sparse or an anchor-spanning candidate almost never fire.

The second defect is in the aggregation: ``block_se`` calls
``values[np.isfinite(values)]``, which *compacts* the series. A day that does not
exist disappears and the "5th block" is five days that happen to exist, not five
consecutive UTC dates. With gaps of any length that misstates the noise and it
silently changes the number of blocks.

What this module does
---------------------
``residual_reward_fixed`` takes the **raw** panels (NaN where the formula is
undefined) and, per UTC day:

1. ``signal_mask`` = eligible & finite(candidate) & finite(every anchor column
   used) — the *raw jointly-valid PIT cross-section*. Zero-variance anchor
   columns are dropped for that day and counted; a day whose remaining rank is
   below ``min_rank`` is refused and counted.
2. OLS residual on the centred design; a day whose residual is numerically inside
   the anchor span (``sd(r)/sd(x) < keep_ratio``) is refused and counted.
3. ``ic_mask`` = signal_mask & finite(label); the residual's cross-sectional
   Pearson IC needs ``min_coins`` names on that day.
4. Days aggregate into **calendar blocks**: ``block = (date - epoch).days //
   block_days``. A block with no valid day is absent; a block with some valid days
   is the mean of those days. Gaps therefore stay gaps and the block count is the
   number of *calendar* blocks actually covered, not ``n_valid // block_days``.
5. ``z = mean / max(se, se_floor)``, clipped to ``±clip``.

Registered rejection bookkeeping: every refused day increments exactly one
counter (``sparse``, ``rank_deficient``, ``negligible``, ``ic_short``) so the
denominator is visible. ``basis`` is one of ``residual_z``,
``residual_negligible`` (zero reward — the candidate *is* the anchors),
``residual_insufficient_days`` / ``residual_no_blocks`` (``reward=None``, the
caller's fallback applies and must be logged).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULTS = {
    "block_days": 5,
    "min_days": 40,
    "min_coins": 8,
    "se_floor": 0.02,
    "clip": 3.0,
    "min_rank": 2,
    "keep_ratio": 0.05,
    "epoch": "2024-01-01",
}


def calendar_blocks(dates: pd.DatetimeIndex, block_days: int, epoch: str) -> np.ndarray:
    """Block id per UTC date, anchored on a fixed epoch so block edges never move."""
    days = (pd.DatetimeIndex(dates).normalize() - pd.Timestamp(epoch)).days
    return (days // int(block_days)).to_numpy()


def _fit_day(x: np.ndarray, design: np.ndarray, min_rank: int, keep_ratio: float):
    """Centre, drop zero-variance columns, check rank, regress, test the residual."""
    spread = design.std(axis=0) > 0
    design = design[:, spread]
    if design.shape[1] < min_rank:
        return None, "rank_deficient"
    rank = np.linalg.matrix_rank(design - design.mean(axis=0))
    if rank < min_rank:
        return None, "rank_deficient"
    design = design - design.mean(axis=0)
    target = x - x.mean()
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ beta
    scale = float(target.std())
    if scale <= 0 or float(residual.std()) / scale < keep_ratio:
        return None, "negligible"
    return residual, None


def residual_reward_fixed(candidate: np.ndarray, anchors: list[np.ndarray], labels: np.ndarray,
                          eligible: np.ndarray, dates: pd.DatetimeIndex, *,
                          config: dict | None = None, label_in_mask: bool = False) -> dict:
    """The repaired reward for one candidate. Never raises on sparse input."""
    cfg = {**DEFAULTS, **(config or {})}
    anchors = [a for a in anchors if a is not None]
    if not anchors:
        return {"basis": "residual_no_anchor", "reward": None, "components": {}}

    eligible = eligible.astype(bool)
    finite_candidate = np.isfinite(candidate)
    finite_anchors = np.ones_like(eligible)
    for anchor in anchors:
        finite_anchors &= np.isfinite(anchor)

    signal = eligible & finite_candidate & finite_anchors
    if label_in_mask:
        signal &= np.isfinite(labels)
    if not signal.any():
        return {"basis": "residual_no_support", "reward": None, "components": {}}

    finite_label = np.isfinite(labels)
    ic_mask = signal & finite_label

    days, coins = signal.shape
    ic = np.full(days, np.nan)
    counts = np.zeros(days, dtype=int)
    reasons = {"sparse": 0, "rank_deficient": 0, "negligible": 0, "ic_short": 0}
    residual_values = np.full((days, coins), np.nan)

    for day in range(days):
        keep = signal[day]
        count = int(keep.sum())
        if count < max(3, cfg["min_coins"]):
            reasons["sparse"] += 1
            continue
        design = np.stack([a[day, keep] for a in anchors], axis=1)
        residual, why = _fit_day(candidate[day, keep], design, cfg["min_rank"], cfg["keep_ratio"])
        if residual is None:
            reasons[why] += 1
            continue
        residual_values[day, keep] = residual
        scored = keep & finite_label[day]
        counts[day] = int(scored.sum())
        if counts[day] < cfg["min_coins"]:
            reasons["ic_short"] += 1
            continue
        r = residual_values[day, scored]
        y = labels[day, scored]
        r = r - r.mean()
        y = y - y.mean()
        denominator = float(np.sqrt((r @ r) * (y @ y)))
        if denominator <= 0:
            reasons["ic_short"] += 1
            continue
        ic[day] = float(np.clip((r @ y) / denominator, -1.0, 1.0))

    valid = np.isfinite(ic)
    valid_days = int(valid.sum())
    components = {
        "days": int(days), "valid_days": valid_days,
        "signal_days": int(signal.any(axis=1).sum()),
        "signed_coin_days": int(signal.sum()),
        "ic_coin_days": int(ic_mask.sum()),
        "mean_coins_per_valid_day": float(counts[valid].mean()) if valid_days else 0.0,
        "median_coins_per_valid_day": float(np.median(counts[valid])) if valid_days else 0.0,
        "rejected": reasons,
        "rejected_total": int(sum(reasons.values())),
        "raw_coverage": float(finite_candidate[eligible].mean()) if eligible.any() else 0.0,
    }

    if valid_days < cfg["min_days"]:
        # A candidate whose residual is numerically inside the anchor span on every
        # day it could be fitted carries no residual information: zero reward, never
        # the level fallback (that would pay for a duplicate of the anchors).
        fitted_days = days - reasons["sparse"] - reasons["rank_deficient"]
        if reasons["negligible"] > 0 and reasons["negligible"] >= max(fitted_days, 1) - reasons["ic_short"]:
            return {"basis": "residual_negligible", "reward": 0.0, "components": components}
        components["required_days"] = cfg["min_days"]
        return {"basis": "residual_insufficient_days", "reward": None, "components": components}

    block_ids = calendar_blocks(dates, cfg["block_days"], cfg["epoch"])[valid]
    ic_valid = ic[valid]
    unique = np.unique(block_ids)
    means = np.array([ic_valid[block_ids == b].mean() for b in unique], dtype=float)
    if len(means) < 2:
        return {"basis": "residual_no_blocks", "reward": None, "components": components}
    mean_ic = float(ic_valid.mean())
    se = float(means.std(ddof=1) / np.sqrt(len(means)))
    components.update({"mean_ic": mean_ic, "se": se, "blocks": int(len(means)),
                       "block_means": int(len(means)),
                       "block_days_used": int(cfg["block_days"]),
                       "days_per_block_mean": float(np.mean([(block_ids == b).sum() for b in unique]))})
    if not np.isfinite(se):
        return {"basis": "residual_no_blocks", "reward": None, "components": components}
    se_used = max(se, cfg["se_floor"])
    z = mean_ic / se_used
    components.update({"se_used": se_used, "z_raw": float(z),
                       "clipped": bool(abs(z) > cfg["clip"])})
    return {"basis": "residual_z", "reward": float(np.clip(z, -cfg["clip"], cfg["clip"])),
            "components": components}


def residual_reward_v3(candidate_filled: np.ndarray, anchors_filled: list[np.ndarray],
                       labels: np.ndarray, eligible: np.ndarray) -> dict:
    """The v3 estimator, reproduced on purpose so the defect can be quantified.

    Calls the frozen implementation with the same filled panels the pool used.
    """
    from ..dfq_v3 import reward as v3

    return v3.residual_reward(candidate_filled, anchors_filled, labels, eligible)


def block_se_compacted(values: np.ndarray, block_days: int) -> tuple[float, int]:
    """v3's compaction: drop non-finite days, then take consecutive runs of 5."""
    from ..dfq_v3 import reward as v3

    return v3.block_se(np.asarray(values, dtype=float), block_days)
