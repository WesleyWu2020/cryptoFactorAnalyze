"""Residual incremental reward: orthogonalise a candidate against the five anchors.

The v2 reward was either the whole-pool IC level or the paired delta of that
level. Both read the *portfolio*, so a candidate that simply correlates with the
anchors still scores, and the level component is dominated by pool size
(R² = 0.696 on the archived logs). This module scores the candidate's own
**residual** information:

1. On each signal day, within the same PIT cross-section, regress the candidate
   panel on the five frozen anchor panels and keep the residual
   ``r = x - B (B'B)^-1 B'x``.
2. Take the residual's cross-sectional Pearson IC against the matured label on
   that day.
3. Aggregate the daily residual ICs and divide by a **date-block** standard
   error, so the reward is a t-like statistic on the scale of the noise the
   search actually faces, not on the scale of the level.

Registered numerical rules (all fixed before any run):

``block_days`` 5          non-overlapping date blocks; the SE is the dispersion of
                          block means divided by ``sqrt(n_blocks)``.
``min_days`` 40           fewer valid days → the residual score is *unavailable*
                          and the event is scored by the level fallback, flagged.
``min_coins`` 8           a day needs at least this many joint-finite names, both
                          for the regression and for the residual IC.
``se_floor`` 0.02         a floor on the SE. Without it a quiet window can turn a
                          0.001 IC into a huge z score.
``clip`` 3.0              the reported z is clipped; the raw components are logged.
rank deficiency           columns of ``B`` with zero variance are dropped per day;
                          a day whose remaining rank is below ``min_rank`` (2) is
                          excluded and counted, never silently zero-filled.

Redundancy and near-duplicate tests stay where they were — on the raw normalised
panels, *before* any residualisation — so the admission rule is unchanged and a
candidate cannot become admissible by being projected away.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {
    "block_days": 5,
    "min_days": 40,
    "min_coins": 8,
    "se_floor": 0.02,
    "clip": 3.0,
    "min_rank": 2,
    "keep_ratio": 0.05,
}


def residual_panel(candidate: np.ndarray, anchors: list[np.ndarray], mask: np.ndarray,
                   *, min_rank: int = 2, keep_ratio: float = 0.05) -> tuple[np.ndarray, dict]:
    """Per-day OLS residual of ``candidate`` on ``anchors`` inside ``mask``.

    Days that are rank deficient, too sparse, or whose residual is numerically
    indistinguishable from the anchor span (``sd(r) / sd(x) < keep_ratio``) come
    back as all-NaN with a counted reason. The last rule is what stops a
    near-duplicate of the anchors from being paid for rounding noise.
    """
    stacked = np.stack([np.where(mask, a, np.nan) for a in anchors], axis=0)  # (k, days, coins)
    x = np.where(mask, candidate, np.nan)
    days, coins = mask.shape
    out = np.full((days, coins), np.nan)
    stats = {"days": days, "rank_deficient_days": 0, "sparse_days": 0, "kept_days": 0,
             "negligible_days": 0}
    for day in range(days):
        keep = mask[day]
        count = int(keep.sum())
        if count < 3:
            stats["sparse_days"] += 1
            continue
        design = stacked[:, day, keep].T                      # (count, k)
        target = x[day, keep]
        spread = design.std(axis=0) > 0
        design = design[:, spread]
        if design.shape[1] < min_rank:
            stats["rank_deficient_days"] += 1
            continue
        design = design - design.mean(axis=0)
        target = target - target.mean()
        rank = np.linalg.matrix_rank(design)
        if rank < min_rank:
            stats["rank_deficient_days"] += 1
            continue
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ beta
        scale = float(target.std()) or 0.0
        if scale <= 0 or float(residual.std()) / scale < keep_ratio:
            stats["negligible_days"] += 1
            continue
        out[day, keep] = residual
        stats["kept_days"] += 1
    return out, stats


def daily_residual_ic(residual: np.ndarray, labels: np.ndarray, mask: np.ndarray,
                      *, min_coins: int) -> tuple[np.ndarray, dict]:
    """Cross-sectional IC of the residual against the label, per day."""
    days = mask.shape[0]
    ic = np.full(days, np.nan)
    counts = np.zeros(days, dtype=int)
    for day in range(days):
        keep = mask[day] & np.isfinite(residual[day]) & np.isfinite(labels[day])
        counts[day] = int(keep.sum())
        if counts[day] < min_coins:
            continue
        r = residual[day, keep]
        y = labels[day, keep]
        r = r - r.mean()
        y = y - y.mean()
        denominator = float(np.sqrt((r @ r) * (y @ y)))
        if denominator <= 0:
            continue
        ic[day] = float(np.clip((r @ y) / denominator, -1.0, 1.0))
    return ic, {"min_coins_days": int((counts < min_coins).sum()),
                "mean_coins": float(counts.mean()) if days else 0.0}


def block_se(values: np.ndarray, block_days: int) -> tuple[float, int]:
    """Standard error from non-overlapping date blocks."""
    values = values[np.isfinite(values)]
    n = len(values)
    if n < block_days * 2:
        return float("nan"), 0
    blocks = n // block_days
    trimmed = values[: blocks * block_days].reshape(blocks, block_days)
    means = trimmed.mean(axis=1)
    if blocks < 2:
        return float("nan"), blocks
    return float(means.std(ddof=1) / np.sqrt(blocks)), blocks


def residual_reward(candidate: np.ndarray, anchors: list[np.ndarray], labels: np.ndarray,
                    eligible: np.ndarray, *, config: dict | None = None) -> dict:
    """The full reward record for one candidate; never raises on sparse input."""
    cfg = {**DEFAULTS, **(config or {})}
    anchors = [a for a in anchors if a is not None]
    if not anchors:
        return {"basis": "residual_no_anchor", "reward": None, "components": {}}
    mask = eligible.astype(bool) & np.isfinite(candidate)
    for anchor in anchors:
        mask &= np.isfinite(anchor)
    mask &= np.isfinite(labels)
    if mask.sum() == 0:
        return {"basis": "residual_no_support", "reward": None, "components": {}}

    residual, rstats = residual_panel(candidate, anchors, mask, min_rank=cfg["min_rank"],
                                      keep_ratio=cfg["keep_ratio"])
    ic, istats = daily_residual_ic(residual, labels, mask, min_coins=cfg["min_coins"])
    valid = np.isfinite(ic)
    days = int(valid.sum())
    components = {**rstats, **istats, "valid_days": days}
    if days < cfg["min_days"]:
        # A candidate that is (nearly) inside the anchor span carries no residual
        # information at all: zero reward, never the level fallback.
        if rstats["negligible_days"] > rstats["kept_days"]:
            return {"basis": "residual_negligible", "reward": 0.0, "components": components}
        return {"basis": "residual_insufficient_days", "reward": None,
                "components": {**components, "required_days": cfg["min_days"]}}
    mean = float(ic[valid].mean())
    se, blocks = block_se(ic, cfg["block_days"])
    components.update(mean_ic=mean, se=se, blocks=blocks)
    if not np.isfinite(se):
        return {"basis": "residual_no_blocks", "reward": None, "components": components}
    se = max(se, cfg["se_floor"])
    z = mean / se
    clipped = float(np.clip(z, -cfg["clip"], cfg["clip"]))
    components.update(se_used=se, z_raw=float(z), clipped=bool(abs(z) > cfg["clip"]))
    return {"basis": "residual_z", "reward": clipped, "components": components}


def penalty_scale(cfg: dict | None = None) -> float:
    """The reward magnitude a hard penalty is mapped onto.

    A length-incomplete episode used to be penalised ``-1.0`` against a signal of
    median size 6e-4…1.2e-3 (800–1600×). In residual-z units the same penalty is
    ``-penalty_z`` (~3), i.e. the same size as the strongest admissible signal,
    which keeps "write a complete formula" learnable without erasing the signal.
    """
    cfg = {**DEFAULTS, **(cfg or {})}
    return float(cfg.get("penalty_z", DEFAULTS["clip"]))
