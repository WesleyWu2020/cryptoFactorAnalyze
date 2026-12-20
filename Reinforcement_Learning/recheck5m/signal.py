"""The registered candidate, explicit masks, and the 90/10 blend.

Two v4 defects are repaired here and nowhere else:

1. **Baseline mismatch.** v4 blended the candidate into an *equal-weight* five
   formula base while it compared the result against a *per-fold fitted* base.
   The recheck always builds the base from the same fold's frozen
   ``initial_pool.json`` (formula, direction, weight), so base and overlay share
   one base signal.

2. **Conditional-outside erase.** v4's blend turned a non-triggered coin's
   synthetic score into ``NaN`` and then zero-filled it, which erased that
   coin's base ordering and dropped it to the cross-sectional mean. The repaired
   blend gives a non-triggered coin a *zero contribution* from the new factor
   while keeping its base score at full ``(1-w)`` weight.

Three classes are kept distinct and never conflated:

``triggered``      quality-usable, imbalance in the day's bottom tercile
``non_trigger``    quality-usable, outside the tercile -> new-factor contribution 0
``missing``        PIT-eligible but no usable 5m value (no bar / repair bar /
                   off-grid / duplicate) -> new-factor contribution 0
``out_of_pool``    not in the PIT tradable pool at all -> never scored

Only ``triggered`` ever carries a non-zero new-factor value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..pool import normalize
from . import common, data5m


@dataclass
class Masks:
    eligible: np.ndarray
    measured: np.ndarray
    available: np.ndarray
    triggered: np.ndarray
    non_trigger: np.ndarray
    missing: np.ndarray
    out_of_pool: np.ndarray
    cut: np.ndarray
    imbalance: np.ndarray
    recovery: np.ndarray
    candidate: np.ndarray


def tercile_cut(imbalance: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Per-day bottom-tercile cut over the measured cross-section (linear quantile)."""
    values = np.where(measured, imbalance, np.nan)
    with np.errstate(all="ignore"):
        return np.nanquantile(values, common.TERCILE, axis=1)


def classify(panel: pd.DataFrame, eligible: pd.DataFrame, *,
             quality: pd.DataFrame | None = None) -> tuple[Masks, pd.DataFrame]:
    """Build the registered candidate z-score and the four explicit masks.

    ``quality`` is an optional boolean frame of the same shape as ``eligible``.
    When supplied, only quality-qualified coin-days enter ``available``; a
    placeholder-affected or duplicate day becomes ``missing`` instead. When it
    is ``None`` the candidate is the registered as-used one, which is what the
    reconciliation against v4 needs.
    """
    eligible_arr = eligible.to_numpy(dtype=bool)
    imbalance = data5m.align(data5m.to_wide(panel, "imbalance_trough"), eligible)
    recovery = data5m.align(data5m.to_wide(panel, "recovery_t"), eligible)

    measured = eligible_arr & np.isfinite(imbalance)
    usable = measured & np.isfinite(recovery)
    if quality is not None:
        q = quality.reindex(index=eligible.index, columns=eligible.columns).fillna(False).to_numpy(dtype=bool)
        available = usable & q
    else:
        available = usable

    cut = tercile_cut(imbalance, measured)
    keep = measured & np.isfinite(cut[:, None]) & (imbalance <= cut[:, None])
    triggered = keep & available
    non_trigger = available & ~triggered
    missing = eligible_arr & ~available
    out_of_pool = ~eligible_arr

    candidate_raw = np.where(keep, recovery, np.nan)
    z = normalize(candidate_raw, eligible_arr, fill=False)
    masks = Masks(eligible=eligible_arr, measured=measured, available=available,
                  triggered=triggered, non_trigger=non_trigger, missing=missing,
                  out_of_pool=out_of_pool, cut=cut, imbalance=imbalance,
                  recovery=recovery, candidate=z)
    return masks, pd.DataFrame(z, index=eligible.index, columns=eligible.columns)


def blend(base: pd.DataFrame, candidate_z: pd.DataFrame, masks: Masks,
          eligible: pd.DataFrame, *, weight: float = common.WEIGHT) -> pd.DataFrame:
    """``(1-w) * base + w * new`` with a *zero* contribution for non-triggered coins.

    The base score is preserved at full ``(1-w)`` weight on every eligible coin;
    only a triggered coin with a finite candidate value receives the ``w`` term.
    """
    if weight == 0.0:
        # Short-circuit: with no new-factor weight the overlay *is* the baseline.
        return base.copy()
    candidate = candidate_z.reindex(index=base.index, columns=base.columns).to_numpy(dtype=float)
    contrib = np.where(masks.triggered & np.isfinite(candidate), candidate, 0.0)
    mixed = (1.0 - weight) * base.to_numpy(dtype=float) + weight * contrib
    arr = normalize(mixed, masks.eligible, fill=True)
    return pd.DataFrame(arr, index=base.index, columns=base.columns)


def original_overlay(base: pd.DataFrame, candidate_z: pd.DataFrame,
                     eligible: pd.DataFrame, *, weight: float = common.WEIGHT) -> pd.DataFrame:
    """Reproduce v4 ``mech5m._overlay`` bit for bit, including the NaN -> 0 erase.

    Kept only so the original comparison can be reproduced before it is fixed.
    """
    candidate = candidate_z.reindex(index=base.index, columns=base.columns)
    eligible_arr = eligible.to_numpy(dtype=bool)
    mixed = (1.0 - weight) * base.to_numpy(dtype=float) + weight * normalize(
        candidate.to_numpy(dtype=float), eligible_arr, fill=False)
    arr = normalize(mixed, eligible_arr, fill=True)
    return pd.DataFrame(arr, index=base.index, columns=base.columns)


def day_classes(masks: Masks, i: int, j: int) -> str:
    """Label one cell: triggered / non_trigger / missing / out_of_pool."""
    if masks.out_of_pool[i, j]:
        return "out_of_pool"
    if masks.triggered[i, j]:
        return "triggered"
    if masks.non_trigger[i, j]:
        return "non_trigger"
    if masks.missing[i, j]:
        return "missing"
    return "unclassified"
