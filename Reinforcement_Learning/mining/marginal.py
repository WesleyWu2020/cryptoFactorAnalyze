"""Marginal-information metrics for DFQ candidate factors.

All metrics are defined on a daily panel (index = UTC signal date, columns =
instrument) and use the frozen 3-day forward label. Nothing here touches
``factor`` construction with future data: labels enter only as the evaluation
target, exactly as in the frozen protocol.

Definitions (fixed by ``research/dfq_mining_2026/PLAN.md``):

``blend_ic(f, base, labels, w=0.10)``
    The registered 90/10 mixture. ``base`` (the five-formula initial pool) and
    ``f`` are each cross-sectionally z-scored on ``eligible & finite``; the
    mixture is ``(1-w) * z(base) + w * z(f)``, which is the same
    ``base + w * (new - base)`` form used by ``fixed_initial_overlay.overlay``.
    Returns the per-day Pearson IC series of the mixture.

``marginal_ic(f, base, labels, w=0.10)``
    ``mean_t( IC_blend(t) - IC_base(t) )`` where both ICs are computed on the
    *same* paired cross-section (eligible, finite f, finite base, finite label).
    This is a paired daily difference averaged over days, never a difference of
    two marginal means.

``residual_ic(f, base_signals, labels)``
    Each day: OLS of z(f) on the five z-scored initial signals plus an
    intercept; the residual's daily Pearson IC with the label. Requires more
    than five usable instruments that day, otherwise NaN.

``redundancy(f, members)``
    Per day, cross-sectional Pearson |rho| between z(f) and each collected
    member; average over days per member, then take the maximum over members.

``coverage(f, eligible)``
    Share of eligible trading days on which ``f`` has at least
    ``MIN_CROSS_SECTION`` finite values.

``quarter_stability(marginal)``
    Number of natural quarters (of the supplied daily marginal series) whose
    mean carries the sign of the full-series mean; range 0..4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from factor_common.metrics import MIN_CROSS_SECTION

from ..pool import normalize

MIX = 0.10


def _frame(values, like: pd.DataFrame) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        if not values.index.equals(like.index) or not values.columns.equals(like.columns):
            return values.reindex(index=like.index, columns=like.columns)
        return values
    array = np.asarray(values, dtype=float)
    if array.shape != like.shape:
        raise ValueError(f"panel shape {array.shape} does not match {like.shape}")
    return pd.DataFrame(array, index=like.index, columns=like.columns)


def _mask(eligible, like: pd.DataFrame) -> np.ndarray:
    if eligible is None:
        return np.ones(like.shape, dtype=bool)
    if isinstance(eligible, pd.DataFrame):
        return eligible.reindex(index=like.index, columns=like.columns).fillna(False).to_numpy(dtype=bool)
    array = np.asarray(eligible, dtype=bool)
    if array.shape != like.shape:
        raise ValueError("eligible mask shape mismatch")
    return array


def cross_section_z(values: pd.DataFrame, eligible=None) -> pd.DataFrame:
    """Cross-sectional population z-score confined to ``eligible & finite``."""
    mask = _mask(eligible, values)
    z = normalize(values.to_numpy(dtype=float), mask, fill=False)
    return pd.DataFrame(z, index=values.index, columns=values.columns)


def _pairwise_ic(values: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-day Pearson IC over ``mask``; NaN when fewer than 3 pairs or constant."""
    pair = mask & np.isfinite(values) & np.isfinite(labels)
    count = pair.sum(axis=1)
    v = np.where(pair, values, 0.0)
    l = np.where(pair, labels, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v_mean = v.sum(axis=1, keepdims=True) / np.maximum(count, 1)[:, None]
        l_mean = l.sum(axis=1, keepdims=True) / np.maximum(count, 1)[:, None]
        vc = np.where(pair, values - v_mean, 0.0)
        lc = np.where(pair, labels - l_mean, 0.0)
        num = (vc * lc).sum(axis=1)
        den = np.sqrt((vc**2).sum(axis=1) * (lc**2).sum(axis=1))
        ic = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
    spread_v = np.where(pair, values, -np.inf).max(axis=1) > np.where(pair, values, np.inf).min(axis=1)
    spread_l = np.where(pair, labels, -np.inf).max(axis=1) > np.where(pair, labels, np.inf).min(axis=1)
    ic[~((count >= MIN_CROSS_SECTION) & spread_v & spread_l)] = np.nan
    return np.clip(ic, -1.0, 1.0)


def blend_ic(f, base, labels, w: float = MIX, eligible=None) -> pd.Series:
    """Per-day Pearson IC of the registered 90/10 mixture of ``f`` into ``base``."""
    if not isinstance(base, pd.DataFrame):
        raise TypeError("base must be a date x instrument DataFrame")
    f = _frame(f, base)
    labels = _frame(labels, base)
    mask = _mask(eligible, base)
    z_base = cross_section_z(base, mask)
    z_f = cross_section_z(f, mask)
    blend = (1.0 - w) * z_base + w * z_f
    support = mask & np.isfinite(z_base.to_numpy()) & np.isfinite(z_f.to_numpy())
    ic = _pairwise_ic(blend.to_numpy(dtype=float), labels.to_numpy(dtype=float), support)
    return pd.Series(ic, index=base.index, name="ic")


def marginal_control_ic(f, base, labels, eligible=None) -> pd.Series:
    """Baseline IC on exactly the paired support used by :func:`marginal_series`."""
    if not isinstance(base, pd.DataFrame):
        raise TypeError("base must be a date x instrument DataFrame")
    f = _frame(f, base)
    labels = _frame(labels, base)
    mask = _mask(eligible, base)
    z_base = cross_section_z(base, mask)
    z_f = cross_section_z(f, mask)
    support = mask & np.isfinite(z_base.to_numpy()) & np.isfinite(z_f.to_numpy())
    ic = _pairwise_ic(z_base.to_numpy(dtype=float), labels.to_numpy(dtype=float), support)
    return pd.Series(ic, index=base.index, name="ic_base")


def marginal_series(f, base, labels, w: float = MIX, eligible=None) -> pd.Series:
    """Daily paired difference ``IC_blend - IC_base``; NaNs where either is undefined."""
    mixed = blend_ic(f, base, labels, w=w, eligible=eligible)
    control = marginal_control_ic(f, base, labels, eligible=eligible)
    diff = mixed.to_numpy() - control.to_numpy()
    diff = np.where(np.isfinite(mixed.to_numpy()) & np.isfinite(control.to_numpy()), diff, np.nan)
    return pd.Series(diff, index=mixed.index, name="marginal_ic")


def marginal_ic(f, base, labels, w: float = MIX, eligible=None) -> float:
    """Mean paired daily marginal IC (not a difference of two unpaired means)."""
    series = marginal_series(f, base, labels, w=w, eligible=eligible)
    finite = series.to_numpy()
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if len(finite) else float("nan")


def residual_series(f, base_signals, labels, eligible=None) -> pd.Series:
    """Daily IC of the cross-sectional residual of ``f`` after the five signals."""
    panels = list(base_signals.values()) if isinstance(base_signals, dict) else list(base_signals)
    if not panels:
        raise ValueError("base_signals must contain at least one panel")
    f = _frame(f, panels[0])
    labels = _frame(labels, f)
    mask = _mask(eligible, f)
    z_f = cross_section_z(f, mask).to_numpy(dtype=float)
    z_base = np.stack([cross_section_z(_frame(p, f), mask).to_numpy(dtype=float) for p in panels], axis=-1)
    y_all = labels.to_numpy(dtype=float)
    out = np.full(len(f), np.nan)
    valid_rows = mask & np.isfinite(z_f)
    for i in range(len(f)):
        row = valid_rows[i] & np.isfinite(y_all[i]) & np.isfinite(z_base[i]).all(axis=1)
        n = int(row.sum())
        if n <= z_base.shape[-1] + 1:
            continue
        X = np.column_stack([np.ones(n), z_base[i][row]])
        beta, *_ = np.linalg.lstsq(X, z_f[i][row], rcond=None)
        residual = z_f[i][row] - X @ beta
        spread_r = residual.max() > residual.min()
        y = y_all[i][row]
        if not spread_r or y.max() <= y.min():
            continue
        ic = np.corrcoef(residual, y)[0, 1]
        if np.isfinite(ic):
            out[i] = float(np.clip(ic, -1.0, 1.0))
    return pd.Series(out, index=f.index, name="residual_ic")


def residual_ic(f, base_signals, labels, eligible=None) -> float:
    """Mean daily residual IC (see :func:`residual_series`)."""
    series = residual_series(f, base_signals, labels, eligible=eligible).to_numpy()
    finite = series[np.isfinite(series)]
    return float(finite.mean()) if len(finite) else float("nan")


def redundancy(f, members, eligible=None) -> float:
    """Maximum over collected members of the mean daily |rho| with ``f``."""
    panels = list(members.values()) if isinstance(members, dict) else list(members)
    if not panels:
        return 0.0
    f = _frame(f, panels[0])
    mask = _mask(eligible, f)
    z_f = cross_section_z(f, mask).to_numpy(dtype=float)
    worst = 0.0
    for panel in panels:
        z_m = cross_section_z(_frame(panel, f), mask).to_numpy(dtype=float)
        joint = mask & np.isfinite(z_f) & np.isfinite(z_m)
        rho = _pairwise_ic(z_f, z_m, joint)
        finite = np.abs(rho[np.isfinite(rho)])
        if len(finite):
            worst = max(worst, float(finite.mean()))
    return worst


def coverage(f, eligible) -> float:
    """Share of eligible days with at least ``MIN_CROSS_SECTION`` finite values."""
    f = _frame(f, f)
    mask = _mask(eligible, f)
    eligible_days = mask.sum(axis=1) >= MIN_CROSS_SECTION
    finite_days = (mask & np.isfinite(f.to_numpy(dtype=float))).sum(axis=1) >= MIN_CROSS_SECTION
    if not eligible_days.any():
        return float("nan")
    return float(finite_days[eligible_days].mean())


def quarter_stability(marginal) -> int:
    """Number of natural quarters whose mean marginal IC matches the overall sign."""
    series = pd.Series(marginal).dropna()
    if not len(series):
        return 0
    overall = series.mean()
    if overall == 0 or not np.isfinite(overall):
        return 0
    sign = np.sign(overall)
    quarters = series.groupby(series.index.to_period("Q")).mean()
    return int(sum(np.sign(value) == sign for value in quarters if np.isfinite(value)))
