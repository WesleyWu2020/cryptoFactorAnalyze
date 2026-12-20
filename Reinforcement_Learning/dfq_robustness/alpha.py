"""Point-in-time residual panels and separately budgeted target weights."""
import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements.ranking import target_overlap
from Reinforcement_Learning.dfq_v4.rewardx import _fit_day
from Reinforcement_Learning.pool import daily_ic, normalize
from .selection import order


def residual(candidate, anchors, eligible):
    raw = candidate.to_numpy()
    basis = np.stack([p.to_numpy() for p in anchors], axis=-1)
    result = np.full_like(raw, np.nan)
    quality = []
    for i, day in enumerate(candidate.index):
        keep = eligible.iloc[i].to_numpy() & np.isfinite(raw[i]) & np.isfinite(basis[i]).all(axis=1)
        if keep.sum() < 8:
            quality.append((day, int(keep.sum()), "sparse", 0, None, None))
            continue
        exposure = basis[i, keep]
        signal = raw[i, keep]
        error, reason = _fit_day(signal, exposure, 2, .05)
        rank = int(np.linalg.matrix_rank(exposure - exposure.mean(axis=0)))
        if error is None:
            quality.append((day, int(keep.sum()), reason, rank, None, None))
            continue
        result[i, keep] = error / error.std()
        centered = exposure - exposure.mean(axis=0)
        denom = error.std() * centered.std(axis=0)
        correlations = np.divide(np.mean(error[:, None] * centered, axis=0), denom,
                                 out=np.zeros_like(denom), where=denom > 0)
        quality.append((day, int(keep.sum()), "valid", rank, error.std() / signal.std(),
                        float(abs(correlations).max())))
    return pd.DataFrame(result, index=candidate.index, columns=candidate.columns), quality


def signed_overlap(a, b):
    a, b = a.loc[a.index.intersection(b.index)], b.loc[a.index.intersection(b.index)]
    same, reverse = target_overlap(a, b), target_overlap(a, -b)
    return None if same is None or reverse is None else max(same, reverse)


def distinct(ranked, residuals, targets, base, *, cap, limit, records):
    chosen = []
    for candidate in ranked:
        if len(chosen) == cap:
            break
        similar = False
        for other in [None, *chosen]:
            other_targets = base if other is None else targets[other.key]
            overlap = signed_overlap(targets[candidate.key], other_targets)
            corr = None
            if other is not None:
                ic, count = daily_ic(residuals[candidate.key].to_numpy(), residuals[other.key].to_numpy())
                usable = (count >= 8) & np.isfinite(ic)
                corr = float(np.mean(np.abs(ic[usable]))) if usable.sum() >= 40 else None
            comparable = overlap is not None and (other is None or corr is not None)
            rejected = not comparable or overlap > .70 or (corr is not None and corr > limit)
            records.append({"ast": candidate.key, "comparison": other.key if other else "initial",
                            "overlap": overlap, "abs_corr": corr, "rejected": rejected,
                            "cap": cap, "corr_limit": limit})
            if rejected:
                similar = True
                break
        if not similar:
            chosen.append(candidate)
    return chosen


def aggregate(candidates, panels, anchors, eligible, *, project=True):
    if not candidates:
        return pd.DataFrame(np.nan, index=eligible.index, columns=eligible.columns)
    data = np.stack([panels[c.key].to_numpy() for c in candidates])
    count = np.isfinite(data).sum(axis=0)
    score = np.divide(np.nansum(data, axis=0), count, out=np.full(count.shape, np.nan),
                      where=count >= (len(candidates) + 1) // 2)
    score = pd.DataFrame(score, index=eligible.index, columns=eligible.columns)
    if project:
        return residual(score, anchors, eligible)[0]
    z = normalize(score.to_numpy(), eligible.to_numpy(), fill=False)
    return pd.DataFrame(z, index=eligible.index, columns=eligible.columns)


def blend(account, base, add, coefficient):
    u, v = account.targets(base), account.targets(add)
    active = u.abs().sum(axis=1).gt(0) & v.abs().sum(axis=1).gt(0)
    mixed = u.copy()
    mixed.loc[active] = (1 - coefficient) * u.loc[active] + coefficient * v.loc[active]
    return mixed


def budget(base, independent, share):
    paired = pd.concat([base.net_bp.rename("base"), independent.net_bp.rename("independent")],
                       axis=1).dropna().tail(60)
    a, r = paired.std(ddof=1)
    if len(paired) < 40 or not np.isfinite(a + r) or min(a, r) <= 0:
        return 0., a, r, len(paired)
    raw = share * a / ((1 - share) * r + share * a)
    return min(raw, .30), a, r, len(paired)


def rank_key(candidate, record):
    levels = np.array(record["ic"])
    return -(levels.mean() - .5 * levels.std(ddof=1)), *order(candidate)
