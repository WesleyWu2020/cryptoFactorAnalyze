"""Pure single-realization inference for the proposed DFQ advance condition."""

from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    start: pd.Timestamp
    end: pd.Timestamp
    executed_rebalances: int | None = None


@dataclass(frozen=True)
class Thresholds:
    holding_days: int
    years: float
    s_floor: float
    seed: int = 20261211
    draws: int = 10000
    family_alpha: float = .10
    family_max: int = 4
    anchor: str = "2024-01-01"


def critical(family_size, thresholds):
    if not isinstance(family_size, int) or not 1 <= family_size <= thresholds.family_max:
        raise ValueError("family exceeds the preregistered budget")
    return NormalDist().inv_cdf(1 - thresholds.family_alpha / thresholds.family_max)


def _parameters(family_size, sigma, thresholds):
    z = critical(family_size, thresholds)
    if not isfinite(thresholds.years) or thresholds.years <= 0:
        raise ValueError("样本年数必须为正")
    if not isfinite(thresholds.s_floor) or thresholds.s_floor * sqrt(thresholds.years) < z:
        raise ValueError("条件不可满足：S_floor × √T 低于族校正单侧临界值")
    if sigma is None or not isfinite(sigma) or sigma <= 0:
        return z, None
    return z, thresholds.s_floor * sigma / sqrt(365)


def insufficient(reason):
    return {"status": "insufficient", "reason": reason}


def assess_summary(mean, se, ic, counts, blocks, family_size, sigma, thresholds):
    """Apply the identical rule to a compatible archived single-account summary."""
    z, economic_cutoff = _parameters(family_size, sigma, thresholds)
    if len(counts) != 4 or min(counts) < 10:
        return insufficient("fewer than 10 independent scheduled rebalances in a fold")
    if len(blocks) != 4 or min(blocks) < 6:
        return insufficient("fewer than six complete blocks in a fold")
    if any(x is None or not isfinite(x) for x in (mean, se, ic, economic_cutoff)) or se <= 0:
        return insufficient("missing statistic or degenerate variance")
    lower = mean - z * se
    evidence = lower > 0
    economic = mean >= economic_cutoff
    return {
        "status": "passed" if evidence and economic else "not_passed",
        "evidence_gate": evidence, "economic_screen": economic,
        "net_mean_bp": float(mean), "bootstrap_se_bp": float(se), "lower_bp": float(lower),
        "net_sharpe": float(mean / sigma * sqrt(365)), "mean_rank_ic": float(ic),
        "s_floor": thresholds.s_floor, "economic_cutoff_bp": float(economic_cutoff),
        "z": z, "per_comparison_alpha": thresholds.family_alpha / thresholds.family_max,
        "independent_rebalances_each_fold": list(counts), "complete_blocks_each_fold": list(blocks),
    }


def _parts(net_returns, ic, folds, thresholds):
    if len(folds) != 4 or any(left.end >= right.start for left, right in zip(folds, folds[1:])):
        return None
    if net_returns is None or ic is None or not net_returns.index.is_unique or not ic.index.is_unique:
        return None
    net = net_returns.copy()
    ranks = ic.copy()
    net.index = pd.to_datetime(net.index, utc=True)
    ranks.index = pd.to_datetime(ranks.index, utc=True)
    anchor = pd.Timestamp(thresholds.anchor, tz="UTC")
    data, rank_data, counts = [], [], []
    for fold in folds:
        calendar = pd.date_range(fold.start, fold.end, freq="D", tz="UTC")
        values = net.reindex(calendar).to_numpy(dtype=float)
        rank_values = ranks.reindex(calendar).to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all() or not np.isfinite(rank_values).all():
            return None
        data.append(values)
        rank_data.append(rank_values)
        scheduled = int(np.count_nonzero((calendar - anchor).days % thresholds.holding_days == 0))
        counts.append(scheduled if fold.executed_rebalances is None else min(scheduled, fold.executed_rebalances))
    return data, rank_data, counts


def assess(net_returns, ic, folds, family_size, sigma, thresholds):
    """Read no external state. Returns in net bp/day, aligned to a same-date zero reference."""
    _parameters(family_size, sigma, thresholds)
    if thresholds.holding_days < 1 or thresholds.draws < 2:
        raise ValueError("invalid holding period or number of bootstrap draws")
    parts = _parts(net_returns, ic, folds, thresholds)
    if parts is None:
        return insufficient("missing statistics, day gaps or invalid fold segments")
    values, rank_data, counts = parts
    block = max(5, thresholds.holding_days)
    sizes = [len(row) for row in values]
    blocks = [size // block for size in sizes]
    mean, rank = float(np.concatenate(values).mean()), float(np.concatenate(rank_data).mean())
    se = None
    if min(counts) >= 10 and min(blocks) >= 6 and any(np.ptp(row) > 0 for row in values):
        rng = np.random.default_rng(thresholds.seed)
        samples = []
        for row in values:
            n = len(row)
            starts = rng.integers(n - block + 1, size=(thresholds.draws, ceil(n / block)))
            index = (starts[:, :, None] + np.arange(block)).reshape(thresholds.draws, -1)[:, :n]
            samples.append(row[index].mean(axis=1))
        pooled = np.average(samples, axis=0, weights=sizes)
        if np.ptp(pooled) > 1e-12:
            se = float(pooled.std(ddof=1))
    return assess_summary(mean, se, rank, counts, blocks, family_size, sigma, thresholds)


def grid_switch(grid, theoretical_ic):
    """Require a nondecreasing fraction of individually passing realizations."""
    rows = []
    for ic, outcomes in grid:
        valid = all(o["status"] in ("passed", "not_passed") for o in outcomes)
        share = sum(o["status"] == "passed" for o in outcomes) / len(outcomes) if outcomes and valid else None
        rows.append({"ic": ic, "realizations": len(outcomes), "pass_share": share})
    complete = len(rows) >= 2 and all(row["pass_share"] is not None for row in rows)
    monotone = complete and all(a["ic"] < b["ic"] and a["pass_share"] <= b["pass_share"]
                                for a, b in zip(rows, rows[1:]))
    index = next((i for i, row in enumerate(rows)
                  if row["pass_share"] is not None and row["pass_share"] > .5), None)
    first = rows[index]["ic"] if index is not None else None
    previous = rows[index - 1]["ic"] if index else None
    relative = abs(first / theoretical_ic - 1) if first is not None and theoretical_ic > 0 else None
    return {"rows": rows, "monotone": monotone, "first_passing_ic": first,
            "last_nonpassing_ic_before_switch": previous, "relative_deviation": relative,
            "valid": bool(monotone and previous is not None and relative is not None and relative <= .20)}


def independent_hac(net_returns, ic, folds, family_size, sigma, thresholds):
    """Independent analytic Bartlett HAC of the mean, with no cross-fold covariance terms."""
    parts = _parts(net_returns, ic, folds, thresholds)
    if parts is None:
        return insufficient("missing HAC inputs")
    values, rank_data, counts = parts
    block = max(5, thresholds.holding_days)
    n = sum(map(len, values))
    variance = 0.
    for row in values:
        centered = row - row.mean()
        variance += float(centered @ centered)
        for lag in range(1, min(block, len(row))):
            variance += 2 * (1 - lag / block) * float(centered[lag:] @ centered[:-lag])
    se = sqrt(variance) / n if variance > 0 else None
    result = assess_summary(float(np.concatenate(values).mean()), se,
                            float(np.concatenate(rank_data).mean()), counts,
                            [len(row) // block for row in values], family_size, sigma, thresholds)
    if "bootstrap_se_bp" in result:
        result["hac_se_bp"] = result.pop("bootstrap_se_bp")
    return result
