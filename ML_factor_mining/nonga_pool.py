"""Non-GA increment pool: membership decided only on data at or before 2024-12-31.

The rule is fixed in ``PLAN.md`` before any 2025-2026 number is read:

* direction is the sign of the mean RankIC on 2024 H1;
* selection score is the mean RankIC on 2024 H2 (non-overlapping windows);
* family quotas are proportional to the eligible count, largest remainder;
* 43 additions are taken, with a 0.85 rank-correlation redundancy cap.

Nothing here looks at 2025 or 2026.  ``test_nonga_pool.py`` asserts that by
perturbing every value after the cutoff and requiring an identical pool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "reports/portfolio/ml_50_factor_research_plan_v1/inventory.csv"

BASELINE = (
    "GP_0006a47b612eaf9b", "GP_064185107a8f267e", "GP_3eaff470cdb222f5",
    "GP_77282e814dac81a8", "GP_a37c60cf4492e9f1", "GP_ed2c09f43439ff39",
    "Retail_Friction_Illiquidity_Factor",
)

N_ADDITIONS = 43
HORIZON = 3
SIGN_WINDOW = (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-06-30"))
SELECT_WINDOW = (pd.Timestamp("2024-07-01"), pd.Timestamp("2024-12-31"))
CUTOFF = pd.Timestamp("2024-12-31")
CORR_CAP = 0.85
COVERAGE_FLOOR = 0.90
MIN_IC_FRACTION = 0.60
LAMBDA = 0.25
MIN_PAIRS = 20


def candidates(inventory: Path = INVENTORY) -> pd.DataFrame:
    """Daily, non-GA, non-baseline rows of the frozen inventory, in file order."""
    frame = pd.read_csv(inventory)
    eligible = frame.loc[
        frame["include"].eq(1)
        & frame["family"].ne("gp")
        & ~frame["factor_id"].isin(BASELINE)
    ].copy()
    if eligible["factor_id"].duplicated().any():
        duplicates = sorted(eligible.loc[eligible["factor_id"].duplicated(), "factor_id"])
        raise ValueError(f"duplicate candidates: {duplicates}")
    return eligible.reset_index(drop=True)


def forward_returns(opens: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """D+1 open entry, D+horizon+1 open exit, indexed by the signal date."""
    frame = opens.shift(-(horizon + 1)) / opens.shift(-1) - 1.0
    return frame.replace([np.inf, -np.inf], np.nan)


def _row_rank(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=1, method="average")


def _row_corr(left: np.ndarray, right: np.ndarray, min_pairs: int = MIN_PAIRS) -> np.ndarray:
    mask = np.isfinite(left) & np.isfinite(right)
    count = mask.sum(axis=1)
    a = np.where(mask, left, 0.0)
    b = np.where(mask, right, 0.0)
    mean_a = a.sum(axis=1) / np.maximum(count, 1)
    mean_b = b.sum(axis=1) / np.maximum(count, 1)
    da = np.where(mask, left - mean_a[:, None], 0.0)
    db = np.where(mask, right - mean_b[:, None], 0.0)
    covariance = (da * db).sum(axis=1)
    spread = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        result = covariance / spread
    result[~np.isfinite(result)] = np.nan
    result[count < min_pairs] = np.nan
    return result


def _window_dates(opens: pd.DataFrame, window, horizon: int = HORIZON) -> pd.DatetimeIndex:
    """Signal dates whose realised exit still falls inside ``window``'s end."""
    start, stop = window
    index = pd.DatetimeIndex(opens.index)
    exits = index + pd.Timedelta(days=horizon + 1)
    keep = (index >= pd.Timestamp(start)) & (exits <= pd.Timestamp(stop))
    return index[keep]


def rank_ic_series(values: pd.DataFrame, opens: pd.DataFrame, universe: pd.DataFrame,
                   window, horizon: int = HORIZON) -> pd.Series:
    """Daily cross-sectional RankIC of ``values`` against the h-forward return."""
    values = values.reindex(index=opens.index, columns=opens.columns)
    forward = forward_returns(opens, horizon).where(universe)
    dates = _window_dates(opens, window, horizon)
    if len(dates) == 0:
        return pd.Series(dtype="float64")
    label = _row_rank(forward.loc[dates])
    factor = _row_rank(values.where(universe).loc[dates])
    ic = _row_corr(factor.to_numpy(dtype="float64"), label.to_numpy(dtype="float64"))
    return pd.Series(ic, index=dates, dtype="float64")


def allocate_quota(counts: dict[str, int], total: int) -> dict[str, int]:
    """Proportional-to-count allocation by largest remainder, deterministic ties.

    Ties on the fractional remainder are broken by the eligible count and then
    by family name, so the result never depends on dict ordering.
    """
    families = sorted(counts)
    population = sum(counts[family] for family in families)
    if population <= 0 or total <= 0:
        return {family: 0 for family in families}
    exact = {family: total * counts[family] / population for family in families}
    quota = {family: int(np.floor(exact[family])) for family in families}
    shortfall = total - sum(quota.values())
    if shortfall > 0:
        order = sorted(families, key=lambda family: (-(exact[family] - quota[family]),
                                                     -counts[family], family))
        for family in order[:shortfall]:
            quota[family] += 1
    return quota


def _mean_pair_correlation(matrices: dict[str, pd.DataFrame],
                           dates) -> pd.DataFrame:
    """Mean daily cross-sectional rank correlation between every candidate pair.

    Each candidate is a date-by-instrument frame; the correlation is taken across
    instruments within a single date and then averaged over the selection window.
    """
    names = list(matrices)
    size = len(names)
    total = np.zeros((size, size), dtype="float64")
    pairs = np.zeros((size, size), dtype="float64")
    for date in dates:
        block = np.stack([matrices[name].loc[date].to_numpy(dtype="float64")
                          for name in names], axis=1)
        mask = np.isfinite(block)
        count = np.maximum(mask.sum(axis=0, keepdims=True), 1)
        filled = np.where(mask, block, 0.0)
        centred = np.where(mask, filled - filled.sum(axis=0, keepdims=True) / count, 0.0)
        norm = np.sqrt((centred * centred).sum(axis=0, keepdims=True))
        with np.errstate(invalid="ignore", divide="ignore"):
            normalised = np.where(norm > 0, centred / norm, 0.0)
        total += normalised.T @ normalised
        enough = mask.sum(axis=0) >= MIN_PAIRS
        pairs += np.outer(enough, enough)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / pairs
    mean[pairs < MIN_PAIRS] = np.nan
    return pd.DataFrame(mean, index=names, columns=names)


def select_pool(values: dict[str, pd.DataFrame], opens: pd.DataFrame,
                universe: pd.DataFrame, candidate_rows: pd.DataFrame,
                *, total: int = N_ADDITIONS,
                corr_cap: float = CORR_CAP, coverage_floor: float = COVERAGE_FLOOR,
                min_ic_fraction: float = MIN_IC_FRACTION) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (selected, rejected) frames built only from <=2024-12-31 data."""
    records = []
    select_ranks = {}
    sign_dates = _window_dates(opens, SIGN_WINDOW)
    select_dates = _window_dates(opens, SELECT_WINDOW)
    universe_cells = float(universe.loc[select_dates].to_numpy(dtype=bool).sum())

    for row in candidate_rows.itertuples(index=False):
        name = row.factor_id
        matrix = values.get(name)
        if matrix is None:
            records.append({"factor_id": name, "family": row.family, "status": "missing",
                            "reason": "not_computed"})
            continue
        matrix = matrix.reindex(index=opens.index, columns=opens.columns)
        sign_ic = rank_ic_series(matrix, opens, universe, SIGN_WINDOW)
        select_ic = rank_ic_series(matrix, opens, universe, SELECT_WINDOW)
        mean_sign = float(sign_ic.mean()) if len(sign_ic) else float("nan")
        direction = 1 if not np.isfinite(mean_sign) or mean_sign == 0 else int(np.sign(mean_sign))
        score = float((direction * select_ic).mean()) if len(select_ic) else float("nan")
        coverage = float(matrix.where(universe).loc[select_dates].notna().to_numpy().sum()
                         / max(universe_cells, 1.0))
        ic_days = int(np.isfinite(select_ic.to_numpy()).sum())
        required = max(int(np.ceil(min_ic_fraction * len(select_dates))), 1)
        eligible = (np.isfinite(score) and coverage >= coverage_floor and ic_days >= required)
        reason = ""
        if not eligible:
            if not np.isfinite(score):
                reason = "no_score"
            elif coverage < coverage_floor:
                reason = "coverage"
            else:
                reason = "ic_days"
        records.append({
            "factor_id": name, "family": row.family, "status": "ok" if eligible else "rejected",
            "reason": reason, "direction": direction,
            "direction_flag": int(not np.isfinite(mean_sign) or mean_sign == 0),
            "sign_ic": mean_sign, "score": score, "coverage": coverage,
            "ic_days": ic_days, "required_days": required,
        })
        if eligible:
            select_ranks[name] = _row_rank(matrix.where(universe).loc[select_dates])

    scored = pd.DataFrame(records)
    pool = scored.loc[scored.status.eq("ok")].sort_values(
        ["score", "family", "factor_id"], ascending=[False, True, True], kind="mergesort")
    if pool.empty:
        raise ValueError("no eligible candidate survived the mechanical screens")

    quota = allocate_quota(pool.family.value_counts().to_dict(), total)

    correlation = (_mean_pair_correlation(select_ranks, select_dates)
                   if select_ranks else pd.DataFrame())

    kept: list[str] = []
    kept_family: dict[str, int] = {family: 0 for family in quota}
    dropped: dict[str, str] = {}
    for row in pool.itertuples(index=False):
        name, family = row.factor_id, row.family
        if kept_family.get(family, 0) >= quota.get(family, 0):
            continue
        if correlation.empty:
            blocked = False
        else:
            peers = correlation.loc[name, kept] if kept else pd.Series(dtype="float64")
            blocked = bool(np.nanmax(np.abs(peers.to_numpy(dtype="float64"))) >= corr_cap) if len(peers) else False
        if blocked:
            dropped[name] = "corr_cap"
            continue
        kept.append(name)
        kept_family[family] = kept_family.get(family, 0) + 1
        if len(kept) >= total:
            break

    if len(kept) < total:
        for row in pool.itertuples(index=False):
            if len(kept) >= total:
                break
            name = row.factor_id
            if name in kept or name in dropped:
                continue
            if not correlation.empty:
                peers = correlation.loc[name, kept] if kept else pd.Series(dtype="float64")
                if len(peers) and np.nanmax(np.abs(peers.to_numpy(dtype="float64"))) >= corr_cap:
                    dropped[name] = "corr_cap"
                    continue
            kept.append(name)
            dropped.pop(name, None)

    order = {name: index for index, name in enumerate(kept)}
    selected = pool.loc[pool.factor_id.isin(kept)].copy()
    selected["rank"] = selected.factor_id.map(order)
    selected = selected.sort_values("rank").reset_index(drop=True)

    rejected = scored.loc[~scored.factor_id.isin(kept)].copy()
    reasons = []
    for row in rejected.itertuples(index=False):
        if row.status != "ok":
            reasons.append(row.reason)
        elif row.factor_id in dropped:
            reasons.append(dropped[row.factor_id])
        else:
            reasons.append("quota")
    rejected["reason"] = reasons
    return selected, rejected


__all__ = [
    "BASELINE", "CUTOFF", "HORIZON", "LAMBDA", "N_ADDITIONS", "SIGN_WINDOW",
    "SELECT_WINDOW", "allocate_quota", "candidates", "forward_returns",
    "rank_ic_series", "select_pool",
]
