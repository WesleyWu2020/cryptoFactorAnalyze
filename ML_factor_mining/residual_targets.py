"""Within-baseline-group relative-return labels and pairwise ranking training.

Route A of ``reports/portfolio/ml_prediction_improvement_plan_20261124.md``.
The learning target is *not* the cross-sectional return ranking.  It is the
relative order of forward returns inside a baseline quintile group on the same
signal date, so the model only has to explain the increment the seven-factor
baseline leaves unexplained.

Label availability follows the production execution contract: a signal on day
``t`` executes at ``open[t+1]`` and settles at ``open[t+1+h]``.  Labels are
therefore mature only after ``t+1+h``; every partition boundary is enforced on
that exit date, never on the signal date.

Nothing here reads future data for features.  Forward prices enter labels and
evaluation only, exactly as the project's look-ahead rules require.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.grouping import assign_groups


@dataclass(frozen=True)
class GroupLabelSet:
    """Labels, baseline quintiles, and the trivially invalid dates."""

    labels: pd.DataFrame
    groups: pd.DataFrame
    entry_dates: pd.Series
    exit_dates: pd.Series
    diagnostics: dict


def forward_returns(opens: pd.DataFrame, holding_days: int):
    """Next-open entry to ``h`` days later, with explicit maturity dates.

    ``fwd.loc[t]`` is ``open[t+1+h] / open[t+1] - 1``.  A row whose entry or
    exit price is missing or non-positive is NaN rather than silently zero.
    """
    if holding_days < 1:
        raise ValueError("holding_days must be a positive integer")
    clean = opens.where(np.isfinite(opens) & (opens > 0))
    entry = clean.shift(-1)
    exit_ = clean.shift(-(holding_days + 1))
    fwd = (exit_ / entry - 1.0).where(np.isfinite(exit_ / entry - 1.0))
    index = pd.Series(opens.index, index=opens.index)
    return fwd, index.shift(-1), index.shift(-(holding_days + 1))


def group_labels(base_score, fwd, entry_dates, exit_dates,
                 n_groups: int = 5) -> GroupLabelSet:
    """Label each coin by its forward return rank *inside its baseline group*.

    ``y = 2 * ((rank - 0.5) / n) - 1`` on ``(-1, 1)``, where ``rank`` is the
    average rank of the forward return among group members with a usable
    label.  Average ranking makes ties share the middle of their range instead
    of depending on column order, and groups with a single labelled member are
    dropped because they carry no ordering information.
    """
    if list(base_score.columns) != list(fwd.columns) or not base_score.index.equals(fwd.index):
        raise ValueError("baseline score and forward returns must share exact axes")
    groups, group_diag = assign_groups(base_score, n_groups)
    labels = pd.DataFrame(np.nan, index=fwd.index, columns=fwd.columns)
    pair_counts, name_counts = [], []
    for date in fwd.index:
        group_row = groups.loc[date]
        forward_row = fwd.loc[date]
        for group_id in range(1, n_groups + 1):
            members = (group_row == group_id) & forward_row.notna()
            count = int(members.sum())
            if count < 2:
                continue
            ranks = forward_row[members].rank(method="average")
            labels.loc[date, members] = 2.0 * ((ranks - 0.5) / count) - 1.0
            pair_counts.append(count * (count - 1) // 2)
            name_counts.append(count)
    diagnostics = {
        "insufficient_group_dates": len(group_diag["insufficient_dates"]),
        "labelled_cells": int(labels.notna().to_numpy().sum()),
        "mean_group_names": float(np.mean(name_counts)) if name_counts else 0.0,
        "mean_pairs_per_group": float(np.mean(pair_counts)) if pair_counts else 0.0,
        "group_pairs": int(sum(pair_counts)),
    }
    return GroupLabelSet(labels, groups, entry_dates, exit_dates, diagnostics)


def build_pairs(X: pd.DataFrame, labels: pd.DataFrame, groups: pd.DataFrame,
                *, min_group_names: int = 3) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Enumerate unordered within-(date, group) pairs and their feature deltas.

    Only one orientation of each pair is emitted, chosen by the realised label
    order, so swapping two coins' column order cannot flip a training label.
    Near-ties are dropped using that group-day's median absolute label gap.
    """
    feature_names = list(X.columns)
    feature_dates = set(X.index.get_level_values("date"))
    deltas, targets, rows = [], [], []
    for date in labels.index:
        if date not in feature_dates:
            continue
        features = X.loc[date]
        available = features.index
        label_row = labels.loc[date].reindex(available)
        group_row = groups.loc[date].reindex(available)
        present = features.notna().all(axis=1).to_numpy()
        if label_row.notna().sum() < min_group_names:
            continue
        for group_id in sorted(pd.unique(group_row.dropna())):
            mask = (group_row.eq(group_id).to_numpy() & label_row.notna().to_numpy() & present)
            members = available[mask]
            count = len(members)
            if count < min_group_names:
                continue
            values = label_row.loc[members].to_numpy(dtype="float64")
            matrix = features.loc[members].to_numpy(dtype="float64")
            upper = np.triu_indices(count, k=1)
            gaps = np.abs(values[upper[0]] - values[upper[1]])
            threshold = float(np.median(gaps)) if gaps.size else 0.0
            keep = gaps > threshold
            if not keep.any():
                continue
            left, right = upper[0][keep], upper[1][keep]
            sign = np.sign(values[left] - values[right])
            deltas.append(matrix[left] - matrix[right])
            targets.append((sign > 0).astype("int8"))
            rows.append({"date": date, "group": int(group_id), "names": count,
                         "pairs": int(len(left)), "gap_threshold": threshold})
    if not deltas:
        raise ValueError("no pairwise training pairs were produced")
    return (np.concatenate(deltas), np.concatenate(targets),
            pd.DataFrame(rows).assign(features=len(feature_names)))


def fit_pairwise(deltas: np.ndarray, targets: np.ndarray, *, C: float):
    """L2-regularised logistic loss on feature differences (RankNet form).

    The plan's loss is ``log(1 + exp(-(s_i - s_j) * sign))``; with
    ``s = w·x`` that is exactly logistic regression on ``x_i - x_j`` with an
    intercept fixed at zero and ``alpha = 1/C``.
    """
    if C <= 0 or not np.isfinite(C):
        raise ValueError("C must be positive and finite")
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=float(C), fit_intercept=False, solver="lbfgs",
                               max_iter=2000, tol=1e-10)
    model.fit(deltas, targets)
    return model


def score_pairwise(model, X: pd.DataFrame) -> pd.Series:
    """Linear score ``w·x`` per (date, instrument) row."""
    values = X.to_numpy(dtype="float64")
    intercept = float(np.asarray(getattr(model, "intercept_", 0.0)).reshape(-1)[0])
    predicted = values @ model.coef_.reshape(-1) + intercept
    return pd.Series(predicted, index=X.index, name="score")


class _LinearScore:
    """Minimal reloadable linear scorer; mirrors the sklearn attribute names."""

    def __init__(self, coef, intercept, columns):
        self.coef_ = np.asarray(coef, dtype="float64").reshape(1, -1)
        self.intercept_ = float(intercept)
        self.columns = tuple(columns)

    def predict(self, X: pd.DataFrame):
        if tuple(X.columns) != self.columns:
            raise ValueError("X columns must match the saved model columns")
        return X.to_numpy(dtype="float64") @ self.coef_.reshape(-1) + self.intercept_


def save_pairwise_model(model, columns, directory) -> Path:
    """Persist the pairwise linear scorer as JSON (no pickle)."""
    from .artifacts import write_json
    directory = Path(directory)
    write_json(directory / "model.json", {
        "name": "pairwise",
        "columns": [str(name) for name in columns],
        "coef": np.asarray(model.coef_, dtype="float64").reshape(-1).tolist(),
        "intercept": float(np.asarray(getattr(model, "intercept_", 0.0)).reshape(-1)[0]),
    })
    return directory


def load_pairwise_model(directory):
    """Reload a model written by :func:`save_pairwise_model`."""
    import json
    payload = json.loads((Path(directory) / "model.json").read_text(encoding="utf-8"))
    if payload.get("name") != "pairwise":
        raise ValueError("not a saved pairwise model")
    return _LinearScore(payload["coef"], payload["intercept"], payload["columns"])


def within_group_ic(scores: pd.DataFrame, labels: pd.DataFrame,
                    groups: pd.DataFrame, *, min_names: int = 5) -> tuple[float, int]:
    """Mean within-(date, group) Spearman correlation and its group count.

    This is the pre-registered primary selection metric: it measures exactly
    what the model is trained and deployed on, instead of a full-cross-section
    RankIC that also rewards ordering coins the strategy never trades.
    """
    values, counts = [], 0
    for date in scores.index:
        group_row = groups.loc[date]
        score_row = scores.loc[date].reindex(group_row.index)
        label_row = labels.loc[date].reindex(group_row.index)
        for group_id in sorted(pd.unique(group_row.dropna())):
            members = (group_row == group_id) & score_row.notna() & label_row.notna()
            if int(members.sum()) < min_names:
                continue
            ic = score_row[members].corr(label_row[members], method="spearman")
            if np.isfinite(ic):
                values.append(float(ic))
                counts += 1
    return (float(np.mean(values)) if values else np.nan), counts


def _percentile(values: pd.Series) -> pd.Series:
    """Uniform 0-1 percentile that keeps ties identical and is order-free."""
    count = len(values)
    if count == 0:
        return values
    ranks = values.rank(method="average")
    return (ranks - 0.5) / count


def pool_order(base_score: pd.Series, increment: pd.Series, groups: pd.Series,
               pool: list, direction: int) -> list:
    """Order one 40% baseline pool so the model can promote across quintiles.

    A 40% pool spans two baseline quintiles while training only constrains the
    order *inside* one.  Training therefore makes ``s_inc`` comparable within a
    group but not across groups, so the frozen rule maps both terms onto a
    common percentile scale:

    ``key = 0.5 * percentile(base within the pool) + 0.5 * percentile(s_inc within its group)``

    **Assumption**: being the best of one quintile is as informative as being
    the best of the adjacent one.  The baseline keeps half the weight across
    groups, the model decides the other half.  Passing a zero increment makes
    every ``s_inc`` percentile identical, so the order collapses to the
    baseline score and the mapping reproduces the baseline legs exactly.

    Missing ``s_inc`` is treated as a neutral 0.5 percentile, i.e. a fallback to
    the baseline ranking rather than an exclusion from the pool.
    """
    names = [name for name in pool
             if np.isfinite(base_score.get(name, np.nan))
             and np.isfinite(groups.get(name, np.nan))]
    if not names:
        return []
    base = pd.Series({name: float(base_score[name]) for name in names})
    if direction < 0:
        base = -base
    base_percentile = _percentile(base)

    group_values = pd.Series({name: float(groups[name]) for name in names})
    increments = pd.Series({name: float(increment.get(name, np.nan)) for name in names})
    increment_percentile = pd.Series(0.5, index=names)
    for group_id in sorted(group_values.unique()):
        members = group_values.index[group_values.eq(group_id)]
        present = increments.loc[members].dropna()
        if present.empty:
            continue
        values = present if direction > 0 else -present
        increment_percentile.loc[present.index] = _percentile(values)
    key = 0.5 * base_percentile + 0.5 * increment_percentile.reindex(names)
    ordered = key.sort_values(ascending=False, kind="mergesort")
    return list(ordered.index)


def map_pool_targets(base_targets: pd.DataFrame, base_score: pd.DataFrame,
                     increment: pd.DataFrame | None, groups: pd.DataFrame) -> pd.DataFrame:
    """Re-pick each baseline leg inside its pooled candidates, keeping risk shape.

    Leg sizes come from the same-day baseline targets, every name keeps the
    baseline's per-name weight magnitude, and names are chosen only from the
    baseline's 40% pools.  Gross, net, single-name and leg exposure therefore
    stay identical to the baseline by construction; only *which* coins fill
    the slots changes.  ``increment=None`` is the control that must reproduce
    the baseline exactly.
    """
    if not base_targets.index.equals(base_score.index):
        raise ValueError("baseline targets and scores must share dates")
    out = pd.DataFrame(0.0, index=base_targets.index, columns=base_targets.columns)
    for date in base_targets.index:
        weights = base_targets.loc[date]
        long_slots = weights[weights > 0]
        short_slots = weights[weights < 0]
        if long_slots.empty and short_slots.empty:
            continue
        base = base_score.loc[date]
        group_row = groups.loc[date]
        if not np.isfinite(base.to_numpy(dtype="float64")).any():
            out.loc[date] = weights.fillna(0.0)
            continue
        if increment is None or date not in increment.index:
            # No model output for this date: fall back to the baseline order.
            inc = pd.Series(np.nan, index=base.index)
        else:
            inc = increment.loc[date].reindex(base.index)
        valid = base.notna() & group_row.notna()
        ranked = base[valid].sort_values(kind="mergesort")
        pool_size = max(1, int(np.ceil(0.4 * len(ranked))))
        long_pool = list(ranked.index[-pool_size:])
        short_pool = list(ranked.index[:pool_size])
        if not long_slots.empty:
            magnitude = float(long_slots.abs().iloc[0])
            chosen = pool_order(base, inc, group_row, long_pool, +1)[:len(long_slots)]
            out.loc[date, chosen] = magnitude
        if not short_slots.empty:
            magnitude = float(short_slots.abs().iloc[0])
            chosen = pool_order(base, inc, group_row, short_pool, -1)[:len(short_slots)]
            out.loc[date, chosen] = -magnitude
    return out


def pool_members(base_score: pd.Series, groups: pd.Series, *,
                 share: float = 0.4) -> tuple[list, list]:
    """Names in the top and bottom ``share`` of the baseline score."""
    valid = base_score.notna() & groups.notna()
    count = int(valid.sum())
    if count == 0:
        return [], []
    size = max(1, int(np.ceil(share * count)))
    ranked = base_score[valid].sort_values(kind="mergesort")
    return list(ranked.index[-size:]), list(ranked.index[:size])
