"""Predeclared IS time validation and date-dependent supplementary evidence."""
import numpy as np
import pandas as pd


def block_interval(sequence, *, repeats=999, block_days=14, alpha=.05, seed=1049):
    if type(repeats) is not int or repeats < 99 or block_days < 1 or not 0 < alpha < 1:
        raise ValueError("invalid block inference settings")
    series = pd.Series(sequence, dtype=float).replace([np.inf, -np.inf], np.nan)
    if not isinstance(series.index, pd.DatetimeIndex) or series.index.has_duplicates:
        raise ValueError("date inference requires unique calendar dates")
    if series.empty or not series.notna().any():
        return None
    series = series.sort_index().reindex(pd.date_range(series.index.min(), series.index.max()))
    values = series.to_numpy()
    n = len(values)
    if n < block_days * 2:
        return None
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (repeats, int(np.ceil(n / block_days))))
    rows = ((starts[:, :, None] + np.arange(block_days)) % n).reshape(repeats, -1)[:, :n]
    sampled = values[rows]
    counts = np.isfinite(sampled).sum(axis=1)
    means = np.divide(np.nansum(sampled, axis=1), counts,
                      out=np.full(repeats, np.nan), where=counts > 0)
    if np.isfinite(means).sum() != repeats:
        return None
    return np.quantile(means, [alpha / 2, 1 - alpha / 2]).tolist()


def unavailable(reason):
    return {"status": "UNAVAILABLE", "estimate": None, "interval": None,
            "limitations": reason, "evidence_refs": []}


def paired_evidence(sequence, *, minimum=0., min_dates=60, **inference):
    series = pd.Series(sequence, dtype=float).replace([np.inf, -np.inf], np.nan)
    n = int(series.notna().sum())
    if n == 0:
        return unavailable("no finite paired dates")
    interval = block_interval(series, **inference)
    status = "INCONCLUSIVE"
    if interval is not None and n >= min_dates:
        if interval[0] > minimum:
            status = "SUPPORTED"
        elif interval[1] < minimum:
            status = "CONTRADICTED"
    return {"status": status, "estimate": float(series.mean()), "interval": interval,
            "n_dates": n, "minimum": minimum, "method": "circular_date_block_percentile",
            "settings": inference, "min_dates": min_dates,
            "assumptions": "weak date dependence; approximate, not adaptive-search corrected",
            "evidence_refs": []}


def _ridge_predictions(xx, yy, xt, weight, ridge, *, scale_floor=1e-12):
    """Fit the existing nested ridge pair using training-only transformations.

    The last feature is the sole augmentation. Return fit metadata as well as
    predictions so diagnostics can audit purged temporal fits without refitting.
    """
    means = np.average(xx, axis=0, weights=weight)
    scale = np.sqrt(np.average((xx - means) ** 2, axis=0, weights=weight))
    scale = np.where(scale > scale_floor, scale, 1)
    if scale_floor == 0:
        # Weighted summation can leave a tiny residual for an exactly constant
        # column. The frozen zero-variance rule refers to the data, not that
        # floating residual. Preserve the older default floor unchanged.
        scale = np.where(np.ptp(xx, axis=0) == 0, 1., scale)
    xx = (xx - means) / scale
    xt = (xt - means) / scale
    predictions, coefficients = [], []
    for width in (xx.shape[1] - 1, xx.shape[1]):
        z = np.column_stack([np.ones(len(xx)), xx[:, :width]])
        zt = np.column_stack([np.ones(len(xt)), xt[:, :width]])
        penalty = np.eye(z.shape[1]) * ridge
        penalty[0, 0] = 0
        coef = np.linalg.solve(z.T @ (weight[:, None] * z) + penalty, z.T @ (weight * yy))
        predictions.append(zt @ coef)
        coefficients.append(coef.tolist())
    return predictions, {'means': means.tolist(), 'scales': scale.tolist(),
                          'coefficients': coefficients, 'scale_floor': scale_floor}


def incremental_sequence(baselines, candidate, target, *, horizon=1,
                         validation_start="2025-01-01", ridge=.01, min_train_cells=100,
                         min_assets=5):
    if not baselines or horizon not in (1, 3, 5) or ridge <= 0:
        raise ValueError("nonempty frozen baseline, registered horizon and positive ridge required")
    dates, columns = target.index, target.columns
    if not isinstance(dates, pd.DatetimeIndex) or not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("target must preserve the full daily calendar")
    frames = [v.reindex(index=dates, columns=columns).rank(axis=1, pct=True) - .5
              for v in [*baselines, candidate]]
    x = np.stack([v.to_numpy(dtype=float) for v in frames], axis=2)
    y = target.to_numpy(dtype=float).copy()
    common = np.isfinite(x).all(axis=2) & np.isfinite(y)
    common[common.sum(axis=1) < min_assets] = False
    counts = common.sum(axis=1)
    daily_means = np.divide(np.where(common, y, 0).sum(axis=1), counts,
                            out=np.zeros(len(dates)), where=counts > 0)
    y -= daily_means[:, None]
    calendar = dates[dates >= pd.Timestamp(validation_start)]
    output = pd.DataFrame(index=calendar, columns=["baseline_loss", "augmented_loss",
                                                  "delta_loss", "n_assets"], dtype=float)
    folds = []
    for month in calendar.to_period("M").unique():
        lo = max(month.start_time, pd.Timestamp(validation_start))
        hi = month.end_time
        exits = dates + pd.Timedelta(days=horizon + 1)
        train = common & (exits < lo)[:, None]
        test = common & ((dates >= lo) & (dates <= hi))[:, None]
        if train.sum() < min_train_cells or not test.any():
            continue
        xx, yy = x[train], y[train]
        weight = 1 / counts[np.nonzero(train)[0]]
        weight /= weight.sum()
        predictions, _ = _ridge_predictions(xx, yy, x[test], weight, ridge)
        scored = pd.DataFrame({
            "date": dates[np.nonzero(test)[0]],
            "baseline_loss": (y[test] - predictions[0]) ** 2,
            "augmented_loss": (y[test] - predictions[1]) ** 2,
        })
        daily = scored.groupby("date").mean()
        daily["delta_loss"] = daily.baseline_loss - daily.augmented_loss
        daily["n_assets"] = scored.groupby("date").size()
        output.loc[daily.index] = daily
        used = np.any(train, axis=1)
        folds.append({"prediction_start": str(lo.date()),
                      "max_train_signal": str(dates[used].max().date()),
                      "max_train_exit": str(exits[used].max().date()),
                      "n_train_cells": int(train.sum()), "n_test_cells": int(test.sum())})
    return output, folds


def mechanism_sequence(candidate, control, state, target, *, expected_sign=1,
                       min_assets=5):
    """Datewise paired rank-return slopes in a predeclared positive state."""
    if expected_sign not in (-1, 1):
        raise ValueError("mechanism direction must be predeclared")
    c, b, s = (v.reindex_like(target) for v in (candidate, control, state))
    common = np.isfinite(c) & np.isfinite(b) & np.isfinite(s) & np.isfinite(target) & (s > 0)
    ranks = [v.where(common).rank(axis=1, pct=True) for v in (c, b)]
    y = target.where(common)
    y = y.sub(y.mean(axis=1), axis=0)
    slopes = []
    for rank in ranks:
        rank = rank.sub(rank.mean(axis=1), axis=0)
        slopes.append((rank * y).sum(axis=1, min_count=min_assets)
                      / (rank * rank).sum(axis=1, min_count=min_assets).replace(0, np.nan))
    return (expected_sign * (slopes[0] - slopes[1])).where(common.sum(axis=1) >= min_assets)


def paired_account_evidence(baseline, combined, *, baseline_contract, combined_contract,
                            **inference):
    """Paired actual net accounts from a frozen portfolio comparison.

    Contract and series provenance must be supplied by the portfolio producer;
    this function performs inference, not portfolio construction or admission.
    """
    required = {"universe", "horizon", "data_snapshot", "costs", "combiner"}
    if (not required <= set(baseline_contract) or baseline_contract != combined_contract):
        raise ValueError("paired accounts require identical frozen contracts")
    if (not isinstance(baseline, pd.Series) or not isinstance(combined, pd.Series)
            or not isinstance(baseline.index, pd.DatetimeIndex)
            or baseline.empty or baseline.index.has_duplicates
            or not baseline.index.equals(combined.index)
            or not baseline.index.equals(pd.date_range(baseline.index[0], baseline.index[-1]))):
        raise ValueError("paired accounts require exactly matching complete daily calendars")
    if not np.isfinite(baseline).all() or not np.isfinite(combined).all():
        raise ValueError("actual cashflow accounts must be finite; missing dates cannot be dropped")
    sequence = (combined - baseline).rename("net_return_delta")
    result = paired_evidence(sequence, **inference)
    result.update(contract=baseline_contract, interpretation="combined-minus-baseline net account improvement",
                  limitations="depends on frozen portfolio producer; no single-factor admission implication")
    return sequence, result
