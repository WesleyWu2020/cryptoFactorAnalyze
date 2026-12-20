"""Independent, simultaneous mean-return evidence for a frozen candidate bank.

Moving blocks resample *account returns*, never feature construction. The
centered bootstrap is approximate under weak temporal dependence, not an exact
randomization p-value or a guarantee for arbitrary nonstationary markets.
"""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


MEAN_GATE_METHOD = "block_max_t_with_group_t_bonferroni_guard_v2"


def _finite_block_guard(matrix, bounds, block_days):
    """Corroborate bootstrap evidence using few contiguous group estimates.

    Group sizes depend only on the frozen calendar/block length, not outcomes.
    Student t degrees of freedom count groups, never daily observations. This
    remains approximate: group means need approximate independence/normality.
    Bonferroni does not assume independence between candidate accounts.
    """
    groups = np.array_split(matrix, len(matrix) // block_days)
    estimates = np.stack([group.mean(axis=0) for group in groups])
    errors = estimates.std(axis=0, ddof=1) / np.sqrt(len(groups))
    degenerate = errors <= 1e-12
    statistics = np.divide(estimates.mean(axis=0) - bounds, errors,
                           out=np.zeros(len(bounds)), where=~degenerate)
    # Identical return/minimum hypotheses represent the same test. Keep all
    # records in the family; do not charge an exact copy twice in Bonferroni.
    unique = len({(matrix[:, j].tobytes(), float(bounds[j])) for j in range(len(bounds))})
    probabilities = np.minimum(1., unique * student_t.sf(statistics, len(groups) - 1))
    probabilities[degenerate] = 1.
    return probabilities, statistics, degenerate, {
        "enabled": True, "method": "contiguous_group_t_bonferroni",
        "group_count": len(groups), "group_sizes": [len(group) for group in groups],
        "degrees_of_freedom": len(groups) - 1, "unique_hypotheses": unique,
        "all_calendar_days_used": True, "only_tightens_bootstrap": True,
        "exact_p_value": False,
        "assumptions": "approximately independent Gaussian group means with a common target mean; no arbitrary-regime guarantee",
        "reference": "https://www.princeton.edu/~umueller/tstat.pdf",
    }


def _mean_se(matrix, lags):
    n = matrix.shape[-2]
    centered = matrix - matrix.mean(axis=-2, keepdims=True)
    variance = np.mean(centered ** 2, axis=-2)
    long_run = variance.copy()
    for lag in range(1, min(lags, n - 1) + 1):
        covariance = np.sum(centered[..., lag:, :] * centered[..., :-lag, :], axis=-2) / n
        long_run += 2 * (1 - lag / (lags + 1)) * covariance
    return np.sqrt(np.maximum(variance, long_run) / n)


def simultaneous_mean_gate(accounts, *, minimums=None, repeats=999, block_days=10,
                           lags=10, alpha=.05, seed=1049, min_days=45):
    """One-sided max-statistic across every precommitted net/delta hypothesis.

Every column uses identical dates and every replicate uses identical block
indices across columns, preserving their dependence. No selection by outcomes,
missing-date intersection, or silent dropping of failed accounts is allowed.
"""
    if (type(repeats) is not int or repeats < 19 or type(block_days) is not int or block_days < 1
            or type(lags) is not int or lags < 1 or type(seed) is not int or seed < 0
            or not np.isfinite(alpha) or not 0 < alpha < 1 or 1 / (repeats + 1) > alpha):
        raise ValueError("invalid independent evidence settings or bootstrap resolution")
    minimums = minimums or {}
    if set(minimums) - set(accounts):
        raise ValueError("unknown minimum-return hypothesis")
    if not accounts:
        return {"records": {}, "hypothesis_count": 0, "status": "no_candidates",
                "method": MEAN_GATE_METHOD, "exact_p_value": False}
    names = sorted(accounts)
    index = accounts[names[0]].index
    if (not isinstance(index, pd.DatetimeIndex) or len(index) < min_days or index.has_duplicates
            or not index.equals(pd.date_range(index[0], index[-1]))
            or block_days * 2 > len(index)):
        raise ValueError("independent evidence requires a complete daily calendar and sufficient blocks")
    for name in names:
        if not isinstance(accounts[name], pd.Series) or not accounts[name].index.equals(index):
            raise ValueError("all frozen hypotheses must use exactly matching account dates")
    matrix = np.column_stack([accounts[name].to_numpy(dtype=float) for name in names])
    bounds = np.asarray([minimums.get(name, 0.0) for name in names], dtype=float)
    if not np.isfinite(matrix).all() or not np.isfinite(bounds).all() or (bounds < 0).any():
        raise ValueError("nonfinite returns or invalid precommitted minimum")
    means = matrix.mean(axis=0)
    se = _mean_se(matrix, lags)
    degenerate = se <= 1e-12
    if np.any(degenerate & (np.abs(means) > 1e-12)):
        raise ValueError("nonzero deterministic account cannot supply statistical evidence")
    safe_se = np.where(degenerate, 1.0, se)
    observed = (means - bounds) / safe_se
    observed[degenerate] = 0.0
    centered = matrix - means
    rng = np.random.default_rng(seed)
    maximum = np.empty(repeats)
    blocks = int(np.ceil(len(index) / block_days))
    # Small batches bound memory for larger frozen banks.
    for begin in range(0, repeats, 64):
        count = min(64, repeats - begin)
        # Circular resampling applies only to evaluation account returns. It
        # gives every date equal sampling probability; no factor sees future rows.
        starts = rng.integers(0, len(index), size=(count, blocks))
        rows = (starts[:, :, None] + np.arange(block_days)).reshape(count, -1)[:, :len(index)] % len(index)
        samples = centered[rows]
        bootstrap_se = _mean_se(samples, lags)
        bootstrap_mean = samples.mean(axis=1)
        statistics = np.divide(bootstrap_mean, bootstrap_se,
                               out=np.zeros((count, len(names))), where=bootstrap_se > 1e-12)
        # Degenerate positive resamples must count against admission rather
        # than disappearing as zeros from the bootstrap upper tail.
        statistics[(bootstrap_se <= 1e-12) & (bootstrap_mean > 1e-12)] = np.inf
        statistics[(bootstrap_se <= 1e-12) & (bootstrap_mean < -1e-12)] = -np.inf
        statistics[:, degenerate] = 0.0
        maximum[begin:begin + count] = np.maximum(0.0, statistics.max(axis=1))
    group_probabilities, group_statistics, group_degenerate, group_guard = _finite_block_guard(
        matrix, bounds, block_days)
    records = {}
    for j, name in enumerate(names):
        exceedances = int(np.sum(maximum >= observed[j]))
        bootstrap_probability = (1 + exceedances) / (repeats + 1)
        probability = max(bootstrap_probability, float(group_probabilities[j]))
        records[name] = {"passed": bool(not degenerate[j] and means[j] > bounds[j]
                                       and probability <= alpha),
                         "daily_mean": float(means[j]), "minimum_daily_mean": float(bounds[j]),
                         "standard_error": float(se[j]), "statistic": float(observed[j]),
                         "adjusted_tail_probability": probability, "exceedances": exceedances,
                         "bootstrap_tail_probability": bootstrap_probability,
                         "group_t_adjusted_probability": float(group_probabilities[j]),
                         "group_t_statistic": float(group_statistics[j]),
                         "group_t_degenerate": bool(group_degenerate[j]),
                         "degenerate_account": bool(degenerate[j])}
    return {"records": records, "status": "complete", "method": MEAN_GATE_METHOD,
            "finite_block_guard": group_guard,
            "hypothesis_count": len(names), "days": len(index), "start": str(index[0].date()),
            "end": str(index[-1].date()), "repeats": repeats, "block_days": block_days,
            "hac_lags": lags, "alpha": alpha, "seed": seed, "exact_p_value": False,
            "multiple_comparisons_scope": "all frozen hypotheses across all three arms in this promotion fold",
            "assumptions": "approximate block bootstrap under weak dependence; no arbitrary-regime guarantee"}


def simultaneous_conditional_loss_gate(cells, *, repeats=999, block_days=10, lags=10,
                                      alpha=.05, seed=1049, min_days=30):
    """Training-only max-t loss test, resampling returns AND conditional masks.

    Cells are stratified by their original calendar quarter. Each replicate
    shares block rows across both ledgers and overlapping masks, and recomputes
    conditional means and HAC errors. Sparse-cell influence functions alone
    cannot substitute for this ratio resampling.
    """
    if (type(repeats) is not int or repeats < 19 or type(block_days) is not int or block_days < 1
            or type(lags) is not int or lags < 1 or type(seed) is not int or seed < 0
            or type(min_days) is not int or min_days < 1
            or not 0 < alpha < 1 or 1 / (repeats + 1) > alpha):
        raise ValueError("invalid conditional evidence settings")
    groups = {}
    for name, cell in sorted(cells.items()):
        r, w = cell['returns'], cell['weights']
        if (not isinstance(r, pd.Series) or not isinstance(w, pd.Series) or r.empty
                or not isinstance(r.index, pd.DatetimeIndex) or not r.index.equals(w.index)
                or not r.index.equals(pd.date_range(r.index[0], r.index[-1]))
                or len(r.index.to_period('Q').unique()) != 1
                or len(r) < 2 * block_days or w.isna().any() or int(w.sum()) < min_days
                or not np.isfinite(r.to_numpy(dtype=float)).all()
                or not w.isin([0, 1]).all()):
            raise ValueError("conditional cells require supported complete matching calendars")
        groups.setdefault((r.index[0], r.index[-1]), []).append((name, r, w))
    if not groups:
        return {'status': 'unverified', 'records': {}, 'hypothesis_count': 0, 'unverified_cells': []}
    rng = np.random.default_rng(seed)
    maximum = np.zeros(repeats)
    observed, records, unknown = {}, {}, []
    for group in groups.values():
        names = [v[0] for v in group]
        returns = np.column_stack([v[1] for v in group]).astype(float)
        weights = np.column_stack([v[2] for v in group]).astype(float)
        n = len(returns)
        counts = weights.sum(axis=0)
        means = (weights * returns).sum(axis=0) / counts
        centered = returns - means
        influence = weights * centered / (counts / n)
        errors = _mean_se(influence, lags)
        degenerate = errors <= 1e-12
        for j, name in enumerate(names):
            observed[name] = -means[j] / errors[j] if not degenerate[j] else 0.
            records[name] = {'daily_mean': float(means[j]), 'standard_error': float(errors[j]),
                             'days': int(counts[j]), 'degenerate_account': bool(degenerate[j])}
            if degenerate[j]:
                unknown.append(name)
        blocks = int(np.ceil(n / block_days))
        for begin in range(0, repeats, 64):
            count = min(64, repeats - begin)
            starts = rng.integers(0, n, size=(count, blocks))
            rows = (starts[:, :, None] + np.arange(block_days)).reshape(count, -1)[:, :n] % n
            w = weights[rows]
            x = centered[rows]
            support = w.sum(axis=1)
            means_b = np.divide((w * x).sum(axis=1), support,
                                out=np.zeros_like(support), where=support > 0)
            influence_b = np.divide(w * (x - means_b[:, None, :]), support[:, None, :] / n,
                                    out=np.zeros_like(x), where=support[:, None, :] > 0)
            se_b = _mean_se(influence_b, lags)
            t = np.divide(-means_b, se_b, out=np.zeros_like(means_b), where=se_b > 1e-12)
            t[(se_b <= 1e-12) & (means_b < -1e-12)] = np.inf
            t[:, degenerate] = 0.
            t[support == 0] = np.inf
            maximum[begin:begin + count] = np.maximum(maximum[begin:begin + count], t.max(axis=1))
    for name, record in records.items():
        probability = (1 + int(np.sum(maximum >= observed[name]))) / (repeats + 1)
        record.update(passed=bool(not record['degenerate_account'] and record['daily_mean'] < 0
                                  and probability <= alpha),
                      statistic=float(observed[name]), adjusted_tail_probability=probability)
    return {'status': 'complete', 'records': records, 'hypothesis_count': len(records),
            'unverified_cells': unknown, 'method': 'quarter_stratified_conditional_ratio_block_max_t',
            'repeats': repeats, 'block_days': block_days, 'hac_lags': lags, 'alpha': alpha, 'seed': seed,
            'training_only': True, 'independent_test': False, 'exact_p_value': False,
            'assumptions': 'approximate block bootstrap under weak within-quarter dependence'}


def calibrate_evidence_gate(*, repeats=999, block_days=10, lags=10, alpha=.05,
                            seed=1049, trials=100, accounts_count=6, require_strong_control=True):
    """Predeclared synthetic account bank: report null errors and a power curve.

These test the statistical checker, not the existence of real alpha. Signal
levels/noise/dependence are fixed here and never tuned to observed GA results.
"""
    if type(trials) is not int or trials < 20:
        raise ValueError("calibration needs at least 20 independent synthetic trials")
    if type(accounts_count) is not int or accounts_count < 1:
        raise ValueError("calibration needs a positive frozen account-bank size")
    levels = (0.0, .0002, .0005, .001, .003)
    detected = {level: 0 for level in levels}
    guard_records = []
    dates = pd.date_range("2025-01-01", periods=90)
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        # Correlated accounts, including serially correlated market noise.
        innovations = rng.normal(size=(120, accounts_count)) * .004
        innovations += rng.normal(size=(120, 1)) * .002
        noise = np.zeros_like(innovations)
        for t in range(1, len(noise)):
            noise[t] = .35 * noise[t - 1] + innovations[t]
        noise = noise[-90:]
        for level in levels:
            matrix = noise.copy()
            matrix[:, 0] += level
            result = simultaneous_mean_gate(
                {str(j): pd.Series(matrix[:, j], index=dates) for j in range(accounts_count)},
                repeats=repeats, block_days=block_days, lags=lags, alpha=alpha,
                seed=seed + 10000 + trial, min_days=45)
            guard_records.append({'trial': trial, 'injected_daily_mean': level,
                                  'seed': seed + 10000 + trial,
                                  'guard': result['finite_block_guard']})
            detected[level] += (any(r["passed"] for r in result["records"].values())
                                if level == 0 else result["records"]["0"]["passed"])
    rates = {level: count / trials for level, count in detected.items()}
    null_tolerance = alpha + 3 * np.sqrt(alpha * (1 - alpha) / trials)
    # Keep shared metadata for compatibility; varying fields belong to their
    # own trial/level record rather than being taken from the final trial.
    common_guard = {key: value for key, value in guard_records[0]['guard'].items()
                    if all(row['guard'].get(key) == value for row in guard_records)}
    guard_summary = {**common_guard,
                     'enabled': all(row['guard']['enabled'] for row in guard_records),
                     'evaluation_count': len(guard_records), 'trial_count': trials,
                     'records': guard_records}
    return {"status": "passed" if rates[0.0] <= null_tolerance and (
                not require_strong_control or rates[.003] >= .8) else "failed",
            "synthetic_only": True, "scope": "statistical checker; not a real factor performance test",
            "trials": trials, "seed": seed, "familywise_null_detection_rate": rates[0.0],
            "null_tolerance": float(null_tolerance), "strong_control_required_power": .8,
            "strong_control_required": require_strong_control,
            "strong_control_detection_passed": rates[.003] >= .8,
            "power_curve": [{"injected_daily_mean": level, "detection_rate": rates[level]} for level in levels],
            "design": {"days": 90, "accounts": accounts_count, "ar_coefficient": .35,
                       "idiosyncratic_noise_std": .004, "common_noise_std": .002},
            "settings": {"repeats": repeats, "block_days": block_days, "hac_lags": lags, "alpha": alpha},
            "finite_block_guard": guard_summary,
            "threshold_tuning_from_market_results": False}
