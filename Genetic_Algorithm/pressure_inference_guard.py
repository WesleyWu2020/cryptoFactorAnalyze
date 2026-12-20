"""Synthetic-only candidate interval guard. Not wired into the frozen diagnostic.

Retains the date-mean point estimate and expands the original block interval by
an existing contiguous-group t guard. Six groups and family settings are fixed;
missing/degenerate data cannot yield evidence. Approximate, not distribution-free.
"""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .evidence import _finite_block_guard
from factor_common.research.evidence import block_interval


METHOD = 'pressure_block10_six_group_t_hull_candidate_v1'
GROUPS = 6


def guarded_interval(sequence, *, original_interval=None):
    series = pd.Series(sequence, dtype=float)
    dates = series.index
    unavailable = {'method': METHOD, 'status': 'UNAVAILABLE', 'interval': None,
                   'deployed': False, 'family_alpha': .05, 'family_size': 3}
    if (not isinstance(dates, pd.DatetimeIndex) or dates.has_duplicates or
            len(series) < 120 or dates.tz is not None or
            not dates.equals(pd.date_range(dates[0], dates[-1], freq='D')) or
            not np.isfinite(series.to_numpy()).all()):
        return {**unavailable, 'reason': 'requires at least120 complete finite consecutive dates; no gap compression/imputation'}
    values = series.to_numpy()
    indices = np.array_split(np.arange(len(values)), GROUPS)
    # The existing guard averages group estimates. Scale by calendar group size
    # so its center is exactly the original equally weighted daily mean even
    # when n is not divisible by six. These weights depend only on the calendar.
    center = float(values.mean())
    weighted = values.copy()
    for group in indices:
        weighted[group] = center + (values[group] - center) * len(group) * GROUPS / len(values)
    _, statistics, degenerate, metadata = _finite_block_guard(
        weighted[:, None], np.zeros(1), len(values) // GROUPS)
    if metadata['group_count'] != GROUPS or degenerate[0]:
        return {**unavailable, 'reason': 'degenerate group uncertainty', 'group_guard': metadata}
    estimates = np.asarray([weighted[group].mean() for group in indices])
    error = float(estimates.std(ddof=1) / np.sqrt(GROUPS))
    critical = float(student_t.ppf(1 - .05 / 6, GROUPS - 1))
    group_interval = [center - critical * error, center + critical * error]
    original = (block_interval(series, repeats=999, block_days=10, alpha=.05/3, seed=42001)
                if original_interval is None else original_interval)
    if original is None or len(original) != 2 or not np.isfinite(original).all() or original[0] > original[1]:
        return {**unavailable, 'reason': 'original interval unavailable; never bypass it'}
    return {'method': METHOD, 'status': 'CANDIDATE_ONLY', 'estimate': center,
            'interval': [min(original[0], group_interval[0]), max(original[1], group_interval[1])],
            'original_interval': list(original), 'group_interval': group_interval,
            'group_standard_error': error, 'group_estimates': estimates.tolist(),
            'group_guard': metadata, 'group_statistic': float(statistics[0]),
            'critical_t': critical, 'degrees_of_freedom': GROUPS - 1,
            'family_alpha': .05, 'family_size': 3, 'only_expands_interval': True,
            'assumptions': 'approximately independent Gaussian group estimates of common mean; shared fitted-model uncertainty is not automatically solved',
            'missing_data_policy': 'UNAVAILABLE; complete finite calendars required by this candidate version',
            'deployed': False}
