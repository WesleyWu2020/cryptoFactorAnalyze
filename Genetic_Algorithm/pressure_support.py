"""Label-free support for one frozen signed-pressure diagnostic.

No prices, labels, fitting or account calls enter this module. Inputs have
already passed the versioned closed-UTC measurement and PIT quality contract.
"""
import numpy as np
import pandas as pd


SUPPORT_RULE = {'min_assets_per_state': 5, 'min_distinct_values': 2,
                'min_paired_dates': 180, 'min_dates_per_quarter': 40}


def signed_states(pressure, response):
    if not pressure.index.equals(response.index) or not pressure.columns.equals(response.columns):
        raise ValueError('pressure/response axes differ')
    finite = np.isfinite(pressure) & np.isfinite(response)
    # Compare signs directly: product can underflow to zero or overflow.
    zero = finite & ((pressure == 0) | (response == 0))
    aligned = finite & ~zero & ((pressure > 0) == (response > 0))
    opposed = finite & ~zero & ~aligned
    return {'aligned': aligned, 'opposed': opposed, 'zero': zero, 'missing': ~finite}


def support_check(pressure, response, response20, momentum20, eligible, quality, *, start, end, rule=None):
    rule = SUPPORT_RULE if rule is None else rule
    frames = [pressure, response, response20, momentum20, eligible, quality]
    axis = pressure.loc[start:end]
    selected = [f.reindex(index=axis.index, columns=axis.columns) for f in frames]
    p, r, x, m, pit, q = selected
    if any(not f.index.equals(pressure.index) or not f.columns.equals(pressure.columns)
           for f in frames[:5]):
        raise ValueError('signal/PIT axes differ')
    if pit.isna().any().any() or q.isna().any().any():
        raise ValueError('unknown PIT/quality membership')
    if ((p.abs() > 1 + 1e-12) & np.isfinite(p)).any().any():
        raise ValueError('pressure outside versioned range')
    pit, q = pit.astype(bool), q.astype(bool)
    states = signed_states(p, r)
    common = pit & q & np.isfinite(x) & np.isfinite(m) & ~states['missing']
    counts = pd.DataFrame({'pit': pit.sum(axis=1), 'quality': (pit & q).sum(axis=1),
                           'common': common.sum(axis=1)}, index=axis.index)
    effective = {}
    masks = {}
    for name, mask in states.items():
        counts[name + '_pit'] = (pit & mask).sum(axis=1)
        masks[name] = common & mask
        counts[name + '_common'] = masks[name].sum(axis=1)
        if name in ('aligned', 'opposed'):
            varied = ((x.where(masks[name]).nunique(axis=1) >= rule['min_distinct_values']) &
                      (m.where(masks[name]).nunique(axis=1) >= rule['min_distinct_values']))
            effective[name] = (counts[name + '_common'] >= rule['min_assets_per_state']) & varied
    counts['paired_supported'] = effective['aligned'] & effective['opposed']
    quarters = {str(k): {'dates': len(v), 'paired_supported_dates': int(v.paired_supported.sum()),
                         'aligned_asset_days': int(v.aligned_common.sum()),
                         'opposed_asset_days': int(v.opposed_common.sum())}
                for k, v in counts.groupby(counts.index.to_period('Q'))}
    sufficient = (int(counts.paired_supported.sum()) >= rule['min_paired_dates'] and
                  all(v['paired_supported_dates'] >= rule['min_dates_per_quarter'] for v in quarters.values()))
    summary = {'support_status': 'SUFFICIENT_FOR_PLANNED_DIAGNOSIS' if sufficient else 'INCONCLUSIVE',
               'rule': rule, 'dates': len(counts), 'paired_supported_dates': int(counts.paired_supported.sum()),
               'asset_days': {k: int(counts[k].sum()) for k in counts if k != 'paired_supported'},
               'quarters': quarters, 'label_queries': 0, 'physical_backtest_calls': 0,
               'predictive_evidence': 'UNAVAILABLE', 'missing_imputed': False}
    return summary, counts, masks
