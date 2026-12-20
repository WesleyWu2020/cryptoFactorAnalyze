"""Estimator for the frozen signed-pressure diagnostic, never a trading signal.

Targets are supplied evaluation-only labels. This module does not read prices,
construct features, query labels, run accounts, select formulas or tune settings.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from factor_common.labels import label_dates
from factor_common.research.evidence import block_interval, _ridge_predictions
from .pressure_support import signed_states


PANEL_NAMES = ('pressure', 'response', 'response20', 'momentum20', 'pit', 'quality')
STATISTICS = ('response_state_contrast', 'aligned_response', 'incremental_delta_loss')
CONTRACT_KEYS = ('availability', 'budgets', 'calendar', 'co_required_statistics', 'common_sample',
                 'competing_explanation', 'daily_model', 'decision', 'direction', 'execution_status',
                 'features', 'groups', 'hold_days', 'hypothesis', 'incremental', 'inference', 'kind',
                 'label', 'label_support', 'primary_contrast', 'prohibitions', 'rank_transform',
                 'registration', 'states', 'window')
CONTRACT_SHA256 = '08645b199a83f30ae489999cd370c1d3d49733fc4bee43e11d7e6d8946baf6b4'


def validate_design(design):
    """This estimator implements exactly the saved v1 recipe, no tuning API."""
    try:
        encoded = json.dumps({k: design[k] for k in CONTRACT_KEYS}, sort_keys=True,
                             separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('incomplete frozen diagnostic contract') from exc
    if hashlib.sha256(encoded).hexdigest() != CONTRACT_SHA256:
        raise ValueError('frozen v1 diagnostic contract changed')


def _validate(panels, target, design):
    validate_design(design)
    if (design['kind'] != 'signed_pressure_response_diagnostic_v1' or
            design['hold_days'] != 3 or design['direction'] != 1 or design['window'] != 20 or
            set(panels) != set(PANEL_NAMES)):
        raise ValueError('estimator requires the frozen v1 diagnostic contract')
    dates = pd.date_range(*design['calendar']['scoring'], freq='D')
    if not isinstance(target, pd.DataFrame) or not target.index.equals(dates):
        raise ValueError('target must retain the complete frozen signal calendar')
    if target.index.tz is not None or target.index.has_duplicates or target.columns.has_duplicates:
        raise ValueError('invalid target axes')
    for name, frame in panels.items():
        if not frame.index.equals(target.index) or not frame.columns.equals(target.columns):
            raise ValueError('diagnostic axes differ: ' + name)
    for name in ('pit', 'quality'):
        if panels[name].isna().any().any() or not all(dtype == bool for dtype in panels[name].dtypes):
            raise ValueError('membership and quality must be known boolean matrices')
    if ((panels['pressure'].abs() > 1 + 1e-12) & np.isfinite(panels['pressure'])).any().any():
        raise ValueError('pressure outside versioned range')
    _, exits = label_dates(dates, design['hold_days'])
    if exits.max() > pd.Timestamp(design['label']['maturity_end']):
        raise ValueError('label maturity exceeds frozen boundary')


def _rank(frame, mask):
    counts = mask.sum(axis=1).replace(0, np.nan)
    return (frame.where(mask).rank(axis=1, method='average') - .5).div(counts, axis=0) - .5


def _paired_sample(panels, target, rule):
    states = signed_states(panels['pressure'], panels['response'])
    x, m = panels['response20'], panels['momentum20']
    no_label = (panels['pit'] & panels['quality'] & np.isfinite(x) & np.isfinite(m) &
                (states['aligned'] | states['opposed']))
    common = no_label & np.isfinite(target)
    daily = pd.DataFrame({'no_label_assets': no_label.sum(axis=1), 'with_label_assets': common.sum(axis=1)})
    supported = pd.Series(True, index=target.index)
    for state in ('aligned', 'opposed'):
        mask = common & states[state]
        daily[state + '_no_label'] = (no_label & states[state]).sum(axis=1)
        daily[state + '_with_label'] = mask.sum(axis=1)
        valid = mask.sum(axis=1) >= rule['min_assets_per_state']
        for frame, minimum in ((x, rule['min_distinct_X_values']), (m, rule['min_distinct_X_values']),
                               (target, rule['min_distinct_Y_values_per_state'])):
            valid &= frame.where(mask).nunique(axis=1) >= minimum
        supported &= valid
    daily['paired_supported'] = supported
    common = common & supported.to_numpy()[:, None]
    daily['paired_assets'] = common.sum(axis=1)
    daily['excluded_nonfinite_labels'] = daily.no_label_assets - daily.with_label_assets
    return states, common, daily


def _daily_slopes(rx, rm, ry, states, common):
    output = pd.DataFrame(index=rx.index, columns=['beta_response_aligned', 'beta_response_opposed',
                                                  'response_state_contrast'], dtype=float)
    masks = {name: common & states[name] for name in ('aligned', 'opposed')}
    for date in rx.index[common.any(axis=1)]:
        for state in ('aligned', 'opposed'):
            mask = masks[state].loc[date]
            xx = np.column_stack([rx.loc[date, mask], rm.loc[date, mask]])
            yy = ry.loc[date, mask].to_numpy()
            xx, yy = xx - xx.mean(axis=0), yy - yy.mean()
            beta = np.linalg.solve(xx.T @ xx + 1e-6 * np.eye(2), xx.T @ yy)
            output.loc[date, 'beta_response_' + state] = beta[0]
    output['response_state_contrast'] = output.beta_response_aligned - output.beta_response_opposed
    return output


def _time_predictions(rx, rm, ry, aligned, common, design):
    dates = rx.index
    indicator = aligned.to_numpy(dtype=float)
    x = np.stack([rx.to_numpy(), rm.to_numpy(), indicator, indicator * rx.to_numpy()], axis=2)
    y, mask = ry.to_numpy(), common.to_numpy()
    counts = mask.sum(axis=1)
    _, exits = label_dates(dates, design['hold_days'])
    # Frozen v1 starts monthly validation in October, with July onward training.
    calendar = dates[dates >= pd.Timestamp('2024-10-01')]
    output = pd.DataFrame(index=calendar, columns=['baseline_loss', 'augmented_loss', 'delta_loss', 'n_assets'], dtype=float)
    predictions, folds = [], []
    support = design['incremental']['support']
    for month in calendar.to_period('M').unique():
        start = month.start_time
        train = mask & (exits < start)[:, None]
        test = mask & ((dates >= start) & (dates <= month.end_time))[:, None]
        used = train.any(axis=1)
        audit = {'prediction_start': str(start.date()), 'n_train_dates': int(used.sum()),
                 'n_train_cells': int(train.sum()), 'n_test_cells': int(test.sum()),
                 'max_train_signal': str(dates[used].max().date()) if used.any() else None,
                 'max_train_exit': str(exits[used].max().date()) if used.any() else None}
        if (used.sum() < support['min_training_dates'] or train.sum() < support['min_training_asset_days'] or not test.any()):
            folds.append({**audit, 'status': 'INSUFFICIENT_SUPPORT'})
            continue
        weight = 1. / counts[np.nonzero(train)[0]]
        weight /= weight.sum()
        pred, fit = _ridge_predictions(x[train], y[train], x[test], weight, 1., scale_floor=0.)
        d, c = np.nonzero(test)
        scored = pd.DataFrame({'date': dates[d], 'instrument': rx.columns[c], 'target_rank': y[test],
                               'baseline_prediction': pred[0], 'augmented_prediction': pred[1],
                               'aligned': indicator[test]})
        scored['baseline_loss'] = (scored.target_rank - scored.baseline_prediction) ** 2
        scored['augmented_loss'] = (scored.target_rank - scored.augmented_prediction) ** 2
        daily = scored.groupby('date')[['baseline_loss', 'augmented_loss']].mean()
        daily['delta_loss'] = daily.baseline_loss - daily.augmented_loss
        daily['n_assets'] = scored.groupby('date').size()
        output.loc[daily.index] = daily
        predictions.append(scored)
        folds.append({**audit, 'status': 'SCORED', 'fit': fit, 'weight_sum': float(weight.sum()),
                      'training_date_weight': 1. / int(used.sum())})
    columns = ['date', 'instrument', 'target_rank', 'baseline_prediction', 'augmented_prediction',
               'aligned', 'baseline_loss', 'augmented_loss']
    records = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(columns=columns)
    return output, records, folds


def _statistic(sequence, design, *, min_dates, min_quarter_dates):
    inference = design['inference']
    finite = np.isfinite(sequence)
    quarters = {str(q): int(np.isfinite(v).sum()) for q, v in sequence.groupby(sequence.index.to_period('Q'))}
    enough = int(finite.sum()) >= min_dates and all(n >= min_quarter_dates for n in quarters.values())
    interval = block_interval(sequence, repeats=inference['replicates'], block_days=inference['block_days'],
                              alpha=inference['family_alpha'] / inference['family_size'], seed=inference['seed'])
    estimate = float(sequence.loc[finite].mean()) if finite.any() else None
    status = 'INCONCLUSIVE'
    if enough:
        if interval is None:
            status = 'UNAVAILABLE'
        elif interval[0] > 0:
            status = 'SUPPORTED'
        elif interval[1] < 0:
            status = 'CONTRADICTED'
    return {'status': status, 'estimate': estimate, 'interval': interval, 'n_dates': int(finite.sum()),
            'quarter_dates': quarters, 'support_passed': bool(enough), 'minimum': 0.,
            'min_dates': min_dates, 'min_quarter_dates': min_quarter_dates,
            'inference': inference, 'interval_method': 'circular_date_block_percentile',
            'bootstrap_failure': interval is None}


def diagnose(panels, target, design):
    """Return JSON summary plus exact series, support, predictions and fit audits."""
    _validate(panels, target, design)
    rule = design['label_support']
    states, common, support = _paired_sample(panels, target, rule)
    rx, rm, ry = [_rank(f, common) for f in (panels['response20'], panels['momentum20'], target)]
    slopes = _daily_slopes(rx, rm, ry, states, common)
    losses, predictions, folds = _time_predictions(rx, rm, ry, states['aligned'], common, design)
    incremental = design['incremental']['support']
    statistics = {
        'response_state_contrast': _statistic(slopes.response_state_contrast, design,
            min_dates=rule['min_primary_dates'], min_quarter_dates=rule['min_primary_dates_per_quarter']),
        'aligned_response': _statistic(slopes.beta_response_aligned, design,
            min_dates=rule['min_primary_dates'], min_quarter_dates=rule['min_primary_dates_per_quarter']),
        'incremental_delta_loss': _statistic(losses.delta_loss, design,
            min_dates=incremental['min_scored_dates'], min_quarter_dates=incremental['min_scored_dates_per_quarter'])}
    if not all(s['support_passed'] for s in statistics.values()):
        status = 'INCONCLUSIVE'
    elif any(s['status'] == 'UNAVAILABLE' for s in statistics.values()):
        status = 'UNAVAILABLE'
    elif any(s['status'] == 'CONTRADICTED' for s in statistics.values()):
        status = 'CONTRADICTED'
    elif all(s['status'] == 'SUPPORTED' for s in statistics.values()):
        status = 'SUPPORTED'
    else:
        status = 'INCONCLUSIVE'
    summary = {'kind': design['kind'], 'status': status, 'decision_class': 'DIAGNOSTIC_ONLY',
        'statistics': statistics, 'next_action': design['decision'][status],
        'sample': {'no_label_asset_days': int(support.no_label_assets.sum()),
                   'finite_label_asset_days': int(support.with_label_assets.sum()),
                   'excluded_nonfinite_label_asset_days': int(support.excluded_nonfinite_labels.sum()),
                   'paired_asset_days': int(support.paired_assets.sum()),
                   'paired_dates': int(support.paired_supported.sum())},
        'search_correction': {'status': 'UNAVAILABLE', 'reason': 'adaptive historical research not fully reconstructed'},
        'new_factor_certified': False, 'oos_outcomes_loaded': False,
        'limitations': ['historically exposed training data; exploratory question',
                       'regularized observational association, not causal identification',
                       'prediction loss improvement is not net trading profit',
                       'approximate block intervals assume weak temporal dependence; no finite-sample guarantee']}
    return {'summary': summary, 'daily_slopes': slopes, 'daily_losses': losses,
            'support': support, 'predictions': predictions, 'folds': folds}
