"""Offline checks for Claude P2-3/9/10; no research data or holdout access."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.cost_fitness import cost_profile, cross_regime_evidence, regime_context
from Genetic_Algorithm.data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.export import export_factor
from Genetic_Algorithm.daily_intraday.expression import Node, history_days, required_fields
from factor_common.data_provider import DataProvider
from factor_common.grouping import target_weights
from factor_common.loader import load_factor
from factor_common.value_engine import compute_factor


@pytest.mark.parametrize('tree', [
    Node('rank', (Node('rolling_mean', (Node('close'),), window=5),)),
    Node('rolling_mean_available', (Node('close'),), window=10),
])
def test_export_and_research_membership_quality_values_and_targets_match(gp_h5, tmp_path, tree):
    from data.crypto_quant.store import CryptoQuantStore
    store = CryptoQuantStore(gp_h5)
    membership = store.read('universe_monthly')
    membership.loc[membership.binance_symbol == 'S28USDT', 'effective_end_date'] = pd.Timestamp('2025-01-10')
    store.replace('universe_monthly', membership)
    quality = store.read('research_panel_daily')
    placeholder = (quality.binance_symbol == 'S27USDT') & (pd.to_datetime(quality.date) == '2024-12-25')
    quality.loc[placeholder, 'has_placeholder_kline'] = True
    store.replace('research_panel_daily', quality)
    exported = export_factor({'tree': tree}, tmp_path / 'export', direction=-1)
    spec = load_factor(exported.path)
    assert spec.setting['universe'] == 'historical_top50'
    profile = cost_profile(SearchConfig(hold_days=3, n_groups=5), -1)
    records = []
    for end in ['2025-02-10', '2025-01-15']:
        start = '2024-12-20'
        data = load_stage(gp_h5, Stage('parity', start, end), history_days(tree),
                          sorted(required_fields(tree)), signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
        seen = []
        def capture(ctx):
            seen.append(ctx['__eligible__'].copy())
            return spec.calc_factor(ctx)
        values, diagnostics = compute_factor(replace(spec, calc_factor=capture),
            DataProvider(gp_h5, as_of=end), start=start, end=end)
        expected = evaluate_tree(tree, data.features, data.eligible).loc[start:end]
        pd.testing.assert_frame_equal(seen[0], data.eligible, check_exact=True)
        pd.testing.assert_frame_equal(values, expected, check_exact=True)
        assert diagnostics['eligible_count'] == int(data.quality_eligible.to_numpy().sum())
        assert not bool(seen[0].loc['2024-12-31', 'S29USDT'])  # Future listing.
        assert not bool(seen[0].loc['2025-01-02', 'S29USDT'])  # Incomplete bar.
        assert not bool(seen[0].loc['2024-12-25', 'S27USDT'])  # Placeholder bar.
        assert not bool(seen[0].loc['2025-01-12', 'S28USDT'])  # Membership exit.
        targets = target_weights(values, profile)
        for key, weights in target_weights(expected, profile).items():
            pd.testing.assert_frame_equal(targets[key], weights, check_exact=True)
        records.append((values, targets, seen[0]))
    full, prefix = records
    pd.testing.assert_frame_equal(full[0].loc[:'2025-01-15'], prefix[0], check_exact=True)
    pd.testing.assert_frame_equal(full[2].loc[:'2025-01-15'], prefix[2], check_exact=True)
    for key in full[1]:
        pd.testing.assert_frame_equal(full[1][key].loc[:'2025-01-15'], prefix[1][key], check_exact=True)


def regime_data():
    dates = pd.date_range('2023-10-01', '2024-12-31', name='date')
    rng = np.random.default_rng(41)
    close = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, .02, (len(dates), 6)), axis=0)), index=dates)
    volume = pd.DataFrame(np.exp(rng.normal(10, 1, close.shape)), index=dates)
    return SimpleNamespace(stage=Stage('walk_forward_train', '2024-01-01', '2024-12-31'),
                           features={'close': close, 'quote_volume': volume}, eligible=close.notna())


@pytest.mark.parametrize('calibration_first', [False, True])
def test_regime_threshold_provenance_is_explicit_without_changing_legacy_values(calibration_first):
    data = regime_data()
    result = regime_context(data, calibration_first=calibration_first)
    start, end = ('2024-01-01', '2024-03-31') if calibration_first else ('2024-04-01', '2024-12-31')
    for name, series in result['states'].items():
        assert result['thresholds'][name] == float(series.loc[start:end].median())
    expected = {'mode': 'calibration_quarter_median' if calibration_first else 'scoring_sample_median',
                'start': start, 'end': end, 'fitted_in_scoring_sample': not calibration_first}
    assert result['threshold_estimation'] == expected
    dual = {'all_costs': {'returns': pd.Series(np.resize([.001, -.0001], 366), index=pd.date_range('2024-01-01', '2024-12-31')),
                         'positions': None}}
    evidence = cross_regime_evidence(dual, data, SearchConfig(), result,
                                     start=pd.Timestamp('2024-04-01'), min_days=10, allow_unobserved=True)
    assert evidence['threshold_estimation'] == expected
    # A later scoring shock may change the legacy in-sample threshold, while
    # the calibration-only path must remain frozen.
    shocked = regime_data()
    shocked.features['quote_volume'].loc['2024-04-01':] *= 1e6
    after = regime_context(shocked, calibration_first=calibration_first)
    if calibration_first:
        assert after['thresholds'] == result['thresholds']
    else:
        assert after['thresholds']['liquidity'] != result['thresholds']['liquidity']


def test_provided_regime_thresholds_do_not_claim_local_calibration():
    result = regime_context(regime_data(), thresholds={'beta': 1., 'liquidity': 2., 'volatility': 3.})
    assert result['threshold_estimation'] == {'mode': 'provided', 'start': None, 'end': None,
                                             'fitted_in_scoring_sample': None}


def test_calibration_reports_every_trial_and_level_guard(monkeypatch):
    from Genetic_Algorithm import evidence as ev
    seen = []
    def gate(accounts, **kwargs):
        number = len(seen)
        result = {'finite_block_guard': {'enabled': number != 0, 'unique_hypotheses': number + 1},
                  'records': {key: {'passed': False} for key in accounts}}
        seen.append((kwargs['seed'], result))
        return result
    monkeypatch.setattr(ev, 'simultaneous_mean_gate', gate)
    report = ev.calibrate_evidence_gate(trials=20, repeats=19, seed=91, accounts_count=2,
                                        require_strong_control=False)
    summary = report['finite_block_guard']
    assert summary['enabled'] is False  # The first disabled guard must stay visible.
    assert summary['evaluation_count'] == 100 and summary['trial_count'] == 20
    assert len(summary['records']) == len(seen) == 100
    for number, row in enumerate(summary['records']):
        assert row['trial'] == number // 5
        assert row['injected_daily_mean'] == (0., .0002, .0005, .001, .003)[number % 5]
        assert row['seed'] == seen[number][0]
        assert row['guard'] == seen[number][1]['finite_block_guard']
    assert report['familywise_null_detection_rate'] == 0.
    assert report['status'] == 'passed'  # Display aggregation does not retune the decision.
