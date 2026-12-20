from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm import cost_fitness as cf
from Genetic_Algorithm.account_diagnostics import (summarize_account, observe_candidate_accounts,
                                                  record_observation, MAX_ACCOUNT_SUMMARIES)
from Genetic_Algorithm.search_budget import accounting_budget
from scripts.verify_ga_telemetry import synthetic_case, assert_same


def raw_case():
    index = pd.date_range('2024-09-30', periods=2)
    ledger = pd.DataFrame({'equity': [1.08, 1.04], 'return': [.08, 1.04 / 1.08 - 1],
                          'price_pnl': [.1, -.03], 'funding_cashflow': [0., .01],
                          'fee': [.01, .01], 'slippage': [.01, .01], 'trade_notional': [20., 20.]}, index=index)
    account = {'status': 'complete', 'ledger': ledger, 'positions': pd.DataFrame(0., index=index, columns=['X']),
               'diagnostics': {'liquidation_reached': True, 'final_quantities': {}, 'liquidation_date': index[-1]}}
    return {'status': 'complete', 'scenarios': {k: deepcopy(account) for k in ('gross', 'trading_net', 'all_costs')}}


def test_summary_uses_continuous_quarters_and_reconciles_costs():
    raw = raw_case()
    summary = summarize_account(raw, SimpleNamespace(initial_equity=1.), pd.Timestamp('2024-10-01'))
    assert summary['status'] == 'AVAILABLE'
    row = summary['scenarios']['gross']
    assert row['quarters']['2024Q3']['total_return'] == pytest.approx(.08)
    assert row['quarters']['2024Q4']['total_return'] == pytest.approx(1.04 / 1.08 - 1)
    assert row['cashflows']['fee'] == .02
    assert row['cashflows']['max_residual'] < 1e-12
    assert row['metrics']['total_return'] == pytest.approx(.04)


@pytest.mark.parametrize('corruption', ['nonfinite', 'fee', 'return', 'unliquidated', 'partial', 'dates', 'missing_gross'])
def test_observation_failures_unavailable_not_zeros(corruption):
    raw = raw_case()
    row = raw['scenarios']['gross']
    if corruption == 'nonfinite': row['ledger'].iloc[0, 0] = np.nan
    if corruption == 'fee': row['ledger'].loc[row['ledger'].index[0], 'fee'] += .1
    if corruption == 'return': row['ledger'].loc[row['ledger'].index[0], 'return'] += .1
    if corruption == 'unliquidated': row['positions'].iloc[-1, 0] = 1
    if corruption == 'partial': row['status'] = 'halted'
    if corruption == 'dates': row['ledger'].index = pd.date_range('2024-09-28', periods=2)
    if corruption == 'missing_gross': del raw['scenarios']['gross']
    summary = summarize_account(raw, SimpleNamespace(initial_equity=1.), pd.Timestamp('2024-10-01'))
    assert summary['status'] == 'UNAVAILABLE' and summary['scenarios'] == {}


def test_collector_bounded_json_and_counts_all_calls():
    @observe_candidate_accounts
    def score():
        for i in range(100):
            record_observation({'identity': str(i), 'status': 'AVAILABLE'}, source='physical', physical_calls=1)
        return (1, True, (), 1, {})
    result = score()[4]['account_observability']
    assert len(result['accounts']) == MAX_ACCOUNT_SUMMARIES
    assert result['requests'] == result['physical_call_delta'] == 100
    assert result['omitted_requests'] == 100 - MAX_ACCOUNT_SUMMARIES
    assert not result['affects_fitness']


@pytest.mark.parametrize('preparation', [False, True])
def test_physical_and_cache_hit_observations_equal_without_new_calls(preparation):
    data, config, values = synthetic_case()
    cfg = SimpleNamespace(**{**config.__dict__, 'raw_account_reuse': not preparation})
    @observe_candidate_accounts
    def score():
        first = cf.evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end, include_positions=True)
        second = cf.evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end, include_positions=True)
        assert_same(first, second)
        return (1, True, (), 1, {})
    with accounting_budget(data, 2, separate_preparation=preparation) as budget:
        budget.preparing = preparation
        result = score()[4]['account_observability']
        assert budget.used + budget.preparation_used == 1
    assert result['requests'] == 2 and result['physical_call_delta'] == 1
    assert len(result['accounts']) == 1
    account = result['accounts'][0]
    assert account['status'] == 'AVAILABLE'
    assert account['sources'] == {'physical': 1, 'preparation_cache' if preparation else 'raw_cache': 1}
    assert set(account['scenarios']) == {'gross', 'trading_net', 'all_costs'}


def test_observer_failure_does_not_change_net_wrapper_contract(monkeypatch):
    data, cfg, values = synthetic_case()
    monkeypatch.setattr(cf, 'summarize_account', lambda *a: {'status': 'UNAVAILABLE', 'scenarios': {}, 'reason': 'corrupt gross'})
    with accounting_budget(data, 1):
        dual = cf.evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end)
    assert set(dual) == {'trading_net', 'all_costs'}
    assert all(dual[k]['metrics']['total_return'] is not None for k in dual)


def test_shared_preparation_hit_retains_summary_in_immutable_archive(tmp_path):
    from Genetic_Algorithm.artifacts import training_archive_entry, write_artifact, read_verified_manifest
    from Genetic_Algorithm.daily_intraday.expression import Node
    data, cfg, values = synthetic_case()
    with accounting_budget(data, 2, separate_preparation=True) as budget:
        budget.preparing = True
        cf.evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end)
        @observe_candidate_accounts
        def score():
            cf.evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end)
            return (1, True, (), 1, {})
        diagnostics = score()[4]
        assert budget.preparation_used == 1
    observations = diagnostics['account_observability']
    assert observations['physical_call_delta'] == 0
    assert observations['accounts'][0]['status'] == 'AVAILABLE'
    candidate = SimpleNamespace(expression_id='fixed', tree=Node('close'), direction=1)
    entry = training_archive_entry(candidate, training_fingerprint=data.fingerprint,
                                   operator_version='test', diagnostics=diagnostics)
    path = tmp_path / 'archive.json'
    write_artifact(path, entry, immutable=True)
    saved = read_verified_manifest(path)['training_diagnostics']['account_observability']
    assert saved == observations


def test_failed_raw_call_is_still_counted_and_observed(monkeypatch):
    data, cfg, values = synthetic_case()
    def fail(*args, **kwargs):
        raise ValueError('synthetic failed raw account')
    monkeypatch.setattr(cf, 'run_backtest', fail)
    @observe_candidate_accounts
    def score():
        with pytest.raises(ValueError, match='failed raw account'):
            cf.evaluate_dual_window(values, data, cfg, 1, data.stage.start, data.stage.end)
        return (None, False, (), 1, {})
    with accounting_budget(data, 2) as budget:
        observations = score()[4]['account_observability']
        assert observations['physical_call_delta'] == budget.used == 1
    assert observations['status'] == observations['accounts'][0]['status'] == 'UNAVAILABLE'
