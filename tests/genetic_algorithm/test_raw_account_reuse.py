"""Raw reuse must preserve certification and charge only physical backtests."""
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import pandas as pd
import pytest

from Genetic_Algorithm import cost_fitness as cf
from Genetic_Algorithm.config import SearchConfig, Stage, load_config
from Genetic_Algorithm.search_budget import accounting_budget, backtest_category, backtest_telemetry
from scripts.verify_ga_telemetry import synthetic_case, assert_same


@pytest.fixture
def case(monkeypatch):
    original, config, values = synthetic_case()
    data = SimpleNamespace(**original.__dict__)
    cfg = SimpleNamespace(**{**config.__dict__, 'raw_account_reuse': True, 'behavior_account_search': False})
    calls = []

    def run(panel, opens, funding, quality, profile, **kwargs):
        calls.append((panel.copy(), profile, kwargs))
        index = opens.index[-2:]
        scenario = {'status': 'complete', 'ledger': pd.DataFrame({'return': [.001, .002]}, index=index),
                    'positions': pd.DataFrame(0., index=index, columns=opens.columns),
                    'diagnostics': {'liquidation_reached': True, 'final_quantities': {}, 'liquidation_date': index[-1]}}
        return {'status': 'complete', 'scenarios': {name: deepcopy(scenario) for name in ('gross', 'trading_net', 'all_costs')}}

    monkeypatch.setattr(cf, 'run_backtest', run)
    monkeypatch.setattr(cf, '_ledger_summary', lambda *a, **kw: {'total_return': .003, 'sharpe': 1.})
    return data, cfg, values, calls


def evaluate(data, cfg, values, *, dual=False, direction=1, start=None, end=None, **kwargs):
    function = cf.evaluate_dual_window if dual else cf.evaluate_cost_window
    return function(values, data, cfg, direction, start or data.stage.start, end or data.stage.end, **kwargs)


def test_opt_in_configuration_is_strict_and_default_off():
    assert SearchConfig().raw_account_reuse is False
    with pytest.raises(TypeError, match='boolean'):
        SearchConfig(raw_account_reuse=1)
    with pytest.raises(ValueError, match='bounded backtest budget'):
        SearchConfig(raw_account_reuse=True, fitness_mode='all_costs_sharpe')
    cfg = replace(load_config('Genetic_Algorithm/configs/cold_start_discovery_3d_library.json'), raw_account_reuse=True)
    assert replace(cfg, raw_account_reuse=False).raw_account_reuse is False
    original = asdict(replace(cfg, raw_account_reuse=False))
    assert {k for k, v in asdict(cfg).items() if v != original[k]} == {'raw_account_reuse'}


def test_default_does_not_construct_raw_keys_or_store_results(case, monkeypatch):
    data, cfg, values, calls = case
    cfg.raw_account_reuse = False
    monkeypatch.setattr(cf, '_account_input_key', lambda *a: pytest.fail('disabled reuse hashed inputs'))
    with accounting_budget(data, 10) as budget:
        evaluate(data, cfg, values)
        evaluate(data, cfg, values, dual=True)
        assert budget.used == 2 and not budget.raw_account_cache
        assert 'raw_account_reuse' not in budget.report()
    assert len(calls) == 2


@pytest.mark.parametrize('first_dual', [False, True])
def test_cross_wrapper_reuse_is_copy_isolated_and_uncharged(case, first_dual):
    data, cfg, values, calls = case
    with accounting_budget(data, 1) as budget:
        first = evaluate(data, cfg, values, dual=first_dual, include_positions=True)
        if first_dual:
            first['all_costs']['ledger'].iloc[0, 0] = -99.
            first['trading_net']['positions'].iloc[0, 0] = 99.
        else:
            first[1].iloc[0] = -99.
            first[2].iloc[0, 0] = 99.
        with backtest_category('training_regime_checks'):
            dual = evaluate(data, cfg, values, dual=True, include_positions=True)
        funded = evaluate(data, cfg, values, include_positions=True)
        assert dual['all_costs']['ledger'].iloc[0, 0] == .001
        assert dual['trading_net']['positions'].iloc[0, 0] == 0
        assert funded[1].iloc[0] == .001 and funded[2].iloc[0, 0] == 0
        assert budget.used == len(calls) == 1
        assert budget.report()['raw_account_reuse']['hits'] == 2
        snapshot = budget.report()
        assert budget.raw_account_cache['bytes'] > 0
    assert not budget.raw_account_cache['entries'] and budget.raw_account_cache['bytes'] == 0
    assert snapshot['raw_account_reuse']['bytes'] > 0
    # A new task never inherits raw account entries, even for the same data.
    with accounting_budget(data, 1) as second:
        evaluate(data, cfg, values)
        assert second.used == 1
    assert len(calls) == 2


@pytest.mark.parametrize('change', ['signal', 'nan', 'opens', 'funding', 'account_quality', 'eligible',
    'quality_eligible', 'direction', 'fee', 'window', 'stage_name', 'stage_bounds', 'fingerprint',
    'accounting_fingerprint', 'version', 'callable', 'reference', 'aggregation'])
def test_every_relevant_identity_change_invalidates(case, monkeypatch, change):
    data, cfg, values, calls = case
    args = {}
    with accounting_budget(data, 3) as budget:
        evaluate(data, cfg, values)
        if change == 'signal': values.iloc[0, 0] += 1.
        elif change == 'nan': values.iloc[0, 0] = float('nan')
        elif change == 'opens': data.opens.iloc[0, 0] *= 2
        elif change == 'funding': data.funding_events.loc[data.funding_events.index[0], 'funding_rate'] += .01
        elif change == 'account_quality': data.accounting_quality['funding_coverage_status'] = 'unknown'
        elif change == 'eligible': data.eligible.iloc[0, 0] = not data.eligible.iloc[0, 0]
        elif change == 'quality_eligible': data.quality_eligible.iloc[0, 0] = not data.quality_eligible.iloc[0, 0]
        elif change == 'direction': args['direction'] = -1
        elif change == 'fee': args['cost_multiplier'] = 2.
        elif change == 'window': args['end'] = data.stage.end - pd.Timedelta(days=1)
        elif change == 'stage_name': data.stage = Stage('train', data.stage.start, data.stage.end)
        elif change == 'stage_bounds':
            args.update(start=data.stage.start, end=data.stage.end)
            data.stage = Stage(data.stage.name, data.stage.start - pd.Timedelta(days=1), data.stage.end)
        elif change == 'fingerprint': data.fingerprint = 'different'
        elif change == 'accounting_fingerprint': data.audit['accounting_fingerprint'] = 'different'
        elif change == 'version': monkeypatch.setattr(cf, '_RAW_ACCOUNT_CACHE_VERSION', 'new_version')
        elif change == 'callable':
            original = cf.run_backtest
            monkeypatch.setattr(cf, 'run_backtest', lambda *a, **kw: original(*a, **kw))
        elif change == 'reference': cfg.reference_factor = 'different_context'
        elif change == 'aggregation': cfg.intraday_aggregation_version = 'different_semantics'
        evaluate(data, cfg, values, **args)
        assert len(calls) == budget.used == 2


@pytest.mark.parametrize('scope', ['none', 'other_data', 'unbounded'])
def test_scope_rejected_before_backtest(case, scope):
    data, cfg, values, calls = case
    if scope == 'none':
        with pytest.raises(ValueError, match='matching bounded training budget'):
            evaluate(data, cfg, values)
    else:
        with accounting_budget(object() if scope == 'other_data' else data, None if scope == 'unbounded' else 10):
            with pytest.raises(ValueError, match='matching bounded training budget'):
                evaluate(data, cfg, values)
    assert not calls


def test_later_stages_run_uncached_and_never_reuse_training_accounts(case):
    data, cfg, values, calls = case
    with accounting_budget(data, 3) as budget:
        evaluate(data, cfg, values)
        data.stage = Stage('walk_forward_validation', data.stage.start, data.stage.end)
        evaluate(data, cfg, values)
        assert budget.used == len(calls) == 2 and budget.raw_account_cache['hits'] == 0
    # The training-only switch must not break the existing unbudgeted validation API.
    evaluate(data, cfg, values, dual=True)
    assert len(calls) == 3


@pytest.mark.parametrize('failure', ['partial', 'unliquidated', 'exception'])
def test_failures_are_rejected_and_not_cached(case, monkeypatch, failure):
    data, cfg, values, calls = case
    original = cf.run_backtest
    error = ValueError('synthetic failure')

    def bad(*a, **kw):
        result = original(*a, **kw)
        if failure == 'exception': raise error
        if failure == 'partial':
            result['status'] = result['scenarios']['all_costs']['status'] = 'incomplete'
        else: result['scenarios']['all_costs']['diagnostics']['liquidation_reached'] = False
        return result

    monkeypatch.setattr(cf, 'run_backtest', bad)
    with accounting_budget(data, 2) as budget:
        for _ in range(2):
            with pytest.raises(ValueError) as raised:
                evaluate(data, cfg, values)
            if failure == 'exception': assert raised.value is error
        assert budget.used == len(calls) == 2 and not budget.raw_account_cache['entries']


def test_lru_and_oversize_are_bounded_without_changing_results(case, monkeypatch):
    data, cfg, values, calls = case
    with accounting_budget(data, 10) as budget:
        first = evaluate(data, cfg, values)
        budget.raw_account_cache['limit_bytes'] = budget.raw_account_cache['bytes']
        changed = values + 1
        second = evaluate(data, cfg, changed)
        assert budget.raw_account_cache['evictions'] == 1
        assert budget.raw_account_cache['bytes'] <= budget.raw_account_cache['limit_bytes']
        assert_same(first, second)
        evaluate(data, cfg, values)
        assert budget.used == 3
    monkeypatch.setattr(cf, '_RAW_ACCOUNT_CACHE_BYTES', 1)
    with accounting_budget(data, 2) as budget:
        evaluate(data, cfg, values)
        evaluate(data, cfg, values)
        assert budget.raw_account_cache['too_large'] == 2 and not budget.raw_account_cache['entries']
        assert budget.used == 2


def test_raw_hits_keep_telemetry_complete_and_preserve_original_preparation_cache(case, tmp_path):
    import json
    data, cfg, values, calls = case
    cfg.behavior_account_search = True
    log = tmp_path / 'training.jsonl'
    with backtest_telemetry(log, arm='raw_reuse', seed=cfg.seed) as recorder:
        with accounting_budget(data, 5, separate_preparation=True) as budget:
            budget.preparing = True
            evaluate(data, cfg, values)
            evaluate(data, cfg, values, dual=True)
            budget.preparing = False
            evaluate(data, cfg, values, dual=True, include_positions=True)
            assert budget.preparation_used == 1 and budget.used == 0
    assert recorder.report()['complete'] and len(calls) == 1
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(e['event'] == 'budget_charge' for e in events) == 1
    assert sum(e.get('cache_kind') == 'raw_account' and e.get('status') == 'hit' for e in events) == 2
    with accounting_budget(data, 5, separate_preparation=True) as next_task:
        next_task.preparing = True
        evaluate(data, cfg, values)
        assert next_task.cache_hits == 1 and next_task.preparation_used == 0
    assert len(calls) == 1


def test_neighbor_account_count_tracks_physical_calls(case, monkeypatch):
    from Genetic_Algorithm import config as config_module, temporal, baselines, incremental
    from Genetic_Algorithm.daily_intraday.expression import Node
    data, cfg, values, calls = case
    cfg.temporal_state_selection = True
    cfg.min_overlap_days = 1
    monkeypatch.setattr(config_module, 'require_research_training', lambda *a: None)
    monkeypatch.setattr(incremental, 'neighboring_trees', lambda *a: [Node('close')])
    monkeypatch.setattr(cf, 'training_regime_context', lambda *a: {})
    monkeypatch.setattr(temporal, 'temporal_state_evidence', lambda *a: {'score': 1.})
    monkeypatch.setattr(baselines, 'remember_feedback_account', lambda *a, **kw: None)
    with accounting_budget(data, 10) as budget:
        result = cf.training_parameter_stability(Node('close'), 1, data, cfg, {'total_return': .003, 'sharpe': 1.})
        assert result['backtest_count'] == budget.used == len(calls) == 1
        assert result['variant_count'] == 1
        assert budget.raw_account_cache['hits'] == 1


def test_pair_attribution_excludes_prior_preparation_charges(monkeypatch):
    from Genetic_Algorithm import evolution as ev
    from test_frontier_decision_budget import simulated
    monkeypatch.setattr(ev.FreshEditFrontier, 'plan', lambda *a, **kw: ({}, {}))
    result, calls, _, _ = simulated(monkeypatch, feedback_batch_size=1,
        scheduled_discovery_continuation=True, symmetric_interaction_templates=True,
        pair_discovery_budget_fraction=.05, behavior_account_search=True, raw_account_reuse=True,
        separate_parameter_evidence=True, baseline_comparison_mode='valid_accounts')
    budget = result.research_diagnostics['backtest_budget']
    pair = result.research_diagnostics['pair_discovery']
    assert budget['preparation_used'] > 0
    assert budget['actual_calls'] == len(calls)
    assert 0 < pair['actual_base_account_calls'] <= pair['base_account_call_cap']
    assert all(n >= 0 for n in pair['calls_by_expression'].values())
