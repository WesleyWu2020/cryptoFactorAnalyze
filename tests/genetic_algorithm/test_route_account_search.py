"""Route-consistent learning and training-only behavior-account search."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.baselines import common_feedback_evidence
from Genetic_Algorithm.research import VariationFeedback, parameter_decision
from test_incremental_variation_guidance import feedback_records, accounts_fixture
from test_robust_exploration_guidance import row


def config(**changes):
    base = json.loads(Path('Genetic_Algorithm/configs/absolute_parameter_3d_library.json').read_text())
    return SearchConfig(**{**base, 'route_aware_variation_feedback': True, **changes})


def qualify(record, route='independent'):
    record['qualification'] = {'route': route, 'status': 'frozen', 'increment_required': route == 'replacement'}
    record['baseline_incremental']['anchor'] = {'expression_id': 'frozen-strong'}
    record['cross_regime_selection'] = {'passed': True, 'status': 'passed'}
    return record


def absolute_records():
    d = feedback_records(child_delta=-.002, child_quality=2., parent_quality=1.)
    for r in d.values():
        qualify(r)
    d['child']['variation_common_evidence'] = {
        'status': 'absolute_measured', 'qualification_route': 'independent',
        'platforms': {name: {'absolute_lower_bound': value, 'scale': .001,
                            'accounts': {a: value for a in ('all_costs', 'trading_net')}}
                      for name, value in [('child', .001), ('parent', .0005)]}}
    return d


def test_independent_reward_and_check_priority_use_absolute_accounts():
    c = config(reference_factor=None)
    d = absolute_records()
    f = VariationFeedback(c); f.observe([row()], d)
    o = f.report()['outcomes'][0]
    assert o['productive'] and o['independent_novel_success'] and not o['incremental_novel_success']
    assert 'paired_delta' not in o
    decision = parameter_decision('child', ['parent'], d, d['child']['variation_common_evidence'], c)
    assert decision['purpose'] == 'learning_progress' and 'base_delta' not in decision


@pytest.mark.parametrize('bad', ['loss', 'unverified', 'reason', 'invalid'])
def test_absolute_discovery_reward_cannot_bypass_training_gates(bad):
    d = absolute_records(); r = d['child']
    if bad == 'loss':
        r['variation_common_evidence']['platforms']['child']['absolute_lower_bound'] = -.001
    elif bad == 'unverified':
        r['cross_regime_selection'] = {'passed': False, 'status': 'unverified'}
    elif bad == 'reason':
        r['reasons'] = ['training edge fails']
    else:
        r['exploration_validity_passed'] = False
    f = VariationFeedback(config(reference_factor=None)); f.observe([row()], d)
    assert not f.report()['outcomes'][0]['productive']


def test_route_feedback_does_not_borrow_success_from_other_route():
    c = config(reference_factor=None); f = VariationFeedback(c)
    before = f.multipliers('redundancy', ['field'], route='replacement')['field']
    f.observe([row()], absolute_records())
    assert f.multipliers('redundancy', ['field'], route='replacement')['field'] == before
    assert f.report()['records'][0]['failure_type'].endswith('|independent')


def test_independent_parent_protection_does_not_require_neighbor_increment_evidence():
    from Genetic_Algorithm.research import ExplorationArchive
    from test_incremental_opportunities import candidate
    d = absolute_records(); record = d['child']
    record['training_parameter_stability']['all_neighbor_increments_valid'] = False
    record['training_parameter_stability']['neighbor_increment_lower_bound_q25'] = None
    item = candidate('child')
    archive = ExplorationArchive(config(reference_factor=None), d)
    assert archive._protection_evidence(item)
    qualify(record, 'replacement')
    assert not archive._protection_evidence(item)


def test_replacement_still_needs_positive_paired_increment():
    d = feedback_records()
    for r in d.values(): qualify(r, 'replacement')
    f = VariationFeedback(config(reference_factor=None)); f.observe([row()], d)
    assert not f.report()['outcomes'][0]['productive']


def test_independent_common_evidence_ignores_stronger_anchor_without_fake_delta():
    _, data, parent, child, _, _ = accounts_fixture()
    from Genetic_Algorithm.daily_intraday.expression import expression_hash
    ids = [expression_hash(t) for t in (parent, child)]
    for identifier in ids: qualify(data.fitness_diagnostics[identifier])
    out = common_feedback_evidence(ids[1], [ids[0]], data, config(reference_factor=None))
    assert out['status'] == 'absolute_measured' and out['additional_backtests'] == 0
    assert all('delta' not in p and 'absolute_lower_bound' in p for p in out['platforms'].values())
    data.baseline_evidence['feedback_accounts'][ids[0]]['profile'] = {'changed': True}
    assert common_feedback_evidence(ids[1], [ids[0]], data, config(reference_factor=None))['status'] == 'incomparable'


def test_preparation_is_capped_separately_and_physical_calls_are_reported():
    from Genetic_Algorithm.search_budget import accounting_budget, charge_backtest, BacktestBudgetExhausted
    data = object()
    with accounting_budget(data, 2, separate_preparation=True) as b:
        b.preparing = True; b.preparation_limit = 3
        for _ in range(3): charge_backtest(data)
        with pytest.raises(BacktestBudgetExhausted): charge_backtest(data)
        b.preparing = False
        for _ in range(2): charge_backtest(data)
        with pytest.raises(BacktestBudgetExhausted): charge_backtest(data)
        assert b.report()['actual_calls'] == 5 and b.report()['used'] == 2


def test_certified_preparation_cache_is_copy_isolated_and_cost_direction_scoped(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cf
    from Genetic_Algorithm.search_budget import accounting_budget
    from test_baseline_evidence import panel
    data = panel(); c = config(behavior_account_search=True)
    calls = []
    def run(values, opens, funding, quality, profile, **kw):
        calls.append(profile)
        result = {'status': 'complete', 'ledger': pd.DataFrame({'return': [.001, .002]}, index=opens.index[-2:]),
                  'positions': pd.DataFrame(0., index=opens.index[-2:], columns=opens.columns),
                  'diagnostics': {'liquidation_reached': True, 'final_quantities': {}, 'liquidation_date': opens.index[-1]}}
        return {'scenarios': {'all_costs': result}}
    monkeypatch.setattr(cf, 'run_backtest', run)
    monkeypatch.setattr(cf, '_ledger_summary', lambda *a, **k: {'total_return': .003})
    def calc(d, direction=1, multiplier=1.):
        return cf.evaluate_cost_window(d.opens, d, c, direction, d.stage.start, d.stage.end, cost_multiplier=multiplier)
    with accounting_budget(data, 1, separate_preparation=True) as b:
        b.preparing = True
        first = calc(data); first[1].iloc[0] = -1.
        assert calc(data)[1].iloc[0] == .001
        assert b.preparation_used == 1 and b.cache_hits == 1
        calc(data, -1); calc(data, multiplier=1.5)
        assert b.preparation_used == 3
    clone = replace(data, fitness_diagnostics={})
    with accounting_budget(clone, 1, separate_preparation=True) as b:
        b.preparing = True
        calc(clone)
        assert b.cache_hits == 1 and b.preparation_used == 0
        changed = replace(clone, opens=clone.opens * 2)
    with accounting_budget(changed, 1, separate_preparation=True) as b:
        b.preparing = True; calc(changed)
        assert b.preparation_used == 1
    assert len(calls) == 4


def test_complete_simple_bank_covers_every_allowed_terminal_and_is_causal():
    from Genetic_Algorithm.baselines import fixed_baselines
    from Genetic_Algorithm.evolution import search_terminals
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from test_baseline_evidence import panel
    c = config(behavior_account_search=True); trees = fixed_baselines(c)
    assert {t.op for t in trees if not t.children} == search_terminals(c)
    assert any(t.op == 'quote_per_trade' for t in trees)
    data = panel(); frame = data.features['close']; cutoff = pd.Timestamp('2024-09-30')
    features = {name: frame * (i+1) for i, name in enumerate(stage_fields(c))}
    for tree in trees:
        full = evaluate_tree(tree, features, data.eligible).loc[:cutoff]
        prefix = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in features.items()}, data.eligible.loc[:cutoff])
        np.testing.assert_allclose(full, prefix, atol=1e-12, rtol=1e-12, equal_nan=True)


def test_behavior_identity_requires_weights_not_only_membership_and_frozen_obligations():
    from dataclasses import asdict
    from Genetic_Algorithm.baselines import behavior_account_identity, deduplicate_behavior_bank
    from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
    from test_baseline_evidence import panel
    data = panel(); c = config(behavior_account_search=True)
    values = data.opens; dates = values.index
    dual = {k: {'returns': pd.Series(.001, index=dates), 'positions': values * 0 + 1.}
            for k in ('all_costs', 'trading_net')}
    key = behavior_account_identity(values, dual, data, c, 1)
    assert behavior_account_identity(values.rank(axis=1), dual, data, c, 1) == key
    dual['all_costs']['positions'] *= 2
    assert behavior_account_identity(values, dual, data, c, 1) != key
    def entry(tree, arm, route='independent'):
        return {'candidate': {'ast': asdict(tree), 'expression_id': expression_hash(tree), 'direction': 1, 'score': [1.]},
                'behavior_account_id': key, 'arms': [arm], 'anchor': {'expression_id': 'frozen'},
                'qualification': {'status': 'frozen', 'route': route, 'increment_required': route == 'replacement'}}
    raw, rank = Node('quote_per_trade'), Node('rank', (Node('quote_per_trade'),))
    entries = {'raw': entry(raw, 'random'), 'rank': entry(rank, 'genetic'),
               'replacement': entry(rank, 'other', 'replacement')}
    out, aliases = deduplicate_behavior_bank(entries)
    assert len(out) == 2 and aliases['rank'] == 'raw'
    assert out['raw']['arms'] == ['genetic', 'random'] and len(out['raw']['source_candidates']) == 2
    assert aliases['replacement'] != aliases['raw']


def test_sequential_ablation_freezes_both_steps_and_equal_random_search_allowances():
    from Genetic_Algorithm.diagnostic_experiment import comparison_configs
    design = {'seeds': [49,73,101], 'backtest_budgets': [512], 'base_evaluation_safety_cap': 4096,
              'route_account_ablation': True}
    base = config(route_aware_variation_feedback=False)
    configs = comparison_configs(base, design)
    assert len(configs) == 20
    for strategy in ('genetic', 'random'):
        for seed in design['seeds']:
            name = f'{strategy}_s{seed}_b512'
            old, route, both = (configs[name+s] for s in ('','_route','_accounts'))
            assert not old.route_aware_variation_feedback
            assert route.route_aware_variation_feedback and not route.behavior_account_search
            assert both.route_aware_variation_feedback and both.behavior_account_search
            assert old.search_backtest_budget == route.search_backtest_budget == both.search_backtest_budget == 512


def test_behavior_bank_representative_is_used_by_every_source_arm_before_promotion(monkeypatch, tmp_path):
    from dataclasses import asdict
    from Genetic_Algorithm import baseline_protocol as bp, incremental
    from Genetic_Algorithm.artifacts import write_artifact, read_verified_manifest
    from Genetic_Algorithm.data import StageData
    from Genetic_Algorithm.evolution import Candidate, SearchResult
    from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
    base = config(behavior_account_search=True, evidence_bootstrap_repeats=99)
    configs = {'genetic': base, 'random': replace(base, search_strategy='random')}
    searches, assessed = [], []
    root = tmp_path / 'run'
    monkeypatch.setattr(bp, '_chronological_runtime_hashes', lambda: {})
    monkeypatch.setattr(bp, '_chronological_source_snapshot', lambda *a: {})
    monkeypatch.setattr(bp, '_require_search_history', lambda *a: None)
    monkeypatch.setattr(incremental, 'reference_library_snapshot', lambda cfg: None)
    monkeypatch.setattr(bp, 'calibrate_evidence_gate', lambda **kw: {'status': 'passed'})
    monkeypatch.setattr(bp, 'training_regime_context', lambda *a: {'thresholds': {}})
    def load(h5, stage, *a, **kw):
        if stage.name == 'walk_forward_promotion':
            assert len(searches) == 4
        dates = pd.date_range(stage.start-pd.Timedelta(days=240), stage.end)
        values = pd.DataFrame(1., index=dates, columns=list('AB'))
        return StageData(stage, {'close': values}, values.notna(), values.loc[stage.start:].notna(),
                         values.loc[stage.start:], str(stage.start), {'accounting_fingerprint': 'fixed'}, pd.DataFrame(), pd.DataFrame())
    monkeypatch.setattr(bp, 'load_stage', load)
    raw = Node('quote_per_trade')
    def search(data, cfg, **kw):
        searches.append(cfg.search_strategy)
        tree = Node('rank', (raw,)) if cfg.search_strategy == 'genetic' else raw
        c = Candidate(tree, expression_hash(tree), (1., 1., -1), direction=1)
        diag = {c.expression_id: {'baseline_incremental': {'kind': 'incremental_child',
                        'anchor': {'expression_id': 'frozen'}}, 'qualification': {'route': 'independent',
                        'status': 'frozen', 'increment_required': False}, 'behavior_account_id': 'same'}}
        return SearchResult((c,), (), 1, {c.expression_id: {'values': data.opens}}, diag)
    monkeypatch.setattr(bp, 'search', search)
    monkeypatch.setattr(bp, 'evaluate_tree', lambda tree, features, eligible: features['close'])
    def dual(values, data, cfg, direction, start, end):
        r = pd.Series(.001, index=data.opens.index)
        return {k: {'returns': r} for k in ('all_costs','trading_net')}
    monkeypatch.setattr(bp, 'evaluate_dual_window', dual)
    monkeypatch.setattr(bp, '_screen_chronological_candidate', lambda *a: {'status': 'accepted', 'reasons': []})
    def joint(accounts, **kw):
        assert len(accounts) == 2
        return {'records': {k: {'passed': True} for k in accounts}}
    monkeypatch.setattr(bp, 'simultaneous_mean_gate', joint)
    def walk(h5, folder, cfg, **kw):
        folder.mkdir()
        for fold in bp.fold_schedule('2025-07-01', '2025-12-31'):
            train, promotion = bp.chronological_training_stages(fold[0], cfg)
            result = kw['search_runner'](load(h5, train), cfg)
            assert len(result.candidates) == 1 and result.candidates[0].tree == raw
            assessed.append(kw['promotion_assessor'](result.candidates[0], load(h5, promotion), cfg, None))
        artifact = write_artifact(folder/'summary.json', {'passed': True, 'all_costs_portfolio': {}, 'folds': []}, immutable=True)
        return {'artifact': str(artifact)}
    monkeypatch.setattr(bp, 'run_chronological_walk_forward', walk)
    path = bp.run_baseline_protocol('unused', root, base, search_configs=configs)
    assert len(assessed) == 4 and len(read_verified_manifest(path)['arms']) == 2
    for i in (1,2):
        bank = read_verified_manifest(root/f'controls_{i:02d}/candidate_bank.json')
        assert len(bank['entries']) == 1
        e = next(iter(bank['entries'].values()))
        assert e['arms'] == ['genetic','random'] and len(e['source_candidates']) == 2
