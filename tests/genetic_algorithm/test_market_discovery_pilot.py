from dataclasses import asdict
from pathlib import Path
import json
import hashlib
import sys

import pytest

from Genetic_Algorithm.discovery_audit import audit_search
from Genetic_Algorithm.market_discovery_experiment import load_design

COMMITTED_DESIGN = Path('Genetic_Algorithm/configs/cold_start_market_pilot_experiment.json')
DESIGN = COMMITTED_DESIGN


@pytest.fixture(autouse=True)
def current_engine_fixture(monkeypatch, tmp_path):
    # Test the current runner without rewriting a historical experiment's
    # engine commitment. Production plans retain their original hashes.
    raw=json.loads(COMMITTED_DESIGN.read_text())
    raw['engine_hashes']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in raw['engine_hashes']}
    fixture=tmp_path/'current_engine_fixture.json';fixture.write_text(json.dumps(raw))
    monkeypatch.setattr(sys.modules[__name__], 'DESIGN', fixture)


def test_historical_engine_commitment_still_rejects_source_drift():
    original=json.loads(COMMITTED_DESIGN.read_text())
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in original['engine_hashes'].items()):
        with pytest.raises(ValueError,match='engine changed'):
            load_design(COMMITTED_DESIGN)


def records():
    observed = {'research': {'pair_discovery': {'actual_base_account_calls': 3, 'base_account_call_cap': 10,
        'calls_by_expression': {'x': 3}}, 'backtest_budget': {'used': 3, 'limit': 10, 'preparation_used': 2,
        'actual_calls': 5, 'calls_by_category': {'pair_discovery': 3, 'fixed_baselines': 2}}},
        'generations': [], 'candidates': [{'expression_id': 'x'}], 'pending_candidates': [],
        'fitness': {'x': {'baseline_incremental': {'kind': 'incremental_child'},
                         'qualification': {'route': 'independent'}}}}
    return observed, {'search': {'records': {'x': {'pipeline_passed': True, 'diagnostic_passed': True}}}}, {'x': {'status': 'accepted'}}


def test_paired_increment_qualification_is_not_breeding_provenance():
    row = audit_search(*records())
    assert row['passed_by_source'] == {'independent_pair': 1}
    assert row['passed_records'][0]['baseline_comparison_kind'] == 'incremental_child'
    assert row['first_evaluated_parent_children'] == row['productive_feedback_records'] == 0


@pytest.mark.parametrize('change', ['actual', 'categories', 'pair_cap', 'screen', 'ambiguous_source'])
def test_audit_rejects_unreconciled_calls_or_false_provenance(change):
    o, t, s = records()
    if change == 'actual': o['research']['backtest_budget']['actual_calls'] = 99
    if change == 'categories': o['research']['backtest_budget']['calls_by_category']['fixed_baselines'] = 99
    if change == 'pair_cap': o['research']['pair_discovery']['base_account_call_cap'] = 2
    if change == 'screen': s['x']['status'] = 'rejected'
    if change == 'ambiguous_source':
        o['generations'] = [{'variation_lineage': [{'child': 'x', 'first_evaluation': True}]}]
    with pytest.raises(ValueError): audit_search(o, t, s)


def test_market_pilot_freezes_ten_tasks_without_changing_gates_or_grammar():
    design, base, configs, audit = load_design(DESIGN)
    assert len(configs) == 10 and configs['fixed_baselines'].search_strategy == 'baseline'
    assert design['seeds'] == [31001, 31002, 31003]
    assert audit['all_controls_reported'] and len(audit['rows']) == 48
    for seed in design['seeds']:
        random, continuation, pairs = [asdict(configs[f'{m}_s{seed}']) for m in design['methods']]
        assert {k for k in continuation if continuation[k] != pairs[k]} == {'pair_discovery_budget_fraction'}
        assert {k for k in random if random[k] != continuation[k]} == {
            'search_strategy', 'scheduled_discovery_continuation', 'research_cycle_budget_fraction'}
        assert pairs['hold_days'] == 3 and pairs['n_groups'] == 5
        assert pairs['return_correlation_limit'] == .6 and pairs['position_overlap_limit'] == .7
        assert pairs['training_min_state_days'] == 45 and pairs['pending_state_validation_limit'] == 3
        assert pairs['research_stage_plan']['independent_end'] == '2025-12-31'
    assert sum(c.search_backtest_budget for c in configs.values() if c.search_strategy != 'baseline') == 4608


@pytest.mark.parametrize('key,value', [('methods', ['genetic_pairs']), ('backtest_budget', 1024),
    ('generations', 64), ('last_outer', '2026-03-31'), ('source_audit_sha256', '0'*64), ('base_config_sha256', '0'*64),
    ('engine_hashes', {'Genetic_Algorithm/evolution.py': '0'*64}), ('seeds', [31001]*3)])
def test_pilot_rejects_changes_to_frozen_design(tmp_path, key, value):
    raw = json.loads(DESIGN.read_text());raw[key] = value
    path = tmp_path/'design.json';path.write_text(json.dumps(raw))
    with pytest.raises(ValueError): load_design(path)


def test_audit_pending_validation_does_not_become_training_certification():
    o, t, s = records();o['candidates']=[];o['pending_candidates']=[{'expression_id':'x'}]
    r=audit_search(o,t,s)
    assert r['pending_pass_count']==1 and r['certified_pass_count']==0


@pytest.mark.parametrize('coverage', [True, False])
def test_market_entry_freezes_plan_and_fails_closed_before_search(monkeypatch, tmp_path, coverage):
    from Genetic_Algorithm import market_discovery_experiment as pilot, runtime_snapshot, temporal, walk_forward
    from Genetic_Algorithm.artifacts import write_artifact, read_verified_manifest
    inputs = tmp_path/'inputs';inputs.mkdir()
    write_artifact(inputs/'snapshot.json', {'snapshot_stats':{}}, immutable=True)
    monkeypatch.setattr(runtime_snapshot, 'verify_runtime_snapshot', lambda *a: {'sha256':'runtime'})
    monkeypatch.setattr(walk_forward, '_chronological_source_snapshot', lambda *a: {})
    monkeypatch.setattr(pilot, 'training_coverage_plan', lambda *a: {'certification_feasible':coverage})
    monkeypatch.setattr(temporal, 'calibrate_state_risk', lambda *a: {'status':'passed'})
    calls=[];root=tmp_path/'run'
    def protocol(h5, path, base, **kwargs):
        assert read_verified_manifest(root/'experiment.json')['market_searches']==10
        assert kwargs['diagnostic_repeats']==0 and len(kwargs['search_configs'])==10
        assert kwargs['first_outer']=='2025-10-01' and kwargs['last_outer']=='2025-12-31'
        calls.append(path)
        return write_artifact(path/'summary.json', {'status':'complete'}, immutable=True)
    monkeypatch.setattr(pilot, 'run_baseline_protocol', protocol)
    monkeypatch.setattr(pilot, 'summarize_market', lambda *a: {'searches':[],'all_predeclared_results_reported':True})
    if coverage:
        pilot.run_experiment(inputs/'crypto_quant.h5',root,DESIGN)
        assert calls==[root/'market'] and (root/'status.txt').read_text().strip()=='complete'
        summary=read_verified_manifest(root/'summary.json')
        assert not summary['uses_2026'] and not summary['automatic_export_or_admission']
    else:
        with pytest.raises(ValueError,match='no search started'):
            pilot.run_experiment(inputs/'crypto_quant.h5',root,DESIGN)
        assert not calls and (root/'status.txt').read_text().strip()=='failed'
