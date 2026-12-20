from copy import deepcopy
from dataclasses import replace

import pytest

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.research import research_parent_class, parent_budget_evidence, ExplorationArchive
from Genetic_Algorithm.evolution import research_breeding_pool
from test_research_parent_pools import candidate, record


def config(**changes):
    return replace(load_config('Genetic_Algorithm/configs/cold_start_discovery_3d_library.json'),
                   **{'route_aware_parent_budget': True, **changes})


def measured(*, duplicate=False, route='independent', bounds=(.001, .002), passed=True):
    r=record()
    r['reference_comparison']={'comparisons':[{'too_similar':duplicate}]}
    r['qualification']={'route':route,'status':'frozen','increment_required':route=='replacement'}
    if route=='replacement':
        r['baseline_incremental']={'kind':'incremental_child','anchor':{'expression_id':'fixed'},'passed':passed,
            'accounts':{k:{'lower_bound':v} for k,v in zip(('all_costs','trading_net'),bounds)}}
    return r


def test_known_library_duplicate_is_repair_even_with_a_strong_absolute_platform():
    r=measured(duplicate=True);c=candidate('x');before=deepcopy(r)
    assert research_parent_class(c,{'x':r},config())=='repair'
    assert research_parent_class(c,{'x':r},config(route_aware_parent_budget=False))=='research'
    assert parent_budget_evidence(r,config())['reasons']==['library_duplicate']
    assert r==before  # Parent-budget policy cannot rewrite fitness or parameter certification.


@pytest.mark.parametrize('bounds,passed,expected', [((.001,.002),True,'research'),
    ((.001,-.001),False,'repair'), ((.001,0.),False,'repair'), ((.001,.002),False,'repair')])
def test_replacement_needs_the_weaker_dual_bound_and_consistent_frozen_pass(bounds,passed,expected):
    r=measured(route='replacement',bounds=bounds,passed=passed)
    assert research_parent_class(candidate('x'),{'x':r},config())==expected
    assert r['training_parameter_stability']['neighbor_absolute_objective_q25']==.8


def test_independent_candidate_has_no_synthetic_increment_requirement():
    r=measured();r['baseline_incremental']={'kind':'independent_discovery'}
    assert research_parent_class(candidate('x'),{'x':r},config())=='research'
    e=parent_budget_evidence(r,config());assert e['increment_status']=='not_required'


def test_neighbor_increment_is_not_mixed_back_into_absolute_parameter_stability():
    r=measured(route='replacement')
    r['training_parameter_stability'].update(all_neighbor_increments_valid=True,
        neighbor_increment_lower_bound_q25=-.01)
    assert research_parent_class(candidate('x'),{'x':r},config())=='research'
    assert parent_budget_evidence(r,config())['increment_status']=='passed'


def test_missing_library_measurements_cannot_be_main_budget_evidence():
    r=measured();r.pop('reference_comparison')
    assert research_parent_class(candidate('x'),{'x':r},config())=='repair'
    assert parent_budget_evidence(r,config())['library_status']=='unverified'
    assert research_parent_class(candidate('x'),{'x':r},config(reference_factor=None,bounded_pareto_progress=False))=='research'


def test_repair_cannot_receive_lifetime_protection_or_bypass_the_quota_as_an_elite():
    c=candidate('x');r=measured(duplicate=True);cfg=config();d={'x':r}
    archive=ExplorationArchive(cfg,d);archive.update([c],0,set(),4)
    assert not archive.needs_opportunity(c,1)
    assert not archive.active(cfg.exploration_candidate_lifetime)
    limit=cfg.research_parent_repair_capacity*cfg.exploration_parent_use_limit
    assert not research_breeding_pool([c],d,cfg,elite_ids={'x'},repair_uses=limit)
    assert research_breeding_pool([c],d,cfg,elite_ids={'x'},repair_uses=0)==[c]


def test_known_risk_and_negative_accounts_remain_excluded():
    r=measured();r['temporal_state']['admission_status']='failed'
    assert research_parent_class(candidate('x'),{'x':r},config())=='excluded'
    r=measured();r['three_day_accounts']['all_costs']['total_return']=-.1
    assert research_parent_class(candidate('x'),{'x':r},config())=='excluded'


def test_main_parent_is_preferred_and_repair_quota_still_resets_per_generation():
    a,b=candidate('main'),candidate('repair',20)
    d={'main':measured(),'repair':measured(route='replacement',bounds=(-.001,-.002),passed=False)}
    cfg=config()
    assert research_breeding_pool([b,a],d,cfg)==[a]
    assert research_breeding_pool([b,a],d,cfg,prefer_research=False)==[a,b]
    limit=cfg.research_parent_repair_capacity*cfg.exploration_parent_use_limit
    assert not research_breeding_pool([b],d,cfg,repair_uses=limit)
    assert research_breeding_pool([b],d,cfg,repair_uses=0)==[b]


def test_a_high_scoring_repair_cannot_remove_main_parent_opportunity_protection():
    a,b=candidate('main'),candidate('duplicate',20)
    duplicate=measured(duplicate=True);duplicate['absolute_quality']=100.
    duplicate['exploration_score'][0]=100.
    d={'main':measured(),'duplicate':duplicate};cfg=config()
    archive=ExplorationArchive(cfg,d);archive.update([a,b],0,set(),8)
    assert archive.needs_opportunity(a,1)
    assert not archive.needs_opportunity(b,1)


def test_frozen_parent_budget_ablation_changes_only_the_parent_eligibility_flag(tmp_path, monkeypatch):
    from dataclasses import asdict
    import hashlib
    import json
    from pathlib import Path
    from Genetic_Algorithm.artifacts import write_artifact, read_verified_manifest
    from Genetic_Algorithm import market_discovery_experiment as pilot
    from Genetic_Algorithm.market_discovery_experiment import load_design
    # Test current configuration behavior in an isolated, explicitly synthetic fixture.
    # Production source/audit commitments remain untouched, and no market outcomes are loaded.
    committed=Path('Genetic_Algorithm/configs/parent_budget_market_pilot_experiment.json')
    original=committed.read_bytes();raw=json.loads(original)
    root=tmp_path/'fixture';folder=root/'Genetic_Algorithm/configs';folder.mkdir(parents=True)
    (folder/raw['base_config']).write_bytes((Path('Genetic_Algorithm/configs')/raw['base_config']).read_bytes())
    for name in raw['engine_hashes']:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(Path(name).read_bytes())
        raw['engine_hashes'][name]=hashlib.sha256(target.read_bytes()).hexdigest()
    source=folder/raw['source_audit']
    write_artifact(source,{'kind':'frozen_market_failure_audit_v1','rows':[{} for _ in range(10)],
        'uses_2026':False,'search_engine_modified':False,'synthetic_test_fixture':True},immutable=True)
    raw['source_audit_sha256']=read_verified_manifest(source)['sha256']
    design_path=tmp_path/'current_design.json';design_path.write_text(json.dumps(raw))
    monkeypatch.setattr(pilot,'__file__',str(root/'Genetic_Algorithm/market_discovery_experiment.py'))
    design,base,configs,audit=load_design(design_path)
    assert committed.read_bytes()==original
    assert len(configs)==10 and design['seeds']==[32001,32002,32003]
    assert len(audit['rows'])==10 and audit['synthetic_test_fixture']
    for seed in design['seeds']:
        old=asdict(configs[f'genetic_parent_legacy_s{seed}']);new=asdict(configs[f'genetic_parent_strict_s{seed}'])
        assert {k for k in old if old[k]!=new[k]}=={'route_aware_parent_budget'}
        assert old['route_aware_parent_budget'] is False and new['route_aware_parent_budget'] is True
        assert new['pair_discovery_budget_fraction']==.2 and new['research_cycle_budget_fraction']==.35
        assert new['search_backtest_budget']==512 and new['return_correlation_limit']==.6
        assert new['research_stage_plan']['independent_end']=='2025-12-31'


def test_strict_policy_with_no_main_parent_still_runs_later_discovery_batches(monkeypatch):
    import test_frontier_decision_budget as fixture
    def cfg(**changes):
        base=config(reference_factor=None,bounded_pareto_progress=False,
            research_stage_plan=None,pending_state_validation_limit=0,
            complete_state_coverage_preflight=False,
            pair_discovery_budget_fraction=0.,research_cycle_budget_fraction=0.,search_space='daily')
        return replace(base,**changes)
    monkeypatch.setattr(fixture,'cfg',cfg)
    result,calls,_,_=fixture.simulated(monkeypatch,feedback_batch_size=1)
    assert max(g['generation'] for g in result.generation_log)==2
    assert result.research_diagnostics['scheduled_discovery']['empty_batch_count']>0
    assert result.research_diagnostics['parent_pool_policy']['route_aware_parent_budget'] is True
    budget=result.research_diagnostics['backtest_budget']
    assert budget['actual_calls']==len(calls)
    assert budget['used']<=240 and budget['actual_calls']==budget['used']+budget['preparation_used']
    assert not result.candidates


@pytest.mark.parametrize('changes',[{'route_aware_parent_budget':1},{'scheduled_discovery_continuation':False},
    {'separate_research_parent_pools':False},{'route_aware_variation_feedback':False},{'search_strategy':'random'}])
def test_invalid_policy_configuration_is_rejected(changes):
    with pytest.raises((TypeError,ValueError)):config(**changes)
