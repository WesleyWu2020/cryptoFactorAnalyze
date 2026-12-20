import json
from dataclasses import asdict
from types import SimpleNamespace
from pathlib import Path
import pytest
from scripts.run_ga_warm_training import PhysicalGuard,FrozenScopeViolation,check_preparation,preparation_payload,verified_parent
from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.preparation_reuse_experiment import value_digest,canonical,experiment_config


def budget(**overrides):
    data={'used':0,'preparation_used':0,'preparing':False}
    data.update(overrides)
    result=SimpleNamespace(**data)
    result.report=lambda:{'preparation_bundle_reuse':{'hits':3,'misses':0,'stores':0}}
    return result


def sample():
    return SimpleNamespace(baseline_evidence={'ready':True,'fixed_ids':{'a'}},fitness_diagnostics={'a':{'passed':True,'score':1.}},
        selection_evidence={},reference_evidence={})


def test_no_physical_preparation_or_unverified_search_and_cap():
    guard=PhysicalGuard(2)
    with pytest.raises(FrozenScopeViolation,match='preparation'):guard.before(budget(preparing=True))
    with pytest.raises(FrozenScopeViolation,match='before preparation'):guard.before(budget())
    assert guard.calls==0
    guard.preparation_verified=True
    guard.before(budget());guard.before(budget())
    with pytest.raises(FrozenScopeViolation,match='cap exceeded'):guard.before(budget())
    assert guard.calls==2


def test_checkpoint_requires_equal_evidence_and_full_cache_hits():
    data=sample();b=budget();expected=value_digest(preparation_payload(data),economic=True)
    assert check_preparation(data,b,expected)==expected
    data.fitness_diagnostics['a']['passed']=False
    with pytest.raises(FrozenScopeViolation,match='evidence differs'):check_preparation(data,b,expected)
    data=sample();b.report=lambda:{'preparation_bundle_reuse':{'hits':3,'misses':1,'stores':0}}
    with pytest.raises(FrozenScopeViolation,match='without misses'):check_preparation(data,b,expected)


@pytest.mark.parametrize('change',[{'used':1},{'preparation_used':1}])
def test_checkpoint_rejects_any_prior_charge(change):
    data=sample();expected=value_digest(preparation_payload(data),economic=True)
    with pytest.raises(FrozenScopeViolation,match='consumed calls'):check_preparation(data,budget(**change),expected)


def test_operational_metadata_does_not_relax_economic_gates():
    a=sample();expected=value_digest(preparation_payload(a),economic=True)
    a.fitness_diagnostics['a']['account_observability']={'physical_call_delta':0}
    a.fitness_diagnostics['a']['training_backtest_calls']=0
    assert check_preparation(a,budget(),expected)==expected
    a.fitness_diagnostics['a']['score']=.99
    with pytest.raises(FrozenScopeViolation):check_preparation(a,budget(),expected)


def test_config_is_json_native_and_preserves_training_contract():
    root=Path(__file__).resolve().parents[2]
    cfg=experiment_config(root);current=canonical(asdict(cfg))
    assert current==json.loads(json.dumps(current))
    assert cfg.search_backtest_budget==128 and cfg.seed==42001
    assert cfg.hold_days==3 and cfg.n_groups==5
    assert cfg.research_stage_plan.scoring_end=='2025-06-30'


def test_short_search_rejects_proof_from_a_different_preparation_run(tmp_path):
    design = tmp_path / 'design.json'
    write_artifact(design, {'kind': 'ga_preparation_cold_warm_v1'}, immutable=True)
    write_artifact(tmp_path / 'verification.json', {
        'status': 'passed', 'warm_calls': 0, 'design_sha256': '0' * 64,
    }, immutable=True)
    with pytest.raises(ValueError, match='verified preparation-only parent required'):
        verified_parent(tmp_path, short_search=True)
