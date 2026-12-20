from dataclasses import asdict,replace

import numpy as np
import pytest

from Genetic_Algorithm.diagnostic_controls import (SyntheticControlSpec,make_synthetic_stage,oracle_tree,
    cutoff_consistency,PURE_FIELDS,PURE_CONTROL_VERSION,_symmetric_log_compensation)
from Genetic_Algorithm.diagnostic_experiment import load_design,synthetic_control_cases
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.evolution import _semantic_valid
from Genetic_Algorithm.search_budget import BacktestBudget,ResearchCycleBudget,research_cycle
from test_synthetic_regime_world import template


def test_pure_interaction_conditional_signal_gross_means_are_exactly_one():
    grid=(2*np.arange(1,51)-51)/50
    signal=3*grid[:,None]*grid[None,:]
    for strength in (0.,.003,.01,.02):
        gross=np.exp(strength*signal-_symmetric_log_compensation(strength*signal))
        np.testing.assert_allclose(gross.mean(axis=0),1.,rtol=0,atol=1e-15)
        np.testing.assert_allclose(gross.mean(axis=1),1.,rtol=0,atol=1e-15)


@pytest.mark.parametrize('kind',['path_simple','pure_path_interaction'])
def test_new_world_is_legal_causal_nonconstant_and_unchanged_at_cutoff(kind):
    spec=SyntheticControlSpec(21001,.01,signal_kind=kind,state_schedule='independent_periodic_v1')
    world=make_synthetic_stage(template(),spec)
    d,c=load_design('Genetic_Algorithm/configs/discovery_cycles_experiment.json')
    cfg=next(cfg for _,cfg,s in synthetic_control_cases(c,d) if s.signal_kind==kind)
    _semantic_valid(oracle_tree(spec),cfg)
    f=evaluate_tree(oracle_tree(spec),world.features,world.eligible)
    assert world.audit['control_version']==PURE_CONTROL_VERSION
    assert f.notna().all().all() and f.nunique(axis=1).median()>5
    check=cutoff_consistency(template(),spec,'2025-03-31')
    assert check['passed'] and check['max_abs_diff']==0 and check['oracle_max_abs_diff']==0
    if kind=='pure_path_interaction':
        assert world.audit['identifiability']['conditional_signal_gross_mean_given_either_component']==1.


def test_simple_and_pure_worlds_share_exogenous_inputs_but_not_returns():
    worlds=[make_synthetic_stage(template(),SyntheticControlSpec(21001,.01,signal_kind=k,
        state_schedule='independent_periodic_v1')) for k in ('path_simple','pure_path_interaction')]
    for field in PURE_FIELDS:
        np.testing.assert_array_equal(worlds[0].features[field],worlds[1].features[field])
    assert not worlds[0].opens.equals(worlds[1].opens)


def test_discovery_comparison_freezes_108_tasks_and_only_cycle_switch_differs():
    d,c=load_design('Genetic_Algorithm/configs/discovery_cycles_experiment.json');cases=synthetic_control_cases(c,d)
    assert d['synthetic_only'] and len(cases)==108
    assert len({n for n,_,_ in cases})==108
    for i in range(0,len(cases),4):
        fixed,random,old,new=cases[i:i+4]
        assert fixed[1].search_strategy=='baseline' and random[1].search_strategy=='random'
        assert old[2]==new[2]==fixed[2]==random[2]
        a,b=asdict(old[1]),asdict(new[1])
        assert {k for k in a if a[k]!=b[k]}=={'research_cycle_budget_fraction'}
        assert b['research_cycle_budget_fraction']==.35
        assert b['training_min_state_days']==45 and b['temporal_state_min_days']==30


def test_reservation_counts_real_calls_and_releases_unused_without_fake_credit():
    b=BacktestBudget(object(),100);c=ResearchCycleBudget(b,.35);c.active=True
    assert c.reserve('child',20)
    assert not c.reserve('other',20)
    with research_cycle(c,'child'):
        for _ in range(7):b.charge()
    assert b.used==7 and c.spent==7 and c.held==13
    c.finish('child','invalid_or_position_alias')
    assert c.held==0 and c.outcomes['child']['actual_calls']==7
    assert c.reserve('next',20)
    assert not c.reserve('child',1)
    assert not c.report()['research_credit_is_certification']


def test_whole_cohort_must_fit_actual_remaining_budget():
    b=BacktestBudget(object(),100,used=92);c=ResearchCycleBudget(b,.35)
    assert not c.reserve('child',10)
    assert c.reserve('small',8)
    assert not c.can_spend_unreserved(1)


def test_independent_random_floor_precedes_another_reserved_cycle():
    b=BacktestBudget(object(),100,used=20);c=ResearchCycleBudget(b,.35);c.active=True
    assert not c.due()
    b.calls_by_category['random_exploration']=4
    assert c.due()
    c.active=False
    assert not c.due()


@pytest.mark.parametrize('fraction',[-.1,.7,True,float('nan')])
def test_invalid_reserve_share_rejected(fraction):
    _,c=load_design('Genetic_Algorithm/configs/discovery_cycles_experiment.json')
    with pytest.raises(ValueError):replace(c,research_cycle_budget_fraction=fraction)


def test_symmetric_control_is_reachable_without_seeding_oracle():
    from Genetic_Algorithm.evolution import _random_tree,symmetric_roles
    d,c=load_design('Genetic_Algorithm/configs/discovery_cycles_experiment.json')
    cfg=next(cfg for _,cfg,s in synthetic_control_cases(c,d) if s.signal_kind=='pure_path_interaction')
    rng=np.random.default_rng(61)
    draws=[_random_tree(rng,cfg) for _ in range(300)]
    assert any(symmetric_roles(t) for t in draws)
    assert not cfg.initial_trees
    old=replace(cfg,symmetric_interaction_templates=False)
    with pytest.raises(ValueError,match='constrained economic templates'):
        _semantic_valid(oracle_tree(SyntheticControlSpec(1,.01,signal_kind='pure_path_interaction')),old)


def test_cycle_overrun_fails_closed_instead_of_hiding_extra_work():
    b=BacktestBudget(object(),100);c=ResearchCycleBudget(b,.35)
    assert c.reserve('x',2)
    with pytest.raises(RuntimeError,match='whole-cohort'):
        with research_cycle(c,'x'):
            for _ in range(3):b.charge()
    assert b.used==3  # measured; cannot pretend only the estimate was spent
