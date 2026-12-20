"""Parameter platforms guide bounded training exploration and legal edits."""
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.evolution import _variation, legal_edits, search
from Genetic_Algorithm.research import (ExplorationArchive, VariationFeedback, exploration_platform,
    exploration_vector, exploration_parent, exploration_pareto_ranks)
from test_incremental_opportunities import cfg as previous_config, candidate, evidence
from test_baseline_evidence import panel


def cfg(**overrides):
    defaults = dict(exploration_robust_selection=True, diagnostic_variation=True)
    defaults.update(overrides)
    return previous_config(**defaults)


def platform(quality=1., delta=.001, *, q25=.8, delta25=.0008, fraction=1., checked=True):
    r=evidence(quality,delta)
    r.update(score=[quality,0.,-2],profile={'factor_direction':1,'fee_rate':.0005},
             exploration_accounting_period={'start':'2024-04-03','end':'2024-12-29'},
             accounting_fingerprint='training-only')
    if checked:
        r['training_parameter_stability']={
            'applicable':True,'neighbor_absolute_objective_q25':q25,
            'all_absolute_neighbors_valid':q25 is not None,
            'absolute_positive_fraction':fraction,
            'neighbor_increment_lower_bound_q25':delta25,
            'all_neighbor_increments_valid':delta25 is not None}
    return r


def test_platform_uses_absolute_quality_and_the_weaker_neighbor_delta():
    c=cfg();r=platform(3.,.01,q25=.2,delta25=-.001)
    r['score']=[0.,0.,-2]  # admission clipping cannot invent zero absolute quality
    result=exploration_platform(r,c)
    assert result=={'status':'passed','quality':.2,'delta':-.001}
    assert exploration_vector(candidate('x'),{'x':r},c)[2]==(.2,-.001,.001)


def test_known_parameter_peak_is_not_protected_and_cannot_beat_steady_parent():
    c=cfg(population=4);peak,steady=candidate('peak'),candidate('steady',20)
    d={'peak':platform(10.,.01,q25=-1.,fraction=.5),'steady':platform()}
    archive=ExplorationArchive(c,d);archive.update([peak,steady],0,set(),4)
    assert not archive.needs_opportunity(peak,1)
    assert archive.needs_opportunity(steady,1)
    assert archive.active(2)==[steady]
    rng=np.random.default_rng(9)
    assert all(exploration_parent([peak,steady],d,c,rng,archive=archive,generation=1)==steady for _ in range(20))


def test_pending_and_incomplete_evidence_never_gain_protection_or_zero_delta():
    c=cfg();p=candidate('x');r=platform(100.,checked=False)
    a=ExplorationArchive(c,{'x':r});a.update([p],0,set(),2)
    assert not a.needs_opportunity(p,1)
    r.update(platform(100.,q25=None,delta25=None))
    measured=exploration_platform(r,c)
    assert measured['status']=='failed' and measured['quality'] is None and measured['delta'] is None
    assert not a.active(2)


def test_repair_capacity_applies_to_archive_and_returned_parent_pool():
    c=cfg(population=8,exploration_niche_capacity=8,exploration_repair_capacity=2)
    items=[candidate(str(i),10+i) for i in range(6)]
    d={i.expression_id:platform(quality=10.,q25=-1.) for i in items}
    a=ExplorationArchive(c,d)
    assert len(a.update(items,0,set(),8))==len(a.entries)==2
    assert not a.active(2)


def test_opportunity_priority_cannot_promote_a_dominated_parent():
    c=cfg(population=4);weak,strong=candidate('weak'),candidate('strong',20)
    d={'weak':platform(.4,.0002,q25=.3,delta25=.0001),
       'strong':platform(2.,.002,q25=1.,delta25=.001)}
    a=ExplorationArchive(c,d);a.update([weak,strong],0,set(),4)
    a.contributions['strong']=10
    rng=np.random.default_rng(7)
    assert all(exploration_parent([weak,strong],d,c,rng,archive=a,generation=1)==strong for _ in range(40))


def test_opportunity_priority_still_helps_nondominated_peers():
    c=cfg();a,b=candidate('a'),candidate('b',20)
    d={'a':platform(2.,.001,q25=1.,delta25=.0005),
       'b':platform(1.,.003,q25=.5,delta25=.002)}
    archive=ExplorationArchive(c,d);archive.update([a,b],0,set(),4)
    archive.contributions['a']=3
    assert exploration_parent([a,b],d,c,np.random.default_rng(7),archive=archive,generation=1)==b


def test_parameter_free_checked_structures_are_not_misclassified_as_pending():
    c=cfg();r=platform();r['training_parameter_stability']={'applicable':False}
    assert exploration_platform(r,c)['status']=='not_applicable'


def test_diagnostic_edit_filters_cache_and_within_generation_duplicates_and_keeps_floor():
    c=cfg(search_space='daily');parent=Node('rolling_mean_available',(Node('taker_base_ratio'),),window=20)
    edits=legal_edits(parent,c);excluded={expression_hash(t) for t in edits.get('window',[])}
    feedback=VariationFeedback(c);rng=np.random.default_rng(49)
    for _ in range(12):
        detail={};child=_variation(parent,parent,rng,c,Counter(),detail,guidance={
            'exclude_ids':excluded,'failure_type':'redundancy','feedback':feedback})
        assert expression_hash(child) not in excluded
        assert 'window' not in detail['available_operations']
        probabilities=detail['operation_probabilities']
        assert sum(probabilities.values())==pytest.approx(1.)
        assert min(probabilities.values())>=c.diagnostic_variation_floor/len(probabilities)
        excluded.add(expression_hash(child))


def test_diagnostic_priors_reduce_window_edits_for_redundancy_and_parameter_failures():
    feedback=VariationFeedback(cfg())
    assert feedback.multipliers('redundancy',['window','field'])['window'] < feedback.multipliers('redundancy',['window','field'])['field']
    assert feedback.multipliers('parameter',['window','prune'])['window'] < feedback.multipliers('parameter',['window','prune'])['prune']


def row(child='child',**changes):
    value={'child':child,'parents':['parent'],'operation':'field','failure_type':'redundancy',
           'first_evaluation':True,'effective_offspring':True}
    return dict(value,**changes)


def test_feedback_waits_for_parameter_evidence_and_ignores_repeated_cache_hits():
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    d={'parent':platform(),'child':platform(2.,q25=1.5,checked=False)}
    feedback.observe([row()],d)
    assert feedback.report()['pending_outcomes']==1
    assert not feedback.report()['records']
    d['child']=platform(2.,q25=1.5)
    feedback.observe([],d)
    rec=feedback.report()['records'][0]
    assert rec['measured']==1 and rec['robust_improvements']==1 and rec['productive']==1
    feedback.observe([row(),row('cached',first_evaluation=False)],d)
    assert feedback.report()['records'][0]['measured']==1


@pytest.mark.parametrize('difference',['profile','exploration_accounting_period','accounting_fingerprint'])
def test_feedback_does_not_reward_incomparable_costs_directions_or_dates(difference):
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    d={'parent':platform(),'child':platform(2.,q25=1.5)}
    d['child'][difference]='different'
    feedback.observe([row()],d)
    record=feedback.report()['records'][0]
    assert record['incomparable']==1 and not record.get('productive')


def test_feedback_requires_same_anchor_and_measured_library_novelty_for_increment_success():
    c=cfg(reference_factor='GP_Factor');feedback=VariationFeedback(c)
    d={'parent':platform(2.,q25=1.5),'child':platform(1.,q25=.8)}
    d['child']['reference_comparison']={'comparisons':[{'too_similar':False}]}
    d['child']['baseline_incremental']['comparison_spec']={'anchor_id':'different'}
    feedback.observe([row()],d)
    rec=feedback.report()['records'][0]
    assert rec['incremental_novel_successes']==0 and rec['productive']==0


def test_same_position_alias_does_not_receive_productive_credit():
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    d={'parent':platform(),'child':platform(2.,q25=1.5)}
    feedback.observe([row(effective_offspring=False)],d)
    assert feedback.report()['records'][0]['productive']==0


def test_measured_feedback_adjusts_weights_only_after_minimum_trials():
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    before=feedback.multipliers('quality',['field'])['field']
    d={'parent':platform()}
    for i in range(4):
        name=f'bad-{i}';d[name]=platform(.5,q25=.2)
        feedback.observe([row(name,failure_type='quality')],d)
        if i<3:assert feedback.multipliers('quality',['field'])['field']==before
    assert feedback.multipliers('quality',['field'])['field']<before


def test_nonpositive_base_is_observed_failure_without_fabricating_parameter_score():
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    d={'parent':platform(checked=False),'child':platform(-1.,checked=False)}
    feedback.observe([row()],d)
    assert feedback.report()['pending_outcomes']==0
    assert feedback.report()['outcomes'][0]['status']=='nonpositive_base_upper_bound'
    assert 'training_parameter_stability' not in d['child']


def test_measured_child_above_parent_upper_bound_proves_improvement_without_replay():
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    d={'parent':platform(-1.,checked=False),'child':platform(2.,q25=1.5)}
    feedback.observe([row()],d)
    outcome=feedback.report()['outcomes'][0]
    assert outcome['productive'] and outcome['robust_improved']
    assert outcome['parent_quality_basis']=='conservative_base_upper_bounds'


def test_failed_child_platform_is_observed_without_waiting_for_parent_check():
    c=cfg(reference_factor=None);feedback=VariationFeedback(c)
    d={'parent':platform(checked=False),'child':platform(2.,q25=-1.,fraction=.5)}
    feedback.observe([row()],d)
    assert feedback.report()['pending_outcomes']==0
    assert feedback.report()['outcomes'][0]['status']=='parameter_platform_failed'


def test_redundancy_repair_does_not_reward_quality_improvement_that_remains_duplicate():
    c=cfg(reference_factor='GP_Factor');feedback=VariationFeedback(c)
    d={'parent':platform(),'child':platform(2.,q25=1.5)}
    d['child']['reference_comparison']={'comparisons':[{'too_similar':True}]}
    feedback.observe([row()],d)
    rec=feedback.report()['records'][0]
    assert rec['robust_improvements']==1 and rec['productive']==0


def test_low_correlation_positive_increment_can_reward_nondominated_tradeoff():
    c=cfg(reference_factor='GP_Factor');feedback=VariationFeedback(c)
    d={'parent':platform(2.,q25=1.5),'child':platform(1.,q25=.8)}
    for value in d.values():value['baseline_incremental']['comparison_spec']={'anchor_id':'fixed','accounting_period':'frozen'}
    d['child']['reference_comparison']={'comparisons':[{'too_similar':False}]}
    feedback.observe([row()],d)
    r=feedback.report()['records'][0]
    assert r['robust_improvements']==0 and r['incremental_novel_successes']==r['productive']==1


def test_neighbor_absolute_quality_is_not_erased_by_failed_paired_increment(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf, temporal
    from Genetic_Algorithm.daily_intraday import evaluator
    from Genetic_Algorithm.baselines import incremental_objective
    from test_incremental_opportunities import bank
    c=cfg();data,anchor,returns=bank(c)
    tree=Node('rolling_mean_available',(anchor,),window=20)
    dual={k:{'returns':returns-.001} for k in ['all_costs','trading_net']}
    _,_,initial=incremental_objective(tree,returns-.001,data,c,(2.,1.,-2),dual=dual,direction=1)
    data.fitness_diagnostics[expression_hash(tree)]={'baseline_incremental':initial}
    metrics={'total_return':.1,'sharpe':2.}
    monkeypatch.setattr(evaluator,'evaluate_tree',lambda *a,**kw:data.opens)
    monkeypatch.setattr(cf,'evaluate_cost_window',lambda *a,**kw:(metrics,returns-.001))
    monkeypatch.setattr(cf,'evaluate_dual_window',lambda *a,**kw:dual)
    monkeypatch.setattr(cf,'training_net_stability',lambda *a:{'quarters':{'Q':metrics}})
    monkeypatch.setattr(cf,'aggregate_cost_score',lambda *a,**kw:((2.,1.,-2),()))
    monkeypatch.setattr(temporal,'temporal_state_evidence',lambda *a:{'score':.001})
    data.baseline_evidence['temporal_context']={}
    result=cf.training_parameter_stability(tree,1,data,c,metrics)
    assert result['neighbor_objective_q25']==0.
    assert result['neighbor_absolute_objective_q25']==2.
    assert result['absolute_positive_fraction']==1. and result['positive_fraction']==0.
    assert result['neighbor_increment_lower_bound_q25']==pytest.approx(-.001)


def test_budgeted_search_checks_ineligible_parents_without_admitting_them(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf
    calls=[];checks=[]
    def evaluate(tree,data,labels,c):
        identifier=expression_hash(tree);calls.append(identifier)
        r=platform(1.,checked=False)
        r['baseline_incremental']['kind']='fixed_baseline' if identifier in data.baseline_evidence['fixed_ids'] else 'incremental_child'
        r.update(position_membership_id=identifier,scoring_period={'total_return':.1,'sharpe':1.})
        data.fitness_diagnostics[identifier]=r
        return {'score':(0.,0.,-node_count(tree)),'eligible':False,'reasons':('quality',),'values':data.opens,'direction':1}
    def check(tree,*args):
        from Genetic_Algorithm.incremental import neighboring_trees
        checks.append(expression_hash(tree))
        count=len(neighboring_trees(tree,.2))
        return {**platform()['training_parameter_stability'],'applicable':bool(count),'variant_count':count,'backtest_count':2*count,
                'penalty_units':0.,'neighbor_objective_q25':.8,'all_neighbors_valid':True,
                'positive_fraction':1.,'neighbor_temporal_q25':.001}
    monkeypatch.setattr(cf,'training_parameter_stability',check)
    c=cfg(population=6,generations=12,search_space='daily',search_evaluation_budget=32,
          exploration_parameter_backtest_budget=8,exploration_parameter_check_top_k=2,
          evaluate_candidate=evaluate)
    first=search(panel(),c)
    assert not first.candidates and first.evaluations==len(calls)==32
    assert checks and len(checks)==len(set(checks))
    assert first.research_diagnostics['exploration_policy']['exploration_parameter_backtests']<=8
    assert first.research_diagnostics['baseline_search']['log'].get('exploration_parameter_checks',0)>0
    lineage=[r for g in first.generation_log for r in g.get('variation_lineage',[])]
    assert all(not r['cached_before_proposal'] for r in lineage)
    assert all('operation_probabilities' in r for r in lineage)
    second=search(panel(),c)
    assert first.generation_log==second.generation_log


def test_three_modes_use_identical_actual_base_budgets_and_preserve_admission(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf
    from Genetic_Algorithm.incremental import neighboring_trees
    calls=[]
    def evaluate(tree,data,labels,c):
        identifier=expression_hash(tree);calls.append(identifier)
        quality=.1+int(identifier[:4],16)/65536
        r=platform(quality,.001,checked=False)
        r['baseline_incremental']['kind']='fixed_baseline' if identifier in data.baseline_evidence['fixed_ids'] else 'incremental_child'
        r.update(position_membership_id=identifier,scoring_period={'total_return':.1,'sharpe':1.})
        data.fitness_diagnostics[identifier]=r
        return {'score':(0.,0.,-node_count(tree)),'eligible':False,'reasons':('quality',),'values':data.opens,'direction':1}
    def check(tree,direction,data,c,metrics):
        quality=data.fitness_diagnostics[expression_hash(tree)]['exploration_score'][0]
        count=len(neighboring_trees(tree,c.parameter_perturbation));lower=quality-.4
        fraction=1. if lower>0 else .5
        return {**platform(q25=lower,fraction=fraction)['training_parameter_stability'],
                'applicable':bool(count),'variant_count':count,'backtest_count':count*2,
                'penalty_units':0.,'neighbor_objective_q25':lower,'all_neighbors_valid':True,
                'positive_fraction':fraction,'neighbor_temporal_q25':.001}
    monkeypatch.setattr(cf,'training_parameter_stability',check)
    base=cfg(population=6,generations=16,search_space='daily',search_evaluation_budget=32,
             evaluate_candidate=evaluate)
    outcomes=[]
    for robust,diagnostic in [(False,False),(True,False),(True,True)]:
        calls.clear()
        result=search(panel(),replace(base,exploration_robust_selection=robust,diagnostic_variation=diagnostic))
        assert result.evaluations==len(calls)==32 and not result.candidates
        outcomes.append(result)
    assert all(r.generation_log[-1]['evaluation_budget_exhausted'] for r in outcomes)


@pytest.mark.parametrize('changes',[{'exploration_robust_selection':False},{'diagnostic_variation_floor':0.},
    {'exploration_parameter_backtest_budget':True},{'exploration_parameter_check_top_k':0},
    {'exploration_repair_capacity':0},{'diagnostic_variation_min_trials':0},
    {'parameter_plateau_fitness':False}])
def test_invalid_config_rejected(changes):
    with pytest.raises((TypeError,ValueError)):
        cfg(**changes)
