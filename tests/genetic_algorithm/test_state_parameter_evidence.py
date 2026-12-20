"""Separate missing-state evidence, actual losses and parameter/route decisions."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.cost_fitness import cross_regime_evidence, regime_coverage, training_regime_check


def states(high=41):
    dates = pd.date_range('2024-04-01', periods=180)
    x = pd.Series(np.r_[np.zeros(len(dates)-high), np.ones(high)], index=dates)
    context = {'states': {k: x.copy() for k in ('volatility', 'beta', 'liquidity')},
               'thresholds': {k: .5 for k in ('volatility', 'beta', 'liquidity')}, 'styles': {}}
    return dates, context


def dual(dates, value=.001):
    r = pd.Series(value, index=dates)
    return {'all_costs': {'returns': r, 'positions': None}, 'trading_net': {'returns': r.copy(), 'positions': None}}


def test_preflight_does_not_move_thresholds_or_inherit_quarter_minimum():
    dates, context = states()
    cfg = SearchConfig(min_quarter_days=10, training_min_state_days=45)
    before = dict(context['thresholds'])
    coverage = regime_coverage(context, dates, cfg.training_min_state_days)
    assert coverage['groups']['liquidity_high'] == {'days': 41, 'required_days': 45, 'status': 'unverified'}
    assert not coverage['full_state_coverage']
    assert context['thresholds'] == before


@pytest.mark.parametrize('high,value,status', [(41,.001,'unverified'), (60,.001,'passed'), (60,-.01,'failed'), (41,-.01,'failed')])
def test_three_states_keep_missing_evidence_separate_from_observed_losses(high, value, status):
    dates, context = states(high)
    result = cross_regime_evidence(dual(dates,value), SimpleNamespace(), SearchConfig(), context,
                                  start=dates[0], min_days=45, tri_state=True)
    assert result['status'] == status
    assert result['passed'] == (status == 'passed')
    if status == 'unverified':
        assert result['observed_passed'] and result['unverified_states']


def test_legacy_explicit_strict_mode_still_raises_for_short_state():
    dates, context = states()
    with pytest.raises(ValueError, match='insufficient'):
        cross_regime_evidence(dual(dates), SimpleNamespace(), SearchConfig(), context, start=dates[0])


def test_shared_check_marks_partial_evidence_research_only():
    dates, context = states()
    data = SimpleNamespace(stage=SimpleNamespace(start=pd.Timestamp('2024-01-01'), end=dates[-1]))
    result = training_regime_check(None, data, SearchConfig(), 1, context, dual=dual(dates))
    assert result['status'] == 'unverified' and result['research_only']
    assert not result['passed']
    result = training_regime_check(None, data, SearchConfig(), 1, context, dual=dual(dates,-.01))
    assert result['status'] == 'failed' and not result['research_only']


def test_unverified_archive_has_its_own_capacity_and_does_not_retain_failed_states():
    from Genetic_Algorithm.evolution import Candidate
    from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
    from Genetic_Algorithm.research import ExplorationArchive
    from test_baseline_evidence import config
    cfg = config(state_evidence_selection=True, state_evidence_exploration_capacity=1,
                 exploration_niches=True, exploration_niche_capacity=10, legal_variation=True,
                 structured_mutation=True, semantic_generation=True)
    items=[]; records={}
    for i, status in enumerate(['unverified','unverified','failed']):
        tree=Node('rolling_mean_available',(Node('return_1d'),),window=(10,20,40)[i])
        c=Candidate(tree,expression_hash(tree),(3.-i,1.,-2),False,(),1);items.append(c)
        records[c.expression_id]={'exploration_score': list(c.score),
            'cross_regime_selection': {'status': status,'research_only': status=='unverified'}}
    archive=ExplorationArchive(cfg, records)
    selected=archive.update(items,0,set(),5)
    assert len(selected)==1
    assert records[selected[0].expression_id]['cross_regime_selection']['status']=='unverified'
    assert len(archive.entries)==1


@pytest.mark.parametrize('changes', [{'training_min_state_days':0}, {'state_evidence_selection':1},
                                   {'state_evidence_exploration_capacity':0}])
def test_configuration_rejects_invalid_state_policy(changes):
    with pytest.raises((ValueError,TypeError)):
        SearchConfig(**changes)


def policy_config(**changes):
    from Genetic_Algorithm.config import load_config
    return replace(load_config('Genetic_Algorithm/configs/absolute_parameter_3d_library.json'), **changes)


def test_absolute_parameter_admission_does_not_mislabel_negative_delta_as_unstable_profit():
    from Genetic_Algorithm.cost_fitness import parameter_admission
    evidence={'applicable':True, 'penalty_units':1., 'positive_fraction':0.,
              'all_neighbors_valid':True, 'neighbor_objective_q25':0.,
              'absolute_positive_fraction':1., 'all_absolute_neighbors_valid':True,
              'neighbor_absolute_objective_q25':1.2, 'neighbor_increment_lower_bound_q25':-.001}
    score, eligible, reasons=parameter_admission((2.,1.,-3),True,(),dict(evidence),policy_config())
    assert score[0]==1.2 and eligible and not reasons
    _, eligible, reasons=parameter_admission((2.,1.,-3),True,(),dict(evidence),
                                           policy_config(separate_parameter_evidence=False))
    assert not eligible and reasons
    bad=dict(evidence, absolute_positive_fraction=.5)
    assert not parameter_admission((2.,1.,-3),True,(),bad,policy_config())[1]
    assert not parameter_admission((2.,1.,-3),False,('negative trading net',),dict(evidence),policy_config())[1]


def behavioral_accounts(*, same=True):
    dates=pd.date_range('2024-04-01',periods=200)
    rng=np.random.default_rng(27)
    baseline=pd.Series(rng.normal(.002,.01,len(dates)),index=dates)
    novel=pd.Series(rng.normal(.002,.01,len(dates)),index=dates)
    base_positions=pd.DataFrame(np.tile([1.,-1.,0.,0.],(len(dates),1)),index=dates,columns=list('ABCD'))
    positions=base_positions.copy() if same else base_positions.iloc[:,::-1].set_axis(base_positions.columns,axis=1)
    r=baseline.copy() if same else novel
    bank={'ready':True,'fixed_ids':{'fixed'},'comparison_accounts':{'fixed':{
        'returns':baseline,'trading_returns':baseline+.0001,'positions':base_positions}}}
    data=SimpleNamespace(baseline_evidence=bank)
    candidate_dual={k:{'returns':r + (0 if k=='all_costs' else .0001),'positions':positions}
                    for k in ('all_costs','trading_net')}
    return data,candidate_dual


@pytest.mark.parametrize('same,expected', [(True,'replacement'),(False,'independent')])
def test_route_uses_actual_accounts_and_positions_not_names(same,expected):
    from Genetic_Algorithm.baselines import qualification_evidence, requires_increment
    from Genetic_Algorithm.daily_intraday.expression import Node
    data,account=behavioral_accounts(same=same)
    result=qualification_evidence(Node('body_relative'),account,data,policy_config(),{'anchor':{'expression_id':'fixed'}})
    assert result['route']==expected and result['status']=='frozen'
    assert requires_increment({'qualification':result,'anchor':{'expression_id':'fixed'}})==same
    assert len(result['comparisons'])==2 and result['training_only']


def test_route_fails_closed_on_missing_positions_dates_or_bank():
    from Genetic_Algorithm.baselines import qualification_evidence
    from Genetic_Algorithm.daily_intraday.expression import Node
    for problem in ['positions','dates','bank']:
        data,account=behavioral_accounts(same=False)
        if problem=='positions': data.baseline_evidence['comparison_accounts']['fixed']['positions']=None
        elif problem=='dates': account['all_costs']['returns']=account['all_costs']['returns'].iloc[1:]
        else: data.baseline_evidence['comparison_accounts']={}
        with pytest.raises(ValueError):
            qualification_evidence(Node('return_1d'),account,data,policy_config(),{})


def test_holding_overlap_alone_forces_replacement_even_when_returns_are_uncorrelated():
    from Genetic_Algorithm.baselines import qualification_evidence
    from Genetic_Algorithm.daily_intraday.expression import Node
    data,account=behavioral_accounts(same=False)
    for a in account.values(): a['positions']=data.baseline_evidence['comparison_accounts']['fixed']['positions']
    assert qualification_evidence(Node('volume_relative_20'),account,data,policy_config(),{'anchor':{'expression_id':'fixed'}})['route']=='replacement'


def test_frozen_increment_requirement_cannot_be_changed_by_a_pass_flag():
    from Genetic_Algorithm.baselines import requires_increment
    assert requires_increment({'anchor':{'expression_id':'x'}})  # historical bank
    with pytest.raises(ValueError,match='conflicts'):
        requires_increment({'anchor':{'expression_id':'x'},'qualification':{
            'route':'replacement','status':'frozen','increment_required':False}})


def test_parameter_ablation_is_paired_and_keeps_costs_states_and_budget_fixed():
    from dataclasses import asdict
    from Genetic_Algorithm.diagnostic_experiment import load_design,comparison_configs
    design,base=load_design('Genetic_Algorithm/configs/parameter_evidence_ablation.json')
    configs=comparison_configs(base,design)
    assert base.state_evidence_selection and not base.separate_parameter_evidence
    assert len(configs)==13
    for name,cfg in configs.items():
        if name.endswith('_absolute'):
            other=configs[name.removesuffix('_absolute')]
            a,b=asdict(cfg),asdict(other)
            assert {k for k in a if a[k]!=b[k]}=={'separate_parameter_evidence'}


def test_pooled_protocol_freezes_both_routes_before_joint_evidence(monkeypatch,tmp_path):
    from dataclasses import asdict
    from Genetic_Algorithm import baseline_protocol as bp, incremental
    from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
    from Genetic_Algorithm.data import StageData
    from Genetic_Algorithm.evolution import Candidate,SearchResult
    from Genetic_Algorithm.daily_intraday.expression import Node,expression_hash
    base=policy_config(separate_parameter_evidence=False,evidence_bootstrap_repeats=99)
    configs={name:replace(base,separate_parameter_evidence=separated,search_backtest_budget=512,search_evaluation_budget=4096)
             for name,separated in [('state_only',False),('absolute',True)]}
    root=tmp_path/'joint'; searches=[]; reads=[]; captured=[]
    monkeypatch.setattr(bp,'_chronological_runtime_hashes',lambda:{})
    monkeypatch.setattr(bp,'_chronological_source_snapshot',lambda *a:{})
    monkeypatch.setattr(bp,'_require_search_history',lambda *a:None)
    monkeypatch.setattr(incremental,'reference_library_snapshot',lambda *a:None)
    monkeypatch.setattr(bp,'calibrate_evidence_gate',lambda **kw:{'status':'passed'})
    monkeypatch.setattr(bp,'training_regime_context',lambda *a:{'thresholds':{'volatility':1.}})
    def load(h5,stage,*a,**kw):
        if stage.name=='walk_forward_promotion':
            assert len(searches)==4
            assert all((root/f'controls_{i:02d}/candidate_bank.json').exists() for i in (1,2))
        reads.append(stage.name)
        dates=pd.date_range(stage.start-pd.Timedelta(days=240),stage.end)
        frame=pd.DataFrame(1.,index=dates,columns=list('AB'))
        return StageData(stage,{'close':frame},frame.notna(),frame.loc[stage.start:].notna(),frame.loc[stage.start:],
                         stage.name+str(stage.start),{'accounting_fingerprint':'fixed'},pd.DataFrame(),pd.DataFrame())
    monkeypatch.setattr(bp,'load_stage',load)
    anchor_tree=Node('quote_per_trade')
    anchor={'expression_id':expression_hash(anchor_tree),'direction':1,'ast':asdict(anchor_tree),'score':[1.]}
    trees=[Node('return_1d'),Node('body_relative')]
    cs=tuple(Candidate(t,expression_hash(t),(2.-i,1.,-1),direction=1) for i,t in enumerate(trees))
    def run(data,cfg,**kw):
        assert 'walk_forward_promotion' not in reads
        searches.append(cfg.separate_parameter_evidence)
        selected=cs if cfg.separate_parameter_evidence else cs[:1]
        records={c.expression_id:{'baseline_incremental':{'kind':'incremental_child','anchor':anchor}} for c in selected}
        if cfg.separate_parameter_evidence:
            for c,route in zip(selected,['independent','replacement']):
                records[c.expression_id]['qualification']={'route':route,'status':'frozen','increment_required':route=='replacement'}
        return SearchResult(selected,(),len(selected),fitness_diagnostics=records)
    monkeypatch.setattr(bp,'search',run)
    monkeypatch.setattr(bp,'evaluate_tree',lambda tree,features,eligible:features['close'])
    def ledger(values,data,cfg,direction,start,end):
        r=pd.Series(np.resize([.001,-.0001],len(data.opens)),index=data.opens.index)
        return {k:{'returns':r,'metrics':{'sharpe':1.}} for k in ('all_costs','trading_net')}
    monkeypatch.setattr(bp,'evaluate_dual_window',ledger)
    monkeypatch.setattr(bp,'_screen_chronological_candidate',lambda *a:{'status':'accepted','reasons':[]})
    def gate(accounts,**kw):
        assert len(searches)==4 and len(accounts)==10
        captured.append(kw)
        # Standalone evidence passes; every replacement delta fails.
        return {'records':{key:{'passed':not key.endswith(':increment')} for key in accounts}}
    monkeypatch.setattr(bp,'simultaneous_mean_gate',gate)
    def quarterly(h5,folder,cfg,**kw):
        assert len(captured)==2
        folder.mkdir()
        path=write_artifact(folder/'summary.json',{'passed':False,'all_costs_portfolio':{},'folds':[]},immutable=True)
        return {'artifact':str(path)}
    monkeypatch.setattr(bp,'run_chronological_walk_forward',quarterly)
    bp.run_baseline_protocol('unused',root,base,search_configs=configs)
    for n in (1,2):
        bank=read_verified_manifest(root/f'controls_{n:02d}/candidate_bank.json')
        assert len(bank['entries'])==3
        records=read_verified_manifest(root/f'controls_{n:02d}/independent_gate.json')['records']
        accepted=[r for r in records.values() if r['status']=='accepted']
        assert len(accepted)==1
        assert accepted[0]['independent_evidence']['qualification']['route']=='independent'
        assert len(accepted[0]['independent_evidence']['hypotheses'])==2
        assert all(len(r['independent_evidence']['hypotheses'])==4 for r in records.values() if r['status']=='rejected')
    assert all(c['alpha']==.025 for c in captured)


def test_search_without_niche_archive_still_caps_unverified_parents(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf
    from Genetic_Algorithm.evolution import search
    from Genetic_Algorithm.daily_intraday.expression import expression_hash
    from test_baseline_evidence import config,panel
    data=panel(); dates=data.opens.loc['2024-04-01':].index
    r=pd.Series(np.resize([.003,-.001,.002],len(dates)),index=dates)
    def context(subject,cfg):
        x=pd.Series(np.r_[np.zeros(len(dates)-41),np.ones(41)],index=dates)
        return {'states':{k:x for k in ('volatility','beta','liquidity')},
                'thresholds':{k:.5 for k in ('volatility','beta','liquidity')},'styles':{}}
    def evaluate(tree,subject,labels,cfg):
        key=expression_hash(tree)
        subject.fitness_diagnostics[key]={'scoring_period':{'total_return':.1,'sharpe':2.},
            'baseline_incremental':{'kind':'fixed_baseline'}}
        subject.selection_evidence[key]=(r,subject.opens.loc[dates])
        return {'score':(2.,1.,-1),'eligible':True,'values':subject.opens,'direction':1}
    monkeypatch.setattr(cf,'training_regime_context',context)
    monkeypatch.setattr(cf,'training_parameter_stability',lambda *a:{
        'applicable':False,'positive_fraction':None,'penalty_units':0.,'backtest_count':0})
    monkeypatch.setattr(cf,'evaluate_dual_window',lambda *a,**kw:dual(dates,.001))
    cfg=config(state_evidence_selection=True,state_evidence_exploration_capacity=1,
               population=4,search_space='daily',evaluate_candidate=evaluate)
    result=search(data,cfg)
    assert not result.candidates
    assert all(log['elite_population']==0 for log in result.generation_log)
    assert all(log['state_unverified_exploration']<=1 for log in result.generation_log)
    assert any(log['state_unverified_exploration']==1 for log in result.generation_log)


def test_preflight_uses_scheduled_ledger_dates_not_signal_window_boundaries():
    from Genetic_Algorithm.cost_fitness import cost_profile
    cfg=policy_config()
    dates=pd.date_range('2024-04-01','2024-12-31')
    # The excluded four boundary dates must not turn 41 days into a 45-day pass.
    high=dates[:2].union(dates[-2:]).union(dates[20:61])
    x=pd.Series(dates.isin(high).astype(float),index=dates)
    context={'states':{'liquidity':x},'thresholds':{'liquidity':.5}}
    result=regime_coverage(context,dates,45,profile=cost_profile(cfg,1))
    assert result['calendar_start']=='2024-04-03' and result['calendar_end']=='2024-12-29'
    assert result['groups']['liquidity_high']['days']==41
    assert result['groups']['liquidity_high']['status']=='unverified'


def test_failed_state_cannot_consume_a_niche_slot_before_valid_parent_is_considered():
    from Genetic_Algorithm.research import ExplorationArchive
    from test_robust_exploration_guidance import cfg,platform
    from test_incremental_opportunities import candidate
    c=cfg(state_evidence_selection=True,exploration_niche_capacity=1)
    bad,good=candidate('bad',10),candidate('good',20)
    records={'bad':platform(10.,q25=10.),'good':platform(1.,q25=1.)}
    records['bad']['cross_regime_selection']={'status':'failed','research_only':False}
    records['good']['cross_regime_selection']={'status':'unverified','research_only':True}
    archive=ExplorationArchive(c,records)
    assert archive.update([bad,good],0,set(),4)==[good]
