from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, required_fields
from Genetic_Algorithm.daily_intraday.features import configured_path_fields, ALL_PATH_FIELDS
from Genetic_Algorithm.evolution import (_random_tree, _semantic_valid, _variation,
    Candidate, SearchResult, search_terminals)
from Genetic_Algorithm.research_protocol import (arm_configs, block_lags, placebo_data,
    empirical_gate, best_checked_score, baseline_trees, run_protocol)


def config(**overrides):
    values = dict(chronological_search=True, chronological_promotion=True,
        fitness_mode='all_costs_sharpe', hold_days=3,
        stability_mode='continuous_leave_best_out', intraday_daily_features=True,
        intraday_aggregation_version='closed_utc_activity_v3', intraday_tolerant_operators=True,
        constrained_templates=True, adaptive_variation=False, semantic_generation=True,
        require_intraday_feature=False, max_depth=3, max_nodes=7, max_history=240,
        windows=(10, 20, 40), population=4, generations=1, render_reports=False)
    values.update(overrides)
    return SearchConfig(**values)


def panel_data():
    dates = pd.date_range('2023-05-06', '2024-12-31')
    frame = pd.DataFrame(np.arange(len(dates)*3).reshape(-1,3)+1.,index=dates,columns=list('ABC'))
    return StageData(Stage('walk_forward_train','2024-01-01','2024-12-31'),
                     {'close':frame, 'quote_volume':frame*2}, frame.notna(),
                     frame.loc['2024':].notna(),frame.loc['2024':], 'base',
                     {'accounting_fingerprint':'real'},pd.DataFrame(),pd.DataFrame())


@pytest.mark.parametrize('arm', ['daily','intraday','mixed'])
def test_generation_and_crossover_cannot_escape_templates_or_terminals(arm):
    cfg=arm_configs(config())[arm]
    rng=np.random.default_rng(45)
    parents=[_random_tree(rng,cfg) for _ in range(100)]
    for tree in parents + [_variation(parents[i],parents[-i-1],rng,cfg) for i in range(100)]:
        _semantic_valid(tree,cfg)
        fields=required_fields(tree)
        assert fields <= search_terminals(cfg)
        if arm=='daily': assert not fields & ALL_PATH_FIELDS
        if arm=='intraday': assert fields <= configured_path_fields(cfg)
    if arm=='mixed':
        assert any(required_fields(t) & ALL_PATH_FIELDS and required_fields(t) - ALL_PATH_FIELDS for t in parents)
    with pytest.raises(ValueError,match='templates'):
        _semantic_valid(Node('rolling_mean',(Node('rolling_std',(Node('close'),),window=20),),window=20),cfg)


def test_config_rejects_contradictory_or_adaptive_protocol():
    with pytest.raises(ValueError,match='cannot require'):
        config(search_space='daily',require_intraday_feature=True)
    with pytest.raises(ValueError,match='search_space'):
        config(search_space='unknown')
    with pytest.raises(ValueError,match='protocol requires'):
        arm_configs(config(constrained_templates=False))


def test_placebo_is_past_only_preserves_accounts_pool_and_reference_features():
    data=panel_data()
    lags=block_lags(data.eligible.index,seed=8)
    shifted=placebo_data(data,lags)
    assert shifted.opens is data.opens and shifted.funding_events is data.funding_events
    assert shifted.quality_eligible is data.quality_eligible and shifted.eligible is data.eligible
    assert shifted.reference_features is data.features
    assert shifted.accounting_quality is data.accounting_quality
    assert shifted.fingerprint != data.fingerprint
    source=np.arange(len(lags))-lags
    for name,frame in shifted.features.items():
        np.testing.assert_equal(frame.iloc[source>=0].to_numpy(),data.features[name].iloc[source[source>=0]].to_numpy())
        assert frame.iloc[source<0].isna().all().all()
    shifted.fitness_diagnostics['x']='test'
    assert not data.fitness_diagnostics
    for bad in (np.zeros(len(lags),dtype=int), -lags, np.ones(3,dtype=int)):
        with pytest.raises(ValueError): placebo_data(data,bad)


def test_placebo_cutoff_invariance_and_no_cross_section_randomization():
    data=panel_data(); cutoff=pd.Timestamp('2024-09-01')
    lags=block_lags(data.eligible.index,seed=123)
    full=placebo_data(data,lags)
    cut=replace(data,features={k:v.loc[:cutoff] for k,v in data.features.items()},eligible=data.eligible.loc[:cutoff])
    shorter=block_lags(cut.eligible.index,seed=123)
    np.testing.assert_array_equal(shorter,lags[:len(shorter)])
    partial=placebo_data(cut,shorter)
    for name in partial.features:
        pd.testing.assert_frame_equal(full.features[name].loc[:cutoff],partial.features[name])
    # Original relative ordering/cross-sectional covariance is kept on each source day.
    assert full.features['close'].dropna().diff(axis=1).iloc[:,1:].eq(1).all().all()


def test_gate_uses_pooled_maximum_ties_and_plus_one_correction():
    assert empirical_gate(2.,[1.]*19)['passed']
    assert empirical_gate(2.,[1.]*19)['exceedance_rate']==.05
    assert not empirical_gate(2.,[2.]+[1.]*18)['passed']
    assert empirical_gate(2.,[None]*19)['passed']
    for bank in ([1.]*18,[1.]*18+[float('nan')],[1.]*18+[float('inf')]):
        with pytest.raises(ValueError): empirical_gate(2.,bank)
    result=SearchResult((),(),10)
    assert best_checked_score(result) is None


def test_baselines_include_all_twelve_fields_and_exact_winner_branches():
    tree=Node('add',(Node('volume_return_corr_5m_daily_v3'),Node('volume_concentration_5m_daily_v3')))
    records=baseline_trees(config(),[tree])
    assert len(records)==54
    for field in configured_path_fields(config()):
        assert sum(name.startswith(field+':') for name,_ in records)==3
    assert [t for name,t in records if 'ablation:' in name]==[tree,*tree.children]


def test_regimes_stay_real_under_placebo():
    from Genetic_Algorithm.cost_fitness import regime_context
    data=panel_data()
    full=regime_context(data)
    placebo=regime_context(placebo_data(data,block_lags(data.eligible.index,seed=9)))
    assert full['thresholds']==placebo['thresholds']
    for key in full['states']:
        pd.testing.assert_series_equal(full['states'][key],placebo['states'][key])


def test_reference_library_uses_real_features_in_placebo(monkeypatch):
    from Genetic_Algorithm import incremental, cost_fitness
    data=panel_data(); shifted=placebo_data(data,block_lags(data.eligible.index,seed=7))
    cfg=config(reference_factor='064185107a8f267e')
    monkeypatch.setattr(incremental,'reference_specs',lambda cfg:[('ref',Node('close'),-1)])
    seen=[]
    def cost(values,subject,*args,**kwargs):
        pd.testing.assert_frame_equal(values,data.features['close'].loc[data.opens.index])
        assert subject.opens is data.opens
        seen.append(values)
        return {},pd.Series(0.,index=values.index),values
    monkeypatch.setattr(cost_fitness,'evaluate_cost_window',cost)
    incremental.reference_evidence(shifted,cfg)
    incremental.reference_evidence(data,cfg)
    assert len(seen)==1


def test_null_support_loss_cannot_be_counted_as_no_alpha():
    from Genetic_Algorithm.research_protocol import displacement_support
    data=panel_data(); minute=next(f for f in configured_path_fields(config()) if f.startswith('realized_vol_'))
    data=replace(data,features={**data.features,minute:data.features['close']})
    assert displacement_support(data,config(min_pairs=2))
    missing=data.features[minute].copy();missing.loc['2024':]=np.nan
    with pytest.raises(ValueError,match='raw support'):
        displacement_support(replace(data,features={**data.features,minute:missing}),config(min_pairs=2))


def test_protocol_binds_search_gate_before_promotions_and_outer_runs(monkeypatch,tmp_path):
    from Genetic_Algorithm import research_protocol as rp
    from Genetic_Algorithm.artifacts import read_verified_manifest
    data=panel_data(); chronology=[]; calls=[]
    monkeypatch.setattr(rp,'_chronological_runtime_hashes',lambda:{'fixed':'code'})
    monkeypatch.setattr(rp,'_chronological_source_snapshot',lambda *a:{'fixed':'data'})
    monkeypatch.setattr(rp,'_require_search_history',lambda *a:None)
    monkeypatch.setattr(rp,'displacement_support',lambda *a:{})
    from Genetic_Algorithm import incremental
    monkeypatch.setattr(incremental,'reference_library_snapshot',lambda cfg:None)
    def load(h5,stage,*a,**kw):
        assert stage.end < pd.Timestamp('2026-01-01')
        if stage.name=='walk_forward_promotion':
            assert (tmp_path/'run/controls_01/search_gate.json').exists()
            chronology.append('promotion')
        return replace(data,stage=stage)
    monkeypatch.setattr(rp,'load_stage',load)
    monkeypatch.setattr(rp,'calibrated_baselines',lambda *a:([],[]))
    def search(panel,cfg,**kw):
        assert not chronology
        calls.append(cfg.search_space)
        t=Node('close'); score=1. if panel.reference_features is not None else 2.
        return SearchResult((Candidate(t,expression_hash(t),(score,),direction=1),),(),4)
    monkeypatch.setattr(rp,'search',search)
    def wf(h5,folder,cfg,**kw):
        assert read_verified_manifest(kw['research_commitment'])['gates']
        result=kw['search_runner'](data,cfg)
        assert not result.candidates  # smoke never admits candidates
        folder.mkdir()
        artifact=rp.write_artifact(folder/'summary.json',{'passed':False,'all_costs_portfolio':{},'folds':[]},immutable=True)
        return {'artifact':str(artifact)}
    monkeypatch.setattr(rp,'run_chronological_walk_forward',wf)
    output=run_protocol('unused',tmp_path/'run',config(),last_outer='2025-09-30',repeats=1,smoke=True)
    assert len(calls)==6
    assert read_verified_manifest(output)['smoke_only']
    with pytest.raises(ValueError,match='19'):
        run_protocol('unused',tmp_path/'bad',config(),repeats=1)


def test_placebo_search_error_fails_closed(monkeypatch,tmp_path):
    from Genetic_Algorithm import research_protocol as rp, incremental
    from Genetic_Algorithm.artifacts import read_verified_manifest
    monkeypatch.setattr(rp,'_chronological_runtime_hashes',lambda:{})
    monkeypatch.setattr(rp,'_chronological_source_snapshot',lambda *a:{})
    monkeypatch.setattr(rp,'_require_search_history',lambda *a:None)
    monkeypatch.setattr(rp,'displacement_support',lambda *a:{})
    monkeypatch.setattr(incremental,'reference_library_snapshot',lambda cfg:None)
    monkeypatch.setattr(rp,'load_stage',lambda *a,**kw:panel_data())
    monkeypatch.setattr(rp,'calibrated_baselines',lambda *a:([],[]))
    def search(panel,cfg,**kw):
        if panel.reference_features is not None: raise ValueError('null failed')
        return SearchResult((),(),4)
    monkeypatch.setattr(rp,'search',search)
    root=tmp_path/'failed'
    with pytest.raises(ValueError,match='null failed'):
        run_protocol('unused',root,config(),last_outer='2025-09-30',repeats=1,smoke=True)
    assert read_verified_manifest(root/'failure.json')['status']=='failed'
    assert not (root/'controls_01/search_gate.json').exists()


@pytest.mark.parametrize('smoke', [False, True])
def test_bash_launcher_reaches_protocol_in_formal_and_smoke_modes(tmp_path, smoke):
    import os
    import subprocess
    import sys
    from pathlib import Path
    import json
    repo=tmp_path/'repo';binary=repo/'.venv/bin/python';binary.parent.mkdir(parents=True)
    config_path=repo/'Genetic_Algorithm/configs/feature_search_controls.json'
    config_path.parent.mkdir(parents=True);config_path.write_text('{}')
    h5=repo/'data/crypto_quant.h5';h5.parent.mkdir();h5.touch()
    out=tmp_path/'args.json'
    # Mock expensive Python modules, execute the actual /bin/bash orchestration.
    # This catches Bash 3.2 nounset errors before the final module invocation.
    binary.write_text('#!'+sys.executable+'\n'+'''
import sys,json,os
from pathlib import Path
a=sys.argv[1:]
if '-m' in a:
    module=a[a.index('-m')+1]
    def option(k): return a[a.index(k)+1]
    if module.endswith('runtime_snapshot'):
        p=Path(option('--destination'));p.mkdir(parents=True);(p/'launch_config.json').write_text('{}')
    elif module.endswith('source_snapshot'):
        p=Path(option('--destination'));p.mkdir();(p/'crypto_quant.h5').touch()
    else:
        Path(os.environ['GA_TEST_ARGS_OUT']).write_text(json.dumps(a))
elif '-' in a:
    values=a[a.index('-')+1:]
    if len(values)==3:
        for v in values: print(Path(v).resolve())
    elif len(values)==2 and values[1] in ('0','1'):
        print(1 if values[1]=='1' else 19)
    else:
        Path(values[0]).write_text('{}')
''')
    binary.chmod(0o755)
    script=Path(__file__).resolve().parents[2]/'scripts/run_ga_search_controls.sh'
    env={k:v for k,v in os.environ.items() if not k.startswith('GA_')}
    env.update(GA_REPO=str(repo),GA_RUN_DIR=str(tmp_path/'run'),GA_TEST_ARGS_OUT=str(out))
    subprocess.run(['/bin/bash',str(script),*(['--smoke'] if smoke else [])],env=env,check=True,capture_output=True,text=True)
    args=json.loads(out.read_text())
    assert ('--smoke' in args)==smoke
    assert args[args.index('--repeats')+1]==('1' if smoke else '19')


def test_native_quarter_pipeline_consumes_gated_search_and_freezes_before_outer(monkeypatch,tmp_path):
    from Genetic_Algorithm import research_protocol as rp, walk_forward as wf, incremental
    from Genetic_Algorithm.artifacts import read_verified_manifest
    from factor_common.metrics import summarize_returns
    root=tmp_path/'protocol';reads=[];searches=[]
    for module in (rp,wf):
        monkeypatch.setattr(module,'_chronological_runtime_hashes',lambda:{'fixed':'code'})
        monkeypatch.setattr(module,'_chronological_source_snapshot',lambda *a:{'fixed':'data'})
    monkeypatch.setattr(incremental,'reference_library_snapshot',lambda cfg:None)
    monkeypatch.setattr(rp,'_require_search_history',lambda *a:None)
    monkeypatch.setattr(rp,'displacement_support',lambda *a:{})
    monkeypatch.setattr(rp,'calibrated_baselines',lambda *a:([],[]))
    def load(h5,stage,*a,**kw):
        reads.append(stage.name)
        assert stage.end < pd.Timestamp('2026-01-01')
        if stage.name=='walk_forward_test':
            assert any(read_verified_manifest(p)['candidates'] for p in root.glob('arm_*/fold_01/frozen.json'))
        dates=pd.date_range(stage.start-pd.Timedelta(days=240),stage.end)
        frame=pd.DataFrame(np.tile(np.arange(1.,31.),(len(dates),1)),index=dates)
        opens=frame.loc[stage.start:]
        return StageData(stage,{'close':frame,'quote_volume':frame,'realized_vol_5m_daily_v3':frame*.01},frame.notna(),opens.notna(),opens,
                         str(stage.start.date())+stage.name,{'accounting_fingerprint':'fixed'},pd.DataFrame(),pd.DataFrame())
    for module in (rp,wf): monkeypatch.setattr(module,'load_stage',load)
    def do_search(data,cfg,**kw):
        assert 'walk_forward_promotion' not in reads
        searches.append(cfg.search_space)
        tree=Node('close');score=1. if data.reference_features is not None else 2.
        return SearchResult((Candidate(tree,expression_hash(tree),(score,1.,-1),direction=1),),(),4)
    monkeypatch.setattr(rp,'search',do_search)
    monkeypatch.setattr(wf,'deduplicate_training',lambda candidates,*a:candidates)
    monkeypatch.setattr(wf,'_screen_chronological_candidate',lambda c,*a,**kw:{
        'expression_id':c.expression_id,'status':'accepted','reasons':[],'metrics':{'sharpe':1.}})
    def account(values,data,cfg,direction,start,end,**kw):
        r=pd.Series(np.resize([.002,-.001,.001],len(data.opens)),index=data.opens.index)
        if kw.get('include_positions'): return summarize_returns(r),r,values
        return summarize_returns(r),r
    monkeypatch.setattr(wf,'evaluate_cost_window',account)
    from Genetic_Algorithm import cost_fitness
    def dual(values,data,*a,**kw):
        _,r=account(values,data,None,None,None,None)
        return {name:{'metrics':summarize_returns(r),'returns':r,'ledger':r.to_frame('return')}
                for name in ('all_costs','trading_net')}
    monkeypatch.setattr(cost_fitness,'evaluate_dual_window',dual)
    output=run_protocol('unused',root,config(),last_outer='2025-09-30')
    doc=read_verified_manifest(output)
    assert len(searches)==60 and len(doc['arms'])==3
    assert all(a['folds'][0]['selected_count']==1 for a in doc['arms'].values())
    assert all(read_verified_manifest(p)['research_commitment_sha256'] for p in root.glob('arm_*/experiment.json'))
