from pathlib import Path
import pandas as pd
import pytest
from Genetic_Algorithm import evolution
from Genetic_Algorithm import cost_fitness as cf
from Genetic_Algorithm.preparation_reuse_experiment import run_preparation,canonical,value_digest,OPERATIONAL_FIELDS
from Genetic_Algorithm.search_budget import accounting_budget,backtest_category
from scripts.verify_ga_telemetry import synthetic_case


def fake_preparation(data,cfg,*,progress_callback):
    with accounting_budget(data,4,separate_preparation=True) as budget:
        budget.preparing=True
        with backtest_category('fixed_baselines'):
            result=cf.evaluate_dual_window(data.features['close'].pct_change(fill_method=None).loc[data.opens.index],
                data,cfg,1,data.stage.start,data.stage.end,include_positions=True)
        data.baseline_evidence.update(ready=True,fixed_ids={'fixed'},accounts=[{'expression_id':'fixed','returns':result['all_costs']['returns']}],comparison_accounts={})
        data.fitness_diagnostics['fixed']={'qualified':True,'score':1.,'reasons':[],
            'training_backtest_calls':budget.preparation_used,'account_observability':{'physical':budget.preparation_used},
            'training_parameter_stability':{'passed':True,'backtest_count':budget.preparation_used}}
        data.selection_evidence['fixed']=(result['all_costs']['returns'],result['all_costs']['positions'])
        budget.preparing=False
        progress_callback({'phase':'fixed_baselines','generation':-1,'cumulative_evaluations':1})
        pytest.fail('preparation checkpoint failed to stop before breeding')


def test_real_synthetic_pair_verifies_all_raw_outputs_and_gate_equality(tmp_path,monkeypatch):
    monkeypatch.setattr(evolution,'search',fake_preparation)
    rows=[]
    for arm in ('cold','warm'):
        data,cfg,_=synthetic_case();cfg.behavior_account_search=False
        rows.append(run_preparation(data,cfg,tmp_path/arm,tmp_path/'bundle',campaign_id='test',arm=arm,remaining_cap=512-rows[0]['physical_calls'] if rows else 512))
    cold,warm=rows
    assert cold['physical_calls']==1 and warm['physical_calls']==0
    assert cold['qualification_digest']==warm['qualification_digest']
    assert cold['raw_window_digest']==warm['raw_window_digest']
    assert cold['search_calls']==warm['search_calls']==0
    assert not cold['evolution_executed'] and not warm['evolution_executed']
    assert cold['baseline_ids']==warm['baseline_ids']==['fixed']


def test_aggregate_guard_refuses_actual_call_at_zero_remaining(tmp_path,monkeypatch):
    monkeypatch.setattr(evolution,'search',fake_preparation)
    data,cfg,_=synthetic_case();cfg.behavior_account_search=False
    with pytest.raises(ValueError,match='aggregate512'):
        run_preparation(data,cfg,tmp_path/'cold',tmp_path/'bundle',campaign_id='test',arm='cold',remaining_cap=0)
    assert not list((tmp_path/'bundle').iterdir())


def test_only_predeclared_operational_fields_excluded():
    assert OPERATIONAL_FIELDS=={'account_observability','training_backtest_calls','backtest_count'}
    a={'passed':True,'score':.1,'account_observability':{'calls':3},'neighbor':{'backtest_count':2}}
    b={'passed':True,'score':.1,'account_observability':{'calls':0},'neighbor':{'backtest_count':0}}
    assert value_digest(a,economic=True)==value_digest(b,economic=True)
    assert value_digest(a)!=value_digest(b)
    assert value_digest(a,economic=True)!=value_digest({**b,'passed':False},economic=True)
    assert value_digest(a,economic=True)!=value_digest({**b,'score':.2},economic=True)


def test_frames_bind_content_axes_and_types():
    frame=pd.DataFrame({'x':[1.,2.]},index=pd.date_range('2024-01-01',periods=2))
    assert value_digest(frame)==value_digest(frame.copy())
    assert value_digest(frame)!=value_digest(frame.astype('float32'))
    assert value_digest(frame)!=value_digest(frame.rename(columns={'x':'y'}))
    with pytest.raises(TypeError):canonical(object())


def test_full_experiment_config_survives_frozen_json_roundtrip():
    import json
    from dataclasses import asdict
    from Genetic_Algorithm.preparation_reuse_experiment import experiment_config
    root=Path(__file__).resolve().parents[2]
    cfg=canonical(asdict(experiment_config(root)))
    assert cfg==json.loads(json.dumps(cfg,sort_keys=True))
    payload=canonical({'a':[(1.,{'b':{1,2}})],'frame':pd.DataFrame({'x':[1.,2.]})})
    assert payload==json.loads(json.dumps(payload,sort_keys=True))
