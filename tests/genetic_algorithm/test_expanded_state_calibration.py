from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import json

import pytest
from Genetic_Algorithm.diagnostic_experiment import load_design, synthetic_control_cases, state_validation_calibration

DESIGN='Genetic_Algorithm/configs/pending_state_expanded_experiment.json'


def test_frozen_70_worlds_140_matched_searches():
    d,c=load_design(DESIGN);cases=synthetic_control_cases(c,d)
    assert len(cases)==140 and len({name for name,_,_ in cases})==140
    assert Counter((s.strength,cfg.pending_state_validation_limit) for _,cfg,s in cases)=={(0.,0):60,(0.,3):60,(.003,0):10,(.003,3):10}
    for off,on in zip(cases[::2],cases[1::2]):
        assert off[2]==on[2]
        a,b=asdict(off[1]),asdict(on[1])
        assert {k for k in a if a[k]!=b[k]}=={'pending_state_validation_limit'}
        assert a['search_backtest_budget']==512
    assert d['synthetic_only'] and set(d['synthetic']['seeds']).isdisjoint({49,73,101})


@pytest.mark.parametrize('counts',[{'0.0':61,'0.003':10},{'0.0':60},{'0.0':True,'0.003':10}])
def test_invalid_counts_fail_before_search(tmp_path,counts):
    d=json.load(open(DESIGN));d['synthetic']['seed_counts_by_strength']=counts
    p=tmp_path/'design.json';p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='seed counts'):load_design(p)


def test_paired_summary_keeps_arms_and_partial_pairs_separate():
    rows=[]
    for seed in range(60):
        for arm in ('off','on'):
            rows.append(dict(seed=seed,strength=0.,pending_arm=arm,search_pipeline_pass_count=0,
                search_independent_pass_count=0,backtest_budget={'actual_calls':512}))
    report=state_validation_calibration(rows)
    assert report['arms']['on']['by_signal_strength']['0.0']['zero_success_one_sided_95_upper']==pytest.approx(0.0487029133)
    assert report['paired_comparison']['0.0']['completed_pairs']==60
    assert report['paired_comparison']['0.0']['training_calls_on']==60*512
    rows.pop()
    assert state_validation_calibration(rows)['paired_comparison']['0.0']['completed_pairs']==59


def test_paired_arms_share_independent_alpha_and_screening(monkeypatch):
    from dataclasses import replace
    from Genetic_Algorithm import diagnostic_experiment as suite, cost_fitness, evidence
    from Genetic_Algorithm.daily_intraday import evaluator
    from Genetic_Algorithm.daily_intraday.expression import Node,expression_hash
    from Genetic_Algorithm.evolution import Candidate
    from test_synthetic_suite_preflight import calendar
    d,base=load_design(DESIGN);data=calendar(base)
    tree=Node('close');identifier=expression_hash(tree);c=Candidate(tree,identifier,(1.,),direction=1)
    diag={identifier:{'qualification':{'status':'frozen','route':'fixed_baseline','increment_required':False}}}
    seen=[]
    monkeypatch.setattr(evaluator,'evaluate_tree',lambda *a:data.opens)
    monkeypatch.setattr(cost_fitness,'evaluate_dual_window',lambda *a:{k:{'returns':data.opens.iloc[:,0]} for k in ('all_costs','trading_net')})
    monkeypatch.setattr(suite,'_screen_chronological_candidate',lambda *a:{'status':'accepted'})
    def joint(accounts,**kwargs):
        seen.append(kwargs['alpha']);return {'records':{k:{'passed':True} for k in accounts}}
    monkeypatch.setattr(evidence,'simultaneous_mean_gate',joint)
    for limit in (0,3):
        result=suite._control_promotion(data,(c,),diag,replace(base,pending_state_validation_limit=limit),{},explicit_calendar=True)
        assert result['records'][identifier]['diagnostic_passed']
    assert seen==[.05,.05]
