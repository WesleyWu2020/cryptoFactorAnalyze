"""Independent synthetic probability-weighting oracles, no empirical labels."""
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
M='factor_analyse.factor_mining.prospect_probability_wedge_factor'


def context(days=150,assets=8):
    rng=np.random.default_rng(107)
    idx=pd.date_range('2023-10-01',periods=days,name='date')
    ret=rng.normal(0,.02,(days,assets))
    close=pd.DataFrame(100*np.cumprod(1+ret,axis=0),index=idx,columns=[f'A{i}' for i in range(assets)])
    return {'close':close,'__eligible__':close.notna()}


def test_independent_mixed_oracle_without_renormalization():
    m=importlib.import_module(M)
    def w(p,g):return p**g/(p**g+(1-p)**g)**(1/g)
    r=np.array([-.16,-.04,.01,.09])
    utility=np.array([-2.25*.16**.88,-2.25*.04**.88,.01**.88,.09**.88])
    weights=np.array([w(.25,.69),w(.5,.69)-w(.25,.69),w(.5,.61)-w(.25,.61),w(.25,.61)])
    assert weights.sum()!=pytest.approx(1.)
    out=m.prospect_statistics(r)
    assert out['cpt_value']==pytest.approx(weights@utility,abs=1e-14)
    assert out['equal_value']==pytest.approx(utility.mean(),abs=1e-14)
    assert out['candidate']==pytest.approx(weights@utility-utility.mean(),abs=1e-14)
    assert out['control']==.09


def test_identity_weights_ties_zeros_and_scale():
    m=importlib.import_module(M)
    for r in [np.array([-.1,0,0,.1,.1]),np.array([.01,.02,.1]),np.array([-.2,-.1,-.01]),np.zeros(6)]:
        x=m.prospect_statistics(r)
        assert m.prospect_statistics(r,gain_gamma=1.,loss_gamma=1.)['candidate']==pytest.approx(0.,abs=1e-14)
        assert m.prospect_statistics(r[::-1])==pytest.approx(x,abs=1e-14)
        scaled=m.prospect_statistics(3*r)
        assert scaled['candidate']==pytest.approx(3**.88*x['candidate'],abs=1e-14)
    flat=m.prospect_statistics(np.zeros(6));assert flat['candidate']==0 and flat['state']==0
    assert all(np.isnan(v) for v in m.prospect_statistics([.1,np.nan]).values())


def test_nonzero_flat_samples_have_zero_native_skew():
    m=importlib.import_module(M)
    for level in [.1,-.01,-.02,-.03]:
        sample=np.full(60,level)
        assert m.prospect_statistics(sample)['state']==0.
        values,_=m._sample_statistics(np.r_[sample[:40],np.full(20,np.nan)][None,:])
        assert values['state'][0]==0.
        assert values['candidate'][0]==pytest.approx(0.,abs=1e-14)


def test_scalar_window_oracle_and_support39_40():
    m=importlib.import_module(M);ctx=context();o=m.measurement_components(ctx)
    close=ctx['close'];ret=close/close.shift(1)-1
    assert o['candidate'].iloc[:40].isna().all().all()
    assert o['candidate'].iloc[40].notna().all()
    for t in [40,60,149]:
        stats=m.prospect_statistics(ret.iloc[max(0,t-59):t+1,0].dropna())
        for key in ['candidate','control','state','cpt_value','equal_value']:
            assert o[key].iloc[t,0]==pytest.approx(stats[key],abs=1e-14)
    assert o['candidate'].notna().equals(o['control'].notna())


def test_pit_entry_exit_and_missing_day():
    m=importlib.import_module(M);ctx=context();ctx['__eligible__'].iloc[:60,0]=False
    o=m.measurement_components(ctx)
    assert o['candidate'].iloc[:100,0].isna().all()
    assert o['candidate'].iloc[100,0]==o['candidate'].iloc[100,0]
    ctx['close'].iloc[:60,0]*=20
    changed=m.measurement_components(ctx)
    for k in o:pd.testing.assert_frame_equal(o[k],changed[k])
    missing=ctx['close'].index[110]
    absent=m.measurement_components({k:v.drop(index=missing) for k,v in ctx.items()})
    ctx['close'].loc[missing]=np.nan;ctx['__eligible__'].loc[missing]=False
    explicit=m.measurement_components(ctx)
    for k in o:pd.testing.assert_frame_equal(absent[k],explicit[k].drop(index=missing))
    ctx['__eligible__'].iloc[130:140,1]=False
    exited=m.measurement_components(ctx)
    assert exited['candidate'].iloc[130:141,1].isna().all()


def test_cutoff_future_perturbation_and_wrappers():
    m=importlib.import_module(M);ctx=context();o=m.measurement_components(ctx)
    cut=ctx['close'].index[100]
    short=m.measurement_components({k:v.loc[:cut] for k,v in ctx.items()})
    for k in o:pd.testing.assert_frame_equal(o[k].loc[:cut],short[k])
    ctx['close'].loc[ctx['close'].index>cut]*=8
    changed=m.measurement_components(ctx)
    for k in o:pd.testing.assert_frame_equal(o[k].loc[:cut],changed[k].loc[:cut])
    from factor_common.loader import load_factor
    root=Path(__file__).resolve().parents[2]/'factor_analyse/factor_mining'
    for name in ['prospect_probability_max_control','prospect_probability_skew_state']:
        path=root/'_research_controls'/(name+'.py');spec=load_factor(path)
        assert spec.meta['factor_name']==name
        component='control' if name.endswith('control') else 'state'
        pd.testing.assert_frame_equal(spec.calc_factor(ctx),changed[component])
    assert load_factor(root/'_research_controls/prospect_probability_skew_state.py').setting['preprocessing']=='none'
