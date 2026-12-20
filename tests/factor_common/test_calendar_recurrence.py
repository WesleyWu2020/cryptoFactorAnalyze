"""Synthetic oracles only; no empirical return-label selection."""
import importlib
import numpy as np
import pandas as pd
import pytest
M='factor_analyse.factor_mining.calendar_recurrence_factor'

def context(days=300,assets=24):
    rng=np.random.default_rng(137)
    idx=pd.date_range('2023-07-01',periods=days,name='date')
    r=rng.normal(0,.01,(days,assets))
    r+=np.sin(np.arange(days)[:,None]*2*np.pi/7)*np.linspace(-.01,.01,assets)
    op=pd.DataFrame(100*np.exp(np.cumsum(r,axis=0)),index=idx,columns=[f'A{i}' for i in range(assets)])
    return {'open':op,'__eligible__':op.notna()}

def test_independent_calendar_start_weekday_oracle():
    m=importlib.import_module(M);ctx=context();o=m.measurement_components(ctx)
    op=ctx['open'];r=np.log(op/op.shift(1));res=r.copy()
    for j in range(len(op.columns)):
        res.iloc[:,j]=r.iloc[:,j]-r.drop(columns=op.columns[j]).mean(axis=1)
    for t in [100,181,200,299]:
        h=res.iloc[max(0,t-181):t+1,0]
        matched=(h.index-pd.Timedelta(days=1)).weekday==(op.index[t]+pd.Timedelta(days=1)).weekday()
        x,y=h[matched].dropna(),h[~matched].dropna()
        if len(x)<13 or len(y)<78:
            assert np.isnan(o['candidate'].iloc[t,0]);continue
        assert o['candidate'].iloc[t,0]==pytest.approx(len(x)/(len(x)+13)*(x.mean()-y.mean()),abs=1e-14)
        assert o['control'].iloc[t,0]==pytest.approx(h.mean(),abs=1e-14)

def test_cutoff_and_future_perturbation():
    m=importlib.import_module(M);ctx=context();full=m.measurement_components(ctx)
    cut=ctx['open'].index[220]
    short=m.measurement_components({k:v.loc[:cut] for k,v in ctx.items()})
    for k in full:pd.testing.assert_frame_equal(full[k].loc[:cut],short[k])
    ctx['open'].loc[ctx['open'].index>cut]*=8
    other=m.measurement_components(ctx)
    for k in full:pd.testing.assert_frame_equal(full[k].loc[:cut],other[k].loc[:cut])

def test_missing_calendar_day_does_not_create_multiday_return():
    m=importlib.import_module(M);ctx=context();missing=ctx['open'].index[210]
    absent=m.measurement_components({k:v.drop(index=missing) for k,v in ctx.items()})
    for k in ctx:ctx[k].loc[missing]=np.nan if k=='open' else False
    explicit=m.measurement_components(ctx)
    for k in absent:pd.testing.assert_frame_equal(absent[k],explicit[k].drop(index=missing))

def test_pit_and_leave_one_out_support():
    m=importlib.import_module(M);ctx=context(300,22)
    ctx['__eligible__'].iloc[:,0]=False
    base=m.measurement_components(ctx)
    ctx['open'].iloc[:,0]*=np.exp(np.arange(300)*.1)
    changed=m.measurement_components(ctx)
    for k in base:pd.testing.assert_frame_equal(base[k],changed[k])
    assert base['candidate'].iloc[:,0].isna().all()
    assert base['candidate'].iloc[-1,1:].notna().all()
    ctx['__eligible__'].iloc[:,1]=False
    assert m.calc_factor(ctx).isna().all().all() # only19 other names

def test_zero_calendar_effect_native_state_and_loader():
    from pathlib import Path
    from factor_common.loader import load_factor
    m=importlib.import_module(M);ctx=context()
    ctx['open'].iloc[:,:]=100
    o=m.measurement_components(ctx)
    assert o['candidate'].iloc[-1].eq(0).all()
    assert o['state'].iloc[-1].eq(0).all()
    root=Path(__file__).resolve().parents[2]/'factor_analyse/factor_mining'
    for name in ['calendar_recurrence_factor','calendar_recurrence_control','calendar_recurrence_state']:
        s=load_factor(root/(name+'.py'));assert s.meta['factor_name']==name
    state=importlib.import_module('factor_analyse.factor_mining.calendar_recurrence_state')
    assert state.SETTING['preprocessing']=='none'
