"""No-label independent oracles for funding/relative-price conflict."""
import importlib
import numpy as np
import pandas as pd
import pytest

MODULE = 'factor_analyse.factor_mining.funding_price_conflict_factor'

def context(days=90, assets=24):
    rng = np.random.default_rng(2210)
    dates = pd.date_range('2024-01-01', periods=days)
    columns = [f'C{k}' for k in range(assets)]
    r = rng.normal(0, .015, (days, assets)) + np.linspace(-.005, .005, assets)
    close = pd.DataFrame(100*np.exp(r.cumsum(axis=0)), index=dates, columns=columns)
    funding = pd.DataFrame(rng.uniform(.4,1.6,(days,assets))*np.linspace(-.001,.001,assets),index=dates,columns=columns)
    return {'close':close,'funding':funding,'__eligible__':close.notna()}

def test_quadrants_hand_oracle():
    mod = importlib.import_module(MODULE)
    # Formula distinguishes short squeeze (+) from long unwind (-).
    f = pd.DataFrame([[-2.,2.,-2.,2.,0.]])
    p = pd.DataFrame([[3.,-3.,-3.,3.,4.]])
    score,state = mod.conflict_score(f,p)
    np.testing.assert_array_equal(score,[[6.,-6.,0.,0.,0.]])
    np.testing.assert_array_equal(state,[[6.,6.,0.,0.,0.]])

def test_independent_scalar_formula_matches_last_row():
    mod=importlib.import_module(MODULE); ctx=context()
    result=mod.measurement_components(ctx)
    logret=np.log(ctx['close']).diff()
    for i in range(ctx['close'].shape[1]):
        rel=logret.iloc[:,i]-logret.drop(columns=logret.columns[i]).mean(axis=1)
        p=rel.iloc[-5:].sum()/(rel.iloc[-20:].std(ddof=1)*np.sqrt(5))
        f=ctx['funding'].iloc[-5:,i].mean()/ctx['funding'].iloc[-60:,i].abs().mean()
        expected=max(-f,0)*max(p,0)-max(f,0)*max(-p,0)
        assert result['candidate'].iloc[-1,i]==pytest.approx(expected,abs=1e-12)
        assert result['control'].iloc[-1,i]==pytest.approx(p,abs=1e-12)

def test_zero_funding_is_valid_but_missing_funding_is_not():
    mod=importlib.import_module(MODULE); ctx=context()
    ctx['funding'].iloc[:,0]=0.;ctx['funding'].iloc[-1,1]=np.nan
    result=mod.measurement_components(ctx)
    assert result['candidate'].iloc[-1,0]==0.
    assert result['state'].iloc[-1,0]==0.
    assert np.isnan(result['candidate'].iloc[-1,1])
    assert np.isnan(result['control'].iloc[-1,1])

def test_loo_and_pit_exclusion():
    mod=importlib.import_module(MODULE);ctx=context(assets=25)
    ctx['__eligible__'].iloc[:,-1]=False
    before=mod.measurement_components(ctx)['market'].iloc[-1,0]
    ctx['close'].iloc[-1,-1]*=100
    ctx['close'].iloc[-1,0]*=2
    after=mod.measurement_components(ctx)['market'].iloc[-1,0]
    assert before==pytest.approx(after,abs=1e-14)
    assert mod.calc_factor(ctx).iloc[:,-1].isna().all()

def test_peer_support_boundary_and_invalid_price():
    mod=importlib.import_module(MODULE)
    assert mod.calc_factor(context(assets=20)).isna().all().all()
    assert mod.calc_factor(context(assets=21)).iloc[-1].notna().all()
    ctx=context();ctx['close'].iloc[-1,0]=0
    assert np.isnan(mod.calc_factor(ctx).iloc[-1,0])

def test_no_future_dependence_for_all_components():
    mod=importlib.import_module(MODULE);ctx=context(days=100)
    cutoff=ctx['close'].index[75]
    full=mod.measurement_components(ctx)
    prefix=mod.measurement_components({k:v.loc[:cutoff].copy() for k,v in ctx.items()})
    for key in full:
        pd.testing.assert_frame_equal(full[key].loc[:cutoff],prefix[key])
    ctx['close'].loc[ctx['close'].index>cutoff]*=8
    ctx['funding'].loc[ctx['funding'].index>cutoff]=-.02
    changed=mod.measurement_components(ctx)
    for key in full:
        pd.testing.assert_frame_equal(full[key].loc[:cutoff],changed[key].loc[:cutoff])

def test_state_contract_and_trailing_support():
    mod=importlib.import_module(MODULE); ctx=context()
    assert mod.calc_factor(ctx).iloc[:59].isna().all().all()
    state=importlib.import_module('factor_analyse.factor_mining.funding_price_conflict_state')
    assert state.SETTING['preprocessing']=='none'
