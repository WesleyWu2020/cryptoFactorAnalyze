"""No market labels: independent peer-network and causal oracles."""
import importlib
import numpy as np
import pandas as pd
import pytest
MODULE='factor_analyse.factor_mining.peer_residual_diffusion_factor'

def context(days=95,assets=30):
    rng=np.random.default_rng(3022)
    dates=pd.date_range('2024-01-01',periods=days)
    cluster=rng.normal(0,.018,(days,3))
    r=np.column_stack([cluster[:,i%3]+rng.normal(0,.003,days) for i in range(assets)])
    close=pd.DataFrame(100*np.exp(r.cumsum(axis=0)),index=dates,columns=[f'C{i:02}' for i in range(assets)])
    return {'close':close,'__eligible__':close.notna()}

def test_pairwise_correlation_with_missing_matches_independent_oracle():
    mod=importlib.import_module(MODULE);rng=np.random.default_rng(1)
    x=rng.normal(size=(60,6));x[3:10,1]=np.nan;x[:,5]=1
    got=mod.paired_correlation(x,40)
    for i in range(5):
        for j in range(5):
            pair=x[np.isfinite(x[:,i])&np.isfinite(x[:,j])][:,[i,j]]
            expected=np.corrcoef(pair.T)[0,1]
            assert got[i,j]==pytest.approx(expected,abs=1e-12)
    assert np.isnan(got[:,5]).all()

def test_scalar_last_day_network_and_pair_benchmark():
    mod=importlib.import_module(MODULE);ctx=context()
    got=mod.measurement_components(ctx)
    r=np.log(ctx['close']).diff()
    market=pd.DataFrame({col:r.drop(columns=col).mean(axis=1) for col in r})
    residual=r-market
    for target in (0,4,11):
        name=r.columns[target];corr={}
        for col in r:
            if col==name:continue
            pair=residual.loc[:,[name,col]].iloc[-61:-1].dropna()
            if len(pair)>=40:
                v=np.corrcoef(pair.to_numpy().T)[0,1]
                if v>0:corr[col]=v
        peers=sorted(corr,key=lambda k:(-corr[k],k))[:5]
        assert len(peers)==5
        vals=[]
        for peer in peers:
            benchmark=r.drop(columns=[name,peer]).iloc[-5:].mean(axis=1)
            vals.append((r[peer].iloc[-5:]-benchmark).sum())
        expected=np.average(vals,weights=[corr[col] for col in peers])
        own=residual[name].iloc[-5:].sum()
        assert got['candidate'].iloc[-1,target]==pytest.approx(expected,abs=1e-12)
        assert got['control'].iloc[-1,target]==pytest.approx(-own,abs=1e-12)
        assert got['state'].iloc[-1,target]==pytest.approx(max(-expected*own,0),abs=1e-12)

def test_own_current_return_cannot_mechanically_drive_own_peer_score():
    mod=importlib.import_module(MODULE);ctx=context()
    a=mod.calc_factor(ctx).iloc[-1,0]
    ctx['close'].iloc[-1,0]*=3
    b=mod.calc_factor(ctx).iloc[-1,0]
    assert a==pytest.approx(b,abs=1e-12)

def test_nonmember_current_and_historical_returns_cannot_enter_peers():
    mod=importlib.import_module(MODULE);ctx=context(assets=31)
    ctx['__eligible__'].iloc[:,-1]=False
    a=mod.calc_factor(ctx)
    ctx['close'].iloc[:,-1]*=np.linspace(1,1000,len(ctx['close']))
    b=mod.calc_factor(ctx)
    pd.testing.assert_frame_equal(a,b)
    assert b.iloc[:,-1].isna().all()

def test_pair_count_and_market_support_remain_missing():
    mod=importlib.import_module(MODULE)
    assert mod.calc_factor(context(days=40)).isna().all().all()
    assert mod.calc_factor(context(assets=21)).isna().all().all() # two exclusions leave19others
    ctx=context();ctx['close'].iloc[-1,0]=np.nan
    assert np.isnan(mod.calc_factor(ctx).iloc[-1,0])

def test_cutoffs_and_future_perturbations_all_outputs():
    mod=importlib.import_module(MODULE);ctx=context();cutoff=ctx['close'].index[75]
    full=mod.measurement_components(ctx)
    truncated=mod.measurement_components({k:v.loc[:cutoff].copy() for k,v in ctx.items()})
    for key in full:pd.testing.assert_frame_equal(full[key].loc[:cutoff],truncated[key])
    ctx['close'].loc[ctx['close'].index>cutoff]*=10
    changed=mod.measurement_components(ctx)
    for key in full:pd.testing.assert_frame_equal(full[key].loc[:cutoff],changed[key].loc[:cutoff])

def test_native_state_and_wrappers():
    mod=importlib.import_module(MODULE);ctx=context();parts=mod.measurement_components(ctx)
    state=importlib.import_module('factor_analyse.factor_mining.peer_residual_diffusion_state')
    control=importlib.import_module('factor_analyse.factor_mining.peer_residual_diffusion_control')
    assert state.SETTING['preprocessing']=='none'
    pd.testing.assert_frame_equal(state.calc_factor(ctx),parts['state'])
    pd.testing.assert_frame_equal(control.calc_factor(ctx),parts['control'])
