"""Independent no-label tests of payoff-weight distortion."""
import importlib
import numpy as np
import pandas as pd
import pytest

MODULE='factor_analyse.factor_mining.salience_distortion_factor'

def context(days=30,assets=24):
    rng=np.random.default_rng(1049)
    close=pd.DataFrame(100*np.cumprod(1+rng.normal(0,.025,(days,assets)),axis=0),
        index=pd.date_range('2024-01-01',periods=days),columns=[f'A{i}' for i in range(assets)])
    return {'close':close,'__eligible__':close.notna()}

def test_hand_weights_and_zero_distortion():
    m=importlib.import_module(MODULE)
    r=np.array([-.1,0.,.2]);s=np.array([1.,2.,3.])
    expected=np.dot([.49,.7,1.],r)/2.19-r.mean()
    assert m.salience_distortion(r,s,.7)==pytest.approx(expected)
    assert m.salience_distortion(r,np.ones(3),.7)==pytest.approx(0.,abs=1e-15)
    assert m.salience_distortion(r,s,1.)==pytest.approx(0.,abs=1e-15)

def test_ties_exchangeability_and_nan():
    m=importlib.import_module(MODULE)
    r=np.array([.1,-.2,.03]);s=np.array([2.,2.,1.])
    expected=np.dot([.7**.5,.7**.5,.7**2],r)/(2*.7**.5+.7**2)-r.mean()
    assert m.salience_distortion(r,s,.7)==pytest.approx(expected)
    assert m.salience_distortion(r[::-1],s[::-1],.7)==pytest.approx(expected)
    assert np.isnan(m.salience_distortion([.1,np.nan],[2.,1.],.7))

def test_independent_scalar_last_row():
    m=importlib.import_module(MODULE);ctx=context();a=m.measurement_components(ctx)
    ret=ctx['close'].div(ctx['close'].shift(1))-1
    for i in range(ret.shape[1]):
        own=ret.iloc[-7:,i].to_numpy()
        market=ret.drop(columns=ret.columns[i]).iloc[-7:].mean(axis=1).to_numpy()
        s=abs(own-market)/(abs(own)+abs(market)+.1)
        # No ties in this seeded case; independently sort and assign probabilities.
        order=np.argsort(-s);w=.7**np.arange(7)
        expected=np.dot(own[order],w)/w.sum()-own.mean()
        assert a['candidate'].iloc[-1,i]==pytest.approx(expected,abs=1e-14)
        assert a['control'].iloc[-1,i]==pytest.approx(max(own))
        assert a['state'].iloc[-1,i]==pytest.approx(abs(expected))

def test_loo_pit_and_minimum_members():
    m=importlib.import_module(MODULE);ctx=context(assets=25)
    ctx['__eligible__'].iloc[:,-1]=False
    before=m.measurement_components(ctx)['market'].iloc[-1,0]
    ctx['close'].iloc[-1,0]*=3;ctx['close'].iloc[-1,-1]*=100
    after=m.measurement_components(ctx)['market'].iloc[-1,0]
    assert after==pytest.approx(before,abs=1e-14)
    assert m.calc_factor(ctx).iloc[:,-1].isna().all()
    assert m.calc_factor(context(assets=20)).isna().all().all()
    assert m.calc_factor(context(assets=21)).iloc[-1].notna().all()

def test_missing_reentry_and_full_window():
    m=importlib.import_module(MODULE);ctx=context()
    assert m.calc_factor(ctx).iloc[:7].isna().all().all()
    ctx['close'].iloc[-2,0]=0
    out=m.measurement_components(ctx)
    assert all(np.isnan(out[k].iloc[-1,0]) for k in ['candidate','control','state'])
    ctx=context();ctx['__eligible__'].iloc[-3,0]=False
    assert np.isnan(m.calc_factor(ctx).iloc[-1,0])

def test_prefix_and_future_perturbation():
    m=importlib.import_module(MODULE);ctx=context();cut=ctx['close'].index[19]
    full=m.measurement_components(ctx)
    prefix=m.measurement_components({k:v.loc[:cut] for k,v in ctx.items()})
    ctx['close'].loc[ctx['close'].index>cut]*=5
    changed=m.measurement_components(ctx)
    for k in full:
        pd.testing.assert_frame_equal(full[k].loc[:cut],prefix[k])
        pd.testing.assert_frame_equal(full[k].loc[:cut],changed[k].loc[:cut])

def test_native_state_and_contract():
    from factor_common.loader import load_factor
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/'factor_analyse/factor_mining'
    for stem in ['salience_distortion_factor','salience_max_control','salience_active_state']:
        spec=load_factor(root/(stem+'.py'))
        assert spec.meta['factor_name']==stem
    state=importlib.import_module('factor_analyse.factor_mining.salience_active_state')
    assert state.SETTING['preprocessing']=='none'

def tied_context():
    ctx=context(days=8,assets=21)
    ctx['close'].iloc[:,:]=100.
    ctx['close'].iloc[:,0]=[64,96,48,72,36,54,27,40.5]
    return ctx

def test_uniform_weight_state_is_exactly_inactive():
    m=importlib.import_module(MODULE);out=m.measurement_components(tied_context())
    assert out['candidate'].iloc[-1,0]==0.
    assert out['state'].iloc[-1,0]==0.
    assert m.salience_distortion([.1,.2,.3],[1.,1.,1.],.7)==0.
    assert m.salience_distortion([.1,-.2,.4],[1.,2.,3.],1.)==0.

def test_calendar_gap_invalidates_daily_window():
    m=importlib.import_module(MODULE);ctx=tied_context()
    dates=pd.to_datetime(['2024-01-01','2024-01-02','2024-01-03','2024-01-04',
                          '2024-01-06','2024-01-07','2024-01-08','2024-01-09'])
    for frame in ctx.values():frame.index=dates
    out=m.calc_factor(ctx)
    assert out.index.equals(dates)
    assert out.iloc[-1].isna().all()

def test_overflowed_return_excluded_from_peer_benchmark():
    m=importlib.import_module(MODULE);ctx=context(assets=22)
    ctx['close'].iloc[-2,-1]=1e-300;ctx['close'].iloc[-1,-1]=1e300
    out=m.measurement_components(ctx)
    assert np.isfinite(out['market'].iloc[-1,0])
    assert np.isnan(out['candidate'].iloc[-1,-1])
