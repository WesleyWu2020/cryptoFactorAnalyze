"""Label-free exact sequence/permutation and raw day-contract oracles."""
import importlib,itertools
import numpy as np
import pandas as pd
import pytest
M='factor_analyse.factor_mining.volume_flow_sequence_factor'

def context(days=8,assets=4):
    rng=np.random.default_rng(1049);idx=pd.date_range('2024-01-01',periods=days*288,freq='5min',name='date')
    q=pd.DataFrame(rng.uniform(1,10,(len(idx),assets)),index=idx,columns=[f'A{i}' for i in range(assets)])
    b=q*pd.DataFrame(rng.uniform(.1,.9,q.shape),index=idx,columns=q.columns)
    return {'quote_volume':q,'taker_buy_quote_volume':b,'trade_count':q*0+10,'__eligible__':q.notna()}

def test_fractional_quote_buckets_hand_oracle():
    m=importlib.import_module(M)
    np.testing.assert_allclose(m.bucket_imbalances(np.array([3.,1.]),np.array([3.,0.]),2),[1.,0.],atol=1e-14)
    assert np.isnan(m.bucket_imbalances(np.array([0.,1.]),np.array([0.,.5]),2)).all()

def test_exact_conditional_permutation_enumeration():
    m=importlib.import_module(M);z=np.array([.9,-.5,.2,-.3,.7,.1])
    actual,expected,tail,excess=m.sequence_statistics(z,3)
    vals=[np.mean(np.array((*p,*z[-3:]))[:-1]*np.array((*p,*z[-3:]))[1:]) for p in itertools.permutations(z[:3])]
    assert actual==pytest.approx(np.mean(z[:-1]*z[1:]))
    assert expected==pytest.approx(np.mean(vals),abs=1e-14)
    assert tail==pytest.approx(z[-3:].mean())
    assert excess==pytest.approx(actual-expected)

def test_rearrangement_changes_sequence_not_distribution_control():
    m=importlib.import_module(M)
    z=np.array([.9,.9,-.9,.4,.4,.4]);w=np.array([.9,-.9,.9,.4,.4,.4])
    a,e,t,_=m.sequence_statistics(z,3);a2,e2,t2,_=m.sequence_statistics(w,3)
    assert a!=pytest.approx(a2);assert e==pytest.approx(e2);assert t==t2

def test_sign_exchange_and_constant_zero_state():
    m=importlib.import_module(M);z=np.linspace(-.8,.9,12)
    a,e,t,x=m.sequence_statistics(z,3);aa,ee,tt,xx=m.sequence_statistics(-z,3)
    assert aa==pytest.approx(a);assert ee==pytest.approx(e);assert tt==pytest.approx(-t);assert xx==pytest.approx(x)
    for v in (0.,.1,.5,-.7):
        a,e,t,x=m.sequence_statistics(np.full(12,v),3)
        assert e==a and x==0.;assert t*a==pytest.approx(v**3)

def test_complete_day_and_calendar_smoothing():
    m=importlib.import_module(M);ctx=context();o=m.measurement_components(ctx)
    assert o['candidate'].shape==(8,4)
    assert o['candidate'].iloc[:4].isna().all().all()
    assert o['candidate'].iloc[4:].notna().all().all()
    pd.testing.assert_frame_equal(o['candidate'].notna(),o['control'].notna())
    ctx['quote_volume'].iloc[0,0]=0;ctx['__eligible__'].iloc[300,1]=False
    o=m.measurement_components(ctx)
    assert np.isnan(o['candidate'].iloc[4,0]);assert np.isfinite(o['candidate'].iloc[5,0])
    assert np.isnan(o['candidate'].iloc[5,1]);assert np.isfinite(o['candidate'].iloc[6,1])

def test_missing_bar_and_constant_balanced_flow():
    m=importlib.import_module(M);ctx=context()
    for k in ctx:ctx[k]=ctx[k].drop(index=ctx[k].index[20])
    assert m.calc_factor(ctx).iloc[4].isna().all()
    ctx=context();ctx['taker_buy_quote_volume']=ctx['quote_volume']*.5
    o=m.measurement_components(ctx)
    for key in ('candidate','control','state'):assert o[key].iloc[4:].eq(0).all().all()

def test_daily_cutoff_and_quote_scale():
    m=importlib.import_module(M);ctx=context();full=m.measurement_components(ctx)
    cut=pd.Timestamp('2024-01-06 23:55')
    short=m.measurement_components({k:v.loc[:cut] for k,v in ctx.items()})
    for k in full:pd.testing.assert_frame_equal(full[k].loc[:cut.normalize()],short[k])
    scaled={k:v.copy() for k,v in ctx.items()}
    for k in ['quote_volume','taker_buy_quote_volume']:scaled[k]*=1e6
    other=m.measurement_components(scaled)
    for k in full:np.testing.assert_allclose(full[k],other[k],atol=1e-13,equal_nan=True)

def test_independent_day_bucket_oracle():
    m=importlib.import_module(M);ctx=context();o=m.measurement_components(ctx);daily=[];controls=[]
    for day in o['candidate'].index:
        q=ctx['quote_volume'].loc[str(day.date()),'A0'].to_numpy();b=ctx['taker_buy_quote_volume'].loc[str(day.date()),'A0'].to_numpy()
        # Independent interval intersection, no production bucket utility.
        edges=np.linspace(0,q.sum(),13);ends=np.cumsum(q);starts=ends-q;z=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            signed=sum(max(0,min(hi,e)-max(lo,s))*(2*bb/qq-1) for s,e,qq,bb in zip(starts,ends,q,b))
            z.append(signed/(hi-lo))
        z=np.array(z);a=np.mean(z[:-1]*z[1:]);t=z[-3:].mean();v=z[:9];E=((v.sum()**2-(v*v).sum())/9+v.mean()*z[9]+sum(z[9:-1]*z[10:]))/11
        daily.append(t*a);controls.append(t*E)
    assert o['candidate'].iloc[-1,0]==pytest.approx(np.mean(daily[-5:]),abs=1e-13)
    assert o['control'].iloc[-1,0]==pytest.approx(np.mean(controls[-5:]),abs=1e-13)

def test_loader_and_native_state():
    from pathlib import Path
    from factor_common.loader import load_factor
    root=Path(__file__).resolve().parents[2]/'factor_analyse/factor_mining'
    for stem in ['volume_flow_sequence_factor','volume_flow_permutation_control','volume_flow_serial_state']:
        spec=load_factor(root/(stem+'.py'));assert spec.meta['factor_name']==stem
        assert spec.setting['data_frequency']=='5m'
    state=importlib.import_module('factor_analyse.factor_mining.volume_flow_serial_state');assert state.SETTING['preprocessing']=='none'
