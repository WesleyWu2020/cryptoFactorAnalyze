"""No-label tests of side-specific transaction-price pressure."""
import importlib
import numpy as np
import pandas as pd
import pytest
M='factor_analyse.factor_mining.aggressor_price_pressure_factor'

def context(days=45,assets=24):
    rng=np.random.default_rng(20261022)
    dates=pd.date_range('2024-01-01',periods=days);cols=[f'A{k}' for k in range(assets)]
    v=rng.uniform(100,10000,(days,assets));b=v*rng.uniform(.2,.8,(days,assets))
    price=np.exp(rng.normal(2,.4,(days,assets)));g=rng.normal(.003,.02,(days,assets))
    pb=price*np.exp(g/2);ps=price*np.exp(-g/2)
    out={k:pd.DataFrame(a,index=dates,columns=cols) for k,a in
         {'volume':v,'quote_volume':b*pb+(v-b)*ps,'taker_buy_base_volume':b,
          'taker_buy_quote_volume':b*pb,'high':np.maximum(pb,ps)*1.03,'low':np.minimum(pb,ps)*.97}.items()}
    out['__eligible__']=out['volume'].notna();return out

def test_quadrant_hand_oracle():
    m=importlib.import_module(M);ctx=context(days=20,assets=4)
    f=np.array([.5,-.5,.5,-.5]);g=np.array([.2,.2,-.2,-.2]);b=(f+1)/2*100
    pb=10*np.exp(g/2);ps=10*np.exp(-g/2)
    for k,a in {'volume':np.ones(4)*100,'quote_volume':b*pb+(100-b)*ps,
        'taker_buy_base_volume':b,'taker_buy_quote_volume':b*pb,
        'high':np.maximum(pb,ps)*1.01,'low':np.minimum(pb,ps)*.99}.items():ctx[k].iloc[:,:]=a
    out=m.measurement_components(ctx)
    np.testing.assert_allclose(out['candidate'].iloc[-1],[.1,-.1,-.1,.1],atol=1e-14)
    np.testing.assert_allclose(out['state'].iloc[-1],[.2,.2,0,0],atol=1e-14)

def test_independent_scalar_formula():
    m=importlib.import_module(M);ctx=context();o=m.measurement_components(ctx)
    for col in ctx['volume']:
        xs=[];cs=[];gs=[]
        for d in ctx['volume'].index[-20:]:
            v,q,b,bq,h,l=[ctx[k].at[d,col] for k in ['volume','quote_volume','taker_buy_base_volume','taker_buy_quote_volume','high','low']]
            f=2*b/v-1;g=np.log((bq/b)/((q-bq)/(v-b)))
            xs.append(f*g);cs.append(f*np.log(h/l));gs.append(g)
        assert o['candidate'].iloc[-1][col]==pytest.approx(np.mean(xs),abs=1e-14)
        assert o['control'].iloc[-1][col]==pytest.approx(np.mean(cs),abs=1e-14)
        assert o['state'].iloc[-1][col]==pytest.approx(max(np.mean(gs),0),abs=1e-14)

def test_invalid_side_volume_and_bounds():
    m=importlib.import_module(M);ctx=context()
    ctx['taker_buy_base_volume'].iloc[-1,0]=0
    ctx['taker_buy_quote_volume'].iloc[-1,1]=ctx['quote_volume'].iloc[-1,1]
    ctx['taker_buy_base_volume'].iloc[-1,2]=2*ctx['volume'].iloc[-1,2]
    ctx['taker_buy_quote_volume'].iloc[-1,3]=ctx['taker_buy_base_volume'].iloc[-1,3]*ctx['high'].iloc[-1,3]*1.1
    o=m.measurement_components(ctx)
    for k in ['candidate','control','state']:assert o[k].iloc[-1,:4].isna().all()

def test_valid_zero_and_matched_mask():
    m=importlib.import_module(M);ctx=context()
    for k,a in {'volume':100.,'quote_volume':1000.,'taker_buy_base_volume':50.,'taker_buy_quote_volume':500.,'high':10.,'low':10.}.items():ctx[k].iloc[:,:]=a
    o=m.measurement_components(ctx)
    for k in ['candidate','control','state']:
        assert o[k].iloc[-1].eq(0).all()
        pd.testing.assert_frame_equal(o[k].notna(),o['candidate'].notna())
    assert o['candidate'].iloc[:19].isna().all().all()

def test_calendar_gap_and_pit_reentry():
    m=importlib.import_module(M);ctx=context();ctx['__eligible__'].iloc[-10,0]=False
    assert np.isnan(m.calc_factor(ctx).iloc[-1,0])
    gap=ctx['volume'].index[-7]
    out=m.calc_factor({k:v.drop(index=gap) for k,v in ctx.items()})
    assert out.iloc[-1].isna().all()

def test_cutoff_and_scale_invariance():
    m=importlib.import_module(M);ctx=context();cut=ctx['volume'].index[30]
    full=m.measurement_components(ctx)
    short=m.measurement_components({k:v.loc[:cut] for k,v in ctx.items()})
    scaled={k:v.copy() for k,v in ctx.items()}
    for k in ['quote_volume','taker_buy_quote_volume','high','low']:scaled[k]*=100
    changed=m.measurement_components(scaled)
    for k in ['candidate','control','state']:
        pd.testing.assert_frame_equal(full[k].loc[:cut],short[k])
        np.testing.assert_allclose(full[k],changed[k],atol=1e-13,equal_nan=True)
    for k in ['volume','quote_volume','taker_buy_base_volume','taker_buy_quote_volume']:scaled[k].loc[scaled[k].index>cut]*=5
    perturbed=m.measurement_components(scaled)
    for k in ['candidate','control','state']:np.testing.assert_allclose(full[k].loc[:cut],perturbed[k].loc[:cut],atol=1e-13,equal_nan=True)

def test_contract_native_state():
    from pathlib import Path
    from factor_common.loader import load_factor
    root=Path(__file__).resolve().parents[2]/'factor_analyse/factor_mining'
    for stem in ['aggressor_price_pressure_factor','aggressor_range_pressure_control','aggressor_price_separation_state']:
        spec=load_factor(root/(stem+'.py'));assert spec.meta['factor_name']==stem
    state=importlib.import_module('factor_analyse.factor_mining.aggressor_price_separation_state')
    assert state.SETTING['preprocessing']=='none'
