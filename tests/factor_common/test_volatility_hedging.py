"""Synthetic oracles; no market data or empirical future labels."""
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

MODULE = 'factor_analyse.factor_mining.volatility_hedging_factor'


def context(days=300, assets=24):
    rng = np.random.default_rng(718)
    index = pd.date_range('2023-07-01', periods=days, name='date')
    columns = [f'A{i}' for i in range(assets)]
    r = rng.normal(0, .02, (days, assets)) + rng.normal(0, .015, (days, 1))
    close = pd.DataFrame(100*np.cumprod(1+r, axis=0), index=index, columns=columns)
    rv = pd.DataFrame(np.exp(rng.normal(-3, .25, (days, assets))
                             + rng.normal(0, .25, (days, 1))), index=index, columns=columns)
    return {'close': close, 'realized_vol_5m_daily': rv, '__eligible__': close.notna()}


def test_independent_lstsq_oracle_and_mask():
    m = importlib.import_module(MODULE)
    ctx = context(); o = m.measurement_components(ctx)
    c, v = ctx['close'], ctx['realized_vol_5m_daily']**2
    r = c/c.shift(1)-1
    for j in [0, 12]:
        others = c.columns.drop(c.columns[j])
        market = r[others].mean(axis=1)
        broad = np.log(v[others].where(r[others].notna()).mean(axis=1))
        own = np.log(v.iloc[:, j]).where(r.iloc[:, j].notna())
        shock = broad-broad.shift(1).rolling(20, min_periods=15).mean()
        ownshock = own-own.shift(1).rolling(20, min_periods=15).mean()
        for t in [150, 220, 299]:
            frame = pd.concat([r.iloc[:, j], market, shock, ownshock], axis=1).iloc[max(0,t-119):t+1].dropna()
            assert len(frame) >= 80
            y = frame.iloc[:, 0].to_numpy()
            x = np.column_stack([np.ones(len(frame)), frame.iloc[:, 1:3]])
            expected = np.linalg.lstsq(x, y, rcond=None)[0][2]
            x[:, 2] = frame.iloc[:, 3]
            control = np.linalg.lstsq(x, y, rcond=None)[0][2]
            assert o['candidate'].iloc[t, j] == pytest.approx(expected, abs=1e-12)
            assert o['control'].iloc[t, j] == pytest.approx(control, abs=1e-12)
            assert o['state'].iloc[t, j] == pytest.approx(max(shock.iloc[t], 0))
    assert o['candidate'].notna().equals(o['control'].notna())


def test_partial_beta_removes_correlated_market_component():
    m = importlib.import_module(MODULE)
    rng = np.random.default_rng(91)
    idx = pd.date_range('2024-01-01', periods=120)
    market = pd.DataFrame(rng.normal(0, .02, (120, 1)), index=idx)
    shock = 12*market + pd.DataFrame(rng.normal(0, .2, (120, 1)), index=idx)
    y = 1.7*market - .025*shock + .004
    result = m.partial_beta(y, market, shock, y.notna(), 120, 80)
    assert result.iloc[-1, 0] == pytest.approx(-.025, abs=1e-12)
    assert m.partial_beta(y, market, 2*market, y.notna(), 120, 80).isna().all().all()


def test_cutoff_future_perturbation_and_missing_day():
    m = importlib.import_module(MODULE); ctx = context(); full = m.measurement_components(ctx)
    cutoff = ctx['close'].index[220]
    short = m.measurement_components({k:v.loc[:cutoff] for k,v in ctx.items()})
    for k in full: pd.testing.assert_frame_equal(full[k].loc[:cutoff], short[k])
    for k in ['close','realized_vol_5m_daily']: ctx[k].loc[ctx[k].index>cutoff] *= 7
    perturbed = m.measurement_components(ctx)
    for k in full: pd.testing.assert_frame_equal(full[k].loc[:cutoff], perturbed[k].loc[:cutoff])
    missing = ctx['close'].index[210]
    absent = m.measurement_components({k:v.drop(index=missing) for k,v in ctx.items()})
    for k in ctx: ctx[k].loc[missing] = False if k=='__eligible__' else np.nan
    explicit = m.measurement_components(ctx)
    for k in absent: pd.testing.assert_frame_equal(absent[k], explicit[k].drop(index=missing))


def test_pit_exclusion_and_minimum_other_support():
    m = importlib.import_module(MODULE); ctx = context(300,22)
    ctx['__eligible__'].iloc[:,0] = False
    before = m.measurement_components(ctx)
    for k in ['close','realized_vol_5m_daily']: ctx[k].iloc[:,0] *= np.exp(np.arange(300)*.1)
    after = m.measurement_components(ctx)
    for k in before: pd.testing.assert_frame_equal(before[k], after[k])
    assert before['candidate'].iloc[:,0].isna().all()
    assert before['candidate'].iloc[-1,1:].notna().all()
    ctx['__eligible__'].iloc[:,1] = False
    assert m.calc_factor(ctx).isna().all().all()


def test_own_excluded_from_market_shock_and_loader():
    m = importlib.import_module(MODULE); ctx = context(); before=m.measurement_components(ctx)
    ctx['realized_vol_5m_daily'].iloc[:,0] *= np.exp(np.sin(np.arange(300))*.8)
    after=m.measurement_components(ctx)
    pd.testing.assert_series_equal(before['market_shock'].iloc[:,0],after['market_shock'].iloc[:,0])
    ctx['realized_vol_5m_daily'].iloc[:,:] = .05
    assert m.calc_factor(ctx).isna().all().all()
    from factor_common.loader import load_factor
    root=Path(__file__).resolve().parents[2]/'factor_analyse/factor_mining'
    paths=[root/'volatility_hedging_factor.py',
           root/'_research_controls/volatility_hedging_control.py',
           root/'_research_controls/volatility_hedging_state.py']
    for p in paths: assert load_factor(p).meta['factor_name']==p.stem
    assert load_factor(paths[-1]).setting['preprocessing']=='none'


def test_membership_boundaries_and_wrapper_outputs():
    m=importlib.import_module(MODULE);ctx=context();day=ctx['close'].index[220]
    ctx['__eligible__'].iloc[220:,0]=False
    ctx['__eligible__'].iloc[240:,0]=True
    o=m.measurement_components(ctx)
    assert o['candidate'].iloc[220:241,0].isna().all()
    assert o['candidate'].iloc[241,0]==o['candidate'].iloc[241,0]
    # A jump on the entry day must not enter any historical return as eligible.
    ctx['close'].iloc[240,0]*=3
    changed=m.measurement_components(ctx)
    pd.testing.assert_series_equal(o['market_return'].iloc[240],changed['market_return'].iloc[240])
    control=importlib.import_module('factor_analyse.factor_mining._research_controls.volatility_hedging_control')
    state=importlib.import_module('factor_analyse.factor_mining._research_controls.volatility_hedging_state')
    pd.testing.assert_frame_equal(control.calc_factor(ctx),changed['control'])
    pd.testing.assert_frame_equal(state.calc_factor(ctx),changed['state'])
    # Once a return is valid, its own market index remains leave-own-out.
    own_market=changed['market_return'].iloc[:,0].copy()
    ctx['close'].iloc[250:,0]*=2
    pd.testing.assert_series_equal(own_market,m.measurement_components(ctx)['market_return'].iloc[:,0])


def test_minimum_observation_boundary():
    m=importlib.import_module(MODULE)
    rng=np.random.default_rng(11);idx=pd.date_range('2024-01-01',periods=100)
    market=pd.DataFrame(rng.normal(0,.01,(100,1)),index=idx)
    shock=pd.DataFrame(rng.normal(0,.2,(100,1)),index=idx)
    y=.5*market+.03*shock
    beta=m.partial_beta(y,market,shock,y.notna(),120,80)
    assert beta.iloc[:79].isna().all().all()
    assert beta.iloc[79,0]==pytest.approx(.03,abs=1e-12)
