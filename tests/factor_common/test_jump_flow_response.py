"""Observable post-jump pressure changes: hand oracle, timing, and prefix tests."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
import pytest
from factor_common.loader import load_factor

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'factor_analyse/factor_mining/intraday_jump_flow_exhaustion_factor.py'


def module():
    return load_factor(SOURCE).calc_factor.__globals__


def inputs(jump_at=100):
    r = np.tile([.001, -.001], 144)[:, None]
    r[jump_at, 0] = .020
    q = np.ones_like(r)
    f = np.zeros_like(r)
    return r, q, f


def test_buy_pressure_fade_has_known_jump_weight_and_direction():
    g = module(); r, q, f = inputs()
    f[101:113] = .6; f[-12:] = .2
    out = g['_daily_response'](r, q, f, np.array([True]), g['SETTING']['params'])
    np.testing.assert_allclose(out['control'], [400/687], atol=1e-12)
    np.testing.assert_allclose(out['candidate'], [400/687*.4], atol=1e-12)
    np.testing.assert_allclose(out['state'], out['candidate'], atol=1e-12)
    assert out['event_count'][0] == 1
    assert g['SETTING']['factor_direction'] == -1


def test_continuing_buying_changes_sign_instead_of_being_dropped():
    g=module(); r,q,f=inputs(); f[101:113]=.2; f[-12:]=.6
    out=g['_daily_response'](r,q,f,np.array([True]),g['SETTING']['params'])
    np.testing.assert_allclose(out['candidate'], [-400/687*.4],atol=1e-12)
    assert out['state'][0]==0


def test_event_bar_excluded_and_quote_weights_applied():
    g=module(); r,q,f=inputs(); f[100]=1; f[101]=1; q[101]=11
    out=g['_daily_response'](r,q,f,np.array([True]),g['SETTING']['params'])
    np.testing.assert_allclose(out['candidate'], [400/687*.5],atol=1e-12)


@pytest.mark.parametrize('k,expected',[ (263,1), (264,0), (287,0)])
def test_event_boundary_leaves_disjoint_post_and_late_windows(k,expected):
    g=module(); r,q,f=inputs(k)
    out=g['_daily_response'](r,q,f,np.array([True]),g['SETTING']['params'])
    assert out['event_count'][0]==expected
    if not expected: assert out['candidate'][0]==out['control'][0]==0


def test_zero_is_legal_but_flat_and_invalid_are_nan():
    g=module(); r,q,f=inputs(); r[100]=.001
    out=g['_daily_response'](r,q,f,np.array([True]),g['SETTING']['params'])
    assert out['candidate'][0]==out['control'][0]==out['state'][0]==0
    for rr,good in [(r,np.array([False])), (r*0,np.array([True]))]:
        out=g['_daily_response'](rr,q,f,good,g['SETTING']['params'])
        assert np.isnan(out['candidate'][0])


def test_complete_history_smoothing_and_prefix_equality():
    g=module()
    ctx=runpy.run_path(str(ROOT/'tests/factor_common/test_idiosyncratic_jump.py'))['context']()
    ctx['taker_buy_quote_volume'].iloc[39*288+101:39*288+113,0]=80
    ctx['taker_buy_quote_volume'].iloc[39*288+276:40*288,0]=60
    full=g['calc_factor'](ctx)
    np.testing.assert_allclose(full.iloc[39,0],400/687*.4/20,atol=1e-10)
    assert full.iloc[:39,0].isna().all()
    short=g['calc_factor']({k:v.iloc[:40*288] for k,v in ctx.items()})
    pd.testing.assert_frame_equal(full.iloc[:40],short)
    ctx['trade_count'].iloc[22*288,0]=0
    assert g['calc_factor'](ctx).iloc[22:,0].isna().all()


def test_mechanism_state_preserves_native_zero_not_cross_sectional_rank():
    state = load_factor(SOURCE.with_name('intraday_jump_flow_exhaustion_state.py'))
    control = load_factor(SOURCE.with_name('intraday_jump_flow_exhaustion_control.py'))
    assert state.setting['preprocessing'] == 'none'
    assert control.setting['preprocessing'] == 'mad_rank'
    ctx=runpy.run_path(str(ROOT/'tests/factor_common/test_idiosyncratic_jump.py'))['context'](40)
    out=state.calc_factor(ctx)
    # All observed flows equal zero: an existing jump must not create state>0.
    assert (out.iloc[-1]==0).all()
