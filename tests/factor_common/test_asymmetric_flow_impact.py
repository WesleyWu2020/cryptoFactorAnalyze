"""Hand-computable directional impact and causal-prefix checks; no market labels."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_common.loader import load_factor

ROOT = Path(__file__).resolve().parents[2]
FACTOR = ROOT / 'factor_analyse/factor_mining/asymmetric_flow_fragility_factor.py'


def context():
    q = np.tile([-.4, -.2, .2, .4], 35)
    dates = pd.date_range('2024-01-01', periods=len(q) + 1)
    r = np.column_stack([.1 * q.clip(0) + .3 * q.clip(max=0),
                         .3 * q.clip(0) + .1 * q.clip(max=0), .2 * q])
    close = pd.DataFrame(np.vstack([np.ones(3), np.cumprod(1 + r, axis=0)]),
                         index=dates, columns=['thin_bid', 'thin_ask', 'symmetric'])
    flow = pd.DataFrame(np.tile(np.r_[0., q][:, None], (1, 3)), index=dates, columns=close.columns)
    amount = close * 0 + 100.
    return {'close': close, 'quote_volume': amount, 'taker_buy_quote_volume': (flow + 1) * 50.}


def test_sell_vs_buy_impact_has_known_scale_and_direction():
    spec = load_factor(FACTOR)
    result = spec.calc_factor(context())
    np.testing.assert_allclose(result.iloc[-1], [.5, -.5, 0.], atol=1e-10)
    assert result.iloc[:79].isna().all().all()
    assert result.iloc[79:].notna().all().all()


def test_missing_flow_and_degenerate_design_do_not_create_zero_signals():
    spec = load_factor(FACTOR)
    data = context()
    data['taker_buy_quote_volume'].loc[:, 'thin_bid'] = 50.
    data['quote_volume'].iloc[-1, 1] = 0.
    result = spec.calc_factor(data)
    assert result['thin_bid'].isna().all()
    assert pd.isna(result.iloc[-1, 1])


@pytest.mark.parametrize('cutoff', [90, 115])
def test_truncation_preserves_values_axes_and_nan_masks(cutoff):
    spec = load_factor(FACTOR)
    data = context()
    full = spec.calc_factor(data)
    truncated = spec.calc_factor({key: frame.iloc[:cutoff] for key, frame in data.items()})
    pd.testing.assert_frame_equal(full.iloc[:cutoff], truncated, atol=1e-12, rtol=0)


def minute_context():
    dates = pd.date_range('2024-01-01', periods=25 * 288, freq='5min')
    q = np.tile([-.4, -.2, .2, .4], len(dates) // 4)
    flow = pd.DataFrame(np.column_stack([q, q]), index=dates, columns=['thin_bid', 'thin_ask'])
    ret = pd.DataFrame(np.column_stack([.001*q.clip(0)+.003*q.clip(max=0),
                                       .003*q.clip(0)+.001*q.clip(max=0)]), index=dates, columns=flow.columns)
    opening = flow * 0 + 100.
    closing = opening * (1 + ret)
    high = opening.where(opening > closing, closing) * 1.001
    low = opening.where(opening < closing, closing) * .999
    amount = opening.copy()
    return {'open': opening, 'close': closing, 'high': high, 'low': low,
            'quote_volume': amount, 'volume': amount / ((opening + closing) / 2),
            'trade_count': opening * 0 + 10., 'taker_buy_quote_volume': (flow + 1) * amount / 2}


def test_minute_measurement_recovers_known_asymmetry_without_future_days():
    spec = load_factor(ROOT / 'factor_analyse/factor_mining/intraday_asymmetric_flow_fragility_factor.py')
    data = minute_context()
    full = spec.calc_factor(data)
    np.testing.assert_allclose(full.iloc[-1], [.5, -.5], atol=1e-10)
    assert full.iloc[:19].isna().all().all()
    trimmed = spec.calc_factor({k: v.iloc[:22*288] for k,v in data.items()})
    pd.testing.assert_frame_equal(full.iloc[:22], trimmed)


def test_minute_incomplete_or_illegal_day_is_not_repaired_with_zero():
    spec = load_factor(ROOT / 'factor_analyse/factor_mining/intraday_asymmetric_flow_fragility_factor.py')
    data = minute_context()
    data['trade_count'].iloc[-1, 0] = 0.
    data['taker_buy_quote_volume'].iloc[-1, 1] = 101.
    assert spec.calc_factor(data).iloc[-1].isna().all()
