import math

import numpy as np
import pandas as pd
import pytest

from factor_analyse.factor_mining import signed_shock_recovery_30m as factor
from Reinforcement_Learning.dfq_b1_controls import event_controls


def bars(day="2024-06-30", n=1):
    grid = pd.date_range(day, periods=288, freq="5min")
    columns = [f"C{i:02d}" for i in range(n)]
    return {field: pd.DataFrame(value, index=grid, columns=columns)
            for field, value in zip(factor.FIELDS, [100., 100., 10., 5., 10.], strict=True)}


def shock(ctx, k, sign, recovery, coin=0):
    ctx["close"].iloc[k, coin] = 100 * np.exp(sign * .1)
    ctx["taker_buy_quote_volume"].iloc[k, coin] = 8. if sign > 0 else 2.
    if k + 6 < len(ctx["close"]):
        ctx["close"].iloc[k+6, coin] = 100 * np.exp(-sign * .1 * recovery)


@pytest.mark.parametrize(("k", "sign", "fraction", "score"), [
    (6, 1, 1., -1.), (281, -1, 1., 1.), (9, 1, .3, -.3), (9, -1, .3, .3),
    (9, -1, -.2, 0.), (9, 1, 1.5, -1.), (5, 1, 1., 0.), (282, -1, 1., 0.),
])
def test_reference_cases(k, sign, fraction, score):
    ctx = bars()
    shock(ctx, k, sign, fraction)
    assert factor.calc_factor(ctx).iat[0, 0] == pytest.approx(score)
    detail = event_controls(ctx).iloc[0]
    assert detail.event_bar == (k if 6 <= k <= 281 else -1)
    assert detail.C_status == ("eligible_not_triggered" if k in (5, 282)
                               else "triggered_true_zero" if score == 0 else "triggered_nonzero")


def test_earliest_same_event_for_c_and_s():
    ctx = bars()
    shock(ctx, 20, -1, .5)
    shock(ctx, 40, 1, 2)
    ctx["close"].iloc[19, 0] = 100*np.exp(.02)
    row = event_controls(ctx).iloc[0]
    assert row.event_bar == 20
    assert row.C == pytest.approx(.5)
    assert row.S == pytest.approx(.2)


@pytest.mark.parametrize(("sign", "buy"), [(1, 6.), (-1, 4.)])
def test_exact_imbalance_boundary_included(sign, buy):
    ctx = bars()
    shock(ctx, 20, sign, .5)
    ctx["taker_buy_quote_volume"].iloc[20, 0] = buy
    assert factor.calc_factor(ctx).iat[0, 0] == pytest.approx(-sign * .5)


@pytest.mark.parametrize(("field", "value"), [
    ("quote_volume", 0), ("trade_count", 0), ("taker_buy_quote_volume", 11),
    ("taker_buy_quote_volume", -1), ("close", 0), ("open", np.inf),
])
def test_invalid_coin_and_provider_exclusion_propagate(field, value):
    ctx = bars(n=2)
    ctx[field].iloc[287, 0] = value
    detail = event_controls(ctx)
    assert detail.C_status.tolist() == ["input_missing", "eligible_not_triggered"]


def test_date_grid_missing_duplicate_unsorted_or_shifted():
    ctx = bars()
    for key in (slice(None, -1), np.r_[0, np.arange(2, 288)]):
        assert factor.calc_factor({k: v.iloc[key] for k,v in ctx.items()}).isna().all().all()
    for index in (np.r_[0, np.arange(287)], np.arange(287, -1, -1)):
        with pytest.raises(ValueError, match="chronological"):
            factor.calc_factor({k: v.iloc[index] for k,v in ctx.items()})
    shifted = {k:v.set_axis(v.index + pd.Timedelta(minutes=1)) for k,v in ctx.items()}
    assert factor.calc_factor(shifted).isna().all().all()


def reference(o, c, q, b, n):
    if not all(math.isfinite(v) and x > 0 and y > 0 and a > 0 and t > 0 and 0 <= z <= a
               for x,y,a,z,t in zip(o,c,q,b,n) for v in (x,y,a,z,t)):
        return np.nan
    sorted_q = sorted(q)
    low, remainder = divmod(287*4, 5)
    threshold = sorted_q[low] + (sorted_q[low+1] - sorted_q[low]) * (remainder/5)
    for k in range(6, 282):
        f, r = 2*(b[k]/q[k])-1, math.log(c[k]/o[k])
        if q[k] >= threshold and abs(f) >= .20 and r*f > 0:
            s = math.copysign(1., f)
            return -s*min(1., max(0., -s*math.log(c[k+6]/o[k+1])/abs(r)))
    return 0.


def test_random_scalar_and_month_end_prefix():
    rng = np.random.default_rng(93)
    inputs = bars(n=30)
    july = bars(day="2024-07-01", n=30)
    for field in factor.FIELDS:
        inputs[field] = pd.concat([inputs[field], july[field]])
    inputs["close"] *= np.exp(rng.normal(0., .01, size=inputs["close"].shape))
    inputs["quote_volume"] *= rng.uniform(1, 10, size=inputs["close"].shape)
    inputs["taker_buy_quote_volume"] = inputs["quote_volume"] * rng.random(inputs["close"].shape)
    inputs["trade_count"].iloc[-1, 1] = np.nan
    actual = factor.calc_factor(inputs)
    expected = np.empty(actual.shape)
    for i in range(2):
        for j in range(30):
            expected[i,j] = reference(*(inputs[f].iloc[i*288:(i+1)*288,j].to_numpy() for f in factor.FIELDS))
    np.testing.assert_array_equal(actual.isna(), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    cutoff = {f:v.iloc[:288].copy() for f,v in inputs.items()}
    pd.testing.assert_frame_equal(actual.iloc[:1], factor.calc_factor(cutoff))
    changed = {f:v.copy() for f,v in inputs.items()}
    changed["quote_volume"].iloc[288:] *= 100
    pd.testing.assert_frame_equal(actual.iloc[:1], factor.calc_factor(changed).iloc[:1])


def test_linear_q80_not_lower_interpolation_and_equality():
    ctx = bars()
    q = ctx["quote_volume"].iloc[:, 0].copy()
    q.iloc[231:] = 100
    q.iloc[[9, 230]] = 20
    ctx["quote_volume"].iloc[:, 0] = q
    ctx["taker_buy_quote_volume"] = ctx["quote_volume"] * .5
    shock(ctx, 9, -1, .5)
    assert event_controls(ctx).iloc[0].event_bar == 9
    ctx["quote_volume"].iloc[230:, 0] = 100
    assert event_controls(ctx).iloc[0].event_bar == -1
