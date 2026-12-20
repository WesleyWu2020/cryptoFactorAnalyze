"""Causal leave-self-out residual jumps with known market beta and raw score."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_common.loader import load_factor

SOURCE = Path(__file__).resolve().parents[2] / "factor_analyse/factor_mining/intraday_idiosyncratic_upside_jump_factor.py"


def context(days=43, count=23, jump_day=39):
    market = np.tile([.001, .001, -.001, -.001], 72)
    own = np.tile([.001, -.001], 144)
    returns = np.tile(market[None, :, None], (days, 1, count))
    residual = np.tile(own, (days, 1))
    if jump_day is not None:
        residual[jump_day, 100] = .020
    returns[:, :, 0] += residual
    close = 100 * np.exp(returns.cumsum(axis=1))
    opening = np.concatenate([np.full((days, 1, count), 100.), close[:, :-1]], axis=1)
    index = pd.date_range("2024-01-01", periods=days * 288, freq="5min")
    columns = ["own"] + [f"peer{k}" for k in range(count - 1)]
    frame = lambda a: pd.DataFrame(a.reshape(-1, count), index=index, columns=columns)
    amount = np.full_like(close, 100.)
    return {"open": frame(opening), "close": frame(close),
            "high": frame(np.maximum(opening, close) * 1.001),
            "low": frame(np.minimum(opening, close) * .999),
            "quote_volume": frame(amount), "volume": frame(amount / ((opening + close) / 2)),
            "trade_count": frame(amount), "taker_buy_quote_volume": frame(amount / 2),
            "__eligible__": frame(np.ones_like(close, dtype=bool))}


def test_known_beta_removes_common_move_and_retains_private_jump():
    spec = load_factor(SOURCE)
    parts = spec.calc_factor.__globals__["measurement_components"](context())
    assert parts["state"].iloc[:20].isna().all().all()
    np.testing.assert_allclose(parts["state"].iloc[39, 0], 1., atol=1e-12)
    np.testing.assert_allclose(parts["candidate"].iloc[39, 0], 400 / 687, atol=1e-10)
    out = spec.calc_factor(context())
    assert out.iloc[:39, 0].isna().all()
    np.testing.assert_allclose(out.iloc[39, 0], 400 / 687 / 20, atol=1e-10)
    assert spec.setting["factor_direction"] == -1


def test_current_day_jump_cannot_enter_beta_fit_and_market_excludes_self():
    spec = load_factor(SOURCE)
    a = spec.calc_factor.__globals__["measurement_components"](context(jump_day=None))
    b = spec.calc_factor.__globals__["measurement_components"](context())
    np.testing.assert_allclose(a["state"].iloc[39], b["state"].iloc[39], atol=1e-12)
    # An own jump must not enter its own benchmark; otherwise expected400/687 fails.
    assert b["candidate"].iloc[39, 0] > .58


@pytest.mark.parametrize("days", [40, 42])
def test_full_vs_cutoff_prefix(days):
    spec = load_factor(SOURCE)
    ctx = context()
    full = spec.calc_factor(ctx)
    short = spec.calc_factor({k: v.iloc[:days * 288] for k, v in ctx.items()})
    pd.testing.assert_frame_equal(full.iloc[:days], short)


def test_twenty_other_valid_members_required_without_changing_own_eligibility():
    spec = load_factor(SOURCE)
    assert spec.calc_factor(context(count=20))["own"].isna().all()
    assert np.isfinite(spec.calc_factor(context(count=21)).iloc[39, 0])


def test_invalid_pit_peer_cannot_enter_benchmark():
    spec = load_factor(SOURCE)
    ctx = context(count=21)
    ctx["__eligible__"].loc[:, "peer0"] = False
    assert spec.calc_factor(ctx)["own"].isna().all()


def test_invalid_own_day_breaks_full_calendar_history_and_smoothing():
    spec = load_factor(SOURCE)
    ctx = context()
    ctx["trade_count"].iloc[22 * 288, 0] = 0
    assert spec.calc_factor(ctx).iloc[22:, 0].isna().all()


def test_pure_common_motion_is_undefined_residual_not_zero_jump():
    spec = load_factor(SOURCE)
    ctx = context()
    for key in ctx:
        ctx[key].loc[:, "own"] = ctx[key]["peer0"]
    assert spec.calc_factor(ctx)["own"].isna().all()


def test_centered_pooled_beta_uses_exact_twenty_prior_days_with_drift():
    spec = load_factor(SOURCE)
    ctx = context(days=43, jump_day=None)
    market = np.tile([.0012, .0012, -.0008, -.0008], 72)
    residual = np.tile([.001, -.001], 144)
    slopes = np.r_[np.ones(25), np.full(18, 2.)]
    returns = np.tile(market[None, :, None], (43, 1, 23))
    # Nonzero own intercept is essential: market drift alone would leave the
    # uncentered slope equal to the centered one in this orthogonal example.
    returns[:, :, 0] = slopes[:, None] * market + residual + .0003
    close = 100 * np.exp(returns.cumsum(axis=1))
    opening = np.concatenate([np.full((43, 1, 23), 100.), close[:, :-1]], axis=1)
    for key, value in {"close": close, "open": opening,
                       "high": np.maximum(opening, close) * 1.001,
                       "low": np.minimum(opening, close) * .999,
                       "volume": 100 / ((opening + close) / 2)}.items():
        ctx[key].iloc[:, :] = value.reshape(-1, 23)
    state = spec.calc_factor.__globals__["measurement_components"](ctx)["state"]
    for day in (20, 26, 40, 42):
        x = returns[day - 20:day, :, 1].reshape(-1)
        y = returns[day - 20:day, :, 0].reshape(-1)
        expected = ((x - x.mean()) * (y - y.mean())).mean() / np.var(x)
        uncentered = (x * y).sum() / (x * x).sum()
        assert abs(expected - uncentered) > .01
        np.testing.assert_allclose(state.iloc[day, 0], expected, atol=1e-12)
