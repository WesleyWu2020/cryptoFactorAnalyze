"""Hand-computable jump concentration and causal daily availability."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_common.loader import load_factor

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "factor_analyse/factor_mining"


def context(days=25):
    base = np.tile([.001, -.001], 144)
    up = base.copy()
    up[100] = .020
    down = -up
    smooth = base * np.sqrt(687 / 288)
    r = np.tile(np.column_stack([up, down, smooth]), (days, 1))
    index = pd.date_range("2024-01-01", periods=days * 288, freq="5min")
    columns = ["up_jump", "down_jump", "diffuse"]
    close = 100 * np.exp(np.cumsum(r.reshape(days, 288, 3), axis=1)).reshape(-1, 3)
    opening = np.concatenate([np.full((days, 1, 3), 100.),
                              close.reshape(days, 288, 3)[:, :-1]], axis=1).reshape(-1, 3)
    frame = lambda a: pd.DataFrame(a, index=index, columns=columns)
    amount = np.full_like(close, 100.)
    return {"open": frame(opening), "close": frame(close),
            "high": frame(np.maximum(opening, close) * 1.001),
            "low": frame(np.minimum(opening, close) * .999),
            "quote_volume": frame(amount), "volume": frame(amount / ((opening + close) / 2)),
            "trade_count": frame(amount), "taker_buy_quote_volume": frame(amount / 2),
            "__eligible__": frame(np.ones_like(close, dtype=bool))}


def test_positive_jump_is_distinct_from_same_total_variance_and_negative_jump():
    spec = load_factor(FOLDER / "intraday_upside_jump_lottery_factor.py")
    out = spec.calc_factor(context())
    np.testing.assert_allclose(out.iloc[-1], [400 / 687, 0., 0.], atol=1e-11)
    assert out.iloc[:19].isna().all().all()
    assert spec.setting["factor_direction"] == -1


def test_semivariance_control_measures_all_positive_bars():
    control = load_factor(FOLDER / "intraday_upside_semivariance_control.py")
    np.testing.assert_allclose(control.calc_factor(context()).iloc[-1],
                               [543 / 687, 144 / 687, .5], atol=1e-11)


def test_near_three_sigma_boundary_distinguishes_bv_finite_sample_correction():
    spec = load_factor(FOLDER / "intraday_upside_jump_lottery_factor.py")
    data = context(20)
    r = np.tile(np.tile([.001, -.001], 144)[:, None], (20, 3)).reshape(20, 288, 3)
    r[:, 100, 0] = .003795
    r[:, 100, 1] = .003800
    # BV/288 = pi/(2*287)*(285e-6 + .002*x).
    # x=.003795 is below the registered3sigma boundary; .003800 is above.
    # Omitting288/287 wrongly classifies the first value as a jump.
    close = 100 * np.exp(r.cumsum(axis=1))
    opening = np.concatenate([np.full((20, 1, 3), 100.), close[:, :-1]], axis=1)
    for key, values in {"open": opening, "close": close,
                        "high": np.maximum(opening, close) * 1.001,
                        "low": np.minimum(opening, close) * .999,
                        "volume": 100 / ((opening + close) / 2)}.items():
        data[key].iloc[:, :] = values.reshape(-1, 3)
    np.testing.assert_allclose(spec.calc_factor(data).iloc[-1],
                               [0., .0038**2 / (287e-6 + .0038**2), 0.], atol=1e-12)


@pytest.mark.parametrize("cutoff", [21, 23])
def test_prefix_cannot_be_changed_by_later_bars(cutoff):
    spec = load_factor(FOLDER / "intraday_upside_jump_lottery_factor.py")
    data = context()
    full = spec.calc_factor(data)
    short = spec.calc_factor({k: v.iloc[:cutoff * 288] for k, v in data.items()})
    pd.testing.assert_frame_equal(full.iloc[:cutoff], short)


def test_bad_or_missing_activity_is_not_treated_as_zero_jump():
    spec = load_factor(FOLDER / "intraday_upside_jump_lottery_factor.py")
    data = context()
    data["trade_count"].iloc[-1, 0] = 0.
    data["close"].iloc[-2, 1] = np.nan
    data["__eligible__"].iloc[-1, 2] = False
    assert spec.calc_factor(data).iloc[-1].isna().all()


def test_flat_day_is_undefined_not_a_valid_no_jump_observation():
    spec = load_factor(FOLDER / "intraday_upside_jump_lottery_factor.py")
    data = context()
    for key in ("open", "close", "high", "low"):
        data[key].loc[:, "diffuse"] = 100.
    data["volume"].loc[:, "diffuse"] = 1.
    assert spec.calc_factor(data)["diffuse"].isna().all()


def test_attention_state_uses_only_prior_day_volume_baseline():
    spec = load_factor(FOLDER / "intraday_jump_attention_state.py")
    data = context(65)
    for key in ("volume", "quote_volume", "trade_count", "taker_buy_quote_volume"):
        data[key].iloc[64 * 288:] *= 2
    out = spec.calc_factor(data)
    np.testing.assert_allclose(out.iloc[-1], np.log(2), atol=1e-12)
    assert out.iloc[:60].isna().all().all()


def test_attention_state_has_exact_sixty_day_history_on_nonconstant_volumes():
    spec = load_factor(FOLDER / "intraday_jump_attention_state.py")
    data = context(65)
    multiplier = np.repeat(np.arange(1, 66), 288)
    for key in ("volume", "quote_volume", "trade_count", "taker_buy_quote_volume"):
        data[key] = data[key].mul(multiplier, axis=0)
    out = spec.calc_factor(data)
    np.testing.assert_allclose(out.iloc[60], np.log(61 / 30.5), atol=1e-12)
    np.testing.assert_allclose(out.iloc[64], np.log(65 / 34.5), atol=1e-12)
