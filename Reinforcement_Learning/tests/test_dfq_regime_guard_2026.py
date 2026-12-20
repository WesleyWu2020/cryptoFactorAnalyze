"""Unit tests for the 2026 regime-break diagnosis and guard evaluation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import ml_nested, regime_guard_2026 as guard


def dates_2026(days=270):
    return pd.date_range("2026-01-01", periods=days, freq="D")


def synthetic_2026_panel(names=8, features=4):
    rng = np.random.default_rng(5)
    dates = dates_2026()
    X = rng.normal(size=(len(dates), names, features)).astype(np.float32)
    y = rng.normal(size=(len(dates), names)).astype(np.float32)
    # Feature 0 has positive IC before May and negative IC from May onward.
    split = int(np.searchsorted(dates, pd.Timestamp("2026-05-01")))
    y[:split] += 0.5 * X[:split, :, 0]
    y[split:] -= 0.5 * X[split:, :, 0]
    eligible = np.ones((len(dates), names), dtype=bool)
    return SimpleNamespace(dates=dates, X=X, y=y, eligible=eligible,
                           names=[f"f{i}" for i in range(features)])


def test_guard_scales_are_bounded_and_preregistered():
    dates = dates_2026(60)
    regimes = pd.Series("trend_up_lovol", index=dates)
    ic = pd.Series(0.05, index=dates)
    scales, flags = guard.build_guard_scales(dates, regimes, ic)
    assert set(scales) == {"baseline", *guard.GUARD_NAMES}
    assert len(scales) == 7
    for name, scale in scales.items():
        assert ((scale > 0) & (scale <= 1.0)).all()
        if name == "baseline":
            assert (scale == 1.0).all()
        if name.endswith("half"):
            assert set(scale.unique()) <= {1.0, 0.5}
        if name.endswith("quarter"):
            assert set(scale.unique()) <= {1.0, 0.25}
    for trigger in ("hivol", "icbreak", "either"):
        assert (flags[trigger] == (flags["hivol"] if trigger == "hivol"
                                   else flags["icbreak"] if trigger == "icbreak"
                                   else flags["hivol"] | flags["icbreak"])).all()


def test_hivol_flag_is_past_only():
    dates = dates_2026(120)
    rng = np.random.default_rng(7)
    base = pd.DataFrame(100 + rng.normal(size=(120, 4)).cumsum(axis=0), index=dates)
    regimes_before = ml_nested.causal_regimes(base)
    changed = base.copy()
    changed.loc[dates[90]:] *= 10  # future shock must not move past flags
    regimes_after = ml_nested.causal_regimes(changed)
    flag_before = guard.hivol_flag(dates[:90], regimes_before)
    flag_after = guard.hivol_flag(dates[:90], regimes_after)
    np.testing.assert_array_equal(flag_before, flag_after)


def test_icbreak_flag_uses_only_matured_labels():
    dates = dates_2026(120)
    ic = pd.Series(0.08, index=dates)
    # A realised-IC crash on day 60 (labels matured by then).
    ic.iloc[60:] = -0.1
    flags = guard.icbreak_flag(dates, ic)
    first_true = pd.Timestamp(dates[flags][0])
    # The first decision date that may react is crash_day + HOLD_DAYS + 1 + window.
    assert first_true >= dates[60] + pd.Timedelta(days=ml_nested.HOLD_DAYS + 1)
    # A later change to the ic series must not alter earlier flags.
    ic2 = ic.copy()
    ic2.iloc[100:] = 0.5
    flags2 = guard.icbreak_flag(dates[:95], ic2)
    np.testing.assert_array_equal(flags[:95], flags2)
    assert not flags[:40].any()


def test_guard_scale_values():
    dates = dates_2026(10)
    flag = np.array([True, False] * 5)
    scale = guard.guard_scale(dates, flag, 0.5)
    assert (scale.to_numpy() == np.where(flag, 0.5, 1.0)).all()


def test_feature_ic_shift_detects_sign_flip_at_break():
    panel = synthetic_2026_panel()
    table = guard.feature_ic_shift(panel)
    assert len(table) == panel.X.shape[2]
    row = table.set_index("feature").loc["f0"]
    assert row.ic_before > 0.1
    assert row.ic_after < -0.1
    assert row.sign_flip
    assert row.days_before > 100 and row.days_after > 100
    # Features without signal should sit near zero on both sides.
    others = table[table.feature != "f0"]
    assert others.ic_before.abs().max() < 0.15
    assert not others.sign_flip.any()


def test_registration_declares_exposed_window_and_fixed_family(tmp_path):
    design = guard.registration(tmp_path)
    assert design["data"]["role"] == "test"
    assert design["data"]["end"] == "2026-09-30"
    assert "EXPOSED" in design["scope"]
    assert "NOT a confirmatory test" in design["scope"]
    assert design["guards"]["levels"] == [0.5, 0.25]
    assert design["diagnosis"]["rolling_ic_window"] == guard.IC_WINDOW
    assert (tmp_path / "prereg.json").is_file()


def test_guard_names_cover_family_and_levels():
    assert guard.GUARD_NAMES == ("hivol_half", "hivol_quarter", "icbreak_half",
                                 "icbreak_quarter", "either_half", "either_quarter")
    assert guard.BREAK_DATE == pd.Timestamp("2026-05-01")
