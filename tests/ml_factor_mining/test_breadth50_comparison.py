"""Behavioural tests for the 50-factor breadth comparison layer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.breadth50_comparison import (
    FixedFeatures, date_mask, screen_features, verify_fixed_legs,
)


def rank_frame(dates, names, columns, values):
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(dates, name="date"), names],
                                       names=["date", "instrument"])
    return pd.DataFrame(values, index=index, columns=columns)


def test_fixed_features_keep_rows_when_a_factor_is_missing():
    dates = pd.date_range("2024-01-01", periods=3)
    names = ["A", "B"]
    raw = pd.DataFrame({"f1": [0.1, np.nan, -0.2, 0.4, np.nan, 0.0],
                        "f2": [np.nan] * 6},
                       index=pd.MultiIndex.from_product([dates, names],
                                                        names=["date", "instrument"]))
    features, present = FixedFeatures(["f1", "f2"], "C").transform(raw)
    # Every row survives; missingness is carried by indicator columns.
    assert len(features) == len(raw)
    assert list(features.columns) == ["f1", "f2", "__missing__f1", "__missing__f2"]
    assert features["f1"].isna().sum() == 0
    assert features["__missing__f2"].eq(1.0).all()
    assert int(present.sum()) == 4  # four rows have at least one observed factor


def test_screen_drops_low_coverage_using_only_the_supplied_rows():
    dates = pd.date_range("2024-01-01", periods=6)
    names = [f"N{i}" for i in range(8)]
    rng = np.random.default_rng(0)
    columns = [f"base{i}" for i in range(7)] + ["good", "sparse", "hidden"]
    values = rng.normal(size=(len(dates) * len(names), len(columns)))
    frame = rank_frame(dates, names, columns, values)
    # ``sparse`` is unusable inside the training rows but complete afterwards.
    train = np.asarray(frame.index.get_level_values("date") < dates[3])
    frame.loc[train, "sparse"] = np.nan
    frame.loc[~train, "sparse"] = 1.0
    result = screen_features(frame, train, columns[:7])
    assert "sparse" in result["dropped"]
    assert "sparse" not in result["retained"]
    assert "hidden" in result["retained"]
    assert all(name in result["retained"] for name in columns[:7])


def test_screen_keeps_one_of_two_perfectly_correlated_features():
    dates = pd.date_range("2024-01-01", periods=5)
    names = ["A", "B", "C", "D"]
    rng = np.random.default_rng(7)
    columns = [f"base{i}" for i in range(7)] + ["twin_a", "twin_b"]
    values = rng.normal(size=(len(dates) * len(names), len(columns)))
    values[:, 8] = values[:, 7]  # exact duplicate
    frame = rank_frame(dates, names, columns, values)
    result = screen_features(frame, np.ones(len(frame), dtype=bool), columns[:7])
    assert ("twin_a" in result["retained"]) ^ ("twin_b" in result["retained"])
    assert result["clusters"]


def test_date_mask_requires_the_full_holding_period_to_mature():
    dates = pd.date_range("2024-01-01", periods=10)
    mask = date_mask(dates, "2024-01-01", "2024-01-08", holding_days=3)
    kept = dates[mask]
    # t + 1 + 3 < 2024-01-08  =>  t <= 2024-01-03
    assert kept[-1] == pd.Timestamp("2024-01-03")
    assert kept[0] == pd.Timestamp("2024-01-01")


def test_verify_fixed_legs_accepts_a_consistent_mix_and_rejects_a_broken_one():
    dates = pd.date_range("2024-01-01", periods=2)
    columns = ["A", "B", "C", "D", "E", "F"]
    equal = pd.DataFrame(0.0, index=dates, columns=columns)
    equal[["A", "B"]] = 0.1        # baseline longs
    equal[["E", "F"]] = -0.1       # baseline shorts
    model = pd.DataFrame(0.0, index=dates, columns=columns)
    model[["C", "D"]] = 0.1        # model longs
    model[["E", "F"]] = -0.1       # model shorts
    long_model, short_model = model.clip(lower=0), model.clip(upper=0)
    long_eq, short_eq = equal.clip(lower=0), equal.clip(upper=0)
    targets = {
        "C": model,
        "M_both": model,
        "M_long": long_model.add(short_eq, fill_value=0.0),
        "M_short": long_eq.add(short_model, fill_value=0.0),
    }
    proof = verify_fixed_legs(targets, equal)
    assert proof["M_long_short_leg_exact"] and proof["M_short_long_leg_exact"]
    broken = dict(targets)
    broken["M_long"] = model.copy()
    broken["M_long"]["F"] = -0.2   # tampered short leg
    with pytest.raises(AssertionError):
        verify_fixed_legs(broken, equal)
