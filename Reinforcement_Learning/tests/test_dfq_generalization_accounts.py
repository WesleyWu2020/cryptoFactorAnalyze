import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_generalization.accounts import (
    ACCOUNT_NAMES, add_risk_matched, classify, point_in_time_residual, risk_match_scale,
)


def test_point_in_time_residual_uses_daily_cross_section_and_preserves_future():
    rng = np.random.default_rng(41)
    dates = pd.date_range("2024-01-01", periods=45)
    columns = [f"c{i}" for i in range(12)]
    candidate = pd.DataFrame(rng.normal(size=(45, 12)), index=dates, columns=columns)
    anchors = [pd.DataFrame(rng.normal(size=(45, 12)), index=dates, columns=columns)]
    eligible = candidate.notna()
    full, _ = point_in_time_residual(candidate, anchors, eligible)
    cutoff = dates[30]
    short, _ = point_in_time_residual(candidate.loc[:cutoff], [a.loc[:cutoff] for a in anchors],
                                      eligible.loc[:cutoff])
    pd.testing.assert_frame_equal(full.loc[:cutoff], short)


def test_risk_matched_base_is_frozen_from_training_volatility():
    rng = np.random.default_rng(7)
    base = pd.Series(rng.normal(0, 2, 100))
    combined = base * .5 + rng.normal(0, .1, 100)
    coefficient, info = risk_match_scale(base, combined)
    assert 0 < coefficient < 1
    assert info["status"] == "ok" and info["days"] == 60
    target = {"A_base": pd.DataFrame([[.5, -.5]])}
    target, _ = add_risk_matched(target, base, combined)
    np.testing.assert_allclose(target["E_risk_matched_base"], coefficient * target["A_base"])
    assert risk_match_scale(base[:10], combined[:10])[0] == 0


def test_classification_requires_interval_resolution_and_separates_construction():
    positive = {"mean": 2., "low": .1, "high": 3.}
    negative = {"mean": -2., "low": -3., "high": -.1}
    noisy = {"mean": 5., "low": -1., "high": 8.}
    assert classify(positive, positive, positive) == "promote"
    assert classify(positive, positive, negative) == "keep_factor_check_construction"
    assert classify(positive, negative, negative) == "check_duplicate"
    assert classify(negative, positive, positive) == "check_complement_or_hedge"
    assert classify(negative, negative, negative) == "reject"
    assert classify(positive, noisy, positive) == "pending"
    assert ACCOUNT_NAMES[-1] == "E_risk_matched_base"
