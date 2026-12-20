"""Unit tests for the rv_5m volatility-proxy test.

Synthetic only. The pieces that decide the verdict are pinned here: the per-day
residual, the MDE/power arithmetic, and the precedence of the decision rule.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_vol_reversal_2026_12_12 import common, measure, stats


def test_residual_is_orthogonal_to_the_regressor_each_day():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 40))
    y = 3.0 * x + rng.normal(scale=0.5, size=(20, 40))
    mask = np.ones_like(x, dtype=bool)
    residual = measure._residual_on(y, x, mask)
    for row in range(20):
        # the residual must be orthogonal to both the intercept and x
        assert abs(np.nanmean(residual[row])) < 1e-10
        assert abs(np.nansum(residual[row] * x[row])) < 1e-10


def test_residual_leaves_short_days_untouched():
    x = np.zeros((3, 40))
    y = np.zeros((3, 40))
    mask = np.zeros((3, 40), dtype=bool)
    mask[0, :4] = True            # only four names: below the min_coins floor
    residual = measure._residual_on(y, x, mask)
    assert np.isnan(residual[0]).all()


def test_power_at_the_registered_target():
    """SE 0.804 is exactly the SE that gives 80% power for +2 against zero."""
    assert abs(stats.power_against_zero(2.0, 0.804) - 0.80) < 0.01
    assert stats.power_against_zero(2.0, 4.0) < 0.15
    assert stats.power_against_zero(2.0, 0.25) > 0.99


def test_mde_matches_the_normal_approximation():
    row = stats._describe(0.5, 1.0, 1.645)
    assert abs(row["mde_bp_per_day"] - 2.4866) < 1e-3
    assert abs(row["ordinary_lower_90"] - (0.5 - 1.6449)) < 1e-3
    assert abs(row["simultaneous_lower_90"] - (0.5 - 1.645)) < 1e-3


def _fake(own_mean: float, p1: float, p2: float, p3: float, se: float = 0.5,
          p1_lo: float = None, p2_lo: float = None, p3_lo: float = None) -> dict:
    def block(mean, lower):
        lower = mean - 1.645 * se if lower is None else lower
        return {"mean_bp_per_day": mean, "block_se_bp_per_day": se,
                "mde_bp_per_day": 2.4866 * se, "simultaneous_lower_90": lower,
                "ordinary_lower_90": lower, "t": mean / se}

    return {
        "common_days": 139, "blocks_of_5": 27,
        "arms": {"rv5m": block(own_mean, None)},
        "comparisons": {"P1_rv5m_minus_vol20d": block(p1, p1_lo),
                        "P2_rv5m_minus_absret1": block(p2, p2_lo),
                        "P3_vol_neutral_against_zero": block(p3, p3_lo)},
    }


def test_negative_net_closes_as_not_profitable_before_anything_else():
    decision = stats.decide(_fake(own_mean=-1.0, p1=5.0, p2=5.0, p3=5.0,
                                  p1_lo=4.0, p2_lo=4.0, p3_lo=4.0))
    assert decision["verdict"] == "NOT_PROFITABLE"


def test_losing_to_one_proxy_is_a_vol_proxy_verdict():
    decision = stats.decide(_fake(own_mean=5.0, p1=0.2, p2=5.0, p3=5.0,
                                  p1_lo=-0.5, p2_lo=4.0, p3_lo=4.0))
    assert decision["verdict"] == "VOL_PROXY"


def test_surviving_both_proxies_but_not_vol_removal_is_vol_channel_only():
    decision = stats.decide(_fake(own_mean=5.0, p1=3.0, p2=2.0, p3=0.1,
                                  p1_lo=2.0, p2_lo=1.0, p3_lo=-0.6))
    assert decision["verdict"] == "VOL_CHANNEL_ONLY"


def test_holding_requires_all_three():
    decision = stats.decide(_fake(own_mean=5.0, p1=3.0, p2=2.0, p3=2.0,
                                  p1_lo=2.0, p2_lo=1.0, p3_lo=1.0))
    assert decision["verdict"] == "CANDIDATE_HOLDS"


def test_a_huge_mde_is_reported_as_precision_not_as_a_loss():
    decision = stats.decide(_fake(own_mean=5.0, p1=0.1, p2=0.1, p3=0.1, se=40.0,
                                  p1_lo=-60.0, p2_lo=-60.0, p3_lo=-60.0))
    assert decision["verdict"] == "PRECISION_INSUFFICIENT"


def test_registration_carries_the_required_structure():
    assert common.registration_digest() == common.registration_digest()
    assert set(common.ARMS) == {"rv5m", "vol20d", "absret1", "rv5m_vol_neutral", "base"}
    assert all(spec["direction_applied"] == -1 for name, spec in common.ARMS.items()
               if name != "base")
    assert common.REGISTRATION["budget"]["labels_read"] == 1
    assert common.REGISTRATION["budget"]["accounts"] == 5
    assert common.POWER_BUDGET["rebalance_dates"] == 139
    assert common.POWER_BUDGET["risk_scored_dates"] == 133
    assert common.POWER_BUDGET["informative_dates"] == 112


# --------------------------------------------------------------------------- #
# the tilt-weight diagnostic
# --------------------------------------------------------------------------- #
def test_the_tilt_family_is_charged_a_critical_value_above_the_ordinary_one():
    report = json.loads((common.OUT / "scaling.json").read_text(encoding="utf-8"))
    family = report["family"]
    assert report["labels_read"] == 0
    assert len(family["tests"]) == 6
    assert family["critical_value_95_max_t"] > stats.Z_ONE_SIDED
    assert set(family["simultaneous_lower_90"]) == set(family["tests"])


def test_the_cheap_proxy_survives_the_tilt_correction_and_rv5m_does_not():
    """Pins the stage C addendum: vol20d clears the 6-test bar, rv5m does not at any weight."""
    report = json.loads((common.OUT / "scaling.json").read_text(encoding="utf-8"))
    lower = report["family"]["simultaneous_lower_90"]
    assert lower["vol20d@0.10"] > 0 and lower["vol20d@0.30"] > 0
    assert all(value < 0 for name, value in lower.items() if name.startswith("rv5m"))


def test_tilt_power_is_not_scale_invariant_so_weights_are_not_interchangeable():
    report = json.loads((common.OUT / "scaling.json").read_text(encoding="utf-8"))
    law = report["scale_law"]
    assert law["rv5m"]["t_monotone_in_weight"] is True
    assert law["rv5m"]["t_invariant_in_weight"] is False
    assert law["vol20d"]["t_invariant_in_weight"] is False
    # the return per unit of tilt saturates: the first 10% buys the steepest part
    rows = report["by_pair"]["rv5m"]
    assert rows["0.10"]["mean_per_unit_tilt"] > rows["0.60"]["mean_per_unit_tilt"]
