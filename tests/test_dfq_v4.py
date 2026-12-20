"""DFQ v4 regressions: the five defects this round fixes or guards against.

Each test is written against a failure that actually happened or could silently
happen, not against a shape:

1. ``Stage.sample`` is an **index array**, so a permutation helper that assumes a
   boolean mask permutes the wrong rows and returns an unchanged panel — the first
   version of the negative control did exactly that and measured nothing. The
   helper now refuses to return an unchanged panel, and this test pins both the
   input convention and the refusal.
2. The label negative control must not let one fold's labels reach another fold.
3. ``power.power_for`` must satisfy its own identity: proving a floor you were
   sized to detect is exactly alpha, never 0.45 (the first version returned 0.45).
4. A pooled interval must not bridge a segment seam, and a block with a gap must
   keep the gap instead of compacting.
5. The corrected residual reward must refuse a candidate it cannot fit, and must
   pay exactly zero for a candidate that lives inside the anchor span.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_v4 import negcontrol, power, rewardx


# --- 1. the permutation input convention ----------------------------------

def test_permute_labels_treats_sample_as_positions_not_a_mask():
    days, coins = 40, 3
    labels = pd.DataFrame(np.arange(days * coins, dtype=float).reshape(days, coins),
                          index=pd.date_range("2024-01-01", periods=days), columns=list("abc"))
    sample = np.arange(10, 40)                      # integer positions, like Stage.sample
    permuted, meta = negcontrol.permute_labels(labels, sample, seed=1000)
    changed = int((permuted.to_numpy() != labels.to_numpy()).sum())
    assert changed > 0, "an integer sample must permute the sampled rows"
    assert meta["blocks"] == 6 and meta["identity_blocks"] == 0
    # Rows outside the sample are untouched.
    assert np.array_equal(permuted.to_numpy()[:10], labels.to_numpy()[:10])


def test_permute_labels_refuses_a_vacuous_permutation():
    labels = pd.DataFrame(np.full((20, 2), np.nan),
                          index=pd.date_range("2024-01-01", periods=20), columns=["a", "b"])
    with pytest.raises(RuntimeError, match="unchanged"):
        negcontrol.permute_labels(labels, np.arange(20), seed=7)


def test_permute_labels_keeps_each_block_intact():
    days = 30
    labels = pd.DataFrame(np.arange(days, dtype=float)[:, None],
                          index=pd.date_range("2024-01-01", periods=days), columns=["a"])
    permuted, meta = negcontrol.permute_labels(labels, np.arange(days), seed=11)
    values = permuted["a"].to_numpy()
    for start in range(0, meta["blocks"] * meta["block_days"], meta["block_days"]):
        block = values[start:start + meta["block_days"]]
        assert np.all(np.diff(block) == 1.0), "a block must stay five consecutive days"


# --- 2. no fold crossing --------------------------------------------------

def test_permutation_never_moves_a_day_outside_its_sample():
    labels = pd.DataFrame(np.random.default_rng(3).normal(size=(50, 3)),
                          index=pd.date_range("2024-01-01", periods=50), columns=list("abc"))
    sample = np.arange(15, 50)
    permuted, _ = negcontrol.permute_labels(labels, sample, seed=5)
    outside = np.arange(0, 15)
    assert np.array_equal(permuted.to_numpy()[outside], labels.to_numpy()[outside])
    assert np.isfinite(permuted.to_numpy()[sample]).sum() == np.isfinite(labels.to_numpy()[sample]).sum()


# --- 3. the power identity ------------------------------------------------

def test_power_for_floor_identity_is_alpha():
    se = 0.8
    assert power.power_for(2.0, se, floor_bp=2.0)["prove_at_least"] == pytest.approx(0.05, abs=1e-9)
    assert power.power_for(0.0, se, floor_bp=0.0)["detect_vs_zero"] == pytest.approx(0.05, abs=1e-9)
    grow = power.power_for(3.0, se, floor_bp=2.0)["prove_at_least"]
    assert grow > power.power_for(2.5, se, floor_bp=2.0)["prove_at_least"]
    assert power.power_for(2.0, None)["detect_vs_zero"] is None


def test_mde_is_monotone_in_the_standard_error():
    a = power.mde(0.5)["mde_bp"]
    b = power.mde(1.0)["mde_bp"]
    assert a < b and a > 0


# --- 4. seams and gaps ----------------------------------------------------

def test_pooled_block_se_does_not_bridge_a_seam():
    index_a = pd.date_range("2024-04-01", periods=60)
    index_b = pd.date_range("2024-08-01", periods=60)
    left = pd.Series(np.r_[np.full(60, 0.01), np.full(60, -0.01)],
                     index=index_a.append(index_b))
    segments = [("2024-04-01", "2024-05-30"), ("2024-08-01", "2024-09-29")]
    result = power.paired(left, left * 0.0, segments, block=5, draws=500)
    assert result["mean_bp"] == pytest.approx(0.0, abs=1e-9)
    assert result["days"] == 120
    # 60 days x 2 segments / 5 = 24 blocks, and no block spans the July gap.
    assert result["blocks"] == 24


def test_a_gap_inside_a_segment_stays_a_gap():
    index = pd.date_range("2024-04-01", periods=30)
    series = pd.Series(0.001, index=index)
    series = series.drop(series.index[10:15])          # a five-day hole
    se = power.block_se([series], [("2024-04-01", "2024-04-30")], block=5)
    assert se["days"] == 25, "the hole must not be refilled or compacted into other blocks"


# --- 5. the corrected residual reward ------------------------------------

def _panels(days=60, coins=30, seed=0):
    rng = np.random.default_rng(seed)
    anchors = [rng.normal(size=(days, coins)) for _ in range(5)]
    labels = 0.02 * anchors[0] + rng.normal(size=(days, coins))
    eligible = np.ones((days, coins), dtype=bool)
    return anchors, labels, eligible


def test_a_candidate_inside_the_anchor_span_earns_exactly_zero():
    anchors, labels, eligible = _panels()
    dates = pd.date_range("2024-01-01", periods=labels.shape[0])
    candidate = anchors[0] + 1e-12 * np.random.default_rng(1).normal(size=anchors[0].shape)
    record = rewardx.residual_reward_fixed(candidate, anchors, labels, eligible, dates)
    assert record["basis"] == "residual_negligible"
    assert record["reward"] == 0.0


def test_short_windows_refuse_rather_than_fall_back():
    anchors, labels, eligible = _panels(days=20)
    dates = pd.date_range("2024-01-01", periods=labels.shape[0])
    rng = np.random.default_rng(9)
    record = rewardx.residual_reward_fixed(rng.normal(size=labels.shape), anchors, labels,
                                           eligible, dates)
    assert record["basis"] == "residual_insufficient_days"
    assert record["reward"] is None
    assert record["components"]["required_days"] == rewardx.DEFAULTS["min_days"]


def test_missing_values_shrink_the_cross_section_instead_of_becoming_zero():
    anchors, labels, eligible = _panels()
    dates = pd.date_range("2024-01-01", periods=labels.shape[0])
    rng = np.random.default_rng(2)
    candidate = anchors[0] * 0.3 + rng.normal(size=labels.shape)
    candidate[:, :15] = np.nan                       # half the names undefined
    record = rewardx.residual_reward_fixed(candidate, anchors, labels, eligible, dates)
    components = record["components"]
    assert components["raw_coverage"] == pytest.approx(0.5)
    assert components["median_coins_per_valid_day"] <= 15
    filled = rewardx.residual_reward_v3(np.nan_to_num(candidate), anchors, labels, eligible)
    assert filled["components"]["mean_coins"] > components["median_coins_per_valid_day"], (
        "the v3 estimator scores the zero-filled cross-section, the corrected one does not")


def test_date_blocks_follow_the_calendar_not_the_row_count():
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-06", "2024-01-07",
                              "2024-01-11"])
    blocks = rewardx.calendar_blocks(dates, 5, "2024-01-01")
    assert list(blocks) == [0, 0, 1, 1, 2]
