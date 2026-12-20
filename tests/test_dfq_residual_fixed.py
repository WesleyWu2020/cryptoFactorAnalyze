"""Production residual_fixed reward: raw masks, calendar blocks, no level fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_v3.pool3 import ResidualPool
from Reinforcement_Learning.dfq_v4 import rewardx
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.pool import Pool


def _fixture(*, reward_mode="residual_fixed", min_days=40, days=60, coins=20, seed=23,
             positive_admission=False):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=days, freq="D")
    columns = [f"C{i:02d}" for i in range(coins)]
    anchors = [rng.normal(size=(days, coins)) for _ in range(2)]
    truth = rng.normal(size=(days, coins))
    candidate = 0.25 * anchors[0] + truth
    values = {
        "Abs(open)": anchors[0],
        "Abs(close)": anchors[1],
        "Abs(high)": candidate,
        "Abs(low)": rng.normal(size=(days, coins)),
    }
    labels = pd.DataFrame(0.8 * truth + 0.2 * rng.normal(size=(days, coins)),
                          index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    grammar = Grammar()
    evaluator = lambda node: pd.DataFrame(values[node.formula()], index=index, columns=columns)
    config = {
        "capacity": 10,
        "adam_steps": 2,
        "learning_rate": 0.01,
        "l1_scaled": 0.001,
        "correlation_limit": 0.99,
        "construction": "refit",
        "reward_mode": reward_mode,
        "residual_positive_admission": positive_admission,
        "residual": {"block_days": 5, "min_days": min_days, "min_coins": 8,
                     "se_floor": 0.02, "clip": 3.0, "min_rank": 2,
                     "keep_ratio": 0.05, "epoch": "2024-01-01"},
    }
    pool = ResidualPool(evaluator, eligible, labels, np.arange(days), config, 40)
    return pool, grammar, evaluator, labels, eligible, values, anchors, candidate


def _install_two_anchors(pool, grammar):
    pool.initializing = True
    try:
        first = pool.propose(grammar.parse_formula("Abs(open)"), seed_name="a0")
        second = pool.propose(grammar.parse_formula("Abs(close)"), seed_name="a1")
    finally:
        pool.initializing = False
    names = pool.capture_anchors()
    return first, second, names


def test_anchor_installation_is_separate_from_search_reward():
    pool, grammar, *_ = _fixture()
    first, second, names = _install_two_anchors(pool, grammar)
    assert first["reward_basis"].startswith("initial_level:")
    assert second["reward_basis"].startswith("initial_level:")
    assert names == ["a0", "a1"]
    assert len(pool.anchor_panels_raw) == 2
    assert all(panel.shape == pool.labels.shape for panel in pool.anchor_panels_raw)


def test_fixed_reward_uses_raw_candidate_and_raw_anchor_masks():
    pool, grammar, evaluator, labels, eligible, values, anchors, candidate = _fixture(
        positive_admission=True)
    _install_two_anchors(pool, grammar)
    candidate[:, :10] = np.nan
    event = pool.propose(grammar.parse_formula("Abs(high)"), seed_name="candidate")
    expected = rewardx.residual_reward_fixed(
        candidate,
        [a for a in anchors],
        labels.to_numpy(),
        eligible.to_numpy(),
        labels.index,
        config=pool.residual_config,
    )
    assert event["reason"] == "accepted"
    assert event["reward_basis"] == "residual_z"
    assert event["adam_steps"] == pool.config["adam_steps"]
    assert set(event["loss_before"]) == set(event["loss_after"])
    assert np.isfinite(list(event["loss_after"].values())).all()
    assert event["reward"] == pytest.approx(expected["reward"], rel=0, abs=1e-12)
    assert event["residual"]["raw_coverage"] == pytest.approx(0.5)
    assert event["residual"]["median_coins_per_valid_day"] == pytest.approx(10)
    assert event["residual"]["blocks"] == 12


def test_nonpositive_gate_preserves_reward_and_rejects_before_mutation():
    pool, grammar, evaluator, labels, eligible, values, anchors, candidate = _fixture(
        positive_admission=True)
    _install_two_anchors(pool, grammar)
    pool.labels = -pool.labels
    before_members = pool.members.copy()
    before_weights = pool.weights.copy()
    before_corr = pool.corr.copy()
    before_optimizations = pool.optimizations
    before_combination = pool.combination_pearson_ic
    expected = rewardx.residual_reward_fixed(
        candidate, anchors, pool.labels, eligible.to_numpy(), labels.index,
        config=pool.residual_config)
    assert expected["reward"] < 0

    event = pool.propose(grammar.parse_formula("Abs(high)"), seed_name="candidate")
    assert event["reason"] == "residual_nonpositive"
    assert event["reward_basis"] == "residual_z"
    assert event["reward"] == pytest.approx(expected["reward"], rel=0, abs=1e-12)
    assert "adam_steps" not in event
    assert pool.members == before_members
    np.testing.assert_array_equal(pool.weights, before_weights)
    np.testing.assert_array_equal(pool.corr, before_corr)
    assert pool.optimizations == before_optimizations
    assert pool.combination_pearson_ic == before_combination


def test_unavailable_fixed_reward_rejects_before_any_pool_mutation():
    pool, grammar, *_ = _fixture(min_days=100, positive_admission=True)
    _install_two_anchors(pool, grammar)
    before_members = pool.members.copy()
    before_weights = pool.weights.copy()
    before_corr = pool.corr.copy()
    before_optimizations = pool.optimizations
    before_combination = pool.combination_pearson_ic

    event = pool.propose(grammar.parse_formula("Abs(high)"), seed_name="candidate")
    assert event["reason"] == "residual_unavailable"
    assert event["reward"] == 0.0
    assert event["reward_basis"] == "residual_insufficient_days"
    assert not event["reward_basis"].startswith("fallback_level")
    assert pool.members == before_members
    np.testing.assert_array_equal(pool.weights, before_weights)
    np.testing.assert_array_equal(pool.corr, before_corr)
    assert pool.optimizations == before_optimizations
    assert pool.combination_pearson_ic == before_combination


def test_missing_anchor_outside_initialization_cannot_fall_back_to_level():
    pool, grammar, *_ = _fixture()
    event = pool.propose(grammar.parse_formula("Abs(high)"))
    assert event["reason"] == "residual_unavailable"
    assert event["reward_basis"] == "residual_no_anchor"
    assert len(pool.members) == 0


def test_legacy_residual_mode_keeps_its_historical_level_fallback():
    pool, grammar, *_ = _fixture(reward_mode="residual", positive_admission=True)
    event = pool.propose(grammar.parse_formula("Abs(high)"))
    assert event["reason"] == "accepted"
    assert event["reward_basis"] == "fallback_level:residual_no_anchor"
    assert event["reward"] == event["combination_train_pearson_ic"]


def test_runner_selects_fixed_pool_only_for_the_new_mode():
    pool, grammar, evaluator, labels, eligible, *_ = _fixture()
    stage = type("Stage", (), {"evaluator": evaluator, "eligible": eligible, "labels": labels,
                               "sample": np.arange(len(labels))})()
    base_config = runner.read_config(
        "Reinforcement_Learning/configs/dfq_next_h5.json")
    gated_config = {**base_config, "residual_positive_admission": True}
    runner.verify_config(gated_config)
    fixed = runner.make_pool(stage, gated_config)
    assert isinstance(fixed, ResidualPool)
    assert fixed.fixed_residual is True
    assert fixed.residual_positive_admission is True

    legacy_config = {**base_config, "reward_mode": "level"}
    legacy = runner.make_pool(stage, legacy_config)
    assert isinstance(legacy, Pool)
    assert not isinstance(legacy, ResidualPool)
    with pytest.raises(ValueError, match="block_days must equal"):
        runner.verify_config({**base_config, "residual": {"block_days": 3}})
    with pytest.raises(ValueError, match="requires residual_fixed"):
        runner.verify_config({**legacy_config, "residual_positive_admission": True})
    with pytest.raises(ValueError, match="must be boolean"):
        runner.verify_config({**base_config, "residual_positive_admission": 1})
