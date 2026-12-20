"""C1-C3 contract tests for the ext_v2 DFQ configuration and anchor scale."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.pool import ANCHOR_SCALE, Pool
from Reinforcement_Learning.ppo import FormulaEnv
from Reinforcement_Learning.runner import make_grammar, read_config, verify_config

ROOT = Path("Reinforcement_Learning/configs/")


def _config(name):
    return read_config(ROOT / name)


def test_ext_v2_configs_parse_and_declare_c1_c2_c3_settings():
    formal = _config("dfq_external_v2_2024_25_26h2.json")
    smoke = _config("dfq_external_v2_smoke.json")
    for config in (formal, smoke):
        verify_config(config)
        assert config["feature_set"] == "ext_v3"
        assert config["reward_mode"] == "residual_fixed"
        assert config["residual_positive_admission"] is True
        assert config["residual"]["block_days"] == config["rebalance_days"] == 3
        assert config["min_raw_ic_days"] == 120
        assert config["checkpoint_selection"] == "white_reality_check"
        assert config["pool"]["construction"] == "anchor_zero"
        assert config["pool"]["correlation_limit"] == 0.70
        assert config["pool"]["protect_initial"] is True
        assert config["pool"]["anchor_scale"] == 0.50
        assert config["pool"]["gate"] == {
            "enabled": True, "block": 10, "draws": 2000,
            "redundancy_max": 0.70, "coverage_min": 0.95,
        }
        assert make_grammar(config).completion_mask is True

    assert formal["steps"] == 16384 and formal["validate_every"] == 2048
    assert formal["ppo"]["n_steps"] == 1024
    assert formal["seeds"] == [41, 42, 43, 44, 45]
    assert formal["stages"]["test"] == ["2026-07-01", "2026-11-30"]
    assert formal["confirmation_cutoff"] == "2026-11-30"
    assert smoke["seeds"] == [41] and smoke["steps"] == 2048


def test_completion_mask_always_reaches_sep_within_the_token_budget():
    grammar = Grammar(20, 10, "ext_v3", completion_mask=True)
    proposed = []

    class Stub:
        def propose(self, node):
            proposed.append(node)
            return {"formula": node.formula(), "reward": 0.0, "reason": "accepted"}

    env = FormulaEnv(grammar, Stub())
    rng = np.random.default_rng(0)
    endings = []
    for _ in range(500):
        env.reset()
        while True:
            action = int(rng.choice(np.flatnonzero(env.action_masks())))
            _, _, done, _, info = env.step(action)
            if done:
                endings.append(info["end"])
                assert info["reason"] != "length_incomplete"
                assert grammar.is_complete(env.stack)
                break
    assert endings == ["sep"] * 500
    assert len(proposed) == 500
    assert all(node.formula() for node in proposed)
    assert env.token_steps <= 500 * 20


def _anchor_fixture(anchor_scale=None):
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    y = np.array([-1.0, 1.0, -1.0, 1.0])
    z = np.array([-1.0, 1.0, 1.0, -1.0])

    def panel(rows):
        return pd.DataFrame(rows, index=pd.date_range("2024-01-01", periods=len(rows)),
                            columns=list("abcd"))

    labels = panel([0.8 * x + 0.6 * y] * 3)
    eligible = pd.DataFrame(True, index=labels.index, columns=labels.columns)
    values = {"Abs(open)": panel([x] * 3), "Abs(close)": panel([y] * 3),
              "Abs(low)": panel([z] * 3)}
    config = {"capacity": 10, "adam_steps": 100, "learning_rate": 0.01, "l1_scaled": 0.1,
              "correlation_limit": 0.99, "construction": "anchor_zero"}
    if anchor_scale is not None:
        config["anchor_scale"] = anchor_scale
    grammar = Grammar()
    pool = Pool(lambda node: values[node.formula()], eligible, labels, np.arange(3), config, 1)
    for name, formula in (("a0", "Abs(open)"), ("a1", "Abs(low)")):
        pool.propose(grammar.parse_formula(formula), seed_name=name)
    event = pool.propose(grammar.parse_formula("Abs(close)"))
    return pool, event


def test_anchor_scale_defaults_to_module_constant_and_scales_linearly():
    default, event = _anchor_fixture()
    assert default.anchor_coefficient == ANCHOR_SCALE == 0.10
    expected = float(ANCHOR_SCALE * np.abs(default.anchor_base).mean())
    assert default.anchor_scale == pytest.approx(expected, abs=1e-15)
    assert event["reason"] == "accepted"
    assert event["anchor_scale"] == pytest.approx(expected, abs=1e-15)
    assert abs(default.weights[-1]) == pytest.approx(expected, abs=1e-15)
    assert default.weights[0] == default.anchor_weights[default.members[0].node]

    scaled, scaled_event = _anchor_fixture(0.50)
    assert scaled.anchor_coefficient == 0.50
    assert scaled.anchor_scale == pytest.approx(5.0 * expected, abs=1e-15)
    assert scaled_event["anchor_scale"] == pytest.approx(5.0 * expected, abs=1e-15)
    assert abs(scaled.weights[-1]) == pytest.approx(5.0 * expected, abs=1e-15)
    np.testing.assert_array_equal(scaled.weights[:2], default.weights[:2])


@pytest.mark.parametrize("bad", [0, -0.1, 1.2, True, "0.5", None, float("nan"), float("inf")])
def test_verify_config_and_pool_reject_invalid_anchor_scale(bad):
    config = copy.deepcopy(_config("dfq_external_v2_smoke.json"))
    config["pool"]["anchor_scale"] = bad
    with pytest.raises(ValueError):
        verify_config(config)
    pool_cfg = {"capacity": 10, "adam_steps": 1, "learning_rate": 0.01,
                "l1_scaled": 0.1, "correlation_limit": 0.99,
                "construction": "anchor_zero", "anchor_scale": bad}
    labels = pd.DataFrame(np.ones((3, 4)), columns=list("abcd"))
    eligible = pd.DataFrame(True, index=labels.index, columns=labels.columns)
    with pytest.raises(ValueError):
        Pool(lambda node: labels, eligible, labels, np.arange(3), pool_cfg, 1)


def test_old_configs_keep_completion_mask_off():
    for name in ("dfq_external_v1_2024_25_26h1.json", "crypto_cpu_5x4096_a2.json",
                 "crypto_cpu_5x4096_a2_gate_wrc.json", "paper_reference.json"):
        config = _config(name)
        verify_config(config)
        assert make_grammar(config).completion_mask is False


def test_declared_initial_anchors_bypass_correlation_limit():
    grammar = Grammar()
    base = np.array([1.0, 2.0, 3.0, 4.0])
    near = base * 1.02 + 0.01

    def panel(rows):
        return pd.DataFrame(rows, index=pd.date_range("2024-01-01", periods=len(rows)),
                            columns=list("abcd"))

    labels = panel([base, base[::-1], base * 1.1 + 0.05])
    eligible = pd.DataFrame(True, index=labels.index, columns=labels.columns)
    values = {"Abs(open)": panel([base] * 3), "Abs(close)": panel([near] * 3),
              "Abs(low)": panel([base * 1.04 - 0.02] * 3)}
    config = {"capacity": 10, "adam_steps": 10, "learning_rate": 0.01, "l1_scaled": 0.1,
              "correlation_limit": 0.70, "construction": "refit"}
    pool = Pool(lambda node: values[node.formula()], eligible, labels, np.arange(3), config, 1)
    first = pool.propose(grammar.parse_formula("Abs(open)"), seed_name="a0")
    second = pool.propose(grammar.parse_formula("Abs(close)"), seed_name="a1")
    assert first["reason"] == "accepted"
    assert second["reason"] == "accepted"
    assert second["max_abs_pair_pearson"] > 0.70
    search = pool.propose(grammar.parse_formula("Abs(low)"))
    assert search["reason"] == "correlation_rejection"
    assert search["max_abs_pair_pearson"] > 0.70
