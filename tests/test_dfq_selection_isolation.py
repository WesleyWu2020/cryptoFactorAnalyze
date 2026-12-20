"""Checkpoint selection must not depend on external validation labels in FINAL mode."""
from __future__ import annotations

import copy
import inspect
from pathlib import Path

import pytest

from Reinforcement_Learning import runner
from Reinforcement_Learning.mining import selection


ROOT = Path(__file__).resolve().parents[1]


def _candidates():
    return [
        {"step": 0, "pool": "pool_000000.json", "validation_combination_pearson_ic": 0.90},
        {"step": 1024, "pool": "pool_001024.json", "validation_combination_pearson_ic": 0.80},
        {"step": 4096, "pool": "pool_004096.json", "validation_combination_pearson_ic": -0.80},
    ]


def test_final_selection_is_invariant_to_every_validation_score():
    original = _candidates()
    selected = selection.select_checkpoint(original, selection.FINAL)
    assert selected["step"] == 4096
    assert selected["pool"] == "pool_004096.json"

    perturbed = copy.deepcopy(original)
    for row in perturbed:
        row["validation_combination_pearson_ic"] = 100.0 if row["step"] == 0 else -100.0
    assert selection.select_checkpoint(perturbed, selection.FINAL)["step"] == selected["step"]
    assert original == _candidates(), "selection must not mutate candidate records"


def test_legacy_validation_argmax_and_tie_break_are_preserved():
    candidates = _candidates()
    candidates[2]["validation_combination_pearson_ic"] = 0.95
    assert selection.select_checkpoint(candidates, selection.VALIDATION_ARGMAX)["step"] == 4096
    candidates[2]["validation_combination_pearson_ic"] = 0.90
    assert selection.select_checkpoint(candidates, selection.VALIDATION_ARGMAX)["step"] == 0
    assert selection.selection_mode({}) == selection.VALIDATION_ARGMAX


def test_selection_rejects_empty_or_unscorable_candidates():
    with pytest.raises(ValueError, match="no checkpoints"):
        selection.select_checkpoint([], selection.FINAL)
    rows = [{"step": 0, "validation_combination_pearson_ic": None}]
    with pytest.raises(ValueError, match="no validation-scorable"):
        selection.select_checkpoint(rows, selection.VALIDATION_ARGMAX)
    with pytest.raises(ValueError, match="unknown checkpoint_selection"):
        selection.selection_mode({"checkpoint_selection": "best_on_test"})


def test_new_h5_config_uses_final_and_legacy_config_keeps_default():
    configs = ROOT / "Reinforcement_Learning" / "configs"
    new = runner.read_config(configs / "dfq_next_h5.json")
    legacy = runner.read_config(configs / "crypto_cpu_5x4096.json")
    runner.verify_config(new)
    runner.verify_config(legacy)
    assert new["label_days"] == new["rebalance_days"] == 5
    assert selection.selection_mode(new) == selection.FINAL
    assert selection.selection_mode(legacy) == selection.VALIDATION_ARGMAX


def test_runner_freezes_final_choices_before_constructing_validation_stage():
    source = inspect.getsource(runner.training)
    final_branch = source.index("if selection == FINAL:")
    validation_stage = source.index('val = Stage(path, config, "validation")')
    assert final_branch < validation_stage
    assert source.index("select_checkpoint(candidates, selection)") < validation_stage


def test_new_stable_mining_dependencies_have_source_fingerprints():
    fingerprints = runner.mining_code_fingerprints()
    assert set(fingerprints) == {
        "Reinforcement_Learning/mining/acceptance.py",
        "Reinforcement_Learning/mining/selection.py",
        "Reinforcement_Learning/dfq_v2/pool2.py",
        "Reinforcement_Learning/dfq_v3/pool3.py",
        "Reinforcement_Learning/dfq_v3/reward.py",
        "Reinforcement_Learning/dfq_v4/rewardx.py",
    }
    assert all(len(value) == 64 for value in fingerprints.values())
