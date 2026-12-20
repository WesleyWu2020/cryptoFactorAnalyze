"""The pilot's two arms must actually trigger the intended protection branch.

This is a fast, deterministic regression: it does not run the 80-round pilot,
but it proves the branch that the pilot claims to exercise is reachable.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from Genetic_Algorithm.config import STAGES
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from Genetic_Algorithm.selection_ledger import (
    SelectionDataOverlap, assert_independent, build_ledger, interval_from_stage,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ga_remediation_pilot.py"


def _pilot_module():
    spec = importlib.util.spec_from_file_location("ga_remediation_pilot", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pilot_oracle_is_a_legal_distinct_expression():
    pilot = _pilot_module()
    full = expression_hash(pilot.PILOT_ORACLE)
    assert full == pilot.PILOT_ORACLE_ID
    assert full != expression_hash(pilot.PILOT_ORACLE.children[0])


def test_legacy_arm_triggers_the_overlap_guard_and_isolated_arm_does_not():
    pilot = _pilot_module()
    train = interval_from_stage(STAGES["train"], 3, purpose="search", source="training")
    validation = interval_from_stage(STAGES["validation"], 3, purpose="acceptance", source="validation")
    legacy = build_ledger(
        [train, interval_from_stage(
            STAGES["validation"], 3, purpose="elite_promotion", source="cross_regime_elites")],
        run_id="legacy", config_sha256=None, seed=1, search_strategy="genetic", hold_days=3)
    isolated = build_ledger(
        [train], run_id="isolated", config_sha256=None, seed=1,
        search_strategy="genetic", hold_days=3)
    with pytest.raises(SelectionDataOverlap):
        assert_independent(legacy, validation)
    assert assert_independent(isolated, validation)["independent"] is True


def test_wilson_interval_is_bounded_and_aggregate_counts_failures_separately():
    pilot = _pilot_module()
    low, high = pilot.wilson(0, 20)
    assert low == 0.0 and 0 < high < 0.2
    rounds = [
        {"scenario": "null", "arm": "legacy_overlap", "seed": 1, "status": "complete", "exported": []},
        {"scenario": "null", "arm": "legacy_overlap", "seed": 2, "status": "failed"},
        {"scenario": "null", "arm": "isolated", "seed": 1, "status": "complete", "exported": ["GP_x"],
         "unrelated_admitted": ["h"], "true_signal_detected": False},
        {"scenario": "null", "arm": "isolated", "seed": 2, "status": "complete", "exported": [],
         "unrelated_admitted": [], "true_signal_detected": False},
    ]
    summary = pilot.aggregate(rounds)
    assert summary["null/legacy_overlap"]["complete"] == 1
    assert summary["null/legacy_overlap"]["failed"] == 1
    assert summary["null/isolated"]["admitted_rounds"] == 1
    assert summary["null/isolated"]["admission_rate"] == 0.5
