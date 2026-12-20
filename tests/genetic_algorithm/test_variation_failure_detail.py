"""Failure observations must preserve the policy and distinguish evidence gaps."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from Genetic_Algorithm.research import VariationFeedback, variation_failure_detail
from test_incremental_variation_guidance import cfg, feedback_records
from test_robust_exploration_guidance import row


def detail(record, lineage=None, parents=None):
    return variation_failure_detail(record, lineage or row(), {"child": "child", "status": "measured"},
                                    cfg(), parents or {})


@pytest.mark.parametrize("record,lineage,expected", [
    ({"rank_alias_of": "old", "exploration_validity_passed": False, "training_backtest_calls": 0}, row(effective_offspring=False), "exact_rank_alias"),
    ({"exploration_validity_passed": False}, row(effective_offspring=False), "invalid"),
    ({}, row(effective_offspring=False), "unknown"),
])
def test_evaluation_alias_invalid_and_unknown_are_distinct(record, lineage, expected):
    observed = detail(record, lineage)
    assert observed["evaluation_status"] == expected
    if expected == "exact_rank_alias":
        assert observed["candidate_recorded_backtest_calls"] == 0


def test_ineffective_offspring_requires_measured_evidence_to_call_it_an_alias():
    r = {"exploration_validity_passed": True, "position_membership_id": "a"}
    lineage = row(effective_offspring=False, position_changed=True)
    assert detail(r, lineage)["offspring_status"] == "ineffective_unknown"
    assert detail(r, lineage, {"parent": {"position_membership_id": "a"}})["offspring_status"] == "same_as_parent"
    assert detail(r, {**lineage, "position_novel": False})["offspring_status"] == "known_position_pattern"
    assert detail(r, row(effective_offspring=True, position_novel=True))["offspring_status"] == "effective_new_position"


def test_parameter_increment_state_and_missing_evidence_remain_separate():
    r = {"absolute_quality": 1., "exploration_validity_passed": True,
         "qualification": {"route": "replacement", "status": "frozen"},
         "baseline_incremental": {"kind": "incremental_child", "passed": False},
         "training_parameter_stability": {"absolute_stability_status": "passed",
                                           "neighbor_state_stability_status": "unverified"},
         "temporal_state": {"admission_status": "unverified", "confirmed_loss_cells": []}}
    c = SimpleNamespace(graded_exploration_feedback=True, route_aware_variation_feedback=True)
    observed = variation_failure_detail(r, row(), {}, c, {})
    assert observed["base_quality_status"] == "positive"
    assert observed["absolute_parameter_status"] == "passed"
    assert observed["increment_status"] == "failed"
    assert observed["state_status"] == observed["neighbor_state_status"] == "unverified"
    r["temporal_state"] = {"admission_status": "failed", "confirmed_loss_cells": ["all_costs:Q:high", "trading_net:Q:high"]}
    observed = variation_failure_detail(r, row(), {}, c, {})
    assert observed["state_status"] == "failed" and len(observed["confirmed_loss_cells"]) == 2
    assert detail({})["absolute_parameter_status"] == "unknown"
    assert detail({})["base_quality_status"] == "unavailable"
    missing = detail({"training_parameter_stability": None, "temporal_state": None})
    assert missing["absolute_parameter_status"] == missing["state_status"] == "unknown"
    assert detail({"training_parameter_stability": {"applicable": False}})["absolute_parameter_status"] == "not_applicable"


def test_observer_preserves_feedback_counts_multipliers_pending_and_inputs():
    c = cfg(reference_factor=None)
    old, observed = VariationFeedback(c), VariationFeedback(c)
    d = feedback_records(child_delta=.001)
    before = deepcopy(d)
    old._observe([row()], d)
    observed.observe([row()], d)
    assert d == before
    assert old.outcomes == observed.outcomes
    assert old.counts == observed.counts and old.pending == observed.pending
    assert old.multipliers("redundancy", ["field", "window"]) == observed.multipliers("redundancy", ["field", "window"])
    report = observed.report()
    assert report["outcomes"][0]["failure_detail"]["observation_only"]
    report["outcomes"][0]["failure_detail"]["proposal"]["parent_ids"].append("mutated")
    report["outcomes"][0]["productive"] = False
    assert observed.outcomes == old.outcomes
    assert observed.report()["outcomes"][0]["failure_detail"]["proposal"]["parent_ids"] == ["parent"]


def test_pending_observations_resolve_once_without_fabricating_failure():
    f = VariationFeedback(cfg(reference_factor=None))
    d = feedback_records(child_delta=.001)
    del d["child"]["training_parameter_stability"]
    f.observe([row()], d)
    pending = f.report()["pending_details"]
    assert len(pending) == 1 and pending[0]["feedback_status"] == "pending"
    assert pending[0]["absolute_parameter_status"] == "unknown"
    d = feedback_records(child_delta=.001)
    f.observe([], d)
    f.observe([row()], d)
    assert not f.report()["pending_details"] and len(f.report()["outcomes"]) == 1
    assert f.report()["records"][0]["measured"] == 1


def test_simulated_search_has_identical_parents_budget_scores_and_bank(monkeypatch):
    from test_feedback_batches_semantics import simulated_search
    with monkeypatch.context() as baseline:
        baseline.setattr(VariationFeedback, "observe", VariationFeedback._observe)
        old, old_parents, old_checks, old_calls = simulated_search(baseline)
    with monkeypatch.context() as observed:
        new, new_parents, new_checks, new_calls = simulated_search(observed)
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items()
                    if k not in {"failure_detail", "pending_details"} and not k.endswith("elapsed_ns")}
        if isinstance(value, (list, tuple)):
            return [strip(v) for v in value]
        return value
    assert old_parents == new_parents and old_checks == new_checks and old_calls == new_calls
    assert old.candidates == new.candidates and old.evaluations == new.evaluations
    assert strip(old.research_diagnostics) == strip(new.research_diagnostics)
    assert strip(old.generation_log) == strip(new.generation_log)
