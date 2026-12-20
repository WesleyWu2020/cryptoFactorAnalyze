"""Search attempts and physical backtest calls are reconciled, never merged."""

from __future__ import annotations

import json

import pytest

from Genetic_Algorithm.attempts import (
    AttemptLedger,
    events_digest,
    make_event,
    summarize,
    write_attempt_artifacts,
)


def test_unknown_event_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown attempt event kind"):
        make_event("surprise")


def test_summary_keeps_physical_calls_out_of_the_trial_count():
    events = [
        make_event("evaluated", candidate_id="a", generation=0, status="complete"),
        make_event("cache_hit", candidate_id="a", generation=1),
        make_event("duplicate_expression", candidate_id="b", generation=1, scope="batch"),
        make_event("failed", candidate_id="c", generation=1, status="invalid"),
        make_event("evaluated", candidate_id="c", generation=2, status="complete"),
        make_event("retried", candidate_id="c", generation=2),
        make_event("formation_rejected", generation=1, reason="MalformedTree"),
        make_event("screened", candidate_id="a"),
        make_event("frozen", candidate_id="a"),
        make_event("exported", candidate_id="a"),
    ]
    summary = summarize(
        events,
        identity={"run_id": "r", "seed": 7, "search_strategy": "genetic"},
        physical_calls={"used": 11, "unit": "run_backtest invocation"},
    )
    assert summary["physical_backtest_calls"]["used"] == 11
    assert summary["attempt_counts"]["evaluated_events"] == 2
    assert summary["attempt_counts"]["cache_hit_events"] == 1
    assert summary["attempt_counts"]["duplicate_expression_events"] == 1
    assert summary["attempt_counts"]["formation_rejections"] == 1
    assert summary["attempt_counts"]["retry_events"] == 1
    assert summary["candidate_counts"]["unique_expressions_evaluated"] == 2
    assert summary["candidate_counts"]["screen_entrants"] == 1
    assert summary["candidate_counts"]["frozen"] == 1
    assert summary["candidate_counts"]["formally_accepted"] == 1
    # Deduplicated expressions are never reported as independent trials.
    assert summary["independent_trials"]["value"] is None
    assert "dependent attempts" in summary["independent_trials"]["reason"]


def test_ledger_records_the_same_expression_across_generations():
    ledger = AttemptLedger(run_id="r", seed=1, search_strategy="genetic")
    ledger.record("evaluated", candidate_id="a", generation=0, status="complete")
    ledger.record("cache_hit", candidate_id="a", generation=1)
    ledger.record("evaluated", candidate_id="b", generation=1, status="complete")
    summary = ledger.summary()
    assert summary["candidate_counts"]["unique_expressions_evaluated"] == 2
    assert summary["cross_generation_reuse"] == 1
    assert summary["by_generation"] == {"0": 1, "1": 1}


def test_attempt_artifacts_are_reproducible_and_carry_a_digest(tmp_path):
    events = [
        make_event("evaluated", candidate_id="a", generation=0, status="complete"),
        make_event("failed", candidate_id="b", generation=0, status="invalid"),
    ]
    first = write_attempt_artifacts(
        tmp_path, events,
        identity={"run_id": "r", "seed": 3, "search_strategy": "genetic"},
        physical_calls={"used": 4},
    )
    rows = (tmp_path / "attempts.jsonl").read_text().splitlines()
    assert len(rows) == 2
    assert json.loads(rows[0])["kind"] == "evaluated"
    assert first["attempt_log_sha256"] == events_digest(events)
    second = write_attempt_artifacts(
        tmp_path, events,
        identity={"run_id": "r", "seed": 3, "search_strategy": "genetic"},
        physical_calls={"used": 4},
    )
    assert second["attempt_log_sha256"] == first["attempt_log_sha256"]


def test_downstream_append_preserves_the_physical_call_ledger(tmp_path):
    from Genetic_Algorithm import cli

    write_attempt_artifacts(
        tmp_path, [make_event("evaluated", candidate_id="a", generation=0, status="complete")],
        identity={"run_id": "r", "seed": 1, "search_strategy": "genetic"},
        physical_calls={"used": 7, "unit": "run_backtest invocation"},
    )
    cli._append_attempt_events(tmp_path, [make_event("screened", candidate_id="a")])
    summary = json.loads((tmp_path / "attempt_summary.json").read_text())
    assert summary["physical_backtest_calls"]["used"] == 7
    assert summary["candidate_counts"]["screen_entrants"] == 1
    from Genetic_Algorithm.artifacts import read_verified_manifest
    from Genetic_Algorithm.config import Stage
    from Genetic_Algorithm.search import _write_search_provenance
    from Genetic_Algorithm.selection_ledger import build_ledger, interval_from_stage

    class Result:
        generation_log = ({"generation": 0, "backtest_budget": {"used": 3}},)
        fitness_diagnostics = {
            "a": {"lineage": {"expression_hash": "a", "generation": 0,
                              "parents": [], "origin": "initial_population"}},
        }
        attempt_events = (make_event("evaluated", candidate_id="a", generation=0,
                                     status="complete"),)

    stage = Stage("train", "2024-01-01", "2024-12-31")
    ledger = build_ledger(
        [interval_from_stage(stage, 3, purpose="search", source="training")],
        run_id="run-x", config_sha256=None, seed=44, search_strategy="genetic", hold_days=3)
    _write_search_provenance(
        tmp_path,
        result=Result(),
        stage=stage,
        config={"hold_days": 3, "seed": 44, "search_strategy": "genetic"},
        config_identity={"seed": 44},
        provenance={"training_experiment_id": "run-x", "operator_version": "v",
                    "stage_content_hashes": {"train": "fp"}},
        training_archive={"training_only": True, "candidates": []},
        archive_entries=[],
        selection_intervals=[interval_from_stage(
            stage, 3, purpose="search", source="training").asdict()],
        selection_ledger=ledger,
    )
    document = read_verified_manifest(tmp_path / "search_provenance.json")
    assert document["run_id"] == "run-x"
    assert document["candidates"]["a"]["origin"] == "initial_population"
    assert document["search_data"]["label_exit"] == "2024-12-31"
    assert document["selection_ledger_sha256"]
    assert read_verified_manifest(tmp_path / "selection_ledger.json")["hold_days"] == 3
    rows = (tmp_path / "attempts.jsonl").read_text().splitlines()
    assert json.loads(rows[0])["kind"] == "evaluated"
    summary = json.loads((tmp_path / "attempt_summary.json").read_text())
    assert summary["physical_backtest_calls"]["used"] == 3
