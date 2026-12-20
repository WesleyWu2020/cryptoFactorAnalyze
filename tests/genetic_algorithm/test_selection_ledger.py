"""Selection-data isolation: an overlapping window is refused before it is read."""

from __future__ import annotations

import argparse
import json

import pytest

from Genetic_Algorithm import cli
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.config import STAGES, Stage, SearchConfig
from Genetic_Algorithm.selection_ledger import (
    SelectionDataOverlap,
    SelectionInterval,
    assert_independent,
    build_ledger,
    find_overlaps,
    interval_from_stage,
    overlaps,
    read_ledger,
)


def test_stage_interval_uses_real_signal_end_not_the_stage_name():
    window = interval_from_stage(STAGES["train"], 3, purpose="search", source="training")
    assert window.signal_start == "2024-01-01"
    assert window.signal_end == "2024-12-27"
    assert window.label_exit == "2024-12-31"


def test_adjacent_stages_with_a_purged_tail_do_not_overlap():
    training = interval_from_stage(STAGES["train"], 3, purpose="search", source="training")
    validation = interval_from_stage(STAGES["validation"], 3, purpose="acceptance", source="validation")
    assert not overlaps(training, validation)


def test_adjacent_names_with_an_unpurged_label_tail_do_overlap():
    # A window that truly scored through 2024-12-31 carries information into
    # 2025-01-04 through its label, so the first 2025 signals are contaminated.
    leaking = SelectionInterval(
        stage="train", signal_start="2024-01-01", signal_end="2024-12-31",
        label_exit="2025-01-04", purpose="search", source="training")
    validation = interval_from_stage(STAGES["validation"], 3, purpose="acceptance", source="validation")
    assert overlaps(leaking, validation)


def test_acceptance_on_the_selection_stage_is_refused():
    interval = interval_from_stage(STAGES["validation"], 3, purpose="elite_promotion", source="cross_regime_elites")
    ledger = build_ledger([interval], run_id="r", config_sha256=None, seed=1,
                          search_strategy="genetic", hold_days=3)
    window = interval_from_stage(STAGES["validation"], 3, purpose="acceptance", source="validation")
    assert find_overlaps(ledger, window)
    with pytest.raises(SelectionDataOverlap, match="already influenced"):
        assert_independent(ledger, window)
    document = assert_independent(ledger, window, allow_overlap=True)
    assert document["evidence_role"] == "selection_only_historical"
    assert document["independent_validation"] is False


def test_independent_window_is_accepted_and_named():
    training = interval_from_stage(STAGES["train"], 3, purpose="search", source="training")
    ledger = build_ledger([training], run_id="r", config_sha256=None, seed=1,
                          search_strategy="genetic", hold_days=3)
    window = interval_from_stage(STAGES["validation"], 3, purpose="acceptance", source="validation")
    document = assert_independent(ledger, window)
    assert document["independent"] is True
    assert document["evidence_role"] == "independent_validation"


def _run_dir(tmp_path, *, cross_regime):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_artifact(run_dir / "training_candidates.json", {"candidates": []}, immutable=True)
    write_artifact(run_dir / "provenance.json", {
        "stage_content_hashes": {"train": "synthetic-train"},
        "selected_code_content_hashes": {},
        "backtest_profile": {"group_tie_policy": "symmetric_fractional"},
    }, immutable=True)
    write_artifact(run_dir / "config.json", {
        **{name: getattr(SearchConfig(), name) for name in SearchConfig.__dataclass_fields__},
        "fitness_mode": "all_costs_sharpe",
        "hold_days": 3,
        "layered_elites": True,
        "training_parameter_stability": True,
        "quality_diversity_elites": False,
        "stability_mode": "continuous_leave_best_out",
        "cross_regime_elites": cross_regime,
    }, immutable=True)
    return run_dir


def test_validate_refuses_overlap_before_reading_validation_returns(monkeypatch, tmp_path):
    run_dir = _run_dir(tmp_path, cross_regime=True)
    monkeypatch.setattr(cli, "_verify_training_runtime", lambda provenance: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("validation returns were read before the overlap guard")

    monkeypatch.setattr(cli, "load_stage", forbidden)
    with pytest.raises(SelectionDataOverlap):
        cli._validate(argparse.Namespace(run_dir=run_dir, h5="unused", historical_replay=False))


def test_historical_replay_allows_the_original_configuration_but_labels_it(monkeypatch, tmp_path):
    run_dir = _run_dir(tmp_path, cross_regime=True)
    monkeypatch.setattr(cli, "_verify_training_runtime", lambda provenance: None)

    class FakeStage:
        fingerprint = "synthetic-validation"

    monkeypatch.setattr(cli, "load_stage", lambda *args, **kwargs: FakeStage())
    outcome = cli._validate(argparse.Namespace(run_dir=run_dir, h5="unused", historical_replay=True))
    assert outcome["status"] == "no_candidates"
    validation = read_verified_manifest(run_dir / "validation.json")
    assert validation["independence"]["evidence_role"] == "selection_only_historical"
    assert validation["independence"]["independent_validation"] is False


def test_training_only_selection_passes_the_independence_guard(monkeypatch, tmp_path):
    run_dir = _run_dir(tmp_path, cross_regime=False)
    monkeypatch.setattr(cli, "_verify_training_runtime", lambda provenance: None)

    class FakeStage:
        fingerprint = "synthetic-validation"

    monkeypatch.setattr(cli, "load_stage", lambda *args, **kwargs: FakeStage())
    cli._validate(argparse.Namespace(run_dir=run_dir, h5="unused", historical_replay=False))
    validation = read_verified_manifest(run_dir / "validation.json")
    assert validation["independence"]["evidence_role"] == "independent_validation"


def test_ledger_round_trips_and_rejects_unsupported_versions(tmp_path):
    window = interval_from_stage(Stage("train", "2024-01-01", "2024-03-31"), 1,
                                 purpose="search", source="training")
    ledger = build_ledger([window], run_id="r", config_sha256="c", seed=2,
                          search_strategy="genetic", hold_days=1)
    path = tmp_path / "selection_ledger.json"
    path.write_text(json.dumps(ledger))
    assert read_ledger(tmp_path)["intervals"][0]["signal_end"] == "2024-03-29"
    path.write_text(json.dumps({"ledger_version": "other"}))
    with pytest.raises(ValueError, match="unsupported selection ledger"):
        read_ledger(tmp_path)
