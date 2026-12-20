"""Formal GH ingestion must trace a candidate to the real freeze and run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from Genetic_Algorithm.artifacts import (
    _manifest_payload, freeze_candidates, read_verified_manifest, write_artifact,
)
from Genetic_Algorithm.expression import Node, expression_hash
from Genetic_Algorithm.export import export_factor
from Genetic_Algorithm.incremental import _gp_factor_library, gp_factor_admission
from Genetic_Algorithm.provenance import (
    PROVENANCE_VERSION,
    IngestionEvidenceError,
    build_search_provenance,
    ingestion_block,
    verify_formal_ingestion,
)


TREE = Node("rolling_mean", (Node("close"),), window=5)
HASH = expression_hash(TREE)


def _provenance(**overrides):
    document = build_search_provenance(
        run_id="run-1",
        config_sha256="c" * 64,
        provenance_sha256="p" * 64,
        training_archive_sha256="a" * 64,
        generation_log_sha256="g" * 64,
        selection_ledger_sha256=None,
        seed=44,
        search_strategy="genetic",
        operator_version="daily-gp-search-v2",
        search_data={
            "stage": "train", "signal_start": "2024-01-01",
            "signal_end": "2024-12-27", "label_exit": "2024-12-31", "hold_days": 3,
        },
        selection_intervals=[{"stage": "train", "purpose": "search"}],
        lineage={HASH: {
            "expression_hash": HASH, "generation": 0, "parents": [],
            "origin": "initial_population", "factor_direction": 1,
        }},
    )
    document.update(overrides)
    return document


def _frozen_dir(tmp_path, document):
    run_dir = tmp_path / "run-1"
    run_dir.mkdir(parents=True)
    config_document = _manifest_payload({"seed": 44})
    archive_document = _manifest_payload({
        "training_only": True,
        "candidates": [{"expression_id": HASH, "training_only": True}],
    })
    write_artifact(run_dir / "config.json", {"seed": 44}, immutable=True)
    run_provenance = {"seed": 44, "stage_content_hashes": {"train": "t"}}
    write_artifact(run_dir / "provenance.json", run_provenance, immutable=True)
    write_artifact(run_dir / "training_candidates.json", {
        "training_only": True,
        "candidates": [{"expression_id": HASH, "training_only": True}],
    }, immutable=True)
    document = dict(document)
    document["config_sha256"] = config_document["sha256"]
    document["training_archive_sha256"] = archive_document["sha256"]
    document["provenance_sha256"] = _manifest_payload(run_provenance)["sha256"]
    write_artifact(run_dir / "search_provenance.json", document, immutable=True)
    frozen = run_dir / "frozen.json"
    freeze_candidates(
        [{"expression_id": HASH, "tree": TREE, "direction": 1}],
        training_fingerprint="t", validation_fingerprint="v",
        config={"seed": 44}, profile={"group_tie_policy": "symmetric_fractional"},
        runtime_source_hashes={}, selection_results={"accepted": [HASH]},
        path=frozen, search_provenance=document,
    )
    return run_dir, frozen


def test_lineage_requires_parents_for_mutation_but_not_for_random_individuals():
    document = _provenance()
    assert document["candidates"][HASH]["parents"] == []
    assert document["candidates"][HASH]["origin"] == "initial_population"
    with pytest.raises(ValueError, match="no recorded parents"):
        build_search_provenance(
            run_id="r", config_sha256="c", provenance_sha256="p",
            training_archive_sha256="a", generation_log_sha256="g",
            selection_ledger_sha256=None, seed=1, search_strategy="genetic",
            operator_version="v", search_data={"signal_end": "x", "label_exit": "y"},
            selection_intervals=[],
            lineage={HASH: {"expression_hash": HASH, "generation": 1,
                            "parents": [], "origin": "mutation"}},
        )


def test_ingestion_block_rejects_a_candidate_outside_the_run():
    with pytest.raises(IngestionEvidenceError, match="not in the search provenance"):
        ingestion_block(_provenance(), frozen_candidates=["f" * 64])


def test_verified_ingestion_answers_every_required_question(tmp_path):
    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    evidence = verify_formal_ingestion(read_verified_manifest(frozen), run_dir)
    answers = evidence["answers"][HASH]
    assert evidence["status"] == "verified"
    for field in ("run_id", "config_sha256", "seed", "search_strategy",
                  "expression_hash", "factor_direction", "search_signal_start",
                  "search_label_exit", "frozen_at", "frozen_candidates"):
        assert answers[field] is not None, field
    assert answers["factor_direction"] == 1
    assert answers["run_id"] == "run-1"
    assert answers["search_label_exit"] == "2024-12-31"
    assert answers["frozen_candidates"] == [HASH]


def test_wrong_run_archive_or_config_is_refused(tmp_path):
    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    document = read_verified_manifest(frozen)
    document["ingestion"]["run_id"] = "some-other-run"
    tampered = write_artifact(tmp_path / "tampered_manifest.json", {
        key: value for key, value in document.items() if key != "sha256"
    }, immutable=True)
    with pytest.raises(IngestionEvidenceError, match="run id"):
        verify_formal_ingestion(read_verified_manifest(tampered), run_dir)

    run_dir2, frozen2 = _frozen_dir(tmp_path / "second", _provenance())
    (run_dir2 / "config.json").write_text("{}")
    with pytest.raises(IngestionEvidenceError):
        verify_formal_ingestion(read_verified_manifest(frozen2), run_dir2)


def test_frozen_candidate_must_belong_to_the_frozen_batch(tmp_path):
    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    document = read_verified_manifest(frozen)
    document["ingestion"]["frozen_candidates"] = ["e" * 64]
    tampered = write_artifact(tmp_path / "tampered.json", {
        key: value for key, value in document.items() if key != "sha256"
    }, immutable=True)
    with pytest.raises(IngestionEvidenceError, match="disagree with the frozen manifest"):
        verify_formal_ingestion(read_verified_manifest(tampered), run_dir)


def test_legacy_freeze_without_ingestion_is_refused(tmp_path):
    run_dir, _ = _frozen_dir(tmp_path, _provenance())
    legacy = run_dir / "legacy.json"
    freeze_candidates(
        [{"expression_id": HASH, "tree": TREE, "direction": 1}],
        training_fingerprint="t", validation_fingerprint="v",
        config={"seed": 44}, profile={"group_tie_policy": "symmetric_fractional"},
        runtime_source_hashes={}, selection_results={"accepted": [HASH]}, path=legacy,
    )
    with pytest.raises(IngestionEvidenceError, match="legacy frozen runs"):
        verify_formal_ingestion(read_verified_manifest(legacy), run_dir)


def test_formal_export_embeds_the_chain_and_rejects_reuse_from_another_run(tmp_path):
    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    evidence = verify_formal_ingestion(read_verified_manifest(frozen), run_dir)
    destination = tmp_path / "exports"
    result = export_factor({"expression_id": HASH, "tree": TREE}, destination,
                           direction=1, provenance=evidence)
    manifest = read_verified_manifest(result.manifest_path)
    assert manifest["admission_status"] == "formal"
    assert manifest["ingestion"]["run_id"] == "run-1"
    assert HASH in manifest["ingestion"]["frozen_candidates"]
    # Reuse of the same verified run is idempotent.
    again = export_factor({"expression_id": HASH, "tree": TREE}, destination,
                          direction=1, provenance=evidence)
    assert again.path == result.path
    # A different run may not hijack the existing formal export.
    other = dict(evidence)
    other["ingestion"] = {**evidence["ingestion"], "run_id": "run-2"}
    with pytest.raises(ValueError, match="different run"):
        export_factor({"expression_id": HASH, "tree": TREE}, destination,
                      direction=1, provenance=other)


def test_research_export_cannot_be_upgraded_in_place(tmp_path):
    destination = tmp_path / "exports"
    export_factor({"expression_id": HASH, "tree": TREE}, destination, direction=1)
    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    evidence = verify_formal_ingestion(read_verified_manifest(frozen), run_dir)
    with pytest.raises(ValueError, match="research-only"):
        export_factor({"expression_id": HASH, "tree": TREE}, destination,
                      direction=1, provenance=evidence)


def test_cli_export_refuses_a_freeze_without_ingestion(monkeypatch, tmp_path):
    import argparse
    from Genetic_Algorithm import cli

    run_dir, _ = _frozen_dir(tmp_path, _provenance())
    legacy = run_dir / "legacy.json"
    freeze_candidates(
        [{"expression_id": HASH, "tree": TREE, "direction": 1}],
        training_fingerprint="t", validation_fingerprint="v",
        config={"seed": 44}, profile={"group_tie_policy": "symmetric_fractional"},
        runtime_source_hashes={}, selection_results={"accepted": [HASH]}, path=legacy,
    )
    monkeypatch.setattr(cli, "_runtime_hashes", lambda: {})
    with pytest.raises(ValueError, match="formal ingestion refused"):
        cli._export(argparse.Namespace(manifest=str(legacy), output_dir=str(tmp_path / "out")))


def test_cli_export_admits_a_verified_freeze(monkeypatch, tmp_path):
    import argparse
    from Genetic_Algorithm import cli

    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    monkeypatch.setattr(cli, "_runtime_hashes", lambda: {})
    outcome = cli._export(argparse.Namespace(
        manifest=str(frozen), output_dir=str(tmp_path / "formal")))
    assert outcome["status"] == "complete"
    manifest = read_verified_manifest(Path(outcome["exports"][0]).with_suffix(".export_manifest.json"))
    assert manifest["admission_status"] == "formal"
    assert manifest["ingestion"]["run_id"] == "run-1"


def test_released_legacy_factors_are_disclosed_and_still_load():
    admission = gp_factor_admission()
    assert len(admission) == 14
    assert set(admission.values()) == {"legacy_unverified"}
    records = _gp_factor_library()
    assert {identifier for identifier, _, _, _ in records} == set(admission)
    assert all(record["admission_status"] == "legacy_unverified" for _, _, _, record in records)


def test_downstream_loader_accepts_a_formally_ingested_export(monkeypatch, tmp_path):
    from Genetic_Algorithm import incremental as inc

    run_dir, frozen = _frozen_dir(tmp_path, _provenance())
    evidence = verify_formal_ingestion(read_verified_manifest(frozen), run_dir)
    destination = tmp_path / "factor_analyse/factor_mining/GP_Factor"
    export_factor({"expression_id": HASH, "tree": TREE}, destination,
                  direction=1, provenance=evidence)
    monkeypatch.setattr(inc, "__file__", str(tmp_path / "Genetic_Algorithm/incremental.py"))
    from Genetic_Algorithm.config import SearchConfig

    specs = inc.reference_specs(SearchConfig(
        reference_factor="GP_Factor", max_history=180, fitness_mode="all_costs_sharpe"))
    assert specs[0][0] == f"GP_{HASH[:16]}"
    assert inc.gp_factor_admission() == {f"GP_{HASH[:16]}": "formal"}
