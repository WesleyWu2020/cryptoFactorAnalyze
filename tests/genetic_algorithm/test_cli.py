"""Black-box contract tests for the Genetic_Algorithm command line."""

from __future__ import annotations

import json
import argparse
import subprocess
import sys
from pathlib import Path

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm import cli
import pytest


ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".venv" / "bin" / "python"


def _cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(PYTHON), "-m", "Genetic_Algorithm", *arguments],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_help_lists_the_six_pipeline_commands():
    result = _cli("--help")

    assert result.returncode == 0
    for command in ("audit", "search", "validate", "freeze", "test", "export"):
        assert command in result.stdout


def test_validation_rejects_changed_gp_factor_library(monkeypatch, tmp_path):
    from dataclasses import asdict
    from Genetic_Algorithm.config import SearchConfig
    from Genetic_Algorithm import incremental

    write_artifact(tmp_path / "training_candidates.json", {"candidates": []}, immutable=True)
    write_artifact(tmp_path / "provenance.json", {}, immutable=True)
    write_artifact(tmp_path / "config.json", asdict(SearchConfig(
        fitness_mode="all_costs_sharpe", reference_factor="GP_Factor",
    )), immutable=True)
    write_artifact(tmp_path / "reference_library.json", {
        "reference_factor": "GP_Factor", "factors": [{"identifier": "old"}],
    }, immutable=True)
    monkeypatch.setattr(cli, "_verify_training_runtime", lambda _: None)
    monkeypatch.setattr(incremental, "reference_library_snapshot", lambda _: {
        "reference_factor": "GP_Factor", "factors": [{"identifier": "new"}],
    })
    with pytest.raises(ValueError, match="library changed since search"):
        cli._validate(argparse.Namespace(run_dir=tmp_path, h5="unused"))


@pytest.mark.parametrize("library_mode", [False, True])
def test_cost_fixed_year_validation_binds_training_and_never_loads_test(monkeypatch, tmp_path, library_mode):
    from types import SimpleNamespace
    from dataclasses import asdict
    import pandas as pd
    from Genetic_Algorithm.config import SearchConfig
    from Genetic_Algorithm.expression import Node
    from Genetic_Algorithm.artifacts import read_verified_manifest
    from Genetic_Algorithm import cost_fitness
    from Genetic_Algorithm.selection import ValidationSelectionResult

    config = SearchConfig(fitness_mode="all_costs_sharpe", n_groups=5, render_reports=False,
                          validation_stability=True, exposure_residual_mode="diagnostic",
                          horizon_diagnostics=True, **(dict(
                              reference_factor="064185107a8f267e", training_reference_objective="similarity_only",
                              quality_diversity_elites=True, layered_elites=True,
                              training_parameter_stability=True, stability_mode="continuous_leave_best_out",
                          ) if library_mode else {}))
    write_artifact(tmp_path / "config.json", asdict(config), immutable=True)
    write_artifact(tmp_path / "training_candidates.json", {"candidates": [
        {"expression_id": "archived", "ast": asdict(Node("open")), "training_direction": 1},
        {"expression_id": "a", "ast": asdict(Node("close")), "training_direction": 1},
    ]}, immutable=True)
    (tmp_path / "deduplication.json").write_text(json.dumps({
        "accepted": ["a"], "rejected": [], "rejection_reasons": {},
    }), encoding="utf-8")
    write_artifact(tmp_path / "provenance.json", {
        "stage_content_hashes": {"train": "train-fingerprint"},
        "selected_code_content_hashes": cli._runtime_hashes(),
        "backtest_profile": {"group_tie_policy": "symmetric_fractional"},
    }, immutable=True)
    write_artifact(tmp_path / "cost_fitness.json", {"candidates": {"a": {"accounting_fingerprint": "accounting"}}}, immutable=True)
    stages = []
    def load(path, stage, *args, **kwargs):
        stages.append(stage.name)
        assert stage.end < pd.Timestamp("2026-01-01")
        panel = pd.DataFrame(1.0, index=pd.date_range(stage.start, stage.end), columns=["A"])
        return SimpleNamespace(stage=stage, fingerprint=f"{stage.name}-fingerprint", features={"close": panel},
                               opens=panel, eligible=panel.astype(bool), audit={"accounting_fingerprint": "accounting"})
    def cost(values, data, config, direction, start, end, **kwargs):
        expected_start = "2024-04-01" if library_mode else "2024-01-01"
        if data.stage.name == "validation":
            assert library_mode
            expected_start = "2025-01-01"
        assert start == pd.Timestamp(expected_start) and end == data.stage.end
        assert kwargs["include_positions"]
        return {}, values.iloc[:, 0], values
    def select(candidates, outcomes, config, *, trading_evidence, window=None):
        assert trading_evidence["a"][0].index.max().year == 2024
        assert outcomes["a"]["net_sharpe"] == 1.5
        assert outcomes["a"]["cost_stability"]["passed"] is True
        if library_mode:
            assert outcomes["a"]["reference_similarity"]["passed"]
            assert "incremental" not in outcomes["a"]
        return ValidationSelectionResult(tuple(candidates), (), {})
    def stability(values, data, config, direction):
        assert values.index.min() == pd.Timestamp("2025-01-01")
        assert values.index.max() == pd.Timestamp("2025-12-31")
        return {"passed": True, "reasons": []}
    monkeypatch.setattr(cli, "load_stage", load)
    from Genetic_Algorithm import incremental
    monkeypatch.setattr(incremental, "similarity_evidence", lambda *a, **k: {"passed": True})
    monkeypatch.setattr(incremental, "incremental_evidence", lambda *a, **k: pytest.fail("unexpected portfolio evaluation"))
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", cost)
    monkeypatch.setattr(cost_fitness, "validation_cost_stability", stability)
    monkeypatch.setattr(cli, "replay", lambda *a, **k: {"metrics": {"total_return": 0.1, "sharpe": 1.5, "turnover": 0.1}, "artifact_path": "replay.json"})
    from Genetic_Algorithm import validation_pipeline
    monkeypatch.setattr(validation_pipeline, "validation_evidence", lambda *a: {"direction": 1})
    monkeypatch.setattr(validation_pipeline, "select_validation", select)
    from barra import crypto_barra_exposure
    from Genetic_Algorithm import exposure
    from Genetic_Algorithm import horizon
    monkeypatch.setattr(crypto_barra_exposure, "build_barra_exposures",
                        lambda *a, **k: {"style": pd.DataFrame(1., index=pd.date_range("2025-01-01", "2025-12-31"), columns=["A"])})
    monkeypatch.setattr(exposure, "assess_exposure_residual",
                        lambda values, data, cfg, direction, styles: {"passed": True, "matched_days": len(values)})
    monkeypatch.setattr(horizon, "assess_horizon_execution",
                        lambda values, data, cfg, direction: {"direction_source": "frozen_training",
                                                               "prediction": {"1": {"valid_days": len(values)}}})
    cli._validate(argparse.Namespace(run_dir=tmp_path, h5="unused"))
    assert stages == ["train", "validation"]
    result = read_verified_manifest(tmp_path / "validation.json")
    assert result["accepted"] == ["a"]
    assert result["training_accounting_fingerprint"] == "accounting"
    assert result["results"]["a"]["exposure_residual"]["matched_days"] == 365
    assert result["results"]["a"]["horizon_execution"]["prediction"]["1"]["valid_days"] == 365


def test_test_rejects_a_missing_manifest(tmp_path):
    result = _cli("test", "--manifest", str(tmp_path / "missing.json"), "--h5", "missing.h5")

    assert result.returncode != 0
    assert "manifest" in result.stderr.lower()


@pytest.mark.parametrize("fail_validation", [False, True])
def test_factor_library_launcher_stops_at_freeze_and_on_validation_failure(tmp_path, fail_validation):
    import os
    executable = tmp_path / "repo/.venv/bin/python"
    executable.parent.mkdir(parents=True)
    log = tmp_path / "calls"
    executable.write_text("#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$GA_CALL_LOG\"\n"
                          "case \"$*\" in *'Genetic_Algorithm validate'*)\n"
                          "  if [ \"$FAIL_VALIDATION\" = 'yes' ]; then exit 2; fi;;\nesac\n")
    executable.chmod(0o755)
    h5 = tmp_path / 'synthetic.h5'
    h5.write_text('Command-routing fixture; the fake interpreter never reads data.\n')
    run = tmp_path / "new-run"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GP_", "GA_"))}
    env.update(GA_REPO=str(executable.parents[2]), GA_H5=str(h5), GA_RUN_DIR=str(run),
               GA_CALL_LOG=str(log), FAIL_VALIDATION="yes" if fail_validation else "no")
    result = subprocess.run(["bash", str(ROOT / "scripts/run_ga_factor_library.sh")], cwd=tmp_path,
                            env=env, text=True, capture_output=True)
    calls = log.read_text()
    assert "Genetic_Algorithm walk-forward" not in calls
    assert "Genetic_Algorithm search" in calls
    assert "Genetic_Algorithm validate" in calls
    assert calls.index('Genetic_Algorithm search') < calls.index('Genetic_Algorithm validate')
    assert 'Genetic_Algorithm test' not in calls
    assert 'summarize_gp_test.py' not in calls
    if fail_validation:
        assert result.returncode == 2
        assert "Genetic_Algorithm freeze" not in calls
        assert (run / 'status.txt').read_text().strip() == 'failed (exit 2)'
    else:
        assert result.returncode == 0, result.stderr
        assert calls.index("Genetic_Algorithm validate") < calls.index("Genetic_Algorithm freeze")
        assert (run / 'status.txt').read_text().strip() == 'complete'


def test_search_rejects_invalid_configuration_before_reading_data(tmp_path):
    config = tmp_path / "invalid.json"
    config.write_text(json.dumps({"population": 0}), encoding="utf-8")

    result = _cli("search", "--config", str(config), "--h5", "missing.h5", "--run-dir", str(tmp_path / "run"))

    assert result.returncode != 0
    assert "population" in result.stderr.lower()


def test_search_forwards_training_archive_for_novelty(monkeypatch, tmp_path):
    from types import SimpleNamespace

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"population": 2, "generations": 1, "fitness_mode": "legacy_ic"}),
        encoding="utf-8",
    )
    archive = tmp_path / "previous" / "training_candidates.json"
    archive.parent.mkdir()
    archive.write_text("{}", encoding="utf-8")
    captured = {}

    def run_search(*args, **kwargs):
        captured["archive_path"] = kwargs.get("archive_path")
        return SimpleNamespace(candidates=(), generation_log=())

    monkeypatch.setattr(cli, "run_search", run_search)
    monkeypatch.setattr(cli, "load_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "evolution_search", lambda *args, **kwargs: None)

    result = cli.main([
        "search", "--config", str(config), "--h5", "unused.h5",
        "--run-dir", str(tmp_path / "run"), "--archive", str(archive),
    ])

    assert result == 0
    assert captured["archive_path"] == str(archive)


def test_audit_rejects_non_training_stage(tmp_path):
    result = _cli("audit", "--stage", "validation", "--h5", "missing.h5", "--output", str(tmp_path / "audit.json"))

    assert result.returncode != 0
    assert "train" in result.stderr.lower()


def test_validate_empty_training_archive_is_a_successful_no_candidate_outcome(tmp_path, gp_h5):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_artifact(run_dir / "training_candidates.json", {"training_only": True, "candidates": []}, immutable=True)
    write_artifact(run_dir / "provenance.json", {
        "selected_code_content_hashes": cli._runtime_hashes(),
        "backtest_profile": {"group_tie_policy": "symmetric_fractional"},
    }, immutable=True)
    write_artifact(run_dir / "config.json", json.loads((ROOT / "Genetic_Algorithm/configs/smoke.json").read_text()), immutable=True)

    result = _cli("validate", "--run-dir", str(run_dir), "--h5", str(gp_h5))

    assert result.returncode == 0, result.stderr
    assert "no_candidates" in result.stdout
    assert (run_dir / "validation.json").is_file()
    assert json.loads((run_dir / "validation.json").read_text())["validation_fingerprint"]


@pytest.mark.parametrize("status", ["partial", "failed"])
def test_test_command_returns_nonzero_for_incomplete_replay_outcomes(monkeypatch, status):
    monkeypatch.setattr(cli, "_test", lambda args: {"status": status, "receipt": "controlled"})
    assert cli.main(["test", "--manifest", "controlled.json", "--h5", "controlled.h5"]) == 2


def test_freeze_rejects_tampered_validation_artifact(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_artifact(run_dir / "validation.json", {"accepted": [], "validation_fingerprint": "validation"}, immutable=True)
    validation = run_dir / "validation.json"
    payload = json.loads(validation.read_text())
    payload["accepted"] = ["injected"]
    validation.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="hash verification"):
        cli._freeze(argparse.Namespace(run_dir=str(run_dir)))


@pytest.mark.parametrize("drift", ["modify", "add", "remove"])
def test_nested_runtime_change_blocks_all_frozen_cli_stages(tmp_path, monkeypatch, drift):
    from shutil import copy2
    from Genetic_Algorithm.search import _default_code_paths
    from Genetic_Algorithm import walk_forward

    dependency = "Genetic_Algorithm/daily_intraday/operators.py"
    source = tmp_path / "source"
    for relative in {*_default_code_paths(ROOT), dependency}:
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(ROOT / relative, target)
    monkeypatch.setattr(cli, "__file__", str(source / "Genetic_Algorithm/cli.py"))
    monkeypatch.setattr(cli, "load_stage", lambda *args, **kwargs: pytest.fail("stage data was loaded"))

    run = tmp_path / "run"
    provenance = write_artifact(run / "provenance.json", {
        "selected_code_content_hashes": cli._runtime_hashes(),
        "stage_content_hashes": {"train": "synthetic-train"},
        "backtest_profile": {"group_tie_policy": "symmetric_fractional"},
    }, immutable=True)
    archive = write_artifact(run / "training_candidates.json", {"candidates": []}, immutable=True)
    config = write_artifact(run / "config.json", {}, immutable=True)
    write_artifact(run / "validation.json", {
        "training_archive_sha256": read_verified_manifest(archive)["sha256"],
        "provenance_sha256": read_verified_manifest(provenance)["sha256"],
        "config_sha256": read_verified_manifest(config)["sha256"],
        "validation_fingerprint": "synthetic-validation",
        "accepted": [],
    }, immutable=True)
    frozen = Path(cli._freeze(argparse.Namespace(run_dir=run))["artifact"])
    previous_manifest = frozen.read_bytes()
    changed = source / dependency
    if drift == "remove":
        changed.unlink()
    elif drift == "add":
        changed.with_name("new_operators.py").touch()
    else:
        with changed.open("ab") as handle:
            handle.write(b" ")

    args = argparse.Namespace(run_dir=run, manifest=frozen, h5="unused", output_dir=run / "exports")
    for handler in (cli._validate, cli._freeze, cli._test, cli._export):
        with pytest.raises(ValueError, match="runtime"):
            handler(args)
    assert frozen.read_bytes() == previous_manifest
    assert not list(run.glob("test_access_commitment_*.json"))
    assert not args.output_dir.exists()

    hashes = cli._runtime_hashes()
    assert set(hashes) == set(_default_code_paths(source))
    assert hashes == walk_forward.runtime_hashes() == walk_forward._chronological_runtime_hashes()


def test_runtime_inventory_tracks_shared_dependencies_and_excludes_run_archives(tmp_path):
    from Genetic_Algorithm.search import _default_code_paths

    required = {
        "Genetic_Algorithm/daily_intraday/operators.py",
        "Genetic_Algorithm/baselines.py",
        "Genetic_Algorithm/temporal.py",
        "Genetic_Algorithm/evidence.py",
        "Genetic_Algorithm/search_budget.py",
        "Genetic_Algorithm/baseline_protocol.py",
        "Genetic_Algorithm/research_protocol.py",
        "Genetic_Algorithm/account_diagnostics.py",
        "Genetic_Algorithm/frozen_preparation.py",
        "factor_common/value_engine.py",
        "factor_common/storage.py",
        "data/crypto_quant/intraday.py",
        "barra/crypto_barra_exposure.py",
    }
    assert required <= set(cli._runtime_hashes())
    for relative in (*required, "Genetic_Algorithm/runs/example/.runtime/operators.py"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    assert set(_default_code_paths(tmp_path)) == required


def test_validation_metrics_use_all_costs_total_return_not_a_missing_alias():
    metrics = cli._all_costs_validation_metrics(
        {"total_return": 0.911753, "sharpe": 1.8495, "turnover": 0.1088}
    )

    assert metrics == {
        "all_costs_cumulative_return": 0.911753,
        "net_sharpe": 1.8495,
        "turnover": 0.1088,
    }
