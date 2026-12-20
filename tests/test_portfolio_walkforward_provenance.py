"""Configured factor sources remain frozen outside the default code folders."""
from dataclasses import make_dataclass
import json
from types import SimpleNamespace

import pytest

import portfolio.fixed_provenance as provenance
import portfolio.main_walkforward as cli


@pytest.fixture
def stubbed_run(tmp_path, monkeypatch):
    factor_paths = [
        tmp_path / "factor_analyse/unsubmit/selected.py",
        tmp_path / "factor_analyse/Alpha101/first50/selected_alpha.py",
    ]
    for path in factor_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SETTING = {'factor_direction': 1}\n")
    source = tmp_path / "source.h5"
    source.write_bytes(b"frozen fixture data")
    config = tmp_path / "strategy.json"
    config.write_text("{}")
    Strategy = make_dataclass("FixtureStrategy", [("h5_path", object), ("factors", object)])
    strategy = Strategy(source, tuple(SimpleNamespace(path=p) for p in factor_paths))
    panel = SimpleNamespace(names=["selected", "selected_alpha"])
    results = {"equal": {"accounting": {"status": "complete"}}}
    summary = {"equal": {"all_costs": {"full": {"sharpe": 1.0}}}}
    directory = tmp_path / "run"
    monkeypatch.setattr(provenance, "CODE_DIRS", ())
    monkeypatch.setattr(cli, "load_strategy_config", lambda _: strategy)
    monkeypatch.setattr(cli, "load_panel", lambda *args, **kwargs: panel)
    monkeypatch.setattr(cli, "save_panel", lambda *args: None)
    monkeypatch.setattr(cli, "write_results", lambda *args: summary)
    monkeypatch.setattr(cli, "audit_comparison", lambda *args: {"status": "passed"})
    monkeypatch.setattr("sys.argv", [
        "main_walkforward", "--strategy-config", str(config), "--run-dir", str(directory),
    ])
    return factor_paths, directory, results


def test_experiment_hashes_every_configured_factor_source(stubbed_run, monkeypatch):
    factor_paths, directory, results = stubbed_run
    monkeypatch.setattr(cli, "run_comparison", lambda *args, **kwargs: ({}, results))

    assert cli.main() == 0

    experiment = json.loads((directory / "experiment.json").read_text())
    for path in factor_paths:
        assert experiment["code_hashes"][str(path.resolve())] == cli.file_hash(path)


def test_run_rejects_configured_factor_source_changed_during_execution(stubbed_run, monkeypatch):
    factor_paths, directory, results = stubbed_run

    def mutate_factor(*args, **kwargs):
        factor_paths[0].write_text("SETTING = {'factor_direction': -1}\n")
        return {}, results

    monkeypatch.setattr(cli, "run_comparison", mutate_factor)

    with pytest.raises(RuntimeError, match="code changed during research run"):
        cli.main()

    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert not manifest["artifact_complete"]
