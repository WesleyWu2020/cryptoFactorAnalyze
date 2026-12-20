"""The private input inventory must use the same exclusive research calendar."""
from dataclasses import replace
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from Genetic_Algorithm import source_snapshot, walk_forward
from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.config import load_config
from factor_common.storage import snapshot_source_stats


def configured():
    return replace(load_config("Genetic_Algorithm/configs/coverage_parent_pools_3d_library.json"),
        research_stage_plan={
            "calibration_start": "2024-04-01", "calibration_end": "2024-06-30",
            "scoring_start": "2024-07-01", "scoring_end": "2025-06-30",
            "screening_start": "2025-07-01", "screening_end": "2025-09-30",
            "independent_start": "2025-10-01", "independent_end": "2025-12-31"})


def test_snapshot_commits_the_explicit_calendar_and_excludes_future_minute_files(monkeypatch, tmp_path):
    cfg = configured()
    source = tmp_path / "live" / "crypto_quant.h5"
    minute = source.parent / "crypto_quant_5m" / "klines" / "A"
    minute.mkdir(parents=True)
    source.write_bytes(b"daily")
    (minute / "2025-12.parquet").write_bytes(b"historical")
    (minute / "2026-01.parquet").write_bytes(b"future must not be copied")
    calls = []

    def inventory(path, config, folds):
        assert config == cfg
        assert len(folds) == 1
        train, screen, final = folds[0]
        assert train == cfg.research_stage_plan.training_stage
        assert screen == cfg.research_stage_plan.screening_stage
        assert final == cfg.research_stage_plan.independent_stage
        assert train.end < screen.start <= screen.end < final.start
        assert final.end == pd.Timestamp("2025-12-31")
        calls.append(folds)
        path = Path(path)
        root = path.parent / "crypto_quant_5m"
        return snapshot_source_stats([path, root, root / "klines", root / "klines" / "A",
                                      root / "klines" / "A" / "2025-12.parquet"])

    monkeypatch.setattr(walk_forward, "_chronological_source_snapshot", inventory)
    target = source_snapshot.create_snapshot(source, tmp_path / "inputs", cfg,
                                               "2025-10-01", "2025-12-31")
    manifest = read_verified_manifest(target.parent / "snapshot.json")
    assert len(calls) == 3
    assert manifest["first_outer"] == "2025-10-01"
    assert manifest["last_outer"] == "2025-12-31"
    assert not (target.parent / "crypto_quant_5m" / "klines" / "A" / "2026-01.parquet").exists()
    assert {r["path"] for r in manifest["files"]} == {
        "crypto_quant.h5", "crypto_quant_5m/klines/A/2025-12.parquet"}
    assert target.stat().st_ino != source.stat().st_ino
    assert target.stat().st_mode & 0o222 == 0


def test_intraday_inventory_uses_training_warmup_and_exclusive_independent_end(monkeypatch, tmp_path):
    from factor_common import data_provider

    cfg = configured()
    source = tmp_path / "crypto_quant.h5"
    source.write_bytes(b"daily")
    calls = []

    class Provider:
        def __init__(self, path, *, as_of):
            assert Path(path) == source
            assert as_of == pd.Timestamp("2025-12-31")

        def intraday_source_paths(self, *, start, end):
            calls.append((start, end))
            assert start == pd.Timestamp("2024-04-01") - pd.Timedelta(days=cfg.max_history)
            assert end == pd.Timestamp("2025-12-31")
            return []

    monkeypatch.setattr(data_provider, "DataProvider", Provider)
    folds = walk_forward.configured_research_folds(cfg, "2025-10-01", "2025-12-31")
    inventory = walk_forward._chronological_source_snapshot(source, cfg, folds)
    assert len(calls) == 1
    assert set(inventory) == {str(source.resolve())}


@pytest.mark.parametrize("first,last", [
    ("2025-07-01", "2025-12-31"),
    ("2026-01-01", "2026-03-31"),
])
def test_snapshot_rejects_calendar_mismatch_before_source_access(monkeypatch, tmp_path, first, last):
    def forbidden(*args):
        raise AssertionError("a mismatched calendar must not inspect source files")

    monkeypatch.setattr(walk_forward, "_chronological_source_snapshot", forbidden)
    destination = tmp_path / "inputs"
    with pytest.raises(ValueError, match="explicit independent evidence quarter"):
        source_snapshot.create_snapshot("unused", destination, configured(), first, last)
    assert not destination.exists()


def test_legacy_recovery_refuses_the_explicit_calendar_before_quarterly_evaluation():
    driver = Path(__file__).resolve().parents[2] / "scripts" / "resume_ga_diagnostics.py"
    spec = importlib.util.spec_from_file_location("explicit_calendar_recovery_guard", driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = configured()
    with pytest.raises(ValueError, match="explicit-calendar recovery is not supported"):
        module.require_legacy_calendar(cfg)
    module.require_legacy_calendar(replace(cfg, research_stage_plan=None))
