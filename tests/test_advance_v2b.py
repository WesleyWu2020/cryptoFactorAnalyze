import builtins
import json

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import advance_v2b as audit
from Reinforcement_Learning import advance_v2b_report as report


def test_simulated_false_stop_and_determinism():
    model = dict(slope=231.466771, intercept=-8.126811, se=4.904902, spread=3.4,
                 cutoff=9.650367, seed=20261211, draws=10000, n=20)
    grids = [np.array([0, .01, .03, .05, .08]), np.linspace(0, .08, 10)]
    for grid in grids:
        actual = audit.simulation(grid, **model)
        assert actual["interval_rate"] <= .05 < actual["raw_rate"]
        assert json.dumps(actual, allow_nan=False) == json.dumps(audit.simulation(grid, **model))


def test_interval_compatible_and_clear_reversal():
    small = audit.monotonicity([1, 0], 20)
    assert small["raw_reversals"] == [0]
    assert small["compatible"]
    large = audit.monotonicity([0, 15, 1], 20)
    assert large["violations"] == [1]
    assert not large["compatible"]
    assert audit.monotonicity([0, 20], 20)["compatible"]


def test_precision_changes_with_effective_sample():
    enough = audit.precision(706, 103, 103 / np.sqrt(706), 1.79, 1.9599639845)
    short = audit.precision(244, 103, 103 / np.sqrt(244), 1.79, 1.9599639845)
    assert enough["status"] == "自洽"
    assert short["status"] == "不自洽"
    assert enough["effective_years"] > short["effective_years"]


def test_full_window_se_floor_and_pure_output(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("pure functions attempted to read a file")

    rng = np.random.default_rng(23)
    net = rng.normal(size=706) * np.tile([1, -1], 353)
    monkeypatch.setattr(builtins, "open", forbidden)
    args = (net, 3, 103, 1.79, 1.9599639845, 20261211, 10000)
    result = audit.full_window_precision(*args)
    assert result["primary"]["days"] == 706
    assert result["primary"]["block_days"] == 5
    assert result["sensitivity"]["block_days"] == 3
    assert result["primary"]["used_se_bp"] >= result["primary"]["reference_iid_se_bp"]
    assert result["sensitivity"]["used_se_bp"] >= result["sensitivity"]["reference_iid_se_bp"]
    assert json.dumps(result, allow_nan=False) == json.dumps(audit.full_window_precision(*args))


def test_zero_labels_panel_and_placebo_only(tmp_path, monkeypatch):
    from Reinforcement_Learning.dfq_v6 import flow
    from factor_common.data_provider import DataProvider

    def forbidden(*args, **kwargs):
        raise AssertionError("label access")

    monkeypatch.setattr(DataProvider, "__init__", forbidden)
    monkeypatch.setattr(flow, "stage", forbidden)
    monkeypatch.setattr(flow.windows, "stage_for", forbidden)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    original = pd.read_csv
    seen = []

    def checked_read(path, *args, **kwargs):
        assert path == report.PLACEBO
        seen.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", checked_read)
    digest = report.verify_panel()
    assert len(digest) == 64
    assert report.placebo_daily_net().size == 706
    assert seen == [report.PLACEBO]
    (tmp_path / "panel.json").write_text(json.dumps({"sha256": digest}))
    (tmp_path / "panel.parquet").write_bytes(b"not the sealed bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        report.verify_panel(tmp_path)


def test_no_historical_writes(tmp_path):
    for name in ("../dfq_v6_advance_v2_2026-12-11/derivation.json",
                 "../../runs/dfq_v6/ledger.json", "/tmp/termination.json", "registration.json"):
        with pytest.raises(ValueError):
            report.output_path(name)
    nested = tmp_path / "owned"
    nested.mkdir()
    historical = tmp_path / "historical.json"
    historical.write_text("frozen")
    (nested / "termination.json").symlink_to(historical)
    with pytest.raises(ValueError):
        report.output_path("termination.json", nested)
    assert historical.read_text() == "frozen"


def test_future_tail_never_enters_full_window():
    index = pd.date_range("2024-01-25", periods=706)
    series = pd.Series(np.arange(len(index), dtype=float), index=index)
    tail = pd.Series([1e9], index=[pd.Timestamp("2026-01-01")])
    past = audit.window_values(series, "2024-01-25", "2025-12-30")
    mutated = audit.window_values(pd.concat([series, tail]), "2024-01-25", "2025-12-30")
    assert len(past) == 706
    np.testing.assert_array_equal(past, mutated)
    with pytest.raises(ValueError, match="gap"):
        audit.window_values(series.drop(series.index[10]), "2024-01-25", "2025-12-30")
