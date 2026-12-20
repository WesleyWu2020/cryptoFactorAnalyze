"""Unit tests for the frozen 2026 Q1-Q3 GBDT-family evaluation."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import ml_nested_2026_eval as eval2026


def test_2026_quarters_and_static_freeze():
    quarters = eval2026.quarters_2026()
    assert [row["quarter"] for row in quarters] == ["2026Q1", "2026Q2", "2026Q3"]
    assert quarters[0]["test_start"] == pd.Timestamp("2026-01-01")
    assert quarters[-1]["test_end"] == pd.Timestamp("2026-09-30")
    start, end = eval2026.train_bounds(quarters[0]["test_start"], "static")
    assert start == pd.Timestamp("2024-01-01")
    assert end == pd.Timestamp("2025-12-26")
    assert end < pd.Timestamp("2026-01-01")


def test_rolling_and_extending_bounds_are_strictly_prior_to_each_scored_quarter():
    for entry in eval2026.quarters_2026():
        for scheme in ("extending", "rolling"):
            start, end = eval2026.train_bounds(entry["test_start"], scheme)
            assert end + pd.Timedelta(days=6) <= entry["test_start"]
            assert end < entry["test_start"]
            assert start >= pd.Timestamp("2024-01-01")
    q2 = eval2026.quarters_2026()[1]["test_start"]
    assert eval2026.train_bounds(q2, "extending") == (pd.Timestamp("2024-01-01"),
                                                       pd.Timestamp("2026-03-26"))
    assert eval2026.train_bounds(q2, "rolling")[0] == pd.Timestamp("2025-04-01")


def test_model_set_contains_all_ten_gbdt_variants_without_ridge():
    assert len(eval2026.MODEL_ORDER) == 10
    assert "nested_ridge" not in eval2026.MODEL_ORDER
    assert "rolling_ridge" not in eval2026.MODEL_ORDER
    assert "legacy_static_gbdt" in eval2026.MODEL_ORDER
    assert "blend_gbdt_shallow_bag5" in eval2026.MODEL_ORDER


def test_decay_flags_and_retention():
    before = pd.DataFrame({"model": ["a", "b", "c"],
                           "y2025q13_net_bp": [10.0, 10.0, -10.0]})
    after = pd.DataFrame({"model": ["a", "b", "c"],
                          "y2026q13_net_bp": [5.0, 6.0, -5.0]})
    frame = before.merge(after, on="model")
    frame["net_bp_retention_pct"] = np.where(
        frame.y2025q13_net_bp > 0,
        frame.y2026q13_net_bp / frame.y2025q13_net_bp * 100, np.nan)
    frame["net_bp_decay_pct"] = 100.0 - frame.net_bp_retention_pct
    frame["net_bp_decay_ge50"] = frame.net_bp_decay_pct >= 50.0
    assert frame.loc[frame.model == "a", "net_bp_decay_pct"].item() == pytest.approx(50.0)
    assert frame.loc[frame.model == "a", "net_bp_decay_ge50"].item()
    assert not frame.loc[frame.model == "b", "net_bp_decay_ge50"].item()
    assert np.isnan(frame.loc[frame.model == "c", "net_bp_decay_pct"].item())


def test_registration_is_quarter_limited(tmp_path):
    design = eval2026.registration(tmp_path)
    assert design["data"]["role"] == "test"
    assert design["data"]["end"] == "2026-09-30"
    assert design["comparison_windows"]["after"] == ["2026-01-01", "2026-09-30"]
    assert len(design["models"]) == 10
    assert (tmp_path / "prereg.json").is_file()
