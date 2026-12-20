"""Unit tests for the quarterly rolling/extending GBDT experiment helpers."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import ml_rolling
from Reinforcement_Learning.grammar import FEATURE_SETS


def test_quarter_calendar():
    rows = ml_rolling.quarters_for("2025")
    assert [row["quarter"] for row in rows] == ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]
    assert rows[0]["test_start"] == pd.Timestamp("2025-01-01")
    assert rows[0]["test_end"] == pd.Timestamp("2025-03-31")
    assert rows[3]["test_end"] == pd.Timestamp("2025-12-31")
    rows = ml_rolling.quarters_for("2026Q1Q3")
    assert [row["quarter"] for row in rows] == ["2026Q1", "2026Q2", "2026Q3"]
    assert rows[-1]["test_end"] == pd.Timestamp("2026-09-30")
    with pytest.raises(ValueError):
        ml_rolling.quarters_for("2024")


def test_training_bounds_purge_and_windows():
    test_start = pd.Timestamp("2025-04-01")
    start, end = ml_rolling.train_bounds(test_start, "extending")
    assert start == pd.Timestamp("2024-01-01")
    assert end == test_start - pd.Timedelta(days=ml_rolling.PURGE_DAYS)
    # Label exit is six calendar days after the signal date.
    assert end + pd.Timedelta(days=6) <= test_start
    start, end = ml_rolling.train_bounds(test_start, "rolling4q")
    assert start == pd.Timestamp("2024-04-01")
    assert end == test_start - pd.Timedelta(days=ml_rolling.PURGE_DAYS)
    # First quarter of 2025: rolling 4 quarters and extending coincide because
    # labels only start on 2024-01-01.
    first = ml_rolling.quarters_for("2025")[0]["test_start"]
    assert ml_rolling.train_bounds(first, "rolling4q") == ml_rolling.train_bounds(first, "extending")
    assert ml_rolling.train_bounds(ml_rolling.quarters_for("2026Q1Q3")[0]["test_start"], "extending")[1] \
        == pd.Timestamp("2025-12-26")
    with pytest.raises(ValueError):
        ml_rolling.train_bounds(test_start, "unknown")


def test_every_training_window_ends_before_its_test_quarter():
    for period in ml_rolling.PERIODS:
        for entry in ml_rolling.quarters_for(period):
            for scheme in ("extending", "rolling4q"):
                _, end = ml_rolling.train_bounds(entry["test_start"], scheme)
                assert end < entry["test_start"]
                assert end + pd.Timedelta(days=6) <= entry["test_start"]


def test_snapshot_info_features_and_magnitude():
    info = ml_rolling._snapshot_info()
    assert info["features"] == list(FEATURE_SETS["ext_v2"])
    assert len(info["features"]) == 31
    assert info["magnitude"]["new"] > info["magnitude"]["old"] > 0


def test_ic_series_masks_ineligible_and_keeps_sign():
    dates = pd.date_range("2025-01-01", periods=40, freq="D")
    symbols = [f"S{i}" for i in range(10)]
    rng = np.random.default_rng(3)
    labels = rng.normal(size=(40, 10))
    prediction = labels + 0.01 * rng.normal(size=(40, 10))
    eligible = np.ones((40, 10), dtype=bool)
    eligible[:, 9] = False
    market = SimpleNamespace(
        open=pd.DataFrame(1.0, index=dates, columns=symbols),
        eligible=pd.DataFrame(eligible, index=dates, columns=symbols),
        labels=pd.DataFrame(labels, index=dates, columns=symbols),
    )
    series = ml_rolling._ic_series(market, prediction, dates[0], dates[-1])
    assert series.index.equals(dates)
    assert series.notna().all()
    assert series.mean() > 0.9
    panel = ml_rolling._prediction_panel(prediction, market)
    assert panel.iloc[:, 9].isna().all()
    assert np.isfinite(panel.iloc[:, :9].to_numpy()).all()


def test_positive_bucket_counts():
    index = pd.date_range("2025-01-01", periods=61, freq="D")
    values = pd.Series(1.0, index=index)
    values.iloc[59:61] = -1.0
    positives, total = ml_rolling._count_positive(values, "M")
    assert total == 3 and positives == 2  # Jan +1, Feb +1, Mar -1
    positives, total = ml_rolling._count_positive(values, "Q")
    assert total == 1 and positives == 1


def test_registration_freezes_protocol(tmp_path):
    design = ml_rolling.registration(tmp_path)
    assert design["feature_set"]["count"] == 31
    assert design["label"]["purge_days"] == 6
    assert design["primary_models"] == ["gbdt_extending", "gbdt_rolling4q"]
    assert set(design["schemes"]) == {"static", "extending", "rolling4q"}
    assert design["models"]["gbdt"]["max_iter"] == 80
    assert any(key.endswith("ml_rolling.py") for key in design["code"])
    assert (tmp_path / "prereg.json").exists()
