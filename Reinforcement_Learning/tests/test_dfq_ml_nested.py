"""Unit tests for the 2024-2025-only nested forward ML experiment."""
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import ml_nested


def synthetic_panel(days=240, names=12, features=20, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    X = rng.normal(size=(days, names, features)).astype(np.float32)
    y = 0.04 * X[:, :, 0] + 0.02 * rng.normal(size=(days, names))
    eligible = np.ones((days, names), dtype=bool)
    panel = SimpleNamespace(dates=dates, X=X, y=y.astype(np.float32), labels=y.copy(),
                            eligible=eligible, T=days, N=names, P=features,
                            names=[f"f{i}" for i in range(features)])

    def rows(self, date_mask, *, require_label=True):
        Xs, ys, codes = [], [], []
        indices = np.where(date_mask)[0]
        for code, t in enumerate(indices):
            mask = self.eligible[t] & np.isfinite(self.y[t])
            Xs.append(self.X[t, mask])
            ys.append(self.y[t, mask])
            codes.append(np.full(mask.sum(), code, dtype=np.int32))
        return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(codes), indices)

    panel.rows = MethodType(rows, panel)
    return panel


def test_outer_protocol_never_opens_2026():
    quarters = ml_nested.outer_quarters()
    assert [row["quarter"] for row in quarters] == ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]
    for row in quarters:
        assert row["test_end"] <= pd.Timestamp("2025-12-31")
        for scheme in ("static", "rolling"):
            start, end = ml_nested.train_bounds(row["test_start"], scheme)
            assert start >= pd.Timestamp("2024-01-01")
            assert end + pd.Timedelta(days=6) <= row["test_start"]
            assert end < pd.Timestamp("2026-01-01")


def test_inner_folds_are_forward_and_purged():
    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    selection, folds = ml_nested.inner_folds(dates)
    assert len(selection) == 182
    assert len(folds) == 3
    previous_end = None
    for fold in folds:
        assert fold["train"].max() + pd.Timedelta(days=8) <= fold["validation"].min()
        assert fold["train"].max() < fold["validation"].min()
        if previous_end is not None:
            assert fold["validation"].min() > previous_end
        previous_end = fold["validation"].max()
    assert folds[0]["train"].max() < folds[-1]["validation"].max()


def test_feature_selection_is_cutoff_invariant():
    panel = synthetic_panel()
    cutoff = panel.dates[:120]
    selected, table = ml_nested.feature_stability(panel, cutoff)
    assert 8 <= len(selected) <= 20
    assert 0 in selected
    assert table.loc[table.feature == "f0", "selected"].item()
    # Any change after the selection cutoff must leave the selection unchanged.
    panel.X[120:] = 1000
    panel.y[120:] = -1000
    selected_after, table_after = ml_nested.feature_stability(panel, cutoff)
    assert selected_after == selected
    pd.testing.assert_frame_equal(table, table_after)


def test_date_equal_weights_have_equal_daily_mass_before_regime_adjustment():
    panel = synthetic_panel(days=100, names=12, features=10)
    for t in range(panel.T):
        panel.eligible[t, 8 + t % 5:] = False
    regimes = pd.Series("all", index=panel.dates)
    X, y, codes, weights, info = ml_nested.training_weights(
        panel, np.arange(panel.T), regimes, regime_balance=False)
    daily_mass = np.bincount(codes, weights=weights)
    assert np.allclose(daily_mass, daily_mass[0])
    assert info["train_dates"] == 100
    assert weights.mean() == pytest.approx(1.0)


def test_regime_weights_are_finite_and_normalized():
    panel = synthetic_panel(days=120, names=12, features=10)
    regimes = pd.Series(np.array(["trend_up_hivol", "trend_up_lovol",
                                  "trend_down_hivol", "unknown"] * 30), index=panel.dates)
    _, _, _, weights, info = ml_nested.training_weights(
        panel, np.arange(panel.T), regimes, regime_balance=True)
    assert np.isfinite(weights).all()
    assert weights.mean() == pytest.approx(1.0)
    assert info["weight_max"] >= info["weight_min"]
    assert info["regimes"]["unknown"] == 30


def test_causal_regimes_do_not_change_when_future_changes():
    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    rng = np.random.default_rng(11)
    open_panel = pd.DataFrame(100 + rng.normal(size=(180, 5)).cumsum(axis=0), index=dates)
    before = ml_nested.causal_regimes(open_panel)
    open_panel.loc[dates[120]:] *= 5
    after = ml_nested.causal_regimes(open_panel)
    pd.testing.assert_series_equal(before.loc[:dates[119]], after.loc[:dates[119]])
    assert set(after.unique()) <= {"unknown", "trend_up_hivol", "trend_up_lovol",
                                   "trend_down_hivol", "trend_down_lovol"}


def test_prediction_metrics_prefer_correct_cross_section():
    panel = synthetic_panel(days=40, names=12, features=10)
    good = panel.y + 0.001 * np.random.default_rng(9).normal(size=panel.y.shape)
    bad = -good
    good_metrics = ml_nested.prediction_metrics(panel, good, panel.dates)
    bad_metrics = ml_nested.prediction_metrics(panel, bad, panel.dates)
    assert good_metrics["rank_ic"] > 0.95
    assert bad_metrics["rank_ic"] < -0.95
    assert good_metrics["gross_proxy_bp"] > bad_metrics["gross_proxy_bp"]


def test_registration_freezes_validation_snapshot(tmp_path):
    design = ml_nested.registration(tmp_path)
    assert design["data"]["role"] == "validation"
    assert design["data"]["end"] == "2025-12-31"
    assert design["outer"]["quarters"] == ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]
    assert design["blends"] == {"weight_static": 0.5, "weight_rolling": 0.5, "tuned": False}
    assert design["inner"]["purge_embargo_days"] == 8
    assert (tmp_path / "prereg.json").is_file()


def test_drawdown_includes_initial_capital():
    assert ml_nested._drawdown(np.array([-100.0, 0.0, 0.0])) == pytest.approx(-0.01)


def test_fit_predict_uses_the_same_selected_columns_in_fit_and_predict():
    panel = synthetic_panel(days=45, names=12, features=10)
    regimes = pd.Series("unknown", index=panel.dates)
    config = ml_nested.SHALLOW_GRID[0]
    model, prediction, info = ml_nested.fit_predict(
        panel, panel.dates[:35], panel.dates[35:], [0, 2], "gbdt", config, regimes)
    assert model.n_features_in_ == 2
    assert np.isfinite(prediction[35:]).all()
    assert np.isnan(prediction[:35]).all()
    assert info["train_dates"] == 35
