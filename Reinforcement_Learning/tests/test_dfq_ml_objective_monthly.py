"""Unit tests for the monthly A-F window/objective nested forward study."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_improvements import ml_nested, ml_objective_monthly as mom
from Reinforcement_Learning.tests.test_dfq_ml_nested import synthetic_panel


def test_outer_months_are_twelve_and_inside_2025():
    months = mom.outer_months()
    assert len(months) == 12
    assert months[0]["test_start"] == pd.Timestamp("2025-01-01")
    assert months[-1]["test_end"] == pd.Timestamp("2025-12-31")
    for row in months:
        assert row["test_start"] >= pd.Timestamp("2025-01-01")
        assert row["test_end"] <= pd.Timestamp("2025-12-31")
        for scheme in ("static", "rolling"):
            start, end = mom.train_bounds(row["test_start"], scheme)
            assert end + pd.Timedelta(days=mom.PURGE_DAYS) <= row["test_start"]
            assert end < row["test_start"]
            assert start >= pd.Timestamp("2024-01-01")
            assert end <= pd.Timestamp("2025-12-25")


def test_static_and_rolling_window_bounds():
    test_start = pd.Timestamp("2025-06-01")
    static_start, static_end = mom.train_bounds(test_start, "static")
    assert static_start == pd.Timestamp("2024-01-01")
    assert static_end == pd.Timestamp("2025-05-26")
    rolling_start, rolling_end = mom.train_bounds(test_start, "rolling")
    assert rolling_start == pd.Timestamp("2024-06-01")
    assert rolling_end == pd.Timestamp("2025-05-26")
    # January rolling clamps to the data start, still strictly before the test month.
    jan_start, jan_end = mom.train_bounds(pd.Timestamp("2025-01-01"), "rolling")
    assert jan_start == pd.Timestamp("2024-01-01")
    assert jan_end == pd.Timestamp("2024-12-26")


def test_inner_protocol_reuses_purged_forward_folds():
    dates = pd.date_range("2024-06-01", periods=360, freq="D")
    selection, folds = ml_nested.inner_folds(dates)
    assert len(folds) == 3
    for fold in folds:
        assert fold["train"].max() + pd.Timedelta(days=8) <= fold["validation"].min()
    # The monthly study must inherit the same embargoed folds.
    assert mom.PURGE_DAYS == 6


def test_model_names_are_the_preregistered_six():
    assert mom.MODEL_ORDER == (
        "static_current_objective", "rolling_current_objective",
        "static_tail_objective", "rolling_tail_objective",
        "static_sharpe_selection", "rolling_sharpe_selection")


def test_tail_weights_change_only_tail_samples_and_stay_normalised():
    rng = np.random.default_rng(3)
    y = rng.uniform(-1, 1, size=500)
    base = np.ones(500)
    adjusted, info = mom.tail_weights(y, base)
    tail = np.abs(y) >= mom.TAIL_CUT
    factor = np.where(tail, mom.TAIL_WEIGHT, 1.0)
    # adjusted == factor / mean(factor): tails get exactly x2 relative mass.
    np.testing.assert_allclose(adjusted, factor / factor.mean(), rtol=1e-12)
    assert np.allclose(adjusted[~tail], adjusted[~tail][0])
    assert np.allclose(adjusted[tail], adjusted[tail][0])
    assert adjusted[tail][0] > adjusted[~tail][0]
    assert adjusted.mean() == pytest.approx(1.0)
    assert info["tail_samples"] == int(tail.sum())
    # Row-local: changing one label moves only that row's weight class; every
    # other row shifts by one shared renormalisation factor.
    y2 = y.copy()
    was_tail = abs(y[0]) >= mom.TAIL_CUT
    y2[0] = 0.0 if was_tail else 0.99
    adjusted2, _ = mom.tail_weights(y2, base)
    factor_change = adjusted2 / adjusted
    others = factor_change[1:]
    assert np.allclose(others, others[0], rtol=1e-12)
    expected = 0.5 if was_tail else 2.0
    assert factor_change[0] / others[0] == pytest.approx(expected, rel=0.05)


def test_sharpe_score_prefers_higher_sharpe_and_penalises_risk():
    jitter = 0.01 * np.sin(np.arange(60))

    def frame(net):
        return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=len(net), freq="D"),
                             "gross_bp": net, "net_bp": net, "turnover": 0.1})
    calm = [frame(2.0 + jitter), frame(2.0 + jitter), frame(2.0 + jitter)]
    strong = [frame(4.0 + jitter), frame(4.0 + jitter), frame(4.0 + jitter)]
    volatile = [frame(np.r_[np.full(30, 12.0), np.full(30, -6.0)] + jitter),
                frame(np.r_[np.full(30, 12.0), np.full(30, -6.0)] + jitter),
                frame(np.r_[np.full(30, 12.0), np.full(30, -6.0)] + jitter)]
    s_calm, gate_calm, _ = mom.sharpe_selection_score(calm)
    s_strong, gate_strong, _ = mom.sharpe_selection_score(strong)
    s_vol, gate_vol, stats_vol = mom.sharpe_selection_score(volatile)
    assert gate_calm and gate_strong and gate_vol
    assert np.isfinite([s_calm, s_strong, s_vol]).all()
    assert s_strong > s_calm
    # Same mean net per fold can still lose via drawdown/worst-month penalties.
    assert s_calm > s_vol
    assert stats_vol["max_drawdown_pct"] < -1
    assert stats_vol["worst_month_net_bp"] < 3.5
    # Negative folds fail the gate.
    losing = [frame(np.full(60, -1.0)), frame(np.full(60, -1.0)), frame(np.full(60, 2.0))]
    _, gate_losing, stats = mom.sharpe_selection_score(losing)
    assert not gate_losing
    assert stats["positive_net_folds"] == 1


def test_select_best_gates_sharpe_variants_but_not_current_variants():
    table = pd.DataFrame({
        "config": ["stump40", "stump80", "depth2_40", "depth2_80"],
        "score": [9.0, 1.0, 5.0, 3.0],
        "gate_passed": [False, True, False, True]})
    # The gated-out stump40 (score 9) must never win the sharpe variant.
    assert mom.select_best(table, "sharpe")["name"] == "depth2_80"
    # Current/tail selection ignores the gate.
    assert mom.select_best(table, "current")["name"] == "stump40"
    assert mom.select_best(table, "tail")["name"] == "stump40"
    # When no candidate passes the gate, all compete.
    table["gate_passed"] = False
    assert mom.select_best(table, "sharpe")["name"] == "stump40"


def test_preregistration_freezes_2026_out(tmp_path):
    design = mom.registration(tmp_path)
    assert design["data"]["end"] == "2025-12-31"
    assert design["data"]["start"] == "2024-01-01"
    assert design["data"]["role"] == "validation"
    assert len(design["outer"]["months"]) == 12
    assert all("2026" not in month for month in design["outer"]["months"])
    blob = str(design["data"]) + str(design["outer"]) + str(design["inner"]) + \
        str(design["models"]) + str(design["weights"]) + str(design["selection_rules"])
    # No 2026 month may appear anywhere in the protocol (the snapshot file name
    # carries a build date, which is not a data-range reference).
    import re
    assert not re.search(r"2026-(0[1-9]|1[0-2])", blob)
    assert "2026" in design["scope"]  # only the freeze statement mentions it
    assert (tmp_path / "prereg.json").is_file()


def test_fit_variant_uses_only_the_selected_feature_subset():
    panel = synthetic_panel(days=200, names=10, features=8)
    regimes = pd.Series("all", index=panel.dates)
    train_dates = panel.dates[:150]
    predict_dates = panel.dates[160:180]
    features = [0, 2, 4]
    config = dict(ml_nested.SHALLOW_GRID[0])
    _, prediction, _ = mom.fit_variant(panel, train_dates, predict_dates, features,
                                       config, regimes, tail=False)
    # Permuting a non-selected feature must not change any prediction.
    saved = panel.X[:, :, 5].copy()
    panel.X[:, :, 5] = panel.X[::-1, :, 5]
    _, prediction2, _ = mom.fit_variant(panel, train_dates, predict_dates, features,
                                        config, regimes, tail=False)
    panel.X[:, :, 5] = saved
    np.testing.assert_allclose(prediction, prediction2, equal_nan=True)
    assert np.isfinite(prediction[:, :]).any()


def test_tail_objective_changes_training_weights_but_not_predictions_protocol():
    panel = synthetic_panel(days=200, names=10, features=6)
    regimes = pd.Series("all", index=panel.dates)
    indices = np.arange(150)
    _, y, _, weights, _ = ml_nested.training_weights(panel, indices, regimes)
    # Synthetic rank-style labels spanning [-1, 1]; the panel labels are too
    # concentrated to populate the tails.
    y = np.linspace(-1.0, 1.0, len(y))
    adjusted, info = mom.tail_weights(y, weights)
    # Tail rows keep exactly the x2 relative factor vs non-tail rows after
    # renormalisation, and no row ordering is perturbed.
    tail = np.abs(y) >= mom.TAIL_CUT
    ratio = (adjusted / weights)
    assert np.allclose(ratio[tail], ratio[tail][0], rtol=1e-12)
    assert np.allclose(ratio[~tail], ratio[~tail][0], rtol=1e-12)
    assert ratio[tail][0] / ratio[~tail][0] == pytest.approx(mom.TAIL_WEIGHT)
    assert info["tail_cut"] == 0.6
