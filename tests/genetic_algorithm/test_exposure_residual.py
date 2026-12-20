"""Matched-sample style residual evidence in bounded GA validation."""

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.data import load_stage
from Genetic_Algorithm.exposure import assess_exposure_residual
from Genetic_Algorithm.selection import select_validation


def _config(**overrides):
    return SearchConfig(fitness_mode="all_costs_sharpe", n_groups=5,
                        **{"exposure_residual_mode": "diagnostic", **overrides})


def test_exposure_mode_is_explicit_and_cost_bounded():
    for mode in ("off", "diagnostic", "gate"):
        assert _config(exposure_residual_mode=mode).exposure_residual_mode == mode
    with pytest.raises(ValueError, match="exposure_residual_mode"):
        _config(exposure_residual_mode="unknown")
    with pytest.raises(ValueError, match="all_costs_sharpe"):
        SearchConfig(exposure_residual_mode="gate")


def test_residual_uses_identical_cells_and_certified_ledgers(gp_h5):
    stage = Stage("validation", "2025-01-01", "2025-03-31")
    data = load_stage(gp_h5, stage, 0, ["close"], include_accounting=True)
    rng = np.random.default_rng(414)
    shape = data.opens.shape
    style = pd.DataFrame(rng.normal(size=shape), index=data.opens.index,
                         columns=data.opens.columns)
    style.iloc[::9, 0] = np.nan
    alpha = 2 * style + pd.DataFrame(rng.normal(scale=.3, size=shape),
                                    index=style.index, columns=style.columns)
    evidence = assess_exposure_residual(alpha, data, _config(min_quarter_days=20), 1,
                                        {"style": style})
    assert evidence["status"] == "complete"
    assert evidence["valid_regression_days"] == len(style)
    assert evidence["mean_r2"] > .9
    assert evidence["style_summary"][0]["style"] == "style"
    assert evidence["style_summary"][0]["pearson_abs_mean"] > .9
    assert evidence["matched_cells"] < alpha.size
    assert evidence["matched_days"] == len(style)
    assert evidence["raw_matched_ic"]["days"] == evidence["residual_ic"]["days"]
    assert evidence["ledger_days"] == len(style) - 1
    assert evidence["raw_matched_net"]["sharpe"] is not None
    assert evidence["residual_net"]["sharpe"] is not None


def test_insufficient_or_degenerate_residual_is_evidence_not_a_spurious_pass(gp_h5):
    stage = Stage("validation", "2025-01-01", "2025-02-15")
    data = load_stage(gp_h5, stage, 0, ["close"], include_accounting=True)
    style = pd.DataFrame(1., index=data.opens.index, columns=data.opens.columns)
    alpha = data.opens.copy()
    result = assess_exposure_residual(alpha, data, _config(min_quarter_days=20), 1,
                                      {"constant": style})
    assert result["status"] == "insufficient_data"
    assert result["passed"] is False
    assert result["regression_status_counts"].get("insufficient_data", 0) > 0
    assert result["matched_cells"] == 0

    rng = np.random.default_rng(96)
    independent_style = pd.DataFrame(rng.normal(size=alpha.shape), index=alpha.index,
                                     columns=alpha.columns)
    exact_style_signal = 3 * independent_style
    rounding = assess_exposure_residual(exact_style_signal, data,
                                        _config(min_quarter_days=20), 1,
                                        {"style": independent_style})
    assert rounding["valid_regression_days"] == len(style)
    assert rounding["numerically_zero_residual_days"] == len(style)
    assert rounding["matched_cells"] == 0
    assert rounding["passed"] is False


def test_residual_gate_rejects_failed_evidence_and_diagnostic_only_records_it():
    candidate = {"expression_id": "candidate", "training_direction": 1, "direction": 1,
                 "complexity": 1}
    base = {
        "direction": 1, "day_coverage": 1., "cell_coverage": 1.,
        "quarter_valid_days": {f"Q{i}": 60 for i in range(1, 5)},
        "all_costs_cumulative_return": .2, "net_sharpe": 2., "turnover": .1,
        "exposure_residual": {"passed": False, "reasons": ["Barra residual net return or Sharpe is not positive"]},
    }
    gate = SearchConfig(fitness_mode="all_costs_sharpe", exposure_residual_mode="gate")
    rejected = select_validation([candidate], {"candidate": base}, gate)
    assert not rejected.accepted
    assert "Barra residual" in rejected.rejection_reasons["candidate"][0]
    diagnostic = SearchConfig(fitness_mode="all_costs_sharpe", exposure_residual_mode="diagnostic")
    assert len(select_validation([candidate], {"candidate": base}, diagnostic).accepted) == 1
    passing = {**base, "exposure_residual": {"passed": True, "reasons": []}}
    assert len(select_validation([candidate], {"candidate": passing}, gate).accepted) == 1


def test_residual_objective_matches_dates_and_rejects_degenerate_signal():
    from types import SimpleNamespace
    from Genetic_Algorithm.cost_fitness import residual_rank_objective

    rng = np.random.default_rng(120)
    dates = pd.date_range("2024-01-01", "2024-12-31")
    def panel():
        return pd.DataFrame(rng.normal(size=(len(dates), 35)), index=dates,
                            columns=[f"S{i}" for i in range(35)])

    style, alpha = panel(), panel()
    signal, labels = style * 2 + alpha, alpha + panel()
    data = SimpleNamespace(training_styles={"style": style}, quality_eligible=signal.notna())
    cfg = _config(rank_ic_objective=True, residual_ic_weight=.6,
                  stability_mode="continuous_leave_best_out")
    result = residual_rank_objective(signal, labels, data, cfg, 1)
    raw, neutral = result["raw_matched"], result["residual"]
    assert neutral["mean_rank_ic"] > raw["mean_rank_ic"]
    assert result["t"] == pytest.approx(.4 * raw["t"] + .6 * neutral["t"])
    assert neutral["days"] == raw["days"] == 275 - 3 * (1 + cfg.hold_days)
    assert residual_rank_objective(style, labels, data, cfg, 1) is None


def test_training_residual_cutoff_and_quarter_purge():
    from types import SimpleNamespace
    from Genetic_Algorithm.cost_fitness import residual_rank_objective
    from barra.crypto_barra_exposure import BarraConfig, analyze_exposures

    rng = np.random.default_rng(475)
    dates = pd.date_range("2024-01-01", "2024-12-31")
    columns = [f"S{i}" for i in range(35)]
    signal, style, labels = [
        pd.DataFrame(rng.normal(size=(366, 35)), index=dates, columns=columns)
        for _ in range(3)
    ]
    cutoff = "2024-06-30"
    def residual(end):
        return analyze_exposures(signal.loc[:end], {"style": style.loc[:end]},
                                 cfg=BarraConfig(min_count=20))["alpha_barra_residual"]

    pd.testing.assert_frame_equal(residual("2024-12-31").loc[:cutoff], residual(cutoff),
                                  check_exact=True)
    data = SimpleNamespace(training_styles={"style": style}, quality_eligible=signal.notna())
    cfg = _config(rank_ic_objective=True, residual_ic_weight=1.0, hold_days=3,
                  stability_mode="continuous_leave_best_out")
    baseline = residual_rank_objective(signal, labels, data, cfg, -1)
    assert baseline["t"] == baseline["residual"]["t"]
    labels.loc[dates + pd.Timedelta(days=4) > dates.to_period("Q").end_time] = 1e9
    assert baseline == residual_rank_objective(signal, labels, data, cfg, -1)


@pytest.mark.parametrize("weight", [-0.1, 1.1, True, np.nan])
def test_invalid_residual_weights(weight):
    with pytest.raises(ValueError, match="residual_ic_weight"):
        _config(rank_ic_objective=True, residual_ic_weight=weight,
                stability_mode="continuous_leave_best_out")


def test_training_barra_and_rank_match_validation_on_sparse_tied_panels():
    from barra.crypto_barra_exposure import BarraConfig, analyze_exposures
    from Genetic_Algorithm.exposure import training_residual
    from Genetic_Algorithm.cost_fitness import _matched_daily_rank_ic
    from factor_common.metrics import _daily_ic

    rng = np.random.default_rng(900)
    dates = pd.date_range("2024-04-01", periods=31)
    def draw():
        return pd.DataFrame(rng.normal(size=(31, 48)), index=dates,
                            columns=[str(i) for i in range(48)])
    values = draw().round(1)
    values.iloc[::3, :4] = np.nan
    styles = {str(i): draw() for i in range(9)}
    styles["2"].iloc[::2, 2:6] = np.nan
    styles["3"].iloc[7] = styles["2"].iloc[7]
    expected = analyze_exposures(values, styles, cfg=BarraConfig(min_count=20))
    actual = training_residual(values, styles, 20)
    pd.testing.assert_frame_equal(actual, expected["alpha_barra_residual"].reindex_like(values),
                                  atol=1e-10, rtol=0)
    labels = draw().round(1)
    labels.iloc[0] = np.nan
    reference = _daily_ic(values, labels)
    fast = _matched_daily_rank_ic(values, labels).reset_index(drop=True)
    pd.testing.assert_frame_equal(fast, reference[fast.columns], atol=1e-12, rtol=0)
