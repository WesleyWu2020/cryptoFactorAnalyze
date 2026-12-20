"""Offline controls exercise actual expression/fitness/accounting functions."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, Stage, STAGES, load_config
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.diagnostic_controls import (
    SyntheticControlSpec, cutoff_consistency, evaluate_oracle,
    make_synthetic_stage, oracle_tree,
)
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.evolution import _random_tree, _semantic_valid, search
from Genetic_Algorithm.baselines import fixed_baselines


def template(stage=STAGES["train"], warmup=60):
    dates = pd.date_range(stage.start - pd.Timedelta(days=warmup), stage.end, name="date")
    cols = pd.Index([f"CONTROL{i:02d}USDT" for i in range(30)], name="instrument")
    unused = pd.DataFrame(np.nan, index=dates, columns=cols)
    return StageData(stage, {"close": unused}, unused, unused, unused.loc[stage.start:],
                     "axes-only", {"unused": True})


@pytest.mark.parametrize("kwargs", [
    {"seed": True}, {"strength": float("nan")}, {"noise_std": 0},
    {"ar_coefficient": 1}, {"signal_kind": "unknown"}, {"window": 5},
])
def test_spec_rejects_invalid_design(kwargs):
    with pytest.raises(ValueError):
        SyntheticControlSpec(**{**{"seed": 49, "strength": .003}, **kwargs})


def test_no_actual_market_values_or_membership_are_copied():
    source = template()
    changed = replace(source, features={"close": source.features["close"].fillna(1e100)},
                      eligible=source.eligible.fillna(False),
                      quality_eligible=source.quality_eligible.fillna(False))
    spec = SyntheticControlSpec(49, .003)
    first, second = make_synthetic_stage(source, spec), make_synthetic_stage(changed, spec)
    assert first.fingerprint == second.fingerprint
    assert first.audit["synthetic_only"] and not first.audit["export_to_real_library"]
    assert first.eligible.to_numpy().all()
    for name in first.features:
        pd.testing.assert_frame_equal(first.features[name], second.features[name])


@pytest.mark.parametrize("kind", ["simple", "interaction"])
def test_prefix_generation_and_oracle_have_no_future_dependency(kind):
    source = template()
    result = cutoff_consistency(source, SyntheticControlSpec(49, .003, signal_kind=kind), "2024-08-31")
    assert result["passed"]
    assert result["max_abs_diff"] == 0
    assert result["finite_oracle_cells"] > 1000


def test_world_is_consistent_across_training_and_promotion_views():
    spec = SyntheticControlSpec(73, .003)
    training = make_synthetic_stage(template(), spec)
    promotion = make_synthetic_stage(template(Stage("promotion", "2025-01-01", "2025-03-31")), spec)
    for name in training.features:
        shared = training.features[name].index.intersection(promotion.features[name].index)
        pd.testing.assert_frame_equal(training.features[name].loc[shared], promotion.features[name].loc[shared])


def test_price_activity_funding_and_complete_quality_are_internally_consistent():
    data = make_synthetic_stage(template(), SyntheticControlSpec(101, .01))
    f = data.features
    assert ((f["low"] <= f["open"]) & (f["low"] <= f["close"])).all().all()
    assert ((f["high"] >= f["open"]) & (f["high"] >= f["close"])).all().all()
    np.testing.assert_allclose(f["quote_volume"], f["volume"] * (f["open"] + f["close"]) / 2)
    assert (f["trade_count"] % 1 == 0).all().all()
    assert (f["taker_buy_base_volume"] < f["volume"]).all().all()
    assert data.funding_events.funding_rate.notna().all()
    assert set(data.accounting_quality.funding_coverage_status) == {"complete"}


class _LegalChoiceStream:
    """Choose an existing nonzero-probability grammar branch; no fitness stub."""
    def __init__(self, kind):
        self.draws = iter([.9, .1, .9, .1, .1] if kind == "interaction"
                          else [.9, .1, .9, .9, .9])

    def random(self):
        return next(self.draws)

    def choice(self, options):
        options = list(options)
        for preferred in ("quote_per_trade", "volume_relative_20", "rolling_mean_available", "subtract", 10):
            if preferred in options:
                return preferred
        raise AssertionError(f"unexpected grammar draw {options}")


@pytest.mark.parametrize("kind", ["simple", "interaction"])
def test_oracle_is_legal_random_grammar_but_is_not_a_fixed_seed(kind):
    cfg = replace(load_config("Genetic_Algorithm/configs/mechanism_temporal_3d_library.json"),
                  search_space="daily", intraday_sampling_probability=0.)
    tree = oracle_tree(SyntheticControlSpec(49, .003, signal_kind=kind))
    _semantic_valid(tree, cfg)
    assert tree not in fixed_baselines(cfg)
    assert tree not in cfg.initial_trees
    assert _random_tree(_LegalChoiceStream(kind), cfg) == tree


def test_real_net_fitness_and_parameter_path_detect_strong_synthetic_control():
    # No patched evaluator, no fabricated account returns: actual certified
    # execution, fees, funding, direction calibration and parameter neighbors.
    cfg = SearchConfig(fitness_mode="all_costs_sharpe", n_groups=5, hold_days=3,
                       stability_mode="continuous_leave_best_out", robust_net_objective=True,
                       intraday_tolerant_operators=True, intraday_daily_features=True,
                       search_space="daily", parameter_plateau_fitness=True,
                       quality_diversity_elites=True, layered_elites=True,
                       training_parameter_stability=True, render_reports=False,
                       reference_factor="064185107a8f267e",
                       training_reference_objective="similarity_only",
                       windows=(10, 20, 40), max_nodes=7, max_depth=3)
    # Production uses 240 warmup days; those dates must never enter the
    # stage-only signal-coverage denominator.
    data = make_synthetic_stage(template(warmup=240), SyntheticControlSpec(49, .01))
    before = dict(data.fitness_diagnostics)
    result = evaluate_oracle(data, cfg)
    assert result["direction"] == 1
    assert result["base_eligible"]
    assert result["diagnostics"]["day_coverage"] >= cfg.min_day_coverage == .8
    assert result["diagnostics"]["cell_coverage"] >= cfg.min_cell_coverage == .8
    assert result["accounts"]["all_costs"]["metrics"]["total_return"] > 0
    assert result["accounts"]["trading_net"]["metrics"]["total_return"] > 0
    assert result["accounts"]["all_costs"]["days"] >= 260
    assert result["training_parameter_stability"]["variant_count"] >= 2
    assert result["training_parameter_stability"]["backtest_count"] >= 2
    budget = result["backtest_budget"]
    assert result["additional_training_backtest_calls"] == budget["used"] > 0
    assert sum(budget["calls_by_category"].values()) == budget["used"]
    assert budget["calls_by_category"]["oracle_fitness"] > 0
    assert budget["calls_by_category"]["oracle_dual_ledger"] == 1
    assert budget["calls_by_category"]["oracle_parameter_neighbors"] >= 2
    assert data.fitness_diagnostics == before
    assert result["synthetic_only"] and result["oracle_seeded"] is False


def test_full_config_search_with_long_warmup_reaches_real_fixed_and_ga_accounts():
    cfg = replace(load_config("Genetic_Algorithm/configs/mechanism_temporal_3d_library.json"),
                  search_space="daily", intraday_sampling_probability=0.,
                  reference_factor="064185107a8f267e", population=4, generations=2,
                  search_evaluation_budget=128, search_backtest_budget=256)
    data = make_synthetic_stage(template(Stage("walk_forward_train", "2024-01-01", "2024-12-31"),
                                         warmup=cfg.max_history),
                                SyntheticControlSpec(49, .003))
    assert cfg.max_history == 240
    assert cfg.min_day_coverage == cfg.min_cell_coverage == .8
    assert data.quality_eligible.index.equals(data.opens.index)
    assert len(data.eligible) == len(data.opens) + 240
    result = search(data, cfg)
    report = result.research_diagnostics["backtest_budget"]
    assert report["calls_by_category"]["fixed_baselines"] > 0
    # A frozen comparison account requires actual certified dual ledgers.
    assert data.baseline_evidence.get("ready")
    assert len(data.baseline_evidence.get("comparison_accounts", {})) > 0
    assert result.research_diagnostics["baseline_search"]["valid_comparison_count"] > 0
    covered = [d for d in result.fitness_diagnostics.values()
               if d.get("day_coverage", 0) >= .8 and d.get("cell_coverage", 0) >= .8]
    assert covered
    assert all("insufficient signal coverage" not in d.get("reasons", []) for d in covered)
    assert result.evaluations > 0
    assert report["used"] == sum(report["calls_by_category"].values())


def test_oracle_refuses_unfrozen_incremental_comparisons():
    cfg = replace(load_config("Genetic_Algorithm/configs/mechanism_temporal_3d_library.json"),
                  search_space="daily", intraday_sampling_probability=0., reference_factor=None)
    data = make_synthetic_stage(template(), SyntheticControlSpec(49, .003))
    with pytest.raises(ValueError, match="frozen baseline"):
        evaluate_oracle(data, cfg)
