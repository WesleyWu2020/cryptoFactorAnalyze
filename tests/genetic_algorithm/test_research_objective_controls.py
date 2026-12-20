"""Tests for the S2/S3 research controls: rank-IC objective, soft gates,
cross-sectional operators, external-state templates and diversity quotas."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, STAGES
from Genetic_Algorithm.cost_fitness import (
    aggregate_cost_score, newey_west_t, rank_ic_t_summary,
)
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node, expression_dimension, validate_tree
from Genetic_Algorithm.daily_intraday.operators import xs_beta_neutral, xs_demean
from Genetic_Algorithm.evolution import (
    EXTERNAL_STATE_PAIRS, Candidate, _random_tree, _semantic_valid,
    configured_context_pairs,
)
from Genetic_Algorithm.external_state_bank import research_bank
from Genetic_Algorithm.selection import (
    _skeleton_signature, _terminal_fields, deduplicate_training,
)


def _metric(sharpe=2.0, total_return=0.2, max_drawdown=0.05):
    return dict(sharpe=sharpe, total_return=total_return, max_drawdown=max_drawdown)


def test_new_config_defaults_are_inert_and_invalid_combinations_raise():
    default = SearchConfig()
    assert default.rank_ic_objective is False
    assert default.training_gate_mode == "hard"
    assert default.training_gate_penalty == 0.05
    assert default.terminal_field_candidate_limit == 0
    assert default.skeleton_candidate_limit == 0
    assert default.external_state_templates is False
    with pytest.raises(ValueError, match="training_gate_mode"):
        SearchConfig(training_gate_mode="lenient")
    with pytest.raises(ValueError, match="rank_ic_objective"):
        SearchConfig(rank_ic_objective=True)
    with pytest.raises(ValueError, match="external_state_templates"):
        SearchConfig(external_state_templates=True)
    with pytest.raises(ValueError, match="terminal_field_candidate_limit"):
        SearchConfig(terminal_field_candidate_limit=-1)
    with pytest.raises(ValueError, match="training_gate_penalty"):
        SearchConfig(training_gate_penalty=-1.0)
    enabled = SearchConfig(
        fitness_mode="all_costs_sharpe", rank_ic_objective=True,
        training_gate_mode="soft", training_gate_penalty=0.05,
        constrained_templates=True, external_state_templates=True,
        terminal_field_candidate_limit=2, skeleton_candidate_limit=3,
    )
    assert enabled.external_state_templates is True


def test_cross_sectional_operators_are_correct_and_causal():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=24, freq="D")
    columns = [f"S{i:02d}" for i in range(8)]
    eligible = pd.DataFrame(True, index=dates, columns=columns)
    a_values = pd.DataFrame(rng.normal(size=(24, 8)), index=dates, columns=columns)
    b_values = pd.DataFrame(rng.normal(size=(24, 8)), index=dates, columns=columns)
    a_values.iloc[3, 2] = np.nan
    demeaned = xs_demean(a_values, eligible)
    residuals = xs_beta_neutral(a_values, b_values, eligible)
    for date in dates:
        row = demeaned.loc[date].dropna()
        assert abs(row.mean()) < 1e-10
        joined = pd.concat([residuals.loc[date], b_values.loc[date]], axis=1).dropna()
        assert joined.iloc[:, 0].mean() == pytest.approx(0.0, abs=1e-9)
        assert float(np.dot(joined.iloc[:, 0], joined.iloc[:, 1])) == pytest.approx(0.0, abs=1e-8)
    cutoff = 15
    pd.testing.assert_frame_equal(
        xs_demean(a_values.iloc[:cutoff], eligible.iloc[:cutoff]),
        demeaned.iloc[:cutoff], check_exact=False, atol=1e-12)
    pd.testing.assert_frame_equal(
        xs_beta_neutral(a_values.iloc[:cutoff], b_values.iloc[:cutoff], eligible.iloc[:cutoff]),
        residuals.iloc[:cutoff], check_exact=False, atol=1e-12)


def test_cross_sectional_templates_validate_and_evaluate():
    config = SearchConfig(
        search_space="daily", external_daily_features=True,
        external_state_templates=True, constrained_templates=True,
        terminal_whitelist=("spot_taker_quote_ratio_1d", "return_1d"),
    )
    raw = Node("rank", (
        Node("xs_beta_neutral", (
            Node("spot_taker_quote_ratio_1d"),
            Node("rolling_mean_available", (Node("return_1d"),), window=10),
        )),
    ))
    assert expression_dimension(raw) == "ratio"
    validate_tree(raw, config)
    demeaned_tree = Node("xs_demean", (Node("spot_taker_quote_ratio_1d"),))
    validate_tree(demeaned_tree, config)

    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    columns = [f"S{i:02d}" for i in range(25)]
    features = {
        "close": pd.DataFrame(rng.normal(size=(30, 25)) + 100.0, index=dates, columns=columns),
        "spot_taker_quote_ratio_1d": pd.DataFrame(rng.normal(size=(30, 25)), index=dates, columns=columns),
        "return_1d": pd.DataFrame(rng.normal(size=(30, 25)), index=dates, columns=columns),
    }
    eligible = pd.DataFrame(True, index=dates, columns=columns)
    values = evaluate_tree(raw, features, eligible)
    assert values.shape == (30, 25)
    assert values.iloc[12:].notna().sum(axis=1).min() == 25


def test_external_state_templates_generate_valid_context_trees():
    config = SearchConfig(
        search_space="daily", external_daily_features=True, require_external_feature=True,
        constrained_templates=True, external_state_templates=True,
        intraday_tolerant_operators=True, semantic_generation=True,
        structured_mutation=True, windows=(10, 20), lags=(1, 3, 10),
        max_depth=6, max_nodes=17, max_history=180,
        terminal_whitelist=("spot_taker_quote_ratio_1d", "return_1d",
                            "count_lsr_mean_1d", "volume_relative_20"),
    )
    assert all(pair in configured_context_pairs(config) for pair in EXTERNAL_STATE_PAIRS)
    rng = np.random.default_rng(3)
    operators = set()
    for _ in range(150):
        tree = _random_tree(rng, config)
        _semantic_valid(tree, config)
        operators.add(tree.op)
    assert "multiply" in operators
    single_field = SearchConfig(
        search_space="daily", external_daily_features=True,
        intraday_tolerant_operators=True, windows=(10,), max_history=180,
        terminal_whitelist=("spot_taker_quote_ratio_1d", "return_1d"),
    )
    assert EXTERNAL_STATE_PAIRS[0] not in configured_context_pairs(single_field)


def test_external_state_bank_is_finite_unique_and_valid():
    config = SearchConfig(
        search_space="daily", external_daily_features=True, require_external_feature=True,
        constrained_templates=True, external_state_templates=True,
        intraday_tolerant_operators=True, max_nodes=17, max_depth=6, max_history=180,
        terminal_whitelist=("spot_taker_quote_ratio_1d", "return_1d", "count_lsr_mean_1d",
                            "volume_relative_20", "funding_spread_1d", "range_relative",
                            "bybit_oi_chg_1d", "premium_mean_1d", "spot_perp_basis_1d",
                            "taker_lsr_mean_1d", "bybit_funding_mean_1d"),
    )
    bank = research_bank()
    assert len(bank) == len(set(bank))
    assert len(bank) >= 50
    from Genetic_Algorithm.daily_intraday.expression import expression_hash
    hashes = set()
    for name, tree in bank.items():
        validate_tree(tree, config)
        _semantic_valid(tree, config)
        leaves = _terminal_fields(tree)
        assert leaves & {"spot_taker_quote_ratio_1d", "count_lsr_mean_1d", "funding_spread_1d",
                         "bybit_oi_chg_1d", "premium_mean_1d", "spot_perp_basis_1d",
                         "taker_lsr_mean_1d", "bybit_funding_mean_1d"}, name
        hashes.add(expression_hash(tree))
    assert len(hashes) == len(bank)


def test_quotas_cap_terminal_fields_and_skeletons_in_training_shortlist():
    rng = np.random.default_rng(5)
    dates = pd.date_range("2024-01-01", periods=150, freq="D")
    columns = [f"S{i:02d}" for i in range(24)]
    values = {f"c{i}": {"values": pd.DataFrame(rng.normal(size=(150, 24)), index=dates, columns=columns),
                        "training_fingerprint": "fp-test", "operator_version": "daily-gp-search-v2"}
              for i in range(6)}
    trees = {
        "c0": Node("rank", (Node("rolling_mean_available", (Node("count_lsr_mean_1d"),), window=10),)),
        "c1": Node("rank", (Node("rolling_mean_available", (Node("count_lsr_mean_1d"),), window=20),)),
        "c2": Node("rank", (Node("rolling_mean_available", (Node("count_lsr_mean_1d"),), window=40),)),
        "c3": Node("rank", (Node("rolling_mean_available", (Node("funding_spread_1d"),), window=10),)),
        "c4": Node("rank", (Node("rolling_mean_available", (Node("premium_mean_1d"),), window=10),)),
    }
    assert _terminal_fields(trees["c0"]) == {"count_lsr_mean_1d"}
    assert _skeleton_signature(trees["c0"]) == _skeleton_signature(trees["c1"])
    assert _skeleton_signature(Node("add", (Node("return_1d"), Node("range_relative")))) != \
        _skeleton_signature(Node("subtract", (Node("return_1d"), Node("range_relative"))))

    candidates = [Candidate(trees[key], key, (1.0, 1.0, -2), eligible=True) for key in trees]
    config = SearchConfig(
        fitness_mode="all_costs_sharpe", min_overlap_days=120, validation_limit=20,
        correlation_limit=0.9, return_correlation_limit=0.6, position_overlap_limit=0.7,
        terminal_field_candidate_limit=2, skeleton_candidate_limit=3,
    )
    result = deduplicate_training(candidates, values, (), config)
    accepted_ids = [candidate.expression_id for candidate in result.accepted]
    assert accepted_ids.count("c0") + accepted_ids.count("c1") + accepted_ids.count("c2") == 2
    assert "c3" in accepted_ids  # different terminal field keeps the same skeleton alive

    skeleton_config = replace(config, terminal_field_candidate_limit=0, skeleton_candidate_limit=1)
    skeleton_result = deduplicate_training(candidates, values, (), skeleton_config)
    assert len(skeleton_result.accepted) == 1

    unconstrained = replace(config, terminal_field_candidate_limit=0, skeleton_candidate_limit=0)
    assert len(deduplicate_training(candidates, values, (), unconstrained).accepted) == 5


def test_newey_west_t_and_rank_ic_summary_freeze_direction_from_calibration():
    series = pd.Series([0.05, -0.02, 0.04, 0.03, -0.01, 0.02] * 10)
    assert newey_west_t(series, lags=3) > 2.0
    assert newey_west_t(pd.Series([0.01, -0.01] * 30), lags=2) == pytest.approx(0.0, abs=1e-9)
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    pattern = np.tile([0.02, 0.04, 0.01], 122)[:len(dates)]
    daily = pd.DataFrame({"date": dates, "rank_ic": pattern, "n_pairs": 30, "ic": 0.0})
    quarters = [pd.Period(value, "Q") for value in ("2024Q2", "2024Q3", "2024Q4")]
    summary = rank_ic_t_summary(daily, calibration_quarter=pd.Period("2024Q1", "Q"),
                                scoring_quarters=quarters, lags=5)
    assert summary["direction"] == 1 and summary["t"] > 0
    assert summary["days"] == int((pd.PeriodIndex(dates, freq="Q") != pd.Period("2024Q1", "Q")).sum())
    negative = rank_ic_t_summary(daily.assign(rank_ic=-daily["rank_ic"]),
                                 calibration_quarter=pd.Period("2024Q1", "Q"),
                                 scoring_quarters=quarters, lags=5)
    assert negative["direction"] == -1 and negative["t"] > 0
    flat = daily.assign(rank_ic=0.0)
    assert rank_ic_t_summary(flat, calibration_quarter=pd.Period("2024Q1", "Q"),
                             scoring_quarters=quarters, lags=5) is None


def _gate_config(**overrides):
    from types import SimpleNamespace
    values = dict(
        stability_mode="continuous_leave_best_out", stability_penalty=0.5,
        worst_quarter_penalty=1.0, robust_net_objective=False, temporal_robust_objective=False,
        state_risk_separation=False, quarter_dispersion_penalty=0.0,
        validation_max_profit_concentration=0.6, concentration_penalty=0.5,
        leave_best_out_penalty=0.5, drawdown_penalty=1.0, complexity_penalty=0.001,
        quality_diversity_elites=True, validation_max_quarter_loss=0.1,
        validation_min_remaining_return=0.0, validation_min_remaining_sharpe=0.0,
        min_all_costs_sharpe=1.0, training_gate_mode="hard", training_gate_penalty=0.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_soft_training_gate_penalises_instead_of_rejecting():
    hard = _gate_config()
    soft = _gate_config(training_gate_mode="soft", training_gate_penalty=0.1)

    def stability():
        return {"positive_quarter_profit_concentration": 0.4,
                "leave_best_quarter_out": {"sharpe": -0.5, "total_return": -0.01},
                "worst_quarter_return": -0.2}

    segments = [_metric(sharpe=0.4, total_return=0.02)] * 3
    full = _metric(sharpe=0.4, total_return=0.05)
    hard_stability = stability()
    hard_score, hard_reasons = aggregate_cost_score(segments, full, hard, 3, stability=hard_stability)
    assert any("Sharpe" in reason for reason in hard_reasons)
    assert any("leave-best-quarter-out" in reason for reason in hard_reasons)
    soft_stability = stability()
    soft_score, soft_reasons = aggregate_cost_score(segments, full, soft, 3, stability=soft_stability)
    assert soft_reasons == ()
    penalty = soft_stability["objective_components"]["training_gate_penalty"]
    assert penalty > 0
    assert soft_stability["objective_components"]["soft_gate_reasons"]
    assert soft_score[0] == pytest.approx(hard_score[0] - penalty, abs=1e-9)
    assert soft_score[0] < hard_score[0]


def test_evaluator_turns_nonfinite_source_panels_into_missing():
    """Raw external panels can carry inf cells; factor values must stay finite/NaN."""
    rng = np.random.default_rng(5)
    dates = pd.date_range("2024-01-01", periods=20)
    columns = [f"S{i:02d}" for i in range(6)]
    panel = pd.DataFrame(rng.normal(size=(20, 6)), index=dates, columns=columns)
    panel.iloc[4, 1] = np.inf
    panel.iloc[7, 3] = -np.inf
    features = {
        "oi_chg_1d": panel,
        "close": pd.DataFrame(100.0, index=dates, columns=columns),
    }
    eligible = pd.DataFrame(True, index=dates, columns=columns)
    for tree in (Node("oi_chg_1d"), Node("rank", (Node("oi_chg_1d"),)),
                 Node("xs_demean", (Node("oi_chg_1d"),))):
        values = evaluate_tree(tree, features, eligible)
        assert not np.isinf(values.to_numpy(dtype=float)).any()
    leaf = evaluate_tree(Node("oi_chg_1d"), features, eligible)
    assert pd.isna(leaf.iloc[4, 1]) and pd.isna(leaf.iloc[7, 3])
    assert leaf.iloc[0, 0] == pytest.approx(panel.iloc[0, 0])
