"""Fixed-reference training objectives under checked elites + external leaf rule."""
import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.daily_intraday.expression import Node, required_fields
from Genetic_Algorithm.daily_intraday.features import ALL_EXTERNAL_FIELDS


def _qde_config(**overrides):
    base = dict(
        fitness_mode="all_costs_sharpe",
        stability_mode="continuous_leave_best_out",
        training_parameter_stability=True,
        layered_elites=True,
        quality_diversity_elites=True,
        exploration_fraction=0.3,
        population=8,
        generations=1,
        hold_days=3,
        n_groups=5,
        reference_factor="GP_Factor",
        max_history=180,
        render_reports=False,
    )
    base.update(overrides)
    return SearchConfig(**base)


@pytest.mark.parametrize(
    "objective",
    ["similarity_only", "similarity_penalty", "portfolio_incremental_sharpe"],
)
def test_quality_diversity_elites_accepts_all_configured_reference_objectives(objective):
    cfg = _qde_config(training_reference_objective=objective)
    assert cfg.quality_diversity_elites and cfg.training_reference_objective == objective


def test_non_similarity_objective_under_checked_elites_requires_reference_library():
    with pytest.raises(ValueError, match="reference library"):
        _qde_config(training_reference_objective="similarity_penalty", reference_factor=None)
    with pytest.raises(ValueError, match="reference"):
        _qde_config(training_reference_objective="portfolio_incremental_sharpe", reference_factor=None)
    with pytest.raises(ValueError, match="training_reference_objective"):
        SearchConfig(
            fitness_mode="all_costs_sharpe",
            training_reference_objective="portfolio_incremental_sharpe",
        )


def test_reference_objective_helper_scores_penalty_and_incremental_delta(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cost_fitness
    import Genetic_Algorithm.incremental as incremental
    import Genetic_Algorithm.selection as selection

    index = pd.date_range("2024-04-01", periods=5, freq="D")
    returns = pd.Series([0.01, 0.0, 0.01, -0.01, 0.0], index=index)
    positions = pd.DataFrame({"A": 1.0, "B": -1.0}, index=index)
    references = [{"reference_id": "R1", "returns": returns * 0.5, "positions": positions}]
    monkeypatch.setattr(
        incremental, "reference_evidence",
        lambda data, config, start=None, end=None: references,
    )
    monkeypatch.setattr(
        selection, "trading_similarity",
        lambda *args, **kwargs: {
            "return_correlation": 0.4, "position_overlap": 0.25, "too_similar": False,
        },
    )

    penalized = SearchConfig(
        reference_factor="GP_Factor",
        training_reference_objective="similarity_penalty",
        reference_similarity_penalty=0.5,
        max_history=180,
        fitness_mode="all_costs_sharpe",
    )
    score, reasons, similarities, evidence, penalty = cost_fitness.reference_objective(
        (1.2, 0.3, -4), returns, positions, None, penalized,
        start=index[0], end=index[-1], nodes=4,
    )
    assert score == pytest.approx((1.0, 0.3, -4))
    assert penalty == pytest.approx(0.2)
    assert evidence is None and reasons == () and len(similarities) == 1

    comparisons = [{"return_correlation": 0.4, "position_overlap": 0.25, "too_similar": False}]
    monkeypatch.setattr(
        incremental, "incremental_evidence",
        lambda returns, positions, data, config, start=None, end=None: {
            "comparisons": comparisons, "sharpe_increment": 0.15,
        },
    )
    incremental_config = SearchConfig(
        reference_factor="GP_Factor",
        training_reference_objective="portfolio_incremental_sharpe",
        complexity_penalty=0.01,
        max_history=180,
        fitness_mode="all_costs_sharpe",
    )
    score, reasons, similarities, evidence, penalty = cost_fitness.reference_objective(
        (1.2, 0.3, -4), returns, positions, None, incremental_config,
        start=index[0], end=index[-1], nodes=4,
    )
    assert score[0] == pytest.approx(0.15 - 0.01 * 4)
    assert penalty == 0.0 and reasons == ()
    assert evidence["sharpe_increment"] == pytest.approx(0.15)


def test_require_external_feature_config_validation():
    with pytest.raises(ValueError, match="requires external_daily_features"):
        SearchConfig(require_external_feature=True)
    with pytest.raises(ValueError, match="terminal_whitelist"):
        SearchConfig(
            external_daily_features=True,
            require_external_feature=True,
            search_space="daily",
            terminal_whitelist=["return_1d"],
        )
    cfg = SearchConfig(
        external_daily_features=True,
        require_external_feature=True,
        search_space="daily",
        terminal_whitelist=["return_1d", "oi_chg_1d"],
    )
    assert cfg.require_external_feature


def test_semantic_validation_requires_an_external_terminal():
    from Genetic_Algorithm.evolution import _semantic_valid

    cfg = SearchConfig(
        fitness_mode="all_costs_sharpe",
        external_daily_features=True,
        require_external_feature=True,
        search_space="daily",
        terminal_whitelist=["return_1d", "oi_chg_1d"],
    )
    _semantic_valid(Node("rank", (Node("oi_chg_1d"),)), cfg)
    with pytest.raises(ValueError, match="at least one external daily feature"):
        _semantic_valid(Node("return_1d"), cfg)
    with pytest.raises(ValueError, match="at least one external daily feature"):
        _semantic_valid(Node("rank", (Node("return_1d"),)), cfg)
    _semantic_valid(
        Node("multiply", (Node("rank", (Node("oi_chg_1d"),)), Node("return_1d"))), cfg
    )


def test_random_trees_include_external_terminal_when_required():
    from Genetic_Algorithm.evolution import _random_tree

    cfg = SearchConfig(
        fitness_mode="all_costs_sharpe",
        external_daily_features=True,
        require_external_feature=True,
        search_space="daily",
        terminal_whitelist=["return_1d", "range_relative", "oi_chg_1d", "bybit_funding_mean_1d"],
        semantic_generation=True,
        family_diversity=True,
        max_depth=3,
        max_nodes=7,
        windows=(10, 20),
        lags=(1, 3),
    )
    rng = np.random.default_rng(3)
    external = set(ALL_EXTERNAL_FIELDS)
    trees = [_random_tree(rng, cfg) for _ in range(40)]
    assert all(required_fields(tree) & external for tree in trees)


def test_quarter_dispersion_penalty_config_validation():
    default = SearchConfig(fitness_mode="all_costs_sharpe")
    assert default.quarter_dispersion_penalty == 0.0
    enabled = SearchConfig(
        fitness_mode="all_costs_sharpe",
        reference_factor="GP_Factor",
        training_reference_objective="portfolio_incremental_sharpe",
        quarter_dispersion_penalty=0.05,
        max_history=180,
    )
    assert enabled.quarter_dispersion_penalty == 0.05
    with pytest.raises(ValueError, match="quarter_dispersion_penalty"):
        SearchConfig(fitness_mode="all_costs_sharpe", quarter_dispersion_penalty=-0.1)
    with pytest.raises(ValueError, match="quarter_dispersion_penalty"):
        SearchConfig(fitness_mode="all_costs_sharpe", quarter_dispersion_penalty=float("inf"))


def test_aggregate_cost_score_subtracts_quarter_dispersion_penalty():
    from Genetic_Algorithm.cost_fitness import aggregate_cost_score

    def metrics(sharpe, total, drawdown=0.05):
        return {"sharpe": sharpe, "total_return": total, "max_drawdown": drawdown}

    segments = [metrics(1.0, 0.05), metrics(0.5, 0.01), metrics(1.5, 0.10)]
    full = metrics(1.0, 0.16)
    stability = {
        "positive_quarter_profit_concentration": 0.4,
        "leave_best_quarter_out": {"sharpe": 0.6, "total_return": 0.06},
        "net_uncertainty": {"lower_bound": 0.4},
        "worst_quarter_return": 0.01,
        "leave_best_quarter_out_days": 100,
    }
    base = dict(
        fitness_mode="all_costs_sharpe",
        stability_mode="continuous_leave_best_out",
        robust_net_objective=True,
        complexity_penalty=0.01,
        concentration_penalty=0.5,
        leave_best_out_penalty=0.5,
    )
    plain = SearchConfig(**base)
    one = dict(stability)
    score_plain, _ = aggregate_cost_score(segments, full, plain, 3, stability=one)
    penalized = SearchConfig(**base, quarter_dispersion_penalty=0.05)
    two = dict(stability)
    score_penalized, _ = aggregate_cost_score(segments, full, penalized, 3, stability=two)
    dispersion = float(np.std([1.0, 0.5, 1.5]))
    assert score_plain[0] - score_penalized[0] == pytest.approx(0.05 * dispersion)
    components = two["objective_components"]
    assert components["quarter_dispersion_penalty"] == pytest.approx(0.05 * dispersion)
    assert components["quarter_dispersion_sharpe_std"] == pytest.approx(dispersion)
    assert "quarter_dispersion_penalty" in one["objective_components"]


def test_incremental_reference_objective_subtracts_dispersion_penalty(monkeypatch):
    import Genetic_Algorithm.cost_fitness as cost_fitness
    import Genetic_Algorithm.incremental as incremental
    import Genetic_Algorithm.selection as selection

    index = pd.date_range("2024-04-10", "2024-12-20", freq="D")
    rng = np.random.default_rng(11)
    noise = pd.Series(rng.normal(0.0, 0.01, len(index)), index=index)
    drift = pd.Series(np.where(index.quarter == 2, 0.001,
                               np.where(index.quarter == 3, 0.0, 0.008)), index=index)
    returns = noise + drift
    positions = pd.DataFrame({"A": 1.0, "B": -1.0}, index=index)
    monkeypatch.setattr(
        selection, "trading_similarity",
        lambda *args, **kwargs: {
            "return_correlation": 0.4, "position_overlap": 0.25, "too_similar": False,
        },
    )
    monkeypatch.setattr(
        incremental, "incremental_evidence",
        lambda returns, positions, data, config, start=None, end=None: {
            "comparisons": [{"return_correlation": 0.4, "position_overlap": 0.25, "too_similar": False}],
            "sharpe_increment": 0.2,
        },
    )
    common = dict(
        reference_factor="GP_Factor",
        training_reference_objective="portfolio_incremental_sharpe",
        complexity_penalty=0.01,
        max_history=180,
        fitness_mode="all_costs_sharpe",
    )
    dispersion = cost_fitness.quarter_sharpe_dispersion(returns)
    assert dispersion > 0

    plain = SearchConfig(**common)
    score, reasons, _, evidence, penalty = cost_fitness.reference_objective(
        (1.2, 0.3, -4), returns, positions, None, plain,
        start=index[0], end=index[-1], nodes=4,
    )
    assert score[0] == pytest.approx(0.2 - 0.01 * 4)
    assert "quarter_dispersion_penalty" not in evidence

    penalized = SearchConfig(**common, quarter_dispersion_penalty=0.05)
    score, reasons, _, evidence, penalty = cost_fitness.reference_objective(
        (1.2, 0.3, -4), returns, positions, None, penalized,
        start=index[0], end=index[-1], nodes=4,
    )
    assert score[0] == pytest.approx(0.2 - 0.01 * 4 - 0.05 * dispersion)
    assert evidence["quarter_dispersion_sharpe_std"] == pytest.approx(dispersion)
    assert evidence["quarter_dispersion_penalty"] == pytest.approx(0.05 * dispersion)
