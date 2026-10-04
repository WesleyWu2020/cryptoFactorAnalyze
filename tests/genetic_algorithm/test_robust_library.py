"""Regression checks for uncertainty, parameter plateaus and bounded search."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import STAGES, load_config
from Genetic_Algorithm.cost_fitness import (
    aggregate_cost_score, net_sharpe_uncertainty, training_parameter_stability,
)
from Genetic_Algorithm.evolution import adaptive_search_config, search
from Genetic_Algorithm.expression import Node, expression_hash
# Import before patching evaluator below: incremental binds evaluate_tree at import.
from Genetic_Algorithm import incremental  # noqa: F401


def config(**kwargs):
    return replace(load_config("Genetic_Algorithm/configs/daily_5groups_robust_library.json"),
                   required_execution_interval=None, **kwargs)


def test_hac_uncertainty_penalizes_serial_dependence_and_short_samples():
    rng = np.random.default_rng(23)
    clustered = np.repeat(rng.normal(0.001, .01, 100), 5)
    shuffled = rng.permutation(clustered)
    a = net_sharpe_uncertainty(clustered, lags=10, z=1.)
    b = net_sharpe_uncertainty(shuffled, lags=10, z=1.)
    assert a["sharpe_estimate"] == pytest.approx(b["sharpe_estimate"])
    assert a["standard_error"] > b["standard_error"]
    assert a["lower_bound"] < b["lower_bound"]
    repeated = net_sharpe_uncertainty(np.tile(shuffled, 2), lags=10, z=1.)
    assert repeated["standard_error"] < b["standard_error"]
    assert not a["multiple_testing_adjusted"]
    with pytest.raises(ValueError):
        net_sharpe_uncertainty([.01] * 100, lags=10, z=1.)


def test_strong_quarter_cannot_hide_weak_lower_bound():
    metric = dict(sharpe=4., total_return=.2, max_drawdown=.05)
    evidence = dict(positive_quarter_profit_concentration=.4,
                    leave_best_quarter_out=dict(sharpe=2., total_return=.1),
                    worst_quarter_return=.01, net_uncertainty=dict(lower_bound=-.1))
    score, reasons = aggregate_cost_score([metric] * 3, metric, config(), 3, stability=evidence)
    assert score[0] < 0 and reasons
    evidence["net_uncertainty"]["lower_bound"] = 1.5
    good, reasons = aggregate_cost_score([metric] * 3, metric, config(), 3, stability=evidence)
    assert good[0] == pytest.approx(1.5 - .05 - .03)
    assert not reasons


def test_neighbors_use_same_period_direction_and_objective_fail_closed(monkeypatch):
    from Genetic_Algorithm import cost_fitness, evaluator
    dates = pd.date_range("2024-04-01", "2024-12-31")
    data = SimpleNamespace(stage=STAGES["train"], features={}, eligible=None,
                           opens=pd.DataFrame(index=dates))
    monkeypatch.setattr(evaluator, "evaluate_tree", lambda *a, **k: data.opens)
    calls = []
    def ledger(values, data, cfg, direction, start, end):
        assert direction == -1
        assert start == dates[0] and end == dates[-1]
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("uncertified neighbor")
        return dict(total_return=.2, sharpe=2., max_drawdown=.05), pd.Series(.001, index=dates)
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", ledger)
    monkeypatch.setattr(cost_fitness, "training_net_stability", lambda *a: {"quarters": {"Q2": {}}})
    monkeypatch.setattr(cost_fitness, "aggregate_cost_score", lambda *a, **k: ((.7, .5, -2), ()))
    result = training_parameter_stability(Node("rolling_mean", (Node("return_1d"),), window=10),
                                         -1, data, config(), dict(total_return=.3, sharpe=3.))
    assert len(calls) == 2
    assert result["variants"][0]["robust_score"] == .7
    assert result["positive_fraction"] == .5
    assert result["neighbor_objective_q25"] is None
    assert not result["all_neighbors_valid"]


def test_plateau_caps_elite_score_and_stagnation_stops_search(monkeypatch):
    from Genetic_Algorithm import cost_fitness
    dates = pd.date_range("2024-04-01", "2024-12-31")
    data = SimpleNamespace(stage=STAGES["train"], opens=None,
                           fitness_diagnostics={}, selection_evidence={})
    def evaluate(tree, *args):
        identifier = expression_hash(tree)
        data.fitness_diagnostics[identifier] = {"scoring_period": {"total_return": .2, "sharpe": 2.}}
        data.selection_evidence[identifier] = (
            pd.Series(np.sin(np.arange(len(dates))) * .01 + .001, index=dates),
            pd.DataFrame({"asset": 1.}, index=dates))
        return {"score": (3., 1., -1), "direction": 1}
    monkeypatch.setattr(cost_fitness, "training_parameter_stability", lambda *a: {
        "penalty_units": 0., "backtest_count": 2, "applicable": True,
        "positive_fraction": 1., "neighbor_objective_q25": .4, "all_neighbors_valid": True})
    c = config(population=4, generations=6, reference_factor=None,
               stagnation_patience=1, early_stop_patience=2, evaluate_candidate=evaluate)
    result = search(data, c)
    assert result.candidates
    assert all(x.score[0] == pytest.approx(.4) for x in result.candidates)
    assert 3 <= len(result.generation_log) <= c.generations
    assert result.generation_log[-1]["early_stop"]
    assert result.generation_log[-1]["variation_schedule"]["mutation_probability"] == .5
    assert result.generation_log[-1]["random_exploration_proposals"] == 2
    assert all("new_robust_elites" in row for row in result.generation_log)


def test_adaptive_schedule_does_not_change_fitness_or_validation():
    base = config()
    assert adaptive_search_config(base, 2) is base
    changed = adaptive_search_config(base, 3)
    assert changed.mutation_probability == .5
    assert changed.exploration_fraction == base.exploration_fraction
    assert changed.mutation_weights == (.25, .30, .25, .20)
    for name in base.__dataclass_fields__:
        if name.startswith("validation_") or name in {"robust_net_objective", "net_lcb_z", "net_hac_lags"}:
            assert getattr(changed, name) == getattr(base, name)
    with pytest.raises(ValueError):
        config(robust_net_objective=False)
    with pytest.raises(ValueError):
        config(early_stop_patience=3)
