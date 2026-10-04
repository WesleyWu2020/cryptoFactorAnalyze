"""Signal information and validation gates for the robust GP profile."""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from Genetic_Algorithm.config import SearchConfig, STAGES, load_config
from Genetic_Algorithm.cost_fitness import (
    score_all_costs, signal_breadth_evidence, training_parameter_stability,
)
from Genetic_Algorithm.expression import Node
from Genetic_Algorithm.selection import select_validation


def _config(**overrides):
    options = dict(fitness_mode="all_costs_sharpe", n_groups=5,
                   signal_breadth_gate=True, horizon_diagnostics=True,
                   stability_mode="continuous_leave_best_out",
                   required_execution_interval=3)
    options.update(overrides)
    return SearchConfig(**options)


def test_sparse_tied_signal_fails_but_continuous_signal_passes():
    dates = pd.date_range("2024-04-01", periods=10)
    sparse = pd.DataFrame(np.tile([0.] * 41 + list(range(1, 10)), (10, 1)), index=dates)
    continuous = pd.DataFrame(np.tile(np.arange(50.), (10, 1)), index=dates)
    config = _config()
    bad = signal_breadth_evidence(sparse, config, 1)
    good = signal_breadth_evidence(continuous, config, -1)
    assert not bad["passed"]
    assert bad["median_dominant_tie_fraction"] == pytest.approx(41 / 50)
    assert bad["median_net_long_count"] == 9
    assert bad["median_net_short_count"] == 41
    assert good["passed"]
    assert good["median_net_long_count"] == 10
    assert good["median_net_short_count"] == 10


def test_validation_requires_breadth_and_three_day_execution():
    config = _config()
    candidate = {"expression_id": "candidate", "direction": 1, "training_direction": 1}
    result = dict(direction=1, day_coverage=1., cell_coverage=1.,
                  quarter_valid_days={f"Q{i}": 90 for i in range(1, 5)},
                  all_costs_cumulative_return=.2, net_sharpe=2.,
                  signal_breadth={"passed": True},
                  horizon_execution={"execution": {"3": {
                      "status": "complete", "net_total_return": .1,
                      "ledger_net_sharpe": .5}}})
    assert len(select_validation([candidate], {"candidate": result}, config).accepted) == 1
    assert not select_validation([candidate], {"candidate": {
        **result, "signal_breadth": {"passed": False}}}, config).accepted
    rejected = select_validation([candidate], {"candidate": {
        **result, "horizon_execution": {"execution": {"3": {
            "status": "complete", "net_total_return": -.1,
            "ledger_net_sharpe": -.5}}}}}, config)
    assert not rejected.accepted
    assert "3-day" in rejected.rejection_reasons["candidate"][0]


def test_robust_profile_enables_all_three_gates():
    config = load_config("Genetic_Algorithm/configs/daily_5groups_robust_library.json")
    assert config.signal_breadth_gate
    assert config.exposure_residual_mode == "gate"
    assert config.required_execution_interval == 3
    with pytest.raises(ValueError, match="required_execution_interval"):
        _config(required_execution_interval=7, execution_intervals=(1, 3))


def test_training_fitness_rejects_failed_three_day_execution(monkeypatch):
    from Genetic_Algorithm import cost_fitness
    dates = pd.date_range("2024-01-01", "2024-12-31")
    values = pd.DataFrame(np.tile(np.arange(50.), (len(dates), 1)), index=dates)
    data = SimpleNamespace(stage=STAGES["train"], opens=values,
                           quality_eligible=pd.DataFrame(True, index=dates, columns=values.columns),
                           audit={}, fitness_diagnostics={})
    labels = values.copy()
    monkeypatch.setattr(cost_fitness, "_daily_ic", lambda *a: pd.DataFrame({
        "date": dates, "n_pairs": 50, "rank_ic": .1}))
    calls = []
    def ledger(_values, _data, _config, _direction, start, end, **kwargs):
        interval = kwargs.get("rebalance_days", 1)
        calls.append(interval)
        return ({"total_return": .2 if interval == 1 else -.1,
                 "sharpe": 2. if interval == 1 else -1., "max_drawdown": .05},
                pd.Series(.001, index=dates[(dates >= start) & (dates <= end)]))
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", ledger)
    monkeypatch.setattr(cost_fitness, "training_net_stability", lambda *a: {
        "quarters": {f"2024Q{i}": {"sharpe": 2., "total_return": .1, "max_drawdown": .05}
                     for i in (2, 3, 4)}})
    def objective(_segments, metrics, _config, _nodes, **kwargs):
        return ((2., 1., -1), ()) if metrics["sharpe"] > 0 else (
            (-1., -1., -1), ("training all_costs return is not positive",))
    monkeypatch.setattr(cost_fitness, "aggregate_cost_score", objective)
    score, eligible, reasons, _, diagnostics = score_all_costs(
        values, labels, data, _config(signal_breadth_gate=False), 1)
    assert calls == [1, 1, 3]
    assert not eligible and score[0] == -1.
    assert "3-day training execution" in reasons[0]
    assert diagnostics["required_execution_training"]["interval"] == 3


def test_parameter_neighbors_must_also_pass_three_day_execution(monkeypatch):
    # incremental binds evaluate_tree when imported; load it before patching.
    from Genetic_Algorithm import cost_fitness, evaluator, incremental  # noqa: F401
    dates = pd.date_range("2024-04-01", "2024-12-31")
    panel = pd.DataFrame(index=dates, columns=range(50), dtype=float)
    data = SimpleNamespace(stage=STAGES["train"], opens=panel, features={}, eligible=None)
    monkeypatch.setattr(evaluator, "evaluate_tree", lambda *a, **k: panel)
    calls = []
    def ledger(_values, _data, _config, _direction, _start, _end, **kwargs):
        interval = kwargs.get("rebalance_days", 1)
        calls.append(interval)
        return ({"total_return": .2 if interval == 1 else -.1,
                 "sharpe": 2. if interval == 1 else -1., "max_drawdown": .05},
                pd.Series(.001, index=dates))
    monkeypatch.setattr(cost_fitness, "evaluate_cost_window", ledger)
    monkeypatch.setattr(cost_fitness, "training_net_stability", lambda *a: {"quarters": {}})
    monkeypatch.setattr(cost_fitness, "aggregate_cost_score", lambda _q, metrics, *_a, **_k: (
        (1., 1., -2), ()) if metrics["sharpe"] > 0 else
        ((-1., -1., -2), ("negative three-day return",)))
    result = training_parameter_stability(
        Node("rolling_mean", (Node("close"),), window=10), 1, data, _config(),
        {"total_return": .2, "sharpe": 2.})
    assert result["variant_count"] == 2
    assert calls == [1, 3, 1, 3]
    assert result["positive_fraction"] == 0.
