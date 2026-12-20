"""Regressions for the corrected pilot's validation evidence and acceptance.

These tests reproduce the two defects found in the first pilot harness before
the corrected experiment is allowed to compare arms:

1. the legacy arm ran with ``cross_regime_elites=True`` but never supplied
   ``three_day_accounts``, so a candidate that cleared every gate it was shown
   was rejected with the *policy* reason "2025 3-day trading-net edge is
   insufficient" instead of being reported as missing evidence;
2. the acceptance window was read before the overlap guard ran, so the guard
   could only record "would have refused" after the returns were already used.

The acceptance function is shared by both arms and must not see which window
was used for promotion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import STAGES, SearchConfig, Stage
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.selection import select_validation
from Genetic_Algorithm.validation_pipeline import (
    EvidenceIncomplete, acceptance_decision, assert_evidence_complete,
    build_validation_outcomes, evaluate_acceptance, required_evidence,
)


PROMOTION = Stage("promotion", "2025-01-01", "2025-06-30")
ACCEPTANCE = Stage("acceptance", "2025-07-01", "2025-12-28")


def template(stage, warmup=60, instruments=24):
    dates = pd.date_range(stage.start - pd.Timedelta(days=warmup), stage.end, name="date")
    columns = pd.Index([f"PILOT{index:02d}USDT" for index in range(instruments)], name="instrument")
    unused = pd.DataFrame(np.nan, index=dates, columns=columns)
    return StageData(stage, {"close": unused}, unused, unused,
                     unused.loc[stage.start:], "axes-only", {"unused": True})


def _candidate(identifier="c1", direction=1):
    return {
        "expression_id": identifier, "tree": None, "direction": direction,
        "training_direction": direction, "complexity": 1, "score": (1.5, 1.2, 4, identifier),
    }


def _positive_outcome(**overrides):
    outcome = {
        "direction": 1,
        "day_coverage": 1.0,
        "cell_coverage": 1.0,
        "quarter_valid_days": {"Q3": 60, "Q4": 60},
        "all_costs_cumulative_return": 0.2,
        "net_sharpe": 1.8,
        "turnover": 0.1,
    }
    outcome.update(overrides)
    return outcome


def _config(**overrides):
    base = dict(
        seed=1, population=4, generations=1, max_nodes=8, max_attempts=50,
        max_history=60, fitness_mode="all_costs_sharpe", hold_days=3,
        layered_elites=True, cross_regime_elites=True,
        training_parameter_stability=True, training_parameter_stability_top_k=1,
        exploration_fraction=0.3,
        validation_limit=4, frozen_limit=2,
        min_all_costs_sharpe=1.0, min_quarter_days=45, min_day_coverage=0.8,
        min_cell_coverage=0.8, correlation_limit=0.95,
        return_correlation_limit=0.99, position_overlap_limit=0.99,
        min_overlap_days=60, training_reference_objective="similarity_only",
    )
    base.update(overrides)
    return SearchConfig(**base)


def test_missing_three_day_accounts_is_reported_as_a_policy_failure():
    """Reproduces defect 1: absent evidence looks like a performance failure."""
    config = _config()
    candidate = _candidate()
    result = select_validation([candidate], {"c1": _positive_outcome()}, config)
    assert result.accepted == ()
    assert any("trading-net edge is insufficient" in reason
               for reason in result.rejection_reasons["c1"])


def test_required_evidence_lists_the_cross_regime_accounts():
    assert "three_day_accounts" in required_evidence(_config())


def test_missing_required_evidence_raises_an_experiment_error():
    config = _config()
    outcomes = {"c1": _positive_outcome()}
    with pytest.raises(EvidenceIncomplete, match="three_day_accounts"):
        assert_evidence_complete(outcomes, config)


def test_window_aware_quarter_gate_uses_only_the_acceptance_quarters():
    config = _config(cross_regime_elites=False)
    outcome = _positive_outcome(quarter_valid_days={"Q1": 0, "Q2": 0, "Q3": 90, "Q4": 90})
    # Full-year default still refuses a window whose Q1/Q2 are empty.
    legacy = select_validation([_candidate()], {"c1": outcome}, config)
    assert legacy.accepted == ()
    # A half-year acceptance window only has to cover its own two quarters.
    windowed = select_validation([_candidate()], {"c1": outcome}, config, window=ACCEPTANCE)
    assert [item["expression_id"] for item in windowed.accepted] == ["c1"]


def test_acceptance_decision_ignores_the_promotion_window():
    config = _config()
    candidate = _candidate()
    outcomes = {"c1": _positive_outcome(three_day_accounts={
        "trading_net": {"total_return": 0.3, "sharpe": 1.4},
        "adverse_funding": {"passed": True, "reasons": []},
    })}
    first = evaluate_acceptance([candidate], outcomes, config, window=ACCEPTANCE)
    second = evaluate_acceptance([candidate], outcomes, config, window=ACCEPTANCE)
    assert first.accepted == second.accepted
    assert first.rejection_reasons == second.rejection_reasons
    assert [item["expression_id"] for item in first.accepted] == ["c1"]


def test_build_validation_outcomes_supplies_every_required_block():
    from Genetic_Algorithm.daily_intraday.expression import Node
    from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, make_synthetic_stage

    stage = ACCEPTANCE
    spec = SyntheticControlSpec(3000, 0.01, signal_kind="simple", origin="2023-01-01")
    data = make_synthetic_stage(template(stage), spec)
    tree = Node("rank", (Node("rolling_mean", (Node("quote_per_trade"),), window=10),))
    candidate = {"expression_id": "c1", "tree": tree, "direction": 1,
                 "training_direction": 1, "complexity": 4, "score": (1.0, 1.0, 4, "c1")}
    config = _config()
    outcomes = build_validation_outcomes(
        [candidate], data, config, metrics_by_id={"c1": {
            "total_return": 0.1, "sharpe": 1.2, "turnover": 0.2}},
    )
    assert set(required_evidence(config)) <= set(outcomes["c1"])
    accounts = outcomes["c1"]["three_day_accounts"]
    assert "trading_net" in accounts and "adverse_funding" in accounts
    assert_evidence_complete(outcomes, config)


def test_acceptance_decision_has_no_promotion_window_input():
    """The acceptance function cannot know which window promoted the candidate."""
    import inspect

    from Genetic_Algorithm.validation_pipeline import acceptance_decision, evaluate_acceptance

    for function in (acceptance_decision, evaluate_acceptance):
        parameters = set(inspect.signature(function).parameters)
        assert not any("promotion" in name for name in parameters)
    config = _config()
    candidate = _candidate()
    outcome = _positive_outcome(three_day_accounts={
        "trading_net": {"total_return": 0.3, "sharpe": 1.4},
        "adverse_funding": {"passed": True, "reasons": []},
    })
    first = acceptance_decision(candidate, outcome, config, window=ACCEPTANCE)
    second = acceptance_decision(candidate, outcome, config, window=ACCEPTANCE)
    assert first["accepted"] == second["accepted"] is True
    assert first["reasons"] == second["reasons"] == []
