"""Candidate-independent feasibility must include every state certificate calendar rule."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.cost_fitness import (complete_state_coverage, cost_profile,
    evaluate_dual_window, planned_accounting_dates, regime_coverage)
from Genetic_Algorithm.temporal import state_calendar_support, temporal_state_evidence


def context(dates, values=None):
    values = np.arange(len(dates)) % 2 if values is None else values
    return {"states": {name: pd.Series(values, index=dates, dtype=float)
                       for name in ("volatility", "beta", "liquidity")},
            "thresholds": {name: .5 for name in ("volatility", "beta", "liquidity")}}


def test_full_period_days_do_not_imply_two_supported_quarters():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    ctx = context(dates, (dates >= "2024-10-28").astype(int))
    cfg = SearchConfig(hold_days=3)
    assert regime_coverage(ctx, dates, 45)["full_state_coverage"]
    before = deepcopy(ctx["thresholds"])
    result = complete_state_coverage(ctx, dates, cfg)
    assert not result["certification_feasible"]
    assert result["supported_blocks"]["beta_high"] == 1
    assert result["groups"]["beta_high"]["days"] == 65
    assert "beta_high:supported_quarters_insufficient" in result["blocking_reasons"]
    assert ctx["thresholds"] == before and result["candidate_independent"]


def test_complete_calendar_support_is_not_a_claim_about_returns_or_bootstrap():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    result = complete_state_coverage(context(dates), dates, SearchConfig())
    assert result["certification_feasible"] and result["full_state_coverage"]
    assert set(result["supported_blocks"].values()) == {3}
    assert not result["returns_used"] and not result["bootstrap_performed"]
    assert not result["common_ledger_support"]["realized_returns_checked"]
    assert result["common_ledger_support"]["ledgers"] == ["trading_net", "all_costs"]


def test_actual_evidence_and_preflight_share_cell_support_counts():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    cfg = SearchConfig()
    ctx = context(dates)
    support = state_calendar_support(ctx, dates, cfg)
    r = pd.Series(.002 + .001 * np.sin(np.arange(len(dates))), index=dates)
    actual = temporal_state_evidence({name: {"returns": r.copy()}
        for name in ("all_costs", "trading_net")}, ctx, cfg)
    for scenario in ("all_costs", "trading_net"):
        for key, expected in support["cells"].items():
            cell = actual["cells"][f"{scenario}:{key}"]
            assert cell["days"] == expected["days"]
            assert cell["calendar_days"] == expected["calendar_days"]
            assert cell["status"] == expected["status"]
        for name, count in support["supported_blocks"].items():
            assert actual["supported_blocks"][f"{scenario}:{name}"] == count


def test_three_day_calendar_matches_real_dual_backtest_boundaries(gp_h5):
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.evaluator import evaluate_tree
    from Genetic_Algorithm.expression import Node
    from Genetic_Algorithm.features import RAW_FIELDS
    cfg = SearchConfig(hold_days=3, n_groups=5)
    stage = Stage("coverage_parity", "2024-04-01", "2024-12-31")
    data = load_stage(gp_h5, stage, 90, sorted(RAW_FIELDS), include_accounting=True)
    values = evaluate_tree(Node("close"), data.features, data.eligible).loc[data.opens.index]
    accounts = evaluate_dual_window(values, data, cfg, 1, stage.start, stage.end)
    planned = planned_accounting_dates(data.opens.index, profile=cost_profile(cfg, 1))
    assert planned.equals(accounts["all_costs"]["returns"].index)
    assert planned.equals(accounts["trading_net"]["returns"].index)
    assert planned[0] == pd.Timestamp("2024-04-03")
    assert planned[-1] == pd.Timestamp("2024-12-29")
    ctx = context(data.opens.index)
    plan = complete_state_coverage(ctx, data.opens.index, cfg, profile=cost_profile(cfg, 1))
    actual = complete_state_coverage(ctx, planned, cfg)
    assert plan["cells"] == actual["cells"]
    assert plan["calendar_days"] == len(accounts["all_costs"]["returns"])


def test_hac_calendar_length_is_checked_independently_of_state_count():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    cfg = SearchConfig(net_hac_lags=50)
    result = complete_state_coverage(context(dates), dates, cfg)
    assert all(g["days"] >= 45 for g in result["groups"].values())
    assert result["minimum_hac_calendar_days"] == 101
    assert not result["certification_feasible"]
    assert set(result["supported_blocks"].values()) == {0}
    assert all("hac_calendar_days_insufficient" in cell["blocking_reasons"]
               for cell in result["cells"].values())


@pytest.mark.parametrize("kind", ["nan", "inf", "absent_date", "missing_threshold"])
def test_unknown_state_calendar_does_not_receive_a_certificate(kind):
    dates = pd.date_range("2024-04-01", "2024-12-31")
    ctx = context(dates)
    if kind == "nan":
        ctx["states"]["beta"].iloc[50] = np.nan
    elif kind == "inf":
        ctx["states"]["beta"].iloc[50] = np.inf
    elif kind == "absent_date":
        ctx["states"]["beta"] = ctx["states"]["beta"].drop(dates[50])
    else:
        ctx["thresholds"].pop("beta")
    result = complete_state_coverage(ctx, dates, SearchConfig())
    assert not result["certification_feasible"]
    assert any(r.startswith("beta_low:") for r in result["blocking_reasons"])


@pytest.mark.parametrize("kind", ["empty", "gap", "duplicate", "reversed", "too_short"])
def test_bad_or_unusable_calendar_fails_without_filling_dates(kind):
    dates = pd.date_range("2024-04-01", "2024-12-31")
    ctx = context(dates)
    supplied = {"empty": dates[:0], "gap": dates.delete(50),
        "duplicate": dates.insert(50, dates[50]), "reversed": dates[::-1],
        "too_short": dates[:2]}[kind]
    cfg = SearchConfig(hold_days=3)
    result = complete_state_coverage(ctx, supplied, cfg, profile=cost_profile(cfg, 1))
    assert not result["certification_feasible"]
    assert result["calendar_days"] == 0 and result["blocking_reasons"]


def test_no_declared_states_does_not_vacuously_pass():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    result = complete_state_coverage({"states": {}, "thresholds": {}}, dates, SearchConfig())
    assert not result["certification_feasible"]
    assert "no_declared_states" in result["blocking_reasons"]
    assert not complete_state_coverage({}, dates, SearchConfig())["certification_feasible"]


def actual_config():
    from Genetic_Algorithm.config import load_config
    return replace(load_config("Genetic_Algorithm/configs/state_risk_learning_3d_library.json"),
        complete_state_coverage_preflight=True, state_coverage_policy="research_only",
        evidence_bootstrap_repeats=99)


def test_missing_state_day_cannot_become_complete_actual_certificate_under_new_policy():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    cfg = actual_config()
    ctx = context(dates)
    ctx["states"]["beta"].iloc[50] = np.nan
    r = pd.Series(.002 + .00001 * np.sin(np.arange(len(dates))), index=dates)
    accounts = {name: {"returns": r.copy()} for name in ("all_costs", "trading_net")}
    evidence = temporal_state_evidence(accounts, ctx, cfg)
    assert evidence["robust_sharpe_lower_bound"] > 0
    assert set(evidence["supported_blocks"].values()) == {3}
    assert not evidence["full_state_coverage"]
    assert evidence["admission_status"] == "unverified"
    # The new calendar rule does not silently change the previous policy.
    old = temporal_state_evidence(accounts, ctx, replace(cfg, complete_state_coverage_preflight=False,
                                                       state_coverage_policy="require_complete"))
    assert old["full_state_coverage"] and old["admission_status"] == "passed"


def test_observed_loss_overrides_missing_calendar_in_actual_certificate():
    dates = pd.date_range("2024-04-01", "2024-12-31")
    cfg = actual_config()
    ctx = context(dates)
    ctx["states"]["beta"].iloc[50] = np.nan
    r = pd.Series(-.01 + .00001 * np.sin(np.arange(len(dates))), index=dates)
    evidence = temporal_state_evidence({name: {"returns": r.copy()}
        for name in ("all_costs", "trading_net")}, ctx, cfg)
    assert not evidence["full_state_coverage"]
    assert evidence["admission_status"] == "failed" and evidence["confirmed_loss_cells"]


@pytest.mark.parametrize("kind", ["different_ledgers", "common_gap", "duplicate"])
def test_actual_dual_calendar_cannot_be_intersected_or_compressed_to_hide_dates(kind):
    dates = pd.date_range("2024-04-01", "2024-12-31")
    ctx = context(dates)
    r = pd.Series(.002 + .00001 * np.sin(np.arange(len(dates))), index=dates)
    if kind == "different_ledgers":
        other = r.drop(dates[50])
    elif kind == "common_gap":
        r = r.drop(dates[50])
        other = r.copy()
    else:
        r = pd.concat((r.iloc[:50], r.iloc[49:])).sort_index()
        other = r.copy()
    with pytest.raises(ValueError, match="identical continuous daily calendars"):
        temporal_state_evidence({"all_costs": {"returns": r},
                                 "trading_net": {"returns": other}}, ctx, actual_config())
