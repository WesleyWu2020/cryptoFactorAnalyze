import numpy as np
import pandas as pd

from scripts.ga_market_incremental_discovery import (
    HAND, STAGES, evaluate_formula, expression_hash, mature_dates, node_count, paired_interval,
    scores_by_date, search_arm, tree_for,
)
from factor_common.profiles import resolve_profile


def test_formula_uses_only_prior_bars_and_requires_full_rolling_window():
    days = pd.date_range("2024-07-01", periods=8)
    basis = pd.DataFrame({"one": range(8)}, index=days, dtype=float)
    basis.iloc[2] = np.nan
    for key in [HAND, ("mean", 3), ("median", 3), ("transient", 3)]:
        full = evaluate_formula(basis, key)
        for cutoff in days[1:]:
            pd.testing.assert_frame_equal(full.loc[:cutoff], evaluate_formula(basis.loc[:cutoff], key))
    assert evaluate_formula(basis, HAND).loc[days[-1], "one"] == 6
    assert np.isnan(evaluate_formula(basis, ("mean", 3)).loc[days[5], "one"])
    assert evaluate_formula(basis, ("mean", 3)).loc[days[6], "one"] == 4


def test_partial_rank_ic_filters_common_finite_assets_and_purges_stage_tail():
    dates = pd.date_range("2024-07-01", periods=4)
    rng = np.random.default_rng(3)
    shape = (len(dates), 30)
    a = pd.DataFrame(rng.normal(size=shape), index=dates)
    x = pd.DataFrame(rng.normal(size=shape), index=dates)
    rewards = x.copy()
    rewards.iloc[0, :11] = np.nan
    result = scores_by_date(x, a, rewards, dates)
    assert np.isnan(result.loc[dates[0], "incremental_rank_ic"])
    np.testing.assert_allclose(result.loc[dates[1]:, "incremental_rank_ic"], 1.)
    profile = resolve_profile("perp_1d", {"rebalance_days": 3, "anchor_date": "2024-01-01"})
    for stage in STAGES.values():
        ds = mature_dates(profile, stage)
        assert (ds + pd.Timedelta(days=4) <= stage.end).all()


def test_budget_and_lineage_are_deterministic_for_both_arms():
    pool = [(family, k) for family in ("mean", "median", "transient") for k in (3, 5, 7, 10, 14)]

    def evaluate(key, arm):
        node = tree_for(key)
        return {"key": key, "primary": key[1] / 100, "nodes": node_count(node),
                "expression_id": expression_hash(node)}

    for arm in ("GA", "random"):
        records, events = search_arm(arm, pool, evaluate)
        assert (records, events) == search_arm(arm, pool, evaluate)
        assert len({r["expression_id"] for r in records}) == 12
        seen = set()
        for row in records:
            assert set(row["lineage"]["parents"]) <= seen
            assert not row["lineage"]["parents"] or arm == "GA"
            seen.add(row["expression_id"])


def test_paired_interval_compounds_each_account_before_subtracting():
    a, b = pd.Series([.05] * 30), pd.Series([.04] * 30)
    result = paired_interval(a, b, 10)
    np.testing.assert_allclose(result, 100 * (1.05**30 - 1.04**30))


def test_period_account_holds_the_last_entry_through_its_three_day_exit():
    from types import SimpleNamespace
    from Genetic_Algorithm.config import Stage
    from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, make_synthetic_stage
    from scripts.ga_pilot_correction import template
    from scripts.ga_market_incremental_discovery import period_account

    stage = Stage("example", "2024-03-01", "2024-03-30")
    view = make_synthetic_stage(template(stage), SyntheticControlSpec(41, 0.))
    profile = resolve_profile("perp_1d", {"rebalance_days": 3, "anchor_date": "2024-01-01"})
    panel = SimpleNamespace(opens=view.opens, events=view.funding_events,
                            quality=view.accounting_quality, profile=profile, settlements=None)
    target = pd.DataFrame(0., index=view.opens.index, columns=view.opens.columns)
    target.iloc[:, :2] = [.2, -.2]
    result = period_account(panel, target, stage)["scenarios"]["all_costs"]
    first, last = mature_dates(profile, stage)[[0, -1]]
    assert result["ledger"].index[0] == first + pd.Timedelta(days=1)
    assert result["ledger"].index[-1] == last + pd.Timedelta(days=4)
    assert result["positions"].iloc[-1].eq(0).all()
