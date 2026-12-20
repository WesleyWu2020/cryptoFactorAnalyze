"""Tests for DFQ v6: the new input channel and the PPO arm replay."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _frame(values, index=None, columns=None):
    return pd.DataFrame(values, index=index, columns=columns)


def test_flow_smooth_applies_direction_and_min_periods():
    from Reinforcement_Learning.dfq_v6 import flow
    index = pd.date_range("2024-04-01", periods=5, freq="D")
    raw = _frame(np.ones((5, 2)), index, ["A", "B"])
    eligible = _frame(np.ones((5, 2), dtype=bool), index, ["A", "B"])
    out = flow._smooth(raw, eligible)
    # Direction -1, and fewer than 15 days means every value stays missing.
    assert out.to_numpy(dtype=float).size == 10
    assert not np.isfinite(out.to_numpy(dtype=float)).any()


def test_flow_common_support_intersects_every_arm():
    from Reinforcement_Learning.dfq_v6 import flow
    index = pd.date_range("2024-04-01", periods=1, freq="D")
    cols = ["A", "B"]
    eligible = _frame([[True, True]], index, cols)
    good = _frame([[1.0, 2.0]], index, cols)
    bad = _frame([[1.0, np.nan]], index, cols)
    mask = flow.common_support({"eligible": eligible,
                                "smoothed": {flow.CANDIDATE: good,
                                             flow.CONTROL_SAME_FORMULA: good,
                                             flow.CONTROL_SIMPLE: bad}})
    assert mask.iloc[0].tolist() == [True, False]


def test_flow_pairwise_rho_identical_is_one_and_missing_is_skipped():
    from Reinforcement_Learning.dfq_v6 import flow
    index = pd.date_range("2024-04-01", periods=2, freq="D")
    cols = [f"S{i}" for i in range(12)]
    rng = np.random.default_rng(3)
    left = _frame(rng.normal(size=(2, 12)), index, cols)
    mask = _frame(np.ones((2, 12), dtype=bool), index, cols)
    same = flow._pairwise_rho(left, left.copy(), mask)
    assert abs(same["mean"] - 1.0) < 1e-12
    assert same["days"] == 2
    # Fewer than ten names on a day is not a cross-section.
    narrow = mask.copy()
    narrow.iloc[0, 5:] = False
    assert flow._pairwise_rho(left, left, narrow)["days"] == 1


def test_flow_candidate_has_no_archived_name_or_formula_collision():
    from Reinforcement_Learning.dfq_v6 import flow
    out = flow._corpus_collision()
    assert out["name_collision"] is False
    assert out["formula_collision"] is False
    assert out["archived_formula_count"] > 0


def test_experiment_strongest_control_can_never_be_the_placebo():
    from Reinforcement_Learning.dfq_v6 import experiment, flow
    means = {flow.CANDIDATE: 1.0, flow.CONTROL_SAME_FORMULA: 2.0,
             flow.CONTROL_SIMPLE: 3.0, flow.PLACEBO: 99.0}
    strongest = experiment.pick_strongest(
        means, [flow.CONTROL_SAME_FORMULA, flow.CONTROL_SIMPLE], flow.PLACEBO)
    assert strongest == flow.CONTROL_SIMPLE
    # Even when the placebo is passed in the direct list by mistake, it is excluded.
    assert experiment.pick_strongest(
        means, [flow.CONTROL_SAME_FORMULA, flow.PLACEBO], flow.PLACEBO) == flow.CONTROL_SAME_FORMULA


def test_arms_same_token_reads_one_budget_and_keeps_distinct_counts():
    from Reinforcement_Learning.dfq_v6 import arms
    rows = []
    for strategy, optimised, ic in (("dfq", 30, 0.09), ("random", 20, 0.08)):
        for token, size in ((0, 5), (1024, 10), (2048, 20)):
            rows.append({"stage": "train", "strategy": strategy, "seed": 41, "token": token,
                         "optimized_distinct": int(optimised * token / 2048) if token else 0,
                         "selected": False, "pool_size": size,
                         "common_pearson_ic": ic if token == 1024 else 0.5})
    checkpoints = pd.DataFrame(rows)
    budget = pd.DataFrame([{"stage": "train", "seed": 41, "matched_candidate": 0,
                            "initial_common_pearson_ic": 0.07,
                            "dfq_token": 0, "random_token": 0,
                            "dfq_full_optimization_count": 5,
                            "random_full_optimization_count": 4,
                            "dfq_common_pearson_ic": 0.07, "random_common_pearson_ic": 0.07,
                            "dfq_minus_random_common_pearson_ic": 0.0}])
    out = arms.same_token(checkpoints, budget, budget=1024)
    seed = out["per_seed"][41]
    assert seed["token"] == 1024
    assert seed["common_pearson_ic"]["ppo"] == 0.09
    assert abs(seed["dfq_minus_random"] - 0.01) < 1e-12
    # Distinct optimised counts, not raw emissions: 15 vs 10 here.
    assert seed["optimized_distinct"] == {"dfq": 15, "random": 10}


def test_arms_matched_uses_one_common_n_and_never_a_favourable_n():
    from Reinforcement_Learning.dfq_v6 import arms
    rows = []
    for seed, max_n in ((41, 40), (42, 30)):
        for n, d in ((10, 0.01), (30, 0.02), (40, 0.05)):
            if n > max_n:
                continue
            rows.append({"stage": "train", "seed": seed, "matched_candidate": n,
                         "dfq_token": n * 10, "random_token": n * 20,
                         "dfq_full_optimization_count": n, "random_full_optimization_count": n,
                         "shared_valid_days": 500,
                         "dfq_common_pearson_ic": 0.10 + d,
                         "random_common_pearson_ic": 0.10,
                         "initial_common_pearson_ic": 0.09,
                         "dfq_minus_random_common_pearson_ic": d})
    out = arms.matched(pd.DataFrame(rows))
    # Seed 42 stops at 30, so the cross-seed N is 30, not seed 41's 40.
    assert out["common_candidate"] == 30
    assert set(out["at_common_candidate"]) == {41, 42}
    assert out["at_common_candidate"][41]["dfq_minus_random"] == 0.02
    # Nested N rows are one path, not independent trials.
    assert out["seeds"] == 2


def test_arms_compare_requires_the_same_seeds_and_reports_wins():
    from Reinforcement_Learning.dfq_v6 import arms
    out = arms.compare_synthetic({41: 0.10, 42: 0.08}, {41: 0.09, 42: 0.09},
                                 0.07, common_candidate=30)
    assert out["mean_ppo_minus_random"] > 0
    assert out["wins_vs_random"] == 1
    assert out["nested_prefixes_are_not_independent"] is True
    try:
        arms.compare_synthetic({41: 0.1}, {42: 0.2}, 0.0, common_candidate=5)
    except ValueError as exc:
        assert "seeds" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("mismatched seeds must raise")


def test_provider_registers_the_flow_location_fields():
    from factor_common import data_provider as dp
    assert dp.INTRADAY_FLOW_LOCATION_VERSION == "closed_utc_flow_location_v6"
    assert "flow_price_location_5m_daily_v6" in dp.INTRADAY_FLOW_LOCATION_FIELDS
    assert "flow_price_location_placebo_5m_daily_v6" in dp.INTRADAY_FLOW_LOCATION_FIELDS
    assert set(dp.INTRADAY_FLOW_LOCATION_FIELDS) <= set(dp.ALL_INTRADAY_PATH_FIELDS)
