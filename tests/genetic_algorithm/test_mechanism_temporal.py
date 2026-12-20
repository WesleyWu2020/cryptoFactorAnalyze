from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.baselines import register_comparison, comparison_spec, incremental_objective
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count, canonical_tree
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.operators import centered_rank, context_rank
from Genetic_Algorithm.evolution import Candidate, _grow_context, _semantic_valid, _random_tree
from Genetic_Algorithm.temporal import temporal_state_evidence
from Genetic_Algorithm.research import training_order, select_quality_diverse
from test_baseline_evidence import config, panel


def cfg(**kw):
    values = dict(baseline_comparison_mode="valid_accounts", mechanism_context_templates=True,
                  temporal_state_selection=True)
    values.update(kw)
    return config(**values)


def dual(r):
    return {k: {"returns": r.copy()} for k in ("all_costs", "trading_net")}


def test_centered_signal_and_constant_context_preserve_values_and_missingness():
    x = pd.DataFrame([[1., 2., 3., 4.], [1., 1., 1., 1.], [1., np.nan, np.inf, 2.]])
    eligible = x.notna(); eligible.iloc[0, -1] = False
    s, g = centered_rank(x, eligible), context_rank(x * 0 + 2, eligible)
    assert s.iloc[0].tolist()[:3] == pytest.approx([-2/3, 0, 2/3])
    assert g.iloc[0].tolist()[:3] == [1., 1., 1.]
    assert s.iloc[1].eq(0).all()
    assert s.iloc[2, 2] != s.iloc[2, 2]
    pd.testing.assert_frame_equal(centered_rank(x[x.columns[::-1]], eligible[x.columns[::-1]])[x.columns], s)
    one = pd.DataFrame([[2., np.nan]])
    assert centered_rank(one, one.notna()).isna().all().all()


def test_context_structure_is_causal_bounded_and_not_arbitrary_cross_family():
    rng = np.random.default_rng(45); c = cfg(semantic_generation=True)
    source = Node("rolling_mean_available", (Node("large_volume_flow_5m_daily_v3"),), window=20)
    tree = _grow_context(source, rng, c); _semantic_valid(tree, c)
    assert node_count(tree) == 7 and tree.op == "multiply"
    data = panel(); index = data.eligible.index; columns = data.eligible.columns
    features = {k: pd.DataFrame(rng.normal(size=(len(index), len(columns))), index=index, columns=columns)
                for k in ("large_volume_flow_5m_daily_v3", "path_efficiency_5m_daily_v3")}
    cut = pd.Timestamp("2024-09-30")
    full = evaluate_tree(tree, features, data.eligible).loc[:cut]
    truncated = evaluate_tree(tree, {k: v.loc[:cut] for k, v in features.items()}, data.eligible.loc[:cut])
    np.testing.assert_allclose(full, truncated, atol=1e-12, rtol=1e-12, equal_nan=True)
    assert expression_hash(tree) == expression_hash(Node("multiply", tree.children[::-1]))
    bad = Node("multiply", (Node("centered_rank", (Node("taker_base_ratio"),)),
                            Node("context_rank", (Node("realized_vol_5m_daily_v3"),))))
    with pytest.raises(ValueError, match="templates"):
        _semantic_valid(bad, c)
    # Generation actually reaches the new shape without violating grammar.
    trees = [_random_tree(rng, c) for _ in range(150)]
    assert any(t.op == "multiply" for t in trees)
    for t in trees: _semantic_valid(t, c)


def test_context_templates_receive_reserved_existing_exploration_budget():
    from Genetic_Algorithm.evolution import search, context_templates
    data = panel()
    def evaluate(tree, subject, labels, c):
        subject.fitness_diagnostics[expression_hash(tree)] = {}
        return {"score":(-1.,-1.,-node_count(tree)), "eligible":False, "values":subject.opens, "direction":1}
    c = cfg(search_space="intraday", population=4, generations=2, evaluate_candidate=evaluate)
    assert len(context_templates(c)) == 18
    result = search(data,c)
    assert result.generation_log[1]["context_exploration_proposals"] == 1
    assert result.generation_log[1]["context_candidates_evaluated"] >= 1
    assert result.generation_log[1]["random_exploration_proposals"] == 1


def test_valid_comparison_survives_elite_failure_but_freezes_strongest_anchor():
    data = panel(); c = cfg()
    leaf = Node("large_volume_flow_5m_daily_v3")
    strong = Node("rolling_mean_available", (leaf,), window=20)
    data.baseline_evidence.update(ready=False, fixed_ids={expression_hash(leaf), expression_hash(strong)}, accounts=[])
    r = pd.Series(np.resize([-.003, .001], 200), index=pd.date_range("2024-04-01", periods=200))
    register_comparison(leaf, dual(r - .002), data, c, 1)
    register_comparison(strong, dual(r), data, c, 1)
    data.baseline_evidence["ready"] = True
    child = _grow_context(strong, np.random.default_rng(1), c)
    spec = comparison_spec(child, data.baseline_evidence)
    assert spec["anchor_id"] == expression_hash(strong)
    # It beats a negative anchor, but keeps its own negative absolute score.
    score, reasons, evidence = incremental_objective(child, r + .0001, data, c, (-1., -.2, -7))
    assert evidence["passed"] and score[0] < 0
    # A neighboring formula equal to its anchor cannot escape the delta gate.
    _, reasons, _ = incremental_objective(strong, r, data, c, (2., 1., -2), frozen_spec=spec)
    assert reasons
    data.baseline_evidence["comparison_accounts"].pop(expression_hash(strong))
    _, reasons, evidence = incremental_objective(child, r + .01, data, c, (2., 1., -7), frozen_spec=spec)
    assert reasons and evidence["anchor"] is None  # no weak/cash fallback


def test_cash_discovery_is_frozen_even_if_a_baseline_becomes_available():
    data = panel(); c = cfg(); tree = Node("rolling_median_available", (Node("taker_base_ratio"),), window=20)
    data.baseline_evidence.update(ready=True, fixed_ids=set(), comparison_accounts={})
    r = pd.Series(np.resize([.002, -.001], 200), index=pd.date_range("2024-04-01", periods=200))
    score, reasons, record = incremental_objective(tree, r, data, c, (1., .2, -2))
    assert record["kind"] == "independent_discovery" and not reasons
    leaf = Node("taker_base_ratio")
    data.baseline_evidence["comparison_accounts"][expression_hash(leaf)] = {
        "tree": leaf, "expression_id": expression_hash(leaf), "direction": 1, "score": (10.,), "returns": r + .01}
    _, reasons, neighbor = incremental_objective(leaf, r, data, c, (1., .2, -1), frozen_spec=record["comparison_spec"])
    assert not reasons and neighbor["kind"] == "independent_discovery"


def context(index):
    state = pd.Series(np.tile([0., 1.], (len(index)+1)//2)[:len(index)], index=index)
    return {"states": {k: state for k in ("volatility", "beta", "liquidity")},
            "thresholds": {k: .5 for k in ("volatility", "beta", "liquidity")}}


def test_time_score_exposes_same_state_reversal_hidden_by_pooled_mean():
    index = pd.date_range("2024-04-01", "2024-12-31"); c = cfg()
    stable = pd.Series(.0005 + np.resize([.0001, -.0001], len(index)), index=index)
    drifting = stable.copy(); drifting.loc[:"2024-06-30"] += .002
    drifting.loc["2024-10-01":] -= .0015
    assert drifting.mean() > stable.mean()
    before = dual(drifting); saved = drifting.copy()
    a = temporal_state_evidence(dual(stable), context(index), c)
    b = temporal_state_evidence(before, context(index), c)
    assert a["score"] > b["score"] and not a["independent_test"]
    pd.testing.assert_series_equal(before["all_costs"]["returns"], saved)
    sparse = context(index)
    for k in sparse["states"]: sparse["states"][k][:] = 0
    ev = temporal_state_evidence(dual(stable), sparse, c)
    assert not ev["full_state_coverage"]
    assert all(v["status"] == "unverified" for k, v in ev["cells"].items() if k.endswith("_high"))
    with pytest.raises(ValueError, match="calendars"):
        temporal_state_evidence(dual(stable.iloc[::2]), context(index), c)


def test_state_thresholds_only_use_first_quarter_and_cutoff_history():
    from Genetic_Algorithm.cost_fitness import training_regime_context
    data = panel(); c = cfg()
    base = training_regime_context(data, c)
    modified = replace(data, features={k: v.copy() for k, v in data.features.items()})
    for v in modified.features.values(): v.loc["2024-04-01":] *= 100
    after = training_regime_context(modified, c)
    assert base["thresholds"] == after["thresholds"]
    pd.testing.assert_series_equal(base["states"]["volatility"].loc[:"2024-03-31"],
                                   after["states"]["volatility"].loc[:"2024-03-31"])


def test_state_uncertainty_retains_calendar_gaps():
    from Genetic_Algorithm.baselines import mean_evidence
    index = pd.date_range("2024-04-01", "2024-06-30")
    rng = np.random.default_rng(998)
    r = pd.Series(rng.normal(.001, .005, len(index)), index=index)
    ctx = context(index); c = cfg(temporal_state_min_blocks=1)
    result = temporal_state_evidence(dual(r), ctx, c)
    observed = result["cells"]["all_costs:2024Q2:volatility_low"]["standard_error"]
    compressed = mean_evidence(r.loc[ctx["states"]["volatility"] <= .5], lags=c.net_hac_lags,
                               z=c.net_lcb_z)["standard_error"]
    assert abs(observed - compressed) > 1e-8


def test_parameter_neighbors_retain_explicit_cash_and_time_context(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf
    data = panel(); c = cfg(); tree = Node("rolling_mean_available", (Node("taker_base_ratio"),), window=20)
    identifier = expression_hash(tree)
    spec = {"mode":"cash_discovery", "anchor_id":None}
    data.baseline_evidence.update(ready=True, fixed_ids=set(), comparison_accounts={})
    data.fitness_diagnostics[identifier] = {"baseline_incremental":{
        "kind":"independent_discovery", "comparison_spec":spec}}
    dates = data.opens.loc["2024-04-01":].index
    r = pd.Series(np.resize([.003, -.001], len(dates)), index=dates)
    metrics = {"total_return":.1,"sharpe":2.}
    from Genetic_Algorithm.daily_intraday import evaluator
    monkeypatch.setattr(evaluator,"evaluate_tree",lambda *a,**k:data.opens)
    monkeypatch.setattr(cf,"evaluate_cost_window",lambda *a,**k:(metrics,r))
    monkeypatch.setattr(cf,"evaluate_dual_window",lambda *a,**k:dual(r))
    monkeypatch.setattr(cf,"training_net_stability",lambda *a:{"quarters":{"Q":metrics}})
    monkeypatch.setattr(cf,"aggregate_cost_score",lambda *a,**k:((2.,1.,-2),()))
    data.baseline_evidence["temporal_context"] = context(dates)
    result = cf.training_parameter_stability(tree,1,data,c,metrics)
    assert result["neighbor_temporal_q25"] is not None
    assert result["backtest_count"] == 4
    assert all(v["baseline_incremental"]["comparison_spec"] == spec for v in result["variants"])


def test_time_objective_changes_duplicate_representative_and_final_order():
    c = cfg(return_correlation_limit=.9, position_overlap_limit=.9, min_overlap_days=100)
    a, b = [Candidate(Node(f), f, (q, 1., -1)) for f, q in [("return_1d", 1.02), ("range_relative", 1.)]]
    dates = pd.date_range("2024-04-01", periods=200)
    r = pd.Series(np.resize([.003, -.001], 200), index=dates)
    pos = pd.DataFrame({"A": 1., "B": -1.}, index=dates)
    d = {a.expression_id: {"temporal_state": {"score": -.002}},
         b.expression_id: {"temporal_state": {"score": .001}}}
    selected, records = select_quality_diverse([a, b], 1, {a.expression_id:(r,pos), b.expression_id:(r,pos)}, {}, c,
                                              diagnostics=d)
    assert selected == [b]
    assert records[b.expression_id]["temporal_score"] == .001
    assert training_order([a,b], d, c)[0] == b


def test_new_cs_operators_export_use_extended_runtime_for_daily_only_tree():
    from Genetic_Algorithm.export import _export_semantics, _ast_payload, _runtime_hashes_for_semantics
    tree = Node("centered_rank", (Node("return_1d"),))
    assert _export_semantics(["close"], _ast_payload(tree)) == 4
    assert "Genetic_Algorithm/daily_intraday/operators.py" in _runtime_hashes_for_semantics(4)
    data = panel()
    result = evaluate_tree(tree, data.features, data.eligible)
    assert result.notna().sum().sum() > 0


def test_unverified_time_does_not_gain_crowding_boundary_preference():
    c = cfg(return_correlation_limit=.9, position_overlap_limit=.9, min_overlap_days=100)
    unknown = Candidate(Node("return_1d"), "a", (2., 1., -1))
    known = Candidate(Node("range_relative"), "b", (1., 1., -1))
    dates = pd.date_range("2024-04-01", periods=200); rng = np.random.default_rng(42)
    evidence = {"a": (pd.Series(rng.normal(0,.01,200),index=dates),pd.DataFrame({"A":1.,"B":-1.},index=dates)),
                "b": (pd.Series(rng.normal(0,.01,200),index=dates),pd.DataFrame({"C":1.,"D":-1.},index=dates))}
    diagnostics = {"a":{"temporal_state":{"score":None}}, "b":{"temporal_state":{"score":.001}}}
    selected,_ = select_quality_diverse([unknown,known],1,evidence,{},c,diagnostics=diagnostics)
    assert selected == [known]
    assert training_order([unknown,known],diagnostics,c) == [known,unknown]
    selected,_ = select_quality_diverse([unknown,known],2,evidence,{},c,diagnostics=diagnostics)
    assert {x.expression_id for x in selected} == {"a","b"}


@pytest.mark.parametrize("overrides", [{"baseline_comparison_mode":"wrong"},
    {"temporal_state_min_blocks":4}, {"temporal_state_min_days":0},
    {"temporal_quality_tolerance":-.1}])
def test_new_config_rejects_invalid_modes(overrides):
    with pytest.raises((ValueError, TypeError)): cfg(**overrides)
