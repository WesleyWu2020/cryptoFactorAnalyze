from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash, node_count
from Genetic_Algorithm.evolution import (Candidate, _semantic_valid, _variation, legal_edits,
                                         search, temporal_templates)
from Genetic_Algorithm.research import ExplorationArchive, exploration_key, exploration_niche
from test_baseline_evidence import config as baseline_config, panel


def cfg(**kw):
    values = dict(semantic_generation=True, structured_mutation=True,
                  mechanism_context_templates=True, baseline_comparison_mode="valid_accounts",
                  temporal_state_selection=True, legal_variation=True, exploration_niches=True)
    values.update(kw)
    return baseline_config(**values)


@pytest.mark.parametrize("space,name", [("daily", "return_1d"),
    ("intraday", "return_autocorr_5m_daily_v3"), ("mixed", "volume_relative_20")])
def test_subtree_only_mutations_of_noncontext_parents_really_change(space, name):
    c = cfg(search_space=space, mutation_weights=(0., 0., 0., 1.),
            crossover_probability=0., mutation_probability=1., copy_probability=0.)
    parent = Node("rolling_mean_available", (Node(name),), window=20)
    def trial():
        rng = np.random.default_rng(49); statistics = Counter(); children = []
        for _ in range(30):
            detail = {}; child = _variation(parent, parent, rng, c, statistics, detail)
            _semantic_valid(child, c)
            assert expression_hash(child) != expression_hash(parent)
            assert detail["operation"] == "ordinary_subtree"
            children.append(expression_hash(child))
        assert statistics["subtree_attempts"] == statistics["subtree_changed"] == 30
        return children
    assert trial() == trial()
    old = replace(c, legal_variation=False, exploration_niches=False)
    assert _variation(parent, parent, np.random.default_rng(49), old) == parent


def test_unavailable_mutation_weight_is_renormalized_without_silent_copy():
    c = cfg(search_space="daily", mutation_weights=(1., 0., 0., 0.),
            crossover_probability=0., mutation_probability=1., copy_probability=0.)
    parent = Node("return_1d"); stat = Counter(); detail = {}
    child = _variation(parent, parent, np.random.default_rng(8), c, stat, detail)
    assert child != parent and "window" not in detail["available_operations"]
    assert stat["zero_available_weight_fallbacks"] == 1
    impossible = replace(c, max_nodes=1, max_depth=0)
    assert not legal_edits(parent, impossible)
    stat = Counter(); detail = {}
    assert _variation(parent, parent, np.random.default_rng(8), impossible, stat, detail) == parent
    assert stat["no_legal_edits"] == 1 and not stat["subtree_changed"]


def test_copying_the_other_parent_is_not_counted_as_new_crossover():
    c = cfg(search_space="daily", crossover_probability=1., mutation_probability=0., copy_probability=0.)
    a, b = Node("return_1d"), Node("taker_base_ratio")
    stat = Counter(); detail = {}
    child = _variation(a, b, np.random.default_rng(6), c, stat, detail)
    assert child not in (a, b)
    assert detail["operation"] != "crossover" and detail["contributing_parents"] == 1
    assert stat["crossover_legal_fallbacks"] == 1 and not stat["crossover_changed"]


def test_predeclared_temporal_grammar_is_bounded_causal_and_rejects_other_pairs():
    c = cfg(); data = panel(); frame = data.features["close"]
    rng = np.random.default_rng(123)
    names = ["close", "volume", "large_volume_flow_5m_daily_v3", "path_efficiency_5m_daily_v3",
             "close_vwap_gap_5m_daily_v3", "volume_concentration_5m_daily_v3"]
    features = {name: pd.DataFrame(rng.normal(size=frame.shape), index=frame.index, columns=frame.columns)
                for name in names}
    features["close"] = features["close"].abs() + 1
    features["volume"] = features["volume"].abs() + 1
    cut = pd.Timestamp("2024-09-30")
    assert len(temporal_templates(c)) == 9
    for tree in temporal_templates(c):
        _semantic_valid(tree, c)
        full = evaluate_tree(tree, features, data.eligible).loc[:cut]
        truncated = evaluate_tree(tree, {k:v.loc[:cut] for k,v in features.items()}, data.eligible.loc[:cut])
        np.testing.assert_allclose(full, truncated, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert node_count(tree) == 3
    bad = Node("rolling_corr", (Node("taker_base_ratio"), Node("realized_vol_5m_daily_v3")), window=20)
    with pytest.raises(ValueError, match="templates"):
        _semantic_valid(bad, c)
    with pytest.raises(ValueError, match="templates"):
        _semantic_valid(temporal_templates(c)[0], replace(c, legal_variation=False, exploration_niches=False))


def test_niche_archive_preserves_raw_quality_diversity_and_does_not_renew_expiry():
    c = cfg(population=4, exploration_niche_capacity=1, exploration_candidate_lifetime=2)
    diagnostics = {}
    items = [Candidate(Node(name), name, (0., -.1, -1), False, ("training candidate too similar to fixed reference",), 1)
             for name in ("return_1d", "close", "taker_base_ratio")]
    for candidate, quality in zip(items, (3., 1., 2.)):
        diagnostics[candidate.expression_id] = {"exploration_score":[quality, .1, -1],
            "reasons":list(candidate.reasons), "position_membership_id":candidate.expression_id}
    archive = ExplorationArchive(c, diagnostics)
    chosen = archive.update(items, 0, set(), 4)
    assert [i.expression_id for i in chosen] == ["return_1d", "taker_base_ratio"]
    assert all(not i.eligible for i in chosen)
    assert exploration_key(items[0], diagnostics) < exploration_key(items[1], diagnostics)
    assert archive.update(items, 1, set(), 4)
    assert archive.update(items, 2, set(), 4) == []  # re-offering cached parents does not reset age
    assert not archive.active(2)


def test_duplicate_position_families_do_not_fill_multiple_niches():
    c=cfg(population=4); items=[Candidate(Node(n), n, (2., .1, -1), False, ("quality",), 1)
                             for n in ("return_1d", "taker_base_ratio", "volume_relative_20")]
    diagnostics={i.expression_id:{"position_membership_id":"same_measured_positions"} for i in items}
    archive=ExplorationArchive(c, diagnostics)
    assert len(archive.update(items,0,set(),4)) == 1


def test_current_elite_duplicate_is_classified_as_redundancy_without_changing_score():
    candidate = Candidate(Node("return_1d"), "child", (2., .1, -1), True)
    diagnostics = {"child": {"exploration_score": [2., .1, -1], "reasons": [],
        "elite_selection": {"rejected": "stronger representative retained", "reference_id": "elite"}}}
    assert exploration_niche(candidate, diagnostics)[1] == "redundancy"
    assert exploration_key(candidate, diagnostics)[0] == -2.


def test_new_search_records_lineage_caps_parent_use_and_cannot_export_rejected_candidates():
    def run():
        data=panel()
        def evaluate(tree, subject, labels, config):
            identifier=expression_hash(tree)
            subject.fitness_diagnostics[identifier]={"exploration_score":[1., .1, -node_count(tree)],
                "score":[0., -.1, -node_count(tree)], "reasons":["training candidate too similar to fixed reference"],
                "position_membership_id":identifier, "baseline_incremental":{"lower_bound":.0001}}
            return {"score":(0., -.1, -node_count(tree)), "eligible":False,
                    "reasons":("training candidate too similar to fixed reference",), "values":subject.opens, "direction":1}
        c=cfg(population=6, generations=3, search_space="daily", exploration_parent_use_limit=2,
              evaluate_candidate=evaluate)
        return search(data,c)
    first=run(); second=run()
    assert not first.candidates
    assert first.generation_log == second.generation_log
    assert first.evaluations <= 20 + 6 * 3
    assert first.generation_log[0]["initial_mechanism_proposals"] == 2
    assert any(row["variation_lineage"] for row in first.generation_log[1:])
    for row in first.generation_log[1:]:
        assert max(row["parent_uses"].values(), default=0) <= 2
        assert max(row["parent_family_uses"].values(), default=0) <= 2
        if not row["variation_lineage"]:
            assert row["mutation_statistics"]["parent_quota_immigrants"] > 0
        assert all(not t["cached_before_proposal"] or not t["first_evaluation"] for t in row["variation_lineage"])
        assert row["effective_variation"]["position_measurements"] == len(row["variation_lineage"])


def test_cost_fitness_keeps_continuous_quality_but_rejects_failed_increment(monkeypatch):
    from Genetic_Algorithm import cost_fitness as cf, baselines
    c = cfg(mechanism_context_templates=False, temporal_state_selection=False,
            min_quarter_days=1)
    data = panel(); dates = data.opens.loc["2024-04-01":].index
    returns = pd.Series(np.resize([.003, -.001], len(dates)), index=dates)
    positions = data.opens.loc[dates] * 0 + 1
    metrics = {"total_return": .2, "sharpe": 2.}
    monkeypatch.setattr(cf, "_daily_ic", lambda *a: pd.DataFrame({
        "date": data.opens.index, "rank_ic": .1, "n_pairs": 6}))
    monkeypatch.setattr(cf, "evaluate_cost_window", lambda *a, **k: (metrics, returns, positions))
    monkeypatch.setattr(cf, "training_net_stability", lambda *a: {"quarters": {"Q": metrics}})
    monkeypatch.setattr(cf, "aggregate_cost_score", lambda *a, **k: ((2., .5, -1), ()))
    monkeypatch.setattr(cf, "evaluate_dual_window", lambda *a, **k: {
        "trading_net": {"metrics": metrics}, "all_costs": {"metrics": metrics}})
    monkeypatch.setattr(cf, "funding_adverse_evidence", lambda *a: {"passed": True})
    monkeypatch.setattr(baselines, "incremental_objective", lambda *a: (
        (0., .5, -1), ("paired net improvement lower bound is not positive",),
        {"lower_bound": -.001, "passed": False}))
    score, eligible, reasons, _, diagnostic = cf.score_all_costs(
        data.opens, data.opens, data, c, 1, baseline_tree=Node("return_1d"))
    assert score[0] == 0 and not eligible and reasons
    assert diagnostic["exploration_score"][0] == 2.
    assert diagnostic["exploration_quality_reasons"] == []
    assert diagnostic["position_membership_id"]


def test_variation_does_not_claim_fresh_immigrants_first_evaluation(monkeypatch):
    from Genetic_Algorithm import evolution
    c = cfg(population=6, generations=2, search_space="daily")
    pool = temporal_templates(c); calls = []
    def fresh(config, known, rng, limit):
        calls.append(1)
        return [pool[0] if len(calls) == 1 else pool[1]]
    def variation(a, b, rng, config, statistics, detail):
        detail.update(operation="ordinary_subtree", contributing_parents=1)
        return pool[1]
    def evaluate(tree, subject, labels, config):
        identifier = expression_hash(tree)
        subject.fitness_diagnostics[identifier] = {"exploration_score": [1., .1, -node_count(tree)],
                                                  "position_membership_id": identifier}
        return {"score": (1., .1, -node_count(tree)), "eligible": False,
                "reasons": ("quality",), "values": subject.opens, "direction": 1}
    monkeypatch.setattr(evolution, "fresh_mechanism_templates", fresh)
    monkeypatch.setattr(evolution, "_variation", variation)
    result = search(panel(), replace(c, evaluate_candidate=evaluate))
    rows = result.generation_log[1]["variation_lineage"]
    assert rows and all(row["evaluated"] for row in rows)
    assert all(not row["cached_before_proposal"] for row in rows)
    assert all(not row["first_evaluation"] for row in rows)  # immigrant proposed it first
    assert result.generation_log[1]["effective_variation"]["first_evaluations"] == 0


@pytest.mark.parametrize("changes", [{"legal_variation":True}, {"exploration_niches":True},
    {"exploration_candidate_lifetime":0}, {"exploration_parent_use_limit":True},
    {"exploration_niche_capacity":0}])
def test_invalid_new_configs_fail_before_search(changes):
    with pytest.raises((ValueError,TypeError)):
        SearchConfig(**changes)
