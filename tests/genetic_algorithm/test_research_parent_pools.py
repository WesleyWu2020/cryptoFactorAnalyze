"""Research slots and bounded repairs share costs, not state-evidence quotas."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.daily_intraday.expression import Node
from Genetic_Algorithm.evolution import Candidate, research_breeding_pool
from Genetic_Algorithm.research import ExplorationArchive, research_parent_class


def config(**changes):
    defaults = dict(separate_research_parent_pools=True, population=8,
                    research_parent_repair_capacity=1)
    defaults.update(changes)
    return replace(load_config("Genetic_Algorithm/configs/state_risk_learning_3d_library.json"),
                   **defaults)


def candidate(name, window=10, field="taker_base_ratio"):
    return Candidate(Node("rolling_mean_available", (Node(field),), window=window),
                     name, (1., 0., -2), False, ("quality",), 1)


def record(quality=1., *, parameter="passed", state="unverified", family=None):
    result = {
        "absolute_quality": quality, "exploration_score": [quality, 0., -2],
        "exploration_validity_passed": True,
        "baseline_incremental": {"kind": "fixed_baseline"},
        "qualification": {"route": "fixed_baseline", "status": "frozen", "increment_required": False},
        "three_day_accounts": {"all_costs": {"total_return": .1},
            "trading_net": {"total_return": .1, "sharpe": 1.},
            "adverse_funding": {"passed": True}},
        "temporal_state": {"admission_status": state, "state_degradation_score": -.5},
        "cross_regime_selection": {"status": state, "passed": state == "passed",
                                   "research_only": state == "unverified"},
        "training_parameter_stability": {"applicable": True,
            "all_absolute_neighbors_valid": True, "neighbor_absolute_objective_q25": .8,
            "absolute_positive_fraction": 1., "neighbor_state_stability_status": state},
    }
    if parameter == "pending":
        result.pop("training_parameter_stability")
    elif parameter == "failed":
        result["training_parameter_stability"]["neighbor_absolute_objective_q25"] = -.5
    elif parameter == "not_applicable":
        result["training_parameter_stability"] = {"applicable": False}
    if family is not None:
        result["position_membership_id"] = family
    return result


@pytest.mark.parametrize("parameter", ["passed", "not_applicable"])
def test_only_measured_positive_robust_platforms_are_research(parameter):
    c = candidate("x"); d = {"x": record(parameter=parameter)}
    assert research_parent_class(c, d, config()) == "research"


@pytest.mark.parametrize("quality,parameter", [(1., "pending"), (1., "failed"), (0., "passed"), (-1., "passed")])
def test_pending_failed_or_nonpositive_platform_is_bounded_repair(quality, parameter):
    c = candidate("x"); d = {"x": record(quality, parameter=parameter)}
    assert research_parent_class(c, d, config()) == "repair"


@pytest.mark.parametrize("mutation", ["invalid", "state_loss", "neighbor_loss", "no_research_permission",
                                      "negative_account", "funding_failed", "missing_quality", "missing_pair"])
def test_invalid_or_known_loss_never_gets_either_slot(mutation):
    c = candidate("x"); r = record()
    if mutation == "invalid":
        r["exploration_validity_passed"] = False
    elif mutation == "state_loss":
        r["temporal_state"]["admission_status"] = "failed"
    elif mutation == "neighbor_loss":
        r["training_parameter_stability"]["neighbor_state_stability_status"] = "failed"
    elif mutation == "no_research_permission":
        r["cross_regime_selection"]["research_only"] = False
    elif mutation == "negative_account":
        r["three_day_accounts"]["trading_net"]["total_return"] = -.1
    elif mutation == "funding_failed":
        r["three_day_accounts"]["adverse_funding"]["passed"] = False
    elif mutation == "missing_quality":
        r.pop("absolute_quality")
    elif mutation == "missing_pair":
        r["baseline_incremental"] = {"kind": "incremental_child"}
    assert research_parent_class(c, {"x": r}, config()) == "excluded"
    assert ExplorationArchive(config(), {"x": r}).update([c], 0, set(), 8) == []


def test_two_robust_research_parents_survive_and_repair_has_separate_unknown_allowance():
    items = [candidate("repair_high", 40, "close"), candidate("a"), candidate("b", 20),
             candidate("repair_negative", 40, "volume")]
    d = {"repair_high": record(100., parameter="pending"), "a": record(1.),
         "b": record(2.), "repair_negative": record(-1.)}
    c = config(); archive = ExplorationArchive(c, d)
    selected = archive.update(items, 0, set(), 8)
    classes = Counter(research_parent_class(i, d, c) for i in selected)
    assert {i.expression_id for i in selected[:2]} == {"a", "b"}
    assert classes == {"research": 2, "repair": 1}
    assert len(archive.entries) == 3
    assert Counter(i["parent_pool"] for i in archive.report(0)) == classes
    # The same total parent limit is enforced, without reserving a repair
    # place at the expense of either research parent.
    assert {i.expression_id for i in archive._select(selected, 2, 0)} == {"a", "b"}


def test_repair_never_takes_the_research_state_quota_even_when_ordered_first():
    items = [candidate("repair", 10, "close"), candidate("a"), candidate("b", 20)]
    d = {"repair": record(100., parameter="failed"), "a": record(), "b": record()}
    c = config(state_evidence_exploration_capacity=1)
    selected = ExplorationArchive(c, d).update(items, 0, set(), 8)
    assert Counter(research_parent_class(i, d, c) for i in selected) == {"research": 1, "repair": 1}


def test_global_niche_and_position_family_caps_still_apply_across_both_pools():
    items = [candidate("research"), candidate("same_family", 20, "close"),
             candidate("same_niche", 40), candidate("different", 40, "volume")]
    d = {"research": record(family="holding_a"),
         "same_family": record(20., parameter="pending", family="holding_a"),
         "same_niche": record(10., parameter="pending"),
         "different": record(5., parameter="pending")}
    c = config(exploration_niche_capacity=1)
    selected = ExplorationArchive(c, d).update(items, 0, set(), 8)
    assert {i.expression_id for i in selected} == {"research", "different"}


def test_research_family_alias_does_not_hide_another_measured_representative():
    items = [candidate("a"), candidate("alias", 20), candidate("other", 40)]
    d = {"a": record(3., family="same"), "alias": record(2., family="same"),
         "other": record(1., family="different")}
    selected = ExplorationArchive(config(), d).update(items, 0, set(), 8)
    assert {i.expression_id for i in selected} == {"a", "other"}


def test_repair_has_no_quality_protection_or_infinite_lifetime():
    items = [candidate("repair", field="close"), candidate("research")]
    d = {"repair": record(-1.), "research": record()}
    c = config(); archive = ExplorationArchive(c, d)
    archive.update(items, 0, set(), 8)
    assert not archive.needs_opportunity(items[0], 1)
    assert archive.needs_opportunity(items[1], 1)
    assert {i.expression_id for i in archive.active(2)} == {"research"}
    assert not archive.active(c.exploration_max_age)


def test_disabled_switch_retains_legacy_joint_state_capacity_and_report():
    items = [candidate("a"), candidate("b", 20), candidate("repair", 40, "close")]
    d = {"a": record(), "b": record(), "repair": record(100., parameter="pending")}
    c = config(separate_research_parent_pools=False)
    archive = ExplorationArchive(c, deepcopy(d))
    selected = archive.update(items, 0, set(), 8)
    assert len(selected) == c.state_evidence_exploration_capacity
    assert all("parent_pool" not in r for r in archive.report(0))


def test_repair_capacity_cannot_expand_total_pool():
    items = [candidate("repair_" + str(i), 10 + i, "close") for i in range(6)]
    d = {i.expression_id: record(-1.) for i in items}
    c = config()
    assert len(ExplorationArchive(c, d).update(items, 0, set(), 8)) == 1


def test_actual_breeding_prefers_research_over_repair_from_the_same_available_pool():
    main, repair = candidate("main"), candidate("repair", 20)
    d = {"main": record(), "repair": record(100., parameter="pending")}
    assert research_breeding_pool([repair, main], d, config()) == [main]
    # Fresh frontier construction may include a repair mate while keeping
    # first-parent selection research-first.
    assert research_breeding_pool([repair, main], d, config(), prefer_research=False) == [main, repair]


def test_actual_repair_breeding_stops_at_the_generation_limit_and_resets_explicitly():
    repair = candidate("repair"); d = {"repair": record(-1.)}; c = config()
    limit = c.research_parent_repair_capacity * c.exploration_parent_use_limit
    for used in range(limit + 3):
        assert research_breeding_pool([repair], d, c, repair_uses=used) == ([repair] if used < limit else [])
    assert research_breeding_pool([repair], d, c, repair_uses=0) == [repair]


def test_frontier_and_empty_fallback_cannot_reintroduce_excluded_parent():
    invalid, risky, repair = [candidate(n, 10 + i) for i, n in enumerate(("invalid", "risky", "repair"))]
    d = {"invalid": record(), "risky": record(state="failed"), "repair": record(-1.)}
    d["invalid"]["exploration_validity_passed"] = False
    c = config(); limit = c.research_parent_repair_capacity * c.exploration_parent_use_limit
    assert research_breeding_pool([invalid, risky], d, c) == []
    assert research_breeding_pool([invalid, risky, repair], d, c,
                                 repair_uses=limit, prefer_research=False) == []
    assert research_breeding_pool([], d, c) == []


def test_checked_elite_remains_available_after_repair_quota_is_exhausted():
    elite, repair = candidate("elite"), candidate("repair", 20)
    d = {"repair": record(-1.)}; c = config()
    limit = c.research_parent_repair_capacity * c.exploration_parent_use_limit
    assert research_breeding_pool([repair, elite], d, c,
                                 elite_ids={"elite"}, repair_uses=limit) == [elite]
