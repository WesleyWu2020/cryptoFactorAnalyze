from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts import ga_initial_local as local

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "reports/portfolio/ga_initial_local_mechanism_audit_20261202T020012Z/DESIGN.json"
ARCHIVE = ROOT / "reports/portfolio/ga_generation_increment_20261201T124117Z"


def test_blind_slots_match_the_frozen_random_draw_and_legal_edit():
    design = local.read_design(PLAN)
    for group in design["groups"]:
        cfg = local.config_for(46400, group)
        for generation in range(1, 5):
            for slot in range(4):
                rng = np.random.default_rng([cfg.seed, 20261202, generation, slot, 917])
                a, b = (cfg.initial_trees[int(rng.integers(6))] for _ in range(2))
                detail = {}
                expected = local.ev._legal_variation(a, b, rng, cfg, Counter(), detail)
                observed = local.blind_slot(cfg, generation, slot)
                assert observed["drawn_parents"] == [local.hash_tree(a), local.hash_tree(b)]
                assert observed["candidate_id"] == local.hash_tree(expected)
                assert observed["operation"] == detail["operation"]


def test_mixed_source_keeps_the_first_strict_behavior_and_the_final_formula_separate():
    rows = local.g.lines(ARCHIVE / "formal/weak_47025/A/discovery.jsonl")
    final = next(r for r in rows if r["nominated"])
    result = local.source_attribution(rows, final["candidate_id"], 45)
    assert result["first_strict_at_common"]["source"] == "immigrant"
    assert result["first_strict_full"]["source"] == "immigrant"
    assert result["nominated_formula"]["source"] == "genetic_child"
    assert result["first_strict_full"]["rank_id"] == result["nominated_formula"]["rank_id"]
    assert result["first_strict_full"]["candidate_id"] != result["nominated_formula"]["candidate_id"]


def test_attribution_does_not_qualify_a_behavior_beyond_the_common_cutoff():
    rows = [
        dict(candidate_id="previous", source="random_fill", rank_id="same", base_complete_at=19,
             strict=True, new_strict=True),
        dict(candidate_id="edited", source="local_child", rank_id="same", base_complete_at=20,
             strict=True, new_strict=True),
    ]
    assert local.source_attribution(rows, "edited", 18)["first_strict_at_common"] is None
    result = local.source_attribution(rows, "edited", 19)
    assert result["first_strict_at_common"]["source"] == "random_fill"
    assert result["nominated_formula"]["source"] == "local_child"
    assert result["nominated_formula"]["base_complete_at"] == 20


@pytest.fixture
def no_returns(monkeypatch):
    """Exercise the real engine and budget against call tokens, never returns."""
    from dataclasses import dataclass

    import pandas as pd

    from Genetic_Algorithm import research
    from Genetic_Algorithm.search_budget import charge_backtest, current_budget

    g = local.g
    opened = pd.DataFrame(index=pd.DatetimeIndex([g.ga.pilot.TRAIN.start], name="date"))
    empty = pd.DataFrame()
    data = g.old.StageData(g.ga.pilot.TRAIN, {}, empty, empty, opened, "no-returns-fixture", {},
                           funding_events=empty, accounting_quality=empty)
    actual = Counter()
    score_override = {}

    @dataclass
    class InputToken:
        stage: str

    def mock_account(*args, **kwargs):
        actual[current_budget().category] += 1
        return {"fixture_only": True}

    def issue_calls(tree, fit_data, n):
        stage = current_budget().category
        for i in range(n):
            frame = pd.DataFrame({"token": [local.hash_tree(tree) + str(i)]}, index=opened.index)
            charge_backtest(fit_data)
            g.cf.run_backtest(frame, empty, empty, empty, InputToken(stage))

    def synthetic_evaluator(tree, fit_data, config):
        key = local.hash_tree(tree)
        value = score_override.get(key, 1.)
        score = (value, value, -local.ev.node_count(tree))
        issue_calls(tree, fit_data, 2)
        fit_data.fitness_diagnostics[key] = {"score": list(score), "reasons": [], "direction": 1,
                                            "scoring_period": {}}
        return score, True, (), None, 1

    def fake_parameter(tree, direction, fit_data, config, baseline):
        return {"backtest_count": 0, "admission_status": "passed"}

    def fake_admission(score, eligible, reasons, evidence, config):
        evidence["adjusted_score"] = list(score)
        return score, eligible, reasons

    def fake_selection(candidates, limit, *args, **kwargs):
        order = sorted(candidates, key=local.ev._cost_key)
        out = order[:limit]
        ids = {r.expression_id for r in out}
        return out, {r.expression_id: {"selected": r.expression_id in ids} for r in order}

    def forbidden_world(*args, **kwargs):
        raise AssertionError("fixture cannot generate a return world")

    monkeypatch.setattr(g.old, "world", forbidden_world)
    monkeypatch.setattr(g.cf, "run_backtest", mock_account)
    monkeypatch.setattr(g.cf, "_cacheable_raw_account", lambda payload, end: payload["fixture_only"])
    monkeypatch.setattr(g.cf, "training_parameter_stability", fake_parameter)
    monkeypatch.setattr(g.cf, "parameter_admission", fake_admission)
    monkeypatch.setattr(local.ev, "_training_evaluate", synthetic_evaluator)
    monkeypatch.setattr(research, "select_quality_diverse", fake_selection)
    return data, actual, score_override, issue_calls


def test_local_engine_keeps_all_slots_fixed_when_immigrant_or_fill_is_promoted(tmp_path, no_returns):
    data, _, scores, _ = no_returns
    cfg = local.config_for(46400, local.read_design(PLAN)["groups"][0])

    def run(tag):
        return local.run_arm(tmp_path / tag, replace(data, fitness_diagnostics={}, selection_evidence={}),
                             cfg, "L", {})

    original = run("low")
    slots = [r for r in original["proposals"] if r["queue_position"] is not None]
    assert len(slots) == 16
    for row in slots:
        assert {k: row[k] for k in local.blind_slot(cfg, row["generation"], row["slot"])} == local.blind_slot(
            cfg, row["generation"], row["slot"])
    assert set(p for row in slots for p in row["drawn_parents"]) <= set(map(local.hash_tree, cfg.initial_trees))
    for source in ("scheduled_immigrant", "random_fill"):
        key = next(r["candidate_id"] for r in original["raw"] if r["source"] == source and not r["retained_eligible"])
        scores.clear()
        scores[key] = 100.
        moved = run(source)
        assert moved["nominee"].expression_id == key
        assert any(r["candidate_id"] == key and r["retained_eligible"] for r in moved["raw"])
        assert moved["lineage"] == original["lineage"]
        assert moved["proposals"] == original["proposals"]


def test_a_replays_archived_engine_path_with_recorded_training_inputs(tmp_path, monkeypatch, no_returns):
    from copy import deepcopy
    import json

    from Genetic_Algorithm import research

    data, _, _, issue = no_returns
    g = local.g
    folder = ARCHIVE / "development/weak_46400/A"
    records = {r["candidate_id"]: r for r in g.lines(folder / "candidates.jsonl")}
    archived_calls = g.lines(folder / "account_calls.jsonl")
    bill = Counter((r["category"], r["candidate_id"]) for r in archived_calls)
    selected = json.loads((folder / "elite_selection.json").read_text())
    remaining = iter(selected)

    def recorded_evaluation(tree, stage, cfg):
        key = local.hash_tree(tree)
        diag = deepcopy(records[key]["diagnostics"])
        neighbors = diag.pop("training_parameter_stability", None)
        reasons = () if neighbors else tuple(diag["reasons"])
        score = tuple(neighbors["base_score"] if neighbors else
                      diag.get("score", (None, None, -local.ev.node_count(tree))))
        assert "score" in diag or reasons
        if neighbors:
            diag["score"] = list(score)
        stage.fitness_diagnostics[key] = {k: v for k, v in diag.items() if k not in {"lineage", "training_evaluation"}}
        issue(tree, stage, bill["base_fitness", key])
        return score, not reasons, reasons, None, diag["direction"]

    def recorded_parameter(tree, direction, stage, cfg, baseline):
        key = local.hash_tree(tree)
        issue(tree, stage, bill["parameter_neighbors", key])
        return deepcopy(records[key]["diagnostics"]["training_parameter_stability"])

    def recorded_admission(score, eligible, reasons, evidence, cfg):
        return tuple(evidence["adjusted_score"]), evidence["admission_status"] == "passed", reasons

    def recorded_selection(items, cap, *args, **kwargs):
        ordered = sorted(items, key=local.ev._cost_key)
        if cap == 4:
            archive = next(remaining)["candidates"]
            assert set(archive) == {r.expression_id for r in ordered}
            return [r for r in ordered if archive[r.expression_id]["selected"]], archive
        assert cap == 15
        return ordered, {}

    monkeypatch.setattr(local.ev, "_training_evaluate", recorded_evaluation)
    monkeypatch.setattr(g.cf, "training_parameter_stability", recorded_parameter)
    monkeypatch.setattr(g.cf, "parameter_admission", recorded_admission)
    monkeypatch.setattr(research, "select_quality_diverse", recorded_selection)
    cfg = local.config_for(46400, local.read_design(PLAN)["groups"][0])
    out = tmp_path / "a"
    replay = local.run_arm(out, data, cfg, "A", {})
    for name in ("proposal_channels.jsonl", "attempts.jsonl", "children.jsonl", "lineage.jsonl", "tournaments.jsonl"):
        assert (out / name).read_bytes() == (folder / name).read_bytes(), name
    projected = lambda rows: [{k: v for k, v in r.items() if k != "input_sha256"} for r in rows]
    assert projected(g.lines(out / "account_calls.jsonl")) == projected(archived_calls)
    assert replay["nominee"].expression_id == "f1746e882cedff46c2e4788a7d3be7c00cdb39d2b3a87053d1d18384e1c0cb25"
    assert replay["billing"]["standalone_T_calls"] == 64


@pytest.mark.parametrize("group_index", [0,1])
def test_zero_return_pair_reuses_initial_calls_and_freezes_before_pv(tmp_path, monkeypatch, no_returns, group_index):
    data, actual, _, _ = no_returns
    design = local.read_design(PLAN)
    group = design["groups"][group_index]
    cfg = local.config_for(46400, group)
    checked = set()

    def bare_behavior(result, panel, target):
        # No prices or returns exist in this fixture.
        normalized = {"initial": "initial", "child": "genetic_child", "scheduled_immigrant": "immigrant",
                      "random_fill": "random_fill"}
        return [{"candidate_id": r["candidate_id"], "source": normalized[r["source"]],
                 "initial": r["generation"] == 0, "strict": False, "new_strict": False,
                 "proxy": False, "base_complete_at": result["base"][r["candidate_id"]]["complete_at"]}
                for r in result["raw"]]

    def future(seed, scenario, config, counter):
        frozen = local.ga.read_verified_manifest(tmp_path / "T_frozen.json")
        assert frozen["group"] == group["name"] and set(frozen["nominees"]) == set(local.ROUTES)

        def evaluate(c, pool):
            assert c.expression_id not in checked
            checked.add(c.expression_id)
            for phase in ("P", "V", "V"):
                counter.invoke("pv_natural", phase, lambda: None)
            return {"accepted": True, "promotion": {"passed": True}}

        return evaluate, {}

    monkeypatch.setattr(local.ga, "truth_panel", lambda *args: None)
    monkeypatch.setattr(local.g, "behavior_rows", bare_behavior)
    monkeypatch.setattr(local.ga, "future_evaluator", future)
    out = local.evaluate_pair(tmp_path, data, cfg, group["name"], 46400, design)
    a, l = (out["arms"][arm] for arm in local.REAL_ARMS)
    assert out["common_call_cutoff"] == min(a["standalone_T_calls"], l["standalone_T_calls"])
    assert out["initial_standalone_T"] == l["reused_T_calls"] == 12
    assert a["actual_T_calls"] + l["actual_T_calls"] == actual.total()
    assert out["initial_reference_additional_T"] == 0
    assert all(r["standalone_T_calls"] <= 64 for r in (a,l))
    assert len(local.g.lines(tmp_path / "PV_calls.jsonl")) == 3 * len(checked) <= 9
    assert out["routes"]["initial"]["nominee"]


def test_batch_tables_keep_task_routes_and_independent_calls_separate(tmp_path):
    spec = local.read_design(PLAN)
    spec["budget"]["formal_worlds"] = 2
    metrics = dict(strict_nomination=False, proxy_nomination=False, P_pass=False,
                   PV_pass=False, strict_PV=False, proxy_PV=False)
    rows = []
    for group in spec["groups"]:
        name = group["name"]
        seed = group["inclusive_seeds"][0]
        first = dict(source="immigrant" if name == "near" else "local_child", candidate_id=name)
        rows.append(dict(group=name, seed=seed, status="complete", common_call_cutoff=50,
                         initial_standalone_T=12, initial_reference_additional_T=0,
                         T_charges={"A": {"independent": 50, "actual": 50},
                                    "L": {"independent": 60, "actual": 48}},
                         PV_charges={"P": 1,"V": 2},
                         arms={"A": {"common_cutoff_hit": name == "near", "first_strict_at_common": first},
                               "L": {"common_cutoff_hit": name == "far"}},
                         routes={route: dict(metrics, nominee=f"{route}-{name}", source="initial" if route == "initial"
                                             else "local_child" if route == "L" else "genetic_child")
                                 for route in local.ROUTES}))
    finished = local.summarize_batch(tmp_path, spec, rows)
    assert finished["actual_T"] == 196
    assert finished["actual_PV"] == 6
    for row in rows:
        group = row["group"]
        text = (tmp_path / f"{group}_worlds.csv").read_text()
        assert "initial_nominee" in text and "L_independent_T,L_actual_T" in text
        assert f"initial-{group}" in text
        assert local.g.lines(tmp_path / f"{group}_worlds.jsonl") == [row]
    assert finished["groups"]["near"]["strict_generation_A_minus_L"]["new_only"] == 1
    assert finished["groups"]["far"]["strict_generation_A_minus_L"]["old_only"] == 1
