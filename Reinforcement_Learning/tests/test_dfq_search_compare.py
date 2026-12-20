import json
from types import SimpleNamespace

import pandas as pd
import pytest

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_generalization.mechanisms import MechanismGrammar
from Reinforcement_Learning.dfq_search_compare import compare
from Reinforcement_Learning.grammar import Node


def test_preregistration_is_immutable(tmp_path):
    design = compare.freeze(tmp_path)
    assert design["actions_per_arm"] == 1536
    assert design["task_block_actions"] == 32
    compare.freeze(tmp_path)
    path = tmp_path / "prereg.json"
    body = json.loads(path.read_text())
    body["actions_per_seed"] = 1024
    path.write_text(json.dumps(body))
    with pytest.raises(RuntimeError, match="registration changed"):
        compare.freeze(tmp_path)


def test_representatives_dedup_directed_targets_without_cumulative_duplication():
    rows = [
        {"reason": "ok", "directed_target": "a" * 64, "direction": 1, "reward": .1,
         "seed": 41, "event_id": 1, "key": "k1", "formula": "f1", "family": "funding"},
        {"reason": "ok", "directed_target": "a" * 64, "direction": 1, "reward": .2,
         "seed": 42, "event_id": 2, "key": "k2", "formula": "f2", "family": "funding"},
        {"reason": "ok", "directed_target": "b" * 64, "direction": -1, "reward": .0,
         "seed": 41, "event_id": 3, "key": "k3", "formula": "f3", "family": "funding"},
        {"reason": "coverage", "formula": "not_admitted"},
    ]
    bodies = [{"arm": "cross_time_ppo", "seed": 41, "rows": rows},
              {"arm": "matched_random", "seed": 41, "rows": []},
              {"arm": "mechanism_random", "seed": 41, "rows": []}]
    candidates, counts = compare._representatives(bodies)
    assert len(candidates) == 2
    assert candidates[0]["formula"] == "f2"
    assert candidates[0]["duplicate_members"] == 2
    assert counts["cross_time_ppo"]["behavior_candidates"] == 3
    assert counts["cross_time_ppo"]["independent_behavior_families"] == 2
    assert counts["cross_time_ppo"]["duplicate_candidates"] == 1


def test_summary_uses_frozen_time_pass_rule_and_action_denominator():
    candidates = [
        {"candidate_id": "p1", "arm": "cross_time_ppo"},
        {"candidate_id": "p2", "arm": "cross_time_ppo"},
    ]
    forward = {start: {"p1": 1., "p2": -1.} for start, _ in compare.FOLDS}
    forward[compare.FOLDS[0][0]]["p1"] = -1.
    bodies = [{"arm": arm, "summary": {"cpu_seconds": 36.}} for arm in compare.ARMS]
    frozen = {"candidates": candidates, "counts": {arm: {} for arm in compare.ARMS}}
    frame, arms = compare._summarize(frozen, forward, bodies)
    assert frame.set_index("candidate_id").loc["p1", "time_pass"]
    assert not frame.set_index("candidate_id").loc["p2", "time_pass"]
    assert arms["cross_time_ppo"]["time_pass_families"] == 1
    assert arms["cross_time_ppo"]["discovery_rate"] == .5
    assert arms["cross_time_ppo"]["families_per_cpu_hour"] == 200.
    assert arms["matched_random"]["discovery_rate"] is None


def test_forward_fold_resumes_only_pending_candidates(tmp_path, monkeypatch):
    frozen = {"candidates": [
        {"candidate_id": "done", "formula": "funding", "direction": 1},
        {"candidate_id": "pending", "formula": "Neg(funding)", "direction": -1},
    ]}
    (tmp_path / "search_frozen.json").write_text("{}")
    search_sha256 = runner.digest(tmp_path / "search_frozen.json")
    (tmp_path / "forward_progress_2025-01-01.json").write_text(json.dumps({
        "start": "2025-01-01", "end": "2025-03-31", "search_sha256": search_sha256,
        "results": {"done": 1.}, "completed": ["done"]}))
    calls = []

    class Grammar:
        def parse_formula(self, formula):
            return Node(formula)

    market = SimpleNamespace(config={}, evaluator=lambda node: pd.DataFrame({"weight": [1.]}))

    class Account:
        def __init__(self, market, start, end):
            pass

        def targets(self, raw):
            return raw

        def run(self, targets):
            calls.append("pending")
            return pd.DataFrame({"net_bp": [2.]})

    monkeypatch.setattr(compare.common, "stage", lambda *args, **kwargs: market)
    monkeypatch.setattr(compare.common, "Account", Account)
    monkeypatch.setattr(compare.runner, "make_grammar", lambda config: Grammar())
    result = compare._forward_fold(tmp_path, frozen, "2025-01-01", "2025-03-31")
    assert calls == ["pending"]
    assert result == {"done": 1., "pending": 2.}


def test_search_freeze_reads_event_files_from_search_directory(tmp_path):
    (tmp_path / "prereg.json").write_text("{}")
    search = tmp_path / "search"
    search.mkdir()
    bodies = []
    for arm in compare.ARMS:
        path = search / f"{arm}_41.json"
        path.write_text("{}")
        bodies.append({"arm": arm, "seed": 41, "rows": []})
    frozen = compare._freeze_search(tmp_path, bodies)
    assert frozen["forward_opened"] is False
    assert set(frozen["event_sha256"]) == {f"{arm}_41" for arm in compare.ARMS}


def test_registration_history_includes_explicit_amendment_ancestors(tmp_path):
    (tmp_path / "prereg.json").write_text("{}")
    current = runner.digest(tmp_path / "prereg.json")
    (tmp_path / "display_amendment.json").write_text(json.dumps({"previous_prereg_sha256": "old-hash"}))
    assert compare._registration_hashes(tmp_path) == {current, "old-hash"}
