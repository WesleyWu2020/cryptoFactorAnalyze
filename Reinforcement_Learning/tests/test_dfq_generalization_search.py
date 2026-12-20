import pandas as pd

from Reinforcement_Learning.dfq_generalization.audit import _search_behavior, finalize
from Reinforcement_Learning.dfq_generalization.mechanisms import MechanismGrammar, MechanismScheduler
from Reinforcement_Learning.dfq_generalization.search_smoke import MechanismEnv
from Reinforcement_Learning.dfq_robustness.hybrid import Search, run_seed
from Reinforcement_Learning.grammar import Node


class Scorer:
    fast = True

    def evaluate(self, node, full=None):
        return {"reward": 0., "status": "ok"}

    def behavior(self, node):
        return None

    def final_direction(self, node):
        return {"direction": 1}


def test_mechanism_rollout_has_no_empty_mask_and_emits_only_valid_candidates():
    scheduler = MechanismScheduler("structured", 41)
    environments = []

    def environment(grammar, pool, emit=None, schedule=None):
        env = MechanismEnv(grammar, pool, emit, schedule, scheduler)
        environments.append(env)
        return env

    config = {"steps": 512, "window_copies": 10, "ppo": {"n_steps": 64, "batch_size": 16}}
    search, summary = run_seed(
        lambda: MechanismGrammar(max_tokens=16, window_copies=10, feature_set="ext_v1",
                                 depth=4, history=120),
        environment, Scorer(), config, 42, learned=False, mode="global", budget={"random": 512})
    assert summary["actions"] == {"random": 512}
    assert search.rows
    assert sum(len(env.rejections) for env in environments) > 0
    accepted = {row["formula"] for row in search.rows}
    rejected = {rejection["formula"] for env in environments for rejection in env.rejections}
    assert accepted.isdisjoint(rejected)


def test_long_history_candidate_is_scored_without_entering_archive():
    class BehaviorScorer(Scorer):
        def behavior(self, node):
            return {"overlap": .5, "turnover": .5,
                    "targets": pd.DataFrame([[.5, -.5]], index=[pd.Timestamp("2024-01-01")],
                                            columns=["BTCUSDT", "ETHUSDT"])}

    search = Search(None, BehaviorScorer(), 42)
    row = search.propose(Node("TsMean", (Node("funding"), 122)), "funding", "free", "random")
    assert row["reason"] == "ok"
    assert row["archive_status"] == "behavior_bounds"
    assert "cell" not in row
    assert not search.qualified
    assert not search.archive.cells


def test_search_behavior_deduplicates_directed_target_identities(tmp_path):
    import json
    rows = [{"target_class": "a"}, {"target_class": "a"}, {"target_class": "b"},
            {"reason": "task_unavailable"}]
    (tmp_path / "cross_time_ppo_events.json").write_text(json.dumps(rows))
    result = _search_behavior(tmp_path)["cross_time_ppo"]
    assert result["completed_candidates"] == 4
    assert result["behavior_evaluated"] == 3
    assert result["independent_exact_target_families"] == 2
    assert result["duplicate_candidates"] == 1


def test_finalize_collects_search_and_only_registers_forward_protocol(tmp_path):
    import json
    out, search = tmp_path / "main", tmp_path / "search"
    out.mkdir()
    search.mkdir()
    (out / "candidate_bank.json").write_text(json.dumps({"bank": {}}))
    pd.DataFrame([{"fold": "2025-07-01", "candidate": "a", "family_members": 9,
                   "forward_net_bp": 1.}]).to_csv(out / "reward_scores.csv", index=False)
    metric = {"folds": 1, "spearman_mean": 1., "spearman_positive_folds": 1,
              "top_uplift_bp_mean": 1., "top_positive_share_mean": 1.}
    methods = {"R0_raw_ic": metric, "R1_residual_ic": metric, "R2_time_median_ic": metric,
               "R3_time_median_net": metric, "R4_parameter_q25_net": metric,
               "R5_regime_q25_net": metric, "R6_robust_composite": metric}
    (out / "reward_audit.json").write_text(json.dumps({"folds": {}, "methods": methods}))
    summary = {"cross_time_ppo": {"updates": 1, "initial_parameter_sha256": "a",
                                  "final_parameter_sha256": "b"},
               "ppo_completed_candidates": 1, "random_completed_candidates": 1,
               "mechanism_completed_candidates": 1, "mechanism_constraint_rejections": 1}
    (search / "search_smoke.json").write_text(json.dumps(summary))
    (search / "cross_time_ppo_events.json").write_text(json.dumps([{"target_class": "x"}]))
    finalize(out, search)
    protocol = json.loads((out / "forward_protocol.json").read_text())
    assert protocol["status"] == "registered_only_not_executed"
    assert (out / "search_smoke.json").exists()
    assert "不能估计 PPO 相对随机的有效率" in (out / "REPORT.md").read_text()


def test_random_rollout_callback_runs_before_each_32_action_block():
    scheduler = MechanismScheduler("structured", 41)
    calls = []

    def environment(grammar, pool, emit=None, schedule=None):
        return MechanismEnv(grammar, pool, emit, schedule, scheduler)

    config = {"steps": 64, "window_copies": 10, "ppo": {"n_steps": 32, "batch_size": 16}}
    _, summary = run_seed(
        lambda: MechanismGrammar(max_tokens=16, window_copies=10, feature_set="ext_v1",
                                 depth=4, history=120),
        environment, Scorer(), config, 42, learned=False, mode="global", budget={"random": 64},
        random_rollout_callback=lambda: calls.append(len(calls) + 1))
    assert summary["actions"] == {"random": 64}
    assert calls == [1, 2]
