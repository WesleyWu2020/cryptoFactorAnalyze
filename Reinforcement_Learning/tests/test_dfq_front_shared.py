import pandas as pd
import numpy as np

from Reinforcement_Learning.dfq_bucket_shared.objective import bucket_signature
from Reinforcement_Learning.dfq_net_consensus.objective import NetConsensusScorer
from Reinforcement_Learning.dfq_robustness import hybrid
from Reinforcement_Learning.dfq_improvements.structured import StructuredEnv, StructuredGrammar
from Reinforcement_Learning.grammar import Grammar


class Temporal:
    def evaluate(self, node, *, full=False):
        if not full:
            return {"reward": .2, "status": "ok", "folds": []}
        return {"reward": .3, "status": "ok", "components": {"n": 1.},
                "folds": [{"net_bp": 1.}, {"net_bp": 2.}, {"net_bp": -1.}]}

    def behavior(self, node):
        return {"overlap": .2, "turnover": .1,
                "targets": pd.DataFrame({"BTCUSDT": [1.]}, index=[pd.Timestamp("2025-01-01")])}

    def final_direction(self, node):
        return {"direction": 1}


def test_scorer_accepts_bucket_signature_without_changing_default_contract():
    node = Grammar(feature_set="ext_v1").parse_formula("TsMean(close, 10)")
    signature = bucket_signature(node)
    scorer = NetConsensusScorer(Temporal(), prior={signature: {
        "net_evaluated_seed_count": 0, "net_positive_seed_count": 0, "bonus": .1}},
        seed=46, phase="phase2", signature_function=bucket_signature)
    result = scorer.evaluate(node)
    assert result["consensus"]["signature"] == signature
    assert result["consensus"]["bonus"] == .1
    assert result["reward"] == .4


def test_shared_seed_enters_archive_without_charging_action_budget(monkeypatch):
    class Env:
        def __init__(self, grammar, pool, emit=None, schedule=None):
            self.pool = pool
            self.token_steps = 0

    def rollout(env, rng, count, obs=None):
        env.token_steps = count
        env.pool.family = "unrestricted"
        env.pool.template = "free"
        return {}

    monkeypatch.setattr(hybrid, "random_rollout", rollout)
    node = Grammar(feature_set="ext_v1").parse_formula("Rank(ret1)")
    search, summary = hybrid.run_seed(
        lambda: Grammar(feature_set="ext_v1"), Env, Temporal(), {}, 41,
        learned=False, budget={"random": 1}, seed_nodes=[node])
    assert summary["actions"] == {"random": 1}
    assert summary["seed_proposals"] == 1
    assert summary["family_actions"] == {"unrestricted": 1}
    assert search.rows[0]["source"] == "shared_bank"
    assert search.rows[0]["action_count"] is None
    assert [item.node for item in search.archive.members()] == [node]


def test_frozen_central_policy_resets_buffer_and_never_trains(monkeypatch):
    class Buffer:
        resets = 0
        def reset(self):
            self.resets += 1

    class Model:
        def __init__(self):
            self.rollout_buffer = Buffer()
            self.calls = 0
            self.env = None
        def set_env(self, env, force_reset):
            assert force_reset
            self.env = env
        def set_random_seed(self, seed):
            self.random_seed = seed
        def predict(self, observation, action_masks, deterministic):
            assert not deterministic
            self.calls += 1
            return int(np.flatnonzero(action_masks)[0]), None

    monkeypatch.setattr(hybrid, "parameter_hash", lambda model: "frozen-hash")
    def forbidden(*args):
        raise AssertionError("frozen policy must not train")
    monkeypatch.setattr(hybrid, "learn_rollout", forbidden)
    monkeypatch.setattr(hybrid, "build_model", forbidden)
    model = Model()
    search, summary, returned = hybrid.run_seed(
        lambda: StructuredGrammar(8, 10, "ext_v1", depth=5, history=120),
        StructuredEnv, Temporal(), {"ppo": {"n_steps": 2, "batch_size": 1}}, 46,
        learned=True, mode="global", budget={"policy": 2}, policy_model=model,
        train_policy=False, return_model=True)
    assert returned is model and model.calls == 2
    assert model.random_seed == 46
    assert model.rollout_buffer.resets == 1
    assert summary["actions"] == {"policy": 2}
    assert summary["updates"] == 0 and summary["policy_tail"] == 2
    assert summary["initial_parameter_sha256"] == summary["final_parameter_sha256"] == "frozen-hash"
    assert not summary["train_policy"]
