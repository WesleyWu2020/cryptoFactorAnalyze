"""DFQ v3 regressions: residual reward, 2024-only fit, penalty scale.

These tests are the contract for the three things the v3 round changes:

1. the reward is the candidate's *residual* information and a near-duplicate of
   the anchors earns exactly zero;
2. the anchored replay fits on the fit window only — it cannot construct a
   scoring panel, so no 2025 label can reach a weight;
3. the incomplete-episode penalty lives on the reward's own scale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_v3 import anchor_replay, reward as R
from Reinforcement_Learning.dfq_v3.env3 import PenaltyEnv, make_env
from Reinforcement_Learning.grammar import Grammar


# --- residual reward ------------------------------------------------------

def _panels(days=60, coins=40, seed=0):
    rng = np.random.default_rng(seed)
    anchors = [rng.normal(size=(days, coins)) for _ in range(5)]
    labels = 0.02 * anchors[0] + 0.01 * anchors[1] + rng.normal(scale=1.0, size=(days, coins))
    eligible = np.ones((days, coins), dtype=bool)
    return anchors, labels, eligible, rng


def test_anchor_span_pays_zero_not_rounding_noise():
    anchors, labels, eligible, _ = _panels()
    duplicate = 0.5 * anchors[0] + 0.018 * anchors[1]
    result = R.residual_reward(duplicate, anchors, labels, eligible)
    assert result["basis"] == "residual_negligible"
    assert result["reward"] == 0.0


def test_anchor_component_does_not_change_the_reward():
    anchors, labels, eligible, rng = _panels(seed=1)
    truth = rng.normal(size=labels.shape)
    with_anchor = 0.7 * anchors[0] - 0.3 * anchors[3] + truth
    plain = R.residual_reward(truth, anchors, labels, eligible)
    mixed = R.residual_reward(with_anchor, anchors, labels, eligible)
    assert plain["basis"] == mixed["basis"] == "residual_z"
    assert mixed["reward"] == pytest.approx(plain["reward"], rel=1e-8, abs=1e-8)


def test_residual_reward_scales_with_real_information():
    anchors, labels, eligible, rng = _panels(seed=2)
    truth = rng.normal(size=labels.shape)
    informed = R.residual_reward(truth, anchors, labels + 0.9 * truth, eligible)
    noise = R.residual_reward(rng.normal(size=labels.shape), anchors, labels, eligible)
    assert informed["reward"] > 1.5
    assert abs(noise["reward"]) < 0.8
    assert informed["reward"] > 3 * abs(noise["reward"])


def test_sparse_days_are_excluded_not_zero_filled():
    anchors, labels, eligible, rng = _panels(seed=3)
    sparse = eligible.copy()
    sparse[:20] = False          # every day below min_coins
    sparse[:20, :3] = True       # three names only
    result = R.residual_reward(rng.normal(size=labels.shape), anchors, labels, sparse)
    assert result["components"]["min_coins_days"] >= 20
    assert result["components"]["valid_days"] <= labels.shape[0] - 20


def test_rank_deficient_days_are_counted():
    anchors, labels, eligible, rng = _panels(seed=4)
    flat = [a * 0 for a in anchors]           # every anchor has zero variance
    result = R.residual_reward(rng.normal(size=labels.shape), flat, labels, eligible)
    assert result["components"]["rank_deficient_days"] == labels.shape[0]


def test_block_se_matches_the_definition():
    values = np.arange(100, dtype=float) % 7
    se, blocks = R.block_se(values, 5)
    means = values.reshape(20, 5).mean(axis=1)
    assert blocks == 20
    assert se == pytest.approx(means.std(ddof=1) / np.sqrt(20))


def test_se_floor_stops_a_quiet_window_from_exploding():
    # 0.0005 mean IC, essentially no dispersion: raw z would be enormous.
    days, coins = 60, 40
    rng = np.random.default_rng(7)
    anchors = [rng.normal(size=(days, coins)) for _ in range(5)]
    truth = rng.normal(size=(days, coins))
    labels = truth * 1e-3
    result = R.residual_reward(truth, anchors, labels, np.ones((days, coins), dtype=bool))
    assert result["components"]["se_used"] == pytest.approx(R.DEFAULTS["se_floor"])
    assert abs(result["reward"]) <= R.DEFAULTS["clip"]


def test_penalty_is_on_the_reward_scale():
    variant = {"residual_penalty": 3.0}
    grammar = Grammar(20, 10)
    env = make_env(variant, grammar, pool=_NullPool())
    assert isinstance(env, PenaltyEnv)
    assert env.penalty == -3.0


class _NullPool:
    def propose(self, node):          # pragma: no cover - not reached here
        return {"reward": 0.0, "reason": "accepted"}


# --- fit/score separation -------------------------------------------------

class _StubPool:
    """Minimal pool that records which stage it was given and the labels it saw."""

    def __init__(self, stage, variant):
        self.stage = stage
        self.weights = np.zeros(0)
        self.saw_labels = []

    def propose(self, node, seed_name=None):
        self.saw_labels.append(float(np.nansum(np.abs(self.stage.labels.to_numpy()))))
        self.weights = np.append(self.weights, 0.1)
        return {"reason": "accepted", "formula": node.formula()}

    def freeze(self):
        return [{"name": f"m{i}", "formula": f"f{i}"} for i in range(len(self.weights))]


def test_fit_snapshots_never_builds_a_scoring_stage(monkeypatch):
    seen: list[str] = []

    class FakeStage:
        name = "fit"
        labels = pd.DataFrame(np.ones((3, 4)))

    def fake_stage_for(variant, data, name, window, **kwargs):
        seen.append(name)
        return FakeStage()

    monkeypatch.setattr(anchor_replay.windows, "stage_for", fake_stage_for)
    monkeypatch.setattr(anchor_replay, "grammar2", _FakeGrammar())
    monkeypatch.setitem(anchor_replay.__dict__, "fit_snapshots",
                        anchor_replay.fit_snapshots)  # keep the original binding
    import Reinforcement_Learning.dfq_v3.run3 as run3

    monkeypatch.setattr(run3, "init_pool", lambda pool, grammar: [pool.propose(n) for n in grammar.nodes()])
    out = anchor_replay.fit_snapshots({"folds": []}, "unused", ("2024-01-01", "2024-06-30"), [],
                                      [1024], pool_factory=_StubPool)
    assert seen == ["fit"]
    assert out["snapshots"][1024]["imputed"] is True


def test_snapshot_weights_survive_any_scoring_input():
    snapshots = {1024: {"weights": {"a": 0.3, "b": -0.1}, "order": ["a", "b"]}}
    archived = {1024: [{"name": "a", "formula": "fa", "weight": 9.9},
                      {"name": "b", "formula": "fb", "weight": 9.9}]}
    before = {k: dict(v["weights"]) for k, v in snapshots.items()}

    class Cache:
        def ic(self, members):
            return sum(m["weight"] for m in members)

    rows = anchor_replay.score_snapshots(Cache(), snapshots, archived)
    assert rows[0]["status"] == "ok"
    assert snapshots == {1024: {**snapshots[1024], "weights": before[1024]}}


def test_missing_member_is_reported_not_approximated():
    snapshots = {1024: {"weights": {"a": 0.3}, "order": ["a"]}}
    archived = {1024: [{"name": "a", "formula": "fa"}, {"name": "zzz", "formula": "fz"}]}

    class Cache:
        def ic(self, members):  # pragma: no cover - must not be called
            raise AssertionError("unreconstructable rows must not be scored")

    rows = anchor_replay.score_snapshots(Cache(), snapshots, archived)
    assert rows[0]["status"] == "unreconstructable"
    assert "fz" in rows[0]["reason"]


class _FakeGrammar:
    def nodes(self):
        return []

    def make_grammar(self, variant):
        return self

    def parse_formula(self, formula):      # pragma: no cover - stub pools only
        return None


# --- gate integrity -------------------------------------------------------

def test_gate_digest_detects_tampering(tmp_path):
    from Reinforcement_Learning.dfq_v3.acceptance import sha256_file

    gate = tmp_path / "gate.json"
    gate.write_text('{"V2": 0.0000}')
    before, size = sha256_file(gate), gate.stat().st_size
    # Same byte length, different threshold: the v2 bug (recording .st_size)
    # would call these two files identical.
    gate.write_text('{"V2": -1.000}')
    assert gate.stat().st_size == size
    assert sha256_file(gate) != before


def test_gate_digest_is_not_the_file_size():
    from Reinforcement_Learning.dfq_v3.acceptance import sha256_file

    path = Path("Reinforcement_Learning/runs/dfq_v3_2026-12-09/residual_anchor/gate.json")
    if not path.exists():
        pytest.skip("frozen gate not present")
    digest = sha256_file(path)
    assert digest != str(path.stat().st_size)
    assert len(digest) == 64


def test_failed_check_keeps_the_test_window_sealed():
    from Reinforcement_Learning.dfq_v3.prereg import decide

    paired = {"dfq-random": {"mean_daily": -5e-5, "block_low": -2.1e-4},
              "dfq-initial": {"mean_daily": 6.4e-5, "block_low": -5.9e-5}}
    verdict = decide(paired, {"1024": 0.0093, "4096": 0.0092})
    assert verdict["checks"]["V1_no_budget_degradation"]["pass"] is True
    assert verdict["checks"]["V2_beats_random"]["pass"] is False
    assert verdict["checks"]["V4_economic_floor"]["pass"] is False
    assert verdict["all_pass"] is False
    assert "sealed" in verdict["verdict"]


def test_evaluate_refuses_any_window_but_the_confirmation_set(tmp_path):
    from Reinforcement_Learning.dfq_v3 import acceptance

    with pytest.raises(RuntimeError, match="confirmation window"):
        acceptance.evaluate(tmp_path, tmp_path / "d.h5", "test", tmp_path / "out")
