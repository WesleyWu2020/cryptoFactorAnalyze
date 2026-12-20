import copy

import numpy as np
import pandas as pd
import pytest
import torch

from Reinforcement_Learning.grammar import Evaluator, Grammar, Node, RAW_FIELDS
from Reinforcement_Learning.market import audit_ic, aggregate_values
from Reinforcement_Learning.pool import Pool, adam_weights, loss_terms, normalize
from Reinforcement_Learning.ppo import FormulaEnv, build_model, learn_rollout, parameter_hash, random_rollout


def panel(rows, columns=None):
    return pd.DataFrame(rows, index=pd.date_range("2024-01-01", periods=len(rows)),
                        columns=columns or list("abcd"))


def tiny_pool(capacity=2, steps=1000):
    x = np.array([-1, -1, 1, 1])
    y = np.array([-1, 1, -1, 1])
    z = np.array([-1, 1, 1, -1])
    labels = panel([0.8 * x + 0.6 * y] * 3)
    eligible = pd.DataFrame(True, index=labels.index, columns=labels.columns)
    values = {
        "Abs(open)": panel([x] * 3),
        "Abs(close)": panel([y] * 3),
        "Abs(low)": panel([z] * 3),
        "Neg(open)": panel([-x] * 3),
        "Abs(high)": panel([[0.0] * 4] * 3),
    }
    g = Grammar()
    config = {"capacity": capacity, "adam_steps": steps, "learning_rate": 0.01,
              "l1_scaled": 0.1, "correlation_limit": 0.99, "construction": "refit"}
    return Pool(lambda n: values[n.formula()], eligible, labels, np.arange(3), config, 1), g


def test_rpn_aliases_roundtrip_and_legality():
    g = Grammar()
    formula = "Rank(TsCorr(close, TsMean(volume, 10), 20))"
    n = g.parse_formula(formula)
    assert n.formula() == formula
    assert g.parse_rpn(("BEG", "close", "volume", "10@9", "TsMean", "20@10", "TsCorr", "Rank", "SEP")) == n
    stack = []
    assert sum(g.mask(stack)) == 14
    g.push(stack, g.action_ids["close"])
    assert g.mask(stack)[0]
    assert sum(g.mask(stack)[g.action_ids[f"20@{i}"]] for i in range(1, 11)) == 10
    g.push(stack, g.action_ids["20@1"])
    assert not g.mask(stack)[g.action_ids["volume"]]
    assert not g.mask(stack)[g.action_ids["10@1"]]
    assert not g.mask(stack)[g.action_ids["TsCorr"]]
    assert not g.mask(stack)[g.action_ids["Add"]]
    assert g.mask(stack)[g.action_ids["TsMean"]]
    assert not g.mask(stack)[0]


@pytest.mark.parametrize("formula", ["add(open, 1)", "Add(open, 5)", "TsMean(open, 1)",
                                     "TsMean(20, open)", "TsCorr(open, 20, close)", "Rank(open, close)"])
def test_formula_rejects_arbitrary_constants_and_incorrect_arity(formula):
    with pytest.raises(ValueError):
        Grammar().parse_formula(formula)


def test_env_mid_length_and_terminal():
    p, g = tiny_pool()
    e = FormulaEnv(Grammar(max_tokens=3), p)
    e.reset()
    assert e.step(e.grammar.action_ids["open"])[1:4] == (0.0, False, False)
    assert e.step(e.grammar.action_ids["close"])[1:4] == (0.0, False, False)
    assert e.step(e.grammar.action_ids["low"])[1:4] == (-1.0, True, False)
    e.reset()
    with pytest.raises(ValueError):
        e.step(0)
    e.step(e.grammar.action_ids["open"])
    assert e.step(0)[4]["reason"] == "single_feature"
    e.reset()
    e.step(e.grammar.action_ids["open"])
    e.step(e.grammar.action_ids["Abs"])
    result = e.step(0)
    assert result[1] == pytest.approx(0.8) and result[2:4] == (True, False)
    assert result[4]["end"] == "sep"
    e = FormulaEnv(Grammar(max_tokens=2), p)
    e.reset()
    e.step(e.grammar.action_ids["open"])
    assert e.step(e.grammar.action_ids["Abs"])[4]["end"] == "length"


def test_loss_adam_eviction_and_actual_combo_reward():
    p, g = tiny_pool()
    w, ic, corr = np.array([0.4, -0.2]), np.array([0.5, -0.3]), np.array([[1, -0.25], [-0.25, 1]])
    terms = loss_terms(w, ic, corr, n=2, l1_scaled=0.1)
    assert terms == pytest.approx(dict(constant=0.5, linear_ic=-0.26, absolute_correlation=0.12,
                                       signed_quadratic=0.06, l1=0.03))
    t = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    tc = torch.tensor(corr, dtype=torch.float64)
    optimizer = torch.optim.Adam([t], lr=0.01)
    for _ in range(20):
        optimizer.zero_grad()
        loss = ((1 - 2 * t.dot(torch.tensor(ic)) + t.abs().dot(tc.abs() @ t.abs())
                 + 0.5 * t.dot(tc @ t)) + 0.1 * t.abs().sum()) / 2
        loss.backward()
        optimizer.step()
    np.testing.assert_allclose(adam_weights(w, ic, corr, 2, steps=20, learning_rate=0.01, l1_scaled=0.1),
                               t.detach().numpy(), atol=1e-14)
    def propose(formula):
        return p.propose(g.parse_formula(formula))
    assert propose("open")["reason"] == "single_feature"
    assert propose("Add(Rank(Rank(open)), close)")["reason"] == "repeated_unary_cross_section"
    assert propose("Abs(high)")["reason"] == "ic_unavailable"
    assert propose("Abs(open)")["reward"] == pytest.approx(0.8)
    rejected = propose("Neg(open)")
    assert rejected["reason"] == "correlation_rejection" and rejected["reward"] == 0
    second = propose("Abs(close)")
    expected = (1.5 * 0.8 + 1.1 * 0.6) / np.sqrt(1.5**2 + 1.1**2)
    np.testing.assert_allclose(p.weights, np.array([1.5, 1.1]) / 3, atol=1e-10)
    assert second["reward"] == pytest.approx(expected)
    assert second["delta_combination_train_pearson_ic"] == pytest.approx(expected - 0.8)
    assert second["reward"] != pytest.approx(p.weights @ np.array([0.8, 0.6]))
    event = propose("Abs(low)")
    assert event["reason"] == "candidate_evicted" and event["evicted_formula"] == "Abs(low)"
    assert event["evicted_weight"] == 0
    assert event["reward"] == pytest.approx(expected)
    assert p.corr.shape == (2, 2)


def test_rank_pearson_masks_and_cutoff():
    rng = np.random.default_rng(9)
    fields = {name: panel(rng.uniform(1, 10, (30, 4))) for name in RAW_FIELDS}
    eligible = fields["open"] > 2
    eligible.iloc[:10, 0] = False
    f = Grammar().parse_formula("Rank(TsMean(close, 5))")
    a = Evaluator(fields, eligible)
    raw = a(f)
    normalized = pd.DataFrame(normalize(raw.to_numpy(), eligible.to_numpy(), fill=True),
                              index=raw.index, columns=raw.columns)
    assert normalized.isna().equals(~eligible)
    labels = fields["close"].round().where(eligible)
    labels.iloc[15:17, -1] = np.nan
    audit = audit_ic(normalized, labels)
    assert audit["n_dates"] > 0 and audit["na_dates"] > 0
    b = Evaluator({k: v.iloc[:22] for k, v in fields.items()}, eligible.iloc[:22])
    frozen = [[{"rpn": f.rpn(), "formula": f.formula(), "ast": f.record(), "weight": -0.5}]]
    pd.testing.assert_frame_equal(aggregate_values(a, frozen, Grammar()).iloc[:22],
                                  aggregate_values(b, frozen, Grammar()))
    other = Grammar().parse_formula("TsPct(close, 5)")
    mix = [*frozen, [{"rpn": other.rpn(), "formula": other.formula(),
                      "ast": other.record(), "weight": 0.25}]]
    pd.testing.assert_frame_equal(aggregate_values(a, mix, Grammar()),
                                  (aggregate_values(a, [mix[0]], Grammar()) +
                                   aggregate_values(a, [mix[1]], Grammar())) / 2)


def test_sb3_reuses_sampled_mask_for_log_probability_and_updates():
    class DummyPool:
        def propose(self, node):
            return {"formula": node.formula(), "reward": 0.3 if node.args else 0.0}

    g = Grammar(max_tokens=7)
    env = FormulaEnv(g, DummyPool())
    config = {"torch_threads": 1, "steps": 32, "transformer": dict(
        layers=1, d_model=16, heads=2, ffn=32, dropout=0.0),
              "ppo": dict(n_steps=32, n_epochs=1, batch_size=16)}
    model = build_model(env, config, 41)
    saved = copy.deepcopy(model.policy.state_dict())
    initial = parameter_hash(model)
    learn_rollout(model, 32, 16)
    assert parameter_hash(model) != initial
    assert model.num_timesteps == 32
    trained = copy.deepcopy(model.policy.state_dict())
    model.policy.load_state_dict(saved)
    model.policy.set_training_mode(False)
    for batch in model.rollout_buffer.get(16):
        a = batch.actions.long().flatten()
        row = torch.arange(len(a))
        assert batch.action_masks[row, a].all()
        with torch.no_grad():
            _, lp, _ = model.policy.evaluate_actions(batch.observations, a, action_masks=batch.action_masks)
            dist = model.policy.get_distribution(batch.observations, action_masks=batch.action_masks)
        torch.testing.assert_close(lp, batch.old_log_prob, atol=1e-6, rtol=1e-6)
        assert (dist.distribution.probs[~batch.action_masks.bool()] == 0).all()
    model.policy.load_state_dict(trained)
    learn_rollout(model, 10, 16)
    assert model.num_timesteps == 42
    baseline = FormulaEnv(g, DummyPool())
    random_rollout(baseline, np.random.default_rng(41), 42)
    assert baseline.token_steps == model.num_timesteps



def test_stage_label_uses_next_open_and_purges_exit_dates():
    from Reinforcement_Learning.market import Stage

    stage = Stage.__new__(Stage)
    stage.config = {"label_transform": "raw"}
    stage.start = pd.Timestamp("2024-01-02")
    stage.maturity = pd.Timestamp("2024-01-09")
    stage.open = panel([[day, day * 2, day**2, day**3] for day in range(1, 12)]).astype(float)
    stage.eligible = stage.open > 0
    stage.eligible.loc["2024-01-02", "d"] = False
    stage.open.loc["2024-01-03", "b"] = np.nan
    labels, selected = stage.label_panel(3)
    np.testing.assert_allclose(labels.loc["2024-01-02"], [6 / 3 - 1, np.nan, 36 / 9 - 1, np.nan],
                               equal_nan=True)
    assert list(labels.index[selected]) == list(pd.date_range("2024-01-02", "2024-01-05"))
    assert labels.loc["2024-01-06":].isna().all().all()


def test_learned_and_random_generators_use_the_same_real_pool_contract():
    from Reinforcement_Learning.pool import daily_ic, finite_mean

    rng = np.random.default_rng(78)
    columns = [f"coin{i}" for i in range(10)]
    fields = {name: panel(rng.uniform(1, 10, (45, 10)), columns) for name in RAW_FIELDS}
    eligible = fields["open"] > 1
    eligible.iloc[10:20, 0] = False
    labels = (fields["close"] / fields["open"] + fields["low"] / 2).where(eligible)
    g = Grammar(max_tokens=7)
    evaluator = Evaluator(fields, eligible)
    rows = np.arange(20, 45)
    pool_cfg = {"capacity": 5, "adam_steps": 16, "learning_rate": 0.01,
                "l1_scaled": 0.001, "correlation_limit": 0.99}
    cfg = {"torch_threads": 1, "steps": 256, "transformer": dict(
        layers=1, d_model=16, heads=2, ffn=32, dropout=0.0),
           "ppo": dict(n_steps=128, n_epochs=1, batch_size=32)}

    def starting_pool():
        pool = Pool(evaluator, eligible, labels, rows, pool_cfg, 2)
        pool.propose(g.parse_formula("Abs(close)"), seed_name="seed")
        return pool

    start = starting_pool().freeze()
    for strategy in ("dfq", "random"):
        pool = starting_pool()
        assert pool.freeze() == start
        events = []
        env = FormulaEnv(g, pool, events.append)
        if strategy == "dfq":
            model = build_model(env, cfg, 41)
            before = parameter_hash(model)
            learn_rollout(model, 128, 32)
            learn_rollout(model, 128, 32)
            assert before != parameter_hash(model)
        else:
            random_rollout(env, np.random.default_rng(41), 256)
        assert env.token_steps == 256 and pool.optimizations > 1
        assert any(event["reason"].startswith("accepted") for event in events)
        values = aggregate_values(evaluator, [pool.freeze()], g)
        score = finite_mean(daily_ic(values.iloc[rows].to_numpy(), labels.iloc[rows].to_numpy())[0])
        assert score == pytest.approx(pool.combination_pearson_ic, abs=1e-14)


def test_target_account_closes_on_in_grid_next_open(monkeypatch):
    from factor_common.profiles import BacktestProfile
    from Reinforcement_Learning import market

    targets = panel(np.full((14, 4), 0.25))
    opens = panel(np.full((14, 4), 1.0))
    before = targets.copy()
    seen = {}
    def capture(t, o, e, q, profile, *, signal_start, signal_end):
        seen.update(targets=t, signal_end=signal_end)
        return {}
    monkeypatch.setattr(market, "run_target_backtest", capture)
    market.target_account(targets, opens, None, None, BacktestProfile(rebalance_days=3),
                          signal_start=pd.Timestamp("2024-01-01"), signal_end=pd.Timestamp("2024-01-09"))
    assert seen["signal_end"] == pd.Timestamp("2024-01-09")
    assert seen["targets"].loc["2024-01-12"].eq(0).all()
    assert seen["targets"].loc["2024-01-10"].isna().all()
    pd.testing.assert_frame_equal(targets, before)
