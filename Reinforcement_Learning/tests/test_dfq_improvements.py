from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_common.loader import load_factor
from Reinforcement_Learning.dfq_improvements import evaluate, panels, protocol, syntax
from Reinforcement_Learning.dfq_v3.pool3 import ResidualPool
from Reinforcement_Learning.grammar import EXT_FEATURES, Evaluator, Grammar, RAW_FIELDS
from Reinforcement_Learning.market import aggregate_values
from Reinforcement_Learning.pool import Pool
from Reinforcement_Learning.runner import _export_source, digest, make_grammar


def test_completion_mask_matches_exhaustive_oracle_and_both_terminations():
    proof = syntax.exhaustive()
    assert proof["prefixes_exhaustively_checked"] > 100
    assert proof["maskable_ppo_consumer"]
    grammar = Grammar(completion_mask=True)
    nodes, attempts, tail, _ = syntax.sample(grammar, 41, 4096)
    assert len(nodes) == len(attempts)
    assert sum(len(attempt["action_ids"]) for attempt in attempts) + tail == 4096


def test_raw_quality_rejects_incomplete_duplicate_and_constant_utc_days():
    opens = pd.date_range("2024-02-01", periods=4 * 288, freq="5min")
    ratios = np.tile(np.tile([0.25, 0.75], 144), 4)
    ratios[-288:] = 0.25
    frame = pd.DataFrame({"date": opens, "close_time": opens + pd.Timedelta(minutes=5, milliseconds=-1),
                          "quote_volume": 100, "taker_buy_quote_volume": ratios * 100})
    frame.loc[289, "date"] = frame.loc[288, "date"]
    frame = frame.drop(index=2 * 288)
    clean, reasons = panels.clean_bars(frame, ())
    assert len(clean) == 288
    assert reasons["duplicate"].sum() == 1
    assert reasons["count"].sum() == 1
    assert reasons["constant_lag_leg"].sum() == 1


def test_extended_frozen_export_uses_the_same_panels_and_vocabulary(tmp_path):
    config = {"max_tokens": 20, "window_copies": 10, "feature_set": "ext_v1",
              "completion_mask": True, "history_start": "2024-02-01"}
    grammar = make_grammar(config)
    assert grammar.completion_mask
    node = grammar.parse_formula("Neg(taker_imbalance_autocorr)")
    members = [[{"ast": node.record(), "rpn": node.rpn(), "formula": node.formula(), "weight": 0.3}]]
    base = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]],
                        index=pd.date_range("2024-02-01", periods=2), columns=list("ABC"))
    context = {**dict.fromkeys(RAW_FIELDS, base), "__eligible__": base.notna()}
    ext = dict.fromkeys(EXT_FEATURES, base)
    path = tmp_path / "ext_features.h5"
    panels.write_panels(path, ext)
    directory = tmp_path / "export"
    directory.mkdir()
    exported = directory / "crypto_dfq_frozen.py"
    exported.write_text(_export_source(config, members, digest(path)))
    spec = load_factor(exported)
    evaluator = Evaluator({**context, **ext}, context["__eligible__"], features=grammar.feature_names)
    pd.testing.assert_frame_equal(spec.calc_factor(context), aggregate_values(evaluator, members, grammar))
    panels.write_panels(path, dict.fromkeys(EXT_FEATURES, base + 1))
    with pytest.raises(ValueError, match="snapshot fingerprint"):
        spec.calc_factor(context)


def test_delivered_account_forces_exit_at_missing_open_and_covers_whole_grid():
    index = pd.date_range("2024-04-01", periods=25)
    columns = list("ABCDEFGHIJ")
    values = pd.DataFrame(np.tile(np.arange(len(columns)), (len(index), 1)),
                          columns=columns, index=index, dtype=float)
    start, end = index[0], index[-1]
    dates = protocol.grid(index, start, end)
    quality = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                            "funding_coverage_status": "not_applicable"},
                           index=pd.MultiIndex.from_product([index, columns], names=["date", "instrument"]))
    openings = pd.DataFrame(100.0, index=index, columns=columns)
    openings.loc[dates[0] + pd.Timedelta(days=2), "J"] = np.nan
    stage = SimpleNamespace(open=openings, quality=quality, events=lambda: pd.DataFrame(
        columns=["funding_time", "instrument", "funding_rate", "mark_price"]))
    targets = evaluate.holdings(values, dates, start, end)
    ledger, info = evaluate.account(stage, values, targets, start, end)
    assert info["status"] == "complete" and info["forced_exits"] == 1
    assert ledger.index[-1] == dates[-1] + pd.Timedelta(days=6)
    assert ledger.net_bp.sum() < 0


def test_a2_residual_and_level_match_after_anchor_eviction(monkeypatch):
    from Reinforcement_Learning import pool as pool_module
    from Reinforcement_Learning.dfq_v2 import pool2

    rng = np.random.default_rng(22)
    index = pd.date_range("2024-02-01", periods=60)
    columns = [f"asset_{number}" for number in range(13)]
    labels = pd.DataFrame(rng.normal(size=(len(index), len(columns))), index=index, columns=columns)
    eligible = labels.notna()
    panels_by_name = {name: pd.DataFrame(rng.normal(size=labels.shape), index=index, columns=columns)
                      for name in ("open", "close", "high", "low", "quote_volume")}
    panels_by_name["quote_volume"].iloc[:, 6:] = np.nan
    grammar = Grammar()
    config = {"capacity": 2, "adam_steps": 2, "learning_rate": .01, "l1_scaled": .001,
              "correlation_limit": .99, "construction": "anchor_zero", "reward_mode": "residual_fixed"}
    args = (lambda node: panels_by_name[node.args[0].name], eligible, labels,
            np.arange(len(index)), config, 40)
    level, residual = Pool(*args), ResidualPool(*args)
    first, second, third, fourth, missing = [
        grammar.parse_formula(f"Abs({name})") for name in ("open", "close", "high", "low", "quote_volume")
    ]
    for obj in (level, residual):
        if obj is residual:
            obj.initializing = True
        obj.propose(first, seed_name="first")
        obj.propose(second, seed_name="second")
        obj.weights = np.array([0.001, -0.8])
        if obj is residual:
            obj.initializing = False
            obj.capture_anchors()

    def deterministic_fit(initial, *args, **kwargs):
        return np.array([0.03, 0.1, -0.2]) if initial[-1] >= 0 else np.array([-0.07, 0.1, 0.2])

    monkeypatch.setattr(pool_module, "adam_weights", deterministic_fit)
    monkeypatch.setattr(pool2, "adam_weights", deterministic_fit)
    for node in (third, fourth):
        left, right = level.propose(node), residual.propose(node)
        assert left["reason"] == right["reason"] == "accepted_with_eviction"
        assert left["evicted_formula"] == right["evicted_formula"]
        assert level.freeze() == residual.freeze()
        assert level.weights[0] == -0.8
        assert abs(level.weights[1]) == level.anchor_scale
    assert left["evicted_formula"] == third.formula()
    before, corr, optimizations = residual.freeze(), residual.corr.copy(), residual.optimizations
    assert residual.propose(missing)["reason"] == "residual_unavailable"
    assert residual.freeze() == before and residual.optimizations == optimizations
    np.testing.assert_array_equal(residual.corr, corr)
