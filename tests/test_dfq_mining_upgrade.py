"""Acceptance and regression tests for the DFQ mining upgrade (tasks A/B/C)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_common.data_provider import DataProvider
from Reinforcement_Learning.grammar import FEATURE_SETS, Grammar, VERSION
from Reinforcement_Learning.mining import gate, marginal as M
from Reinforcement_Learning.mining.features_5m import FEATURE_NAMES, day_features
from Reinforcement_Learning.mining.guard import (
    SEALED_END, SealedDataError, assert_unsealed, sealed_guard,
)
from Reinforcement_Learning.mining.inference import interval, white_reality_check
from Reinforcement_Learning.research.holding_period_pair_2025.prediction import interval as frozen_interval

HERE = Path(__file__).resolve().parents[1]
RL = HERE / "Reinforcement_Learning"
RUN = RL / "runs" / "dfq_2026_four_stage"


def synthetic(seed: int = 0, days: int = 120, coins: int = 40):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days)
    symbols = [f"S{i:02d}" for i in range(coins)]
    eligible = pd.DataFrame(True, index=dates, columns=symbols)
    labels = pd.DataFrame(rng.normal(size=(days, coins)), index=dates, columns=symbols)
    base = pd.DataFrame(rng.normal(size=(days, coins)), index=dates, columns=symbols)
    return dates, symbols, eligible, labels, base


def five_signals(base: pd.DataFrame, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    return {f"b{i}": pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)
            for i in range(5)}


# ---------------------------------------------------------------- A: metrics
def test_marginal_ic_equals_paired_daily_difference():
    dates, _, eligible, labels, base = synthetic(3)
    rng = np.random.default_rng(11)
    candidate = pd.DataFrame(0.15 * labels.to_numpy() + rng.normal(size=base.shape),
                             index=base.index, columns=base.columns)
    mixed = M.blend_ic(candidate, base, labels, eligible=eligible)
    control = M.marginal_control_ic(candidate, base, labels, eligible=eligible)
    paired = np.nanmean((mixed - control).to_numpy())
    assert M.marginal_ic(candidate, base, labels, eligible=eligible) == pytest.approx(paired, abs=1e-15)
    assert not np.allclose(paired, 0.0)


def test_residual_ic_is_zero_for_orthogonalised_signal():
    dates, _, eligible, labels, base = synthetic(4, days=200, coins=200)
    rng = np.random.default_rng(5)
    noise = pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)
    zb = M.cross_section_z(base, eligible)
    residual = noise.copy()
    for day in dates:
        y = noise.loc[day].to_numpy()
        X = np.column_stack([np.ones(len(y)), zb.loc[day].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        residual.loc[day] = y - X @ beta
    assert abs(M.residual_ic(residual, {"base": base}, labels, eligible=eligible)) < 0.02
    # a genuinely informative signal must not be flattened by the residual step
    informative = pd.DataFrame(0.3 * labels.to_numpy() + rng.normal(size=base.shape),
                               index=base.index, columns=base.columns)
    assert M.residual_ic(informative, {"base": base}, labels, eligible=eligible) > 0.05


def test_redundancy_flags_collinear_candidate():
    dates, _, eligible, labels, base = synthetic(6)
    members = five_signals(base)
    target = members["b0"]
    assert M.redundancy(target * 3.0, list(members.values()), eligible=eligible) == pytest.approx(1.0, abs=1e-12)
    result = gate.gate_candidate("collinear", target * 3.0, base, labels, members,
                                 list(members.values()), eligible)
    assert result.redundancy > 0.99
    assert result.checks["redundancy"] is False
    assert result.verdict == "REJECT"


def test_coverage_gate_rejects_sparse_signal():
    dates, _, eligible, labels, base = synthetic(7)
    rng = np.random.default_rng(8)
    sparse = pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)
    sparse.iloc[np.arange(len(sparse)) % 5 != 0] = np.nan   # only 20% of days carry a signal
    assert M.coverage(sparse, eligible) == pytest.approx(0.2, abs=0.02)
    gate_result = gate.gate_candidate("sparse", sparse, base, labels, five_signals(base),
                                      list(five_signals(base).values()), eligible)
    assert gate_result.checks["coverage"] is False
    assert gate_result.verdict == "REJECT"


def test_gate_rejects_marginal_interval_containing_zero():
    dates, _, eligible, labels, base = synthetic(9)
    zero = pd.DataFrame(0.0, index=base.index, columns=base.columns)
    result = gate.gate_candidate("null", zero, base, labels, five_signals(base),
                                 list(five_signals(base).values()), eligible)
    assert result.marginal == pytest.approx(0.0, abs=1e-12)
    assert result.marginal_low <= 0.0 <= result.marginal_high
    assert result.checks["marginal_ci"] is False
    assert result.verdict == "REJECT"

    rng = np.random.default_rng(21)
    noise = pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)
    noise_result = gate.gate_candidate("noise", noise, base, labels, five_signals(base),
                                       list(five_signals(base).values()), eligible)
    assert noise_result.verdict == "REJECT"


def test_bootstrap_interval_matches_frozen_implementation():
    rng = np.random.default_rng(13)
    series = pd.Series(rng.normal(size=140), index=pd.date_range("2025-01-01", periods=140))
    ours, frozen = interval(series, 10), np.asarray(frozen_interval(series, 10), dtype=float)
    np.testing.assert_array_equal(np.asarray(ours, dtype=float), frozen)


def test_white_reality_check_not_significant_for_zero_signals():
    nulls = pd.DataFrame(np.zeros((250, 20)))
    result = white_reality_check(nulls)
    assert result["p_value"] > 0.05
    assert result["statistic"] == pytest.approx(0.0)


# --------------------------------------------------------------- B: features
def build_bars(days: int = 3, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    price = 100.0
    start = pd.Timestamp("2025-03-01")
    for day in range(days):
        base = start + pd.Timedelta(days=day)
        for bar in range(288):
            opening = price
            closes = price * np.exp(rng.normal(0.0, 0.002))
            high = max(opening, closes) * 1.0005
            low = min(opening, closes) * 0.9995
            volume = float(rng.uniform(1e3, 5e3))
            quote = volume * closes
            rows.append({
                "date": base + pd.Timedelta(minutes=5 * bar), "symbol": "TESTUSDT",
                "open": opening, "high": high, "low": low, "close": closes,
                "volume": volume, "quote_volume": quote, "trade_count": int(rng.integers(10, 500)),
                "taker_buy_base_volume": volume * 0.5, "taker_buy_quote_volume": quote * 0.5,
            })
            price = closes
    return pd.DataFrame(rows)


def test_five_minute_features_are_point_in_time():
    bars = build_bars(days=4)
    full = day_features(bars)
    cutoff = bars["date"].dt.normalize().unique()[2]
    truncated = day_features(bars, cutoff=cutoff)
    assert list(full.columns) == list(FEATURE_NAMES)
    left = full.loc[full.index <= cutoff].to_numpy()
    right = truncated.to_numpy()
    assert left.shape == right.shape
    assert float(np.nanmax(np.abs(left - right))) == 0.0
    # adding later bars must not move earlier feature values
    earlier = day_features(bars[bars["date"].dt.normalize() <= cutoff])
    pd.testing.assert_frame_equal(earlier, truncated, check_exact=True)


def test_ext_grammar_gates_new_features_behind_feature_set():
    legacy = Grammar(20, 10)
    extended = Grammar(20, 10, feature_set="ext_v1")
    assert legacy.feature_names == FEATURE_SETS["legacy"]
    assert extended.feature_names[-len(FEATURE_NAMES):] == FEATURE_NAMES
    node = extended.parse_formula("TsMean(rv_5m, 20)")
    assert node.formula() == "TsMean(rv_5m, 20)"
    with pytest.raises(ValueError):
        legacy.parse_formula("TsMean(rv_5m, 20)")


def test_ext_evaluator_serves_extra_panels_and_legacy_does_not():
    dates, symbols, eligible, _, base = synthetic(10, days=30, coins=8)
    context = {name: pd.DataFrame(1.0, index=dates, columns=symbols) for name in
               ("open", "high", "low", "close", "volume", "quote_volume", "trade_count",
                "taker_buy_quote_volume", "funding")}
    feature = pd.DataFrame(np.arange(30, dtype=float)[:, None] * np.ones((1, 8)),
                           index=dates, columns=symbols)
    context["rv_5m"] = feature
    from Reinforcement_Learning.grammar import Evaluator
    legacy = Evaluator(context, eligible)
    with pytest.raises(KeyError):
        legacy(Grammar(20, 10, feature_set="ext_v1").parse_formula("rv_5m"))
    extended = Evaluator(context, eligible, features=FEATURE_SETS["legacy"] + ("rv_5m",))
    values = extended(Grammar(20, 10, feature_set="ext_v1").parse_formula("rv_5m"))
    assert np.allclose(values.to_numpy(), feature.to_numpy())


# ------------------------------------------------------- legacy compatibility
def test_legacy_grammar_and_frozen_ast_hashes_unchanged():
    vocabulary = json.loads((RUN / "vocabulary.json").read_text())
    grammar = Grammar(20, 10)
    assert VERSION == vocabulary["operator_version"]
    assert grammar.pad_id == vocabulary["PAD"] and grammar.beg_id == vocabulary["BEG"]
    assert [{"id": i, "text": t.text, "kind": t.kind.value, "value": t.value}
            for i, t in enumerate(grammar.actions)] == vocabulary["actions"]
    assert list(grammar.feature_names) == vocabulary["features"]

    frozen = json.loads((RUN / "frozen.json").read_text())
    initial = json.loads((RUN / "initial_pool.json").read_text())["members"]
    checked = 0
    for member in initial:
        node = grammar.parse_rpn(("BEG", *member["rpn"], "SEP"))
        assert node.record() == member["ast"] and node.formula() == member["formula"]
        checked += 1
    for arm in frozen["arms"]:
        checkpoint = next(c for c in arm["validation_checkpoints"] if c["step"] == 4096)
        members = json.loads((RUN / checkpoint["pool"]).read_text())["members"]
        for member in members:
            node = grammar.parse_rpn(("BEG", *member["rpn"], "SEP"))
            assert node.record() == member["ast"] and node.formula() == member["formula"]
            checked += 1
    assert checked > 480


def test_legacy_stage_fingerprints_match_archived_receipt():
    receipt_path = RUN / "receipts" / "access_validation.json"
    if not receipt_path.is_file():
        pytest.skip("frozen receipt missing")
    receipt = json.loads(receipt_path.read_text())
    config = json.loads((RUN / "config.json").read_text())
    from Reinforcement_Learning.market import Stage
    stage = Stage(RUN / "market_snapshot.h5", config, "validation")
    fingerprints = stage.fingerprints()
    for key, digest in receipt["hashes"].items():
        if key in fingerprints:
            assert fingerprints[key] == digest, key


# ---------------------------------------------------------------- C: seal
def test_2026_seal_raises_for_stage_and_data_provider():
    assert_unsealed(SEALED_END)
    with pytest.raises(SealedDataError):
        assert_unsealed("2026-01-01")
    config = json.loads((RUN / "config.json").read_text())
    from Reinforcement_Learning.market import Stage
    with sealed_guard():
        with pytest.raises(SealedDataError):
            Stage(RUN / "market_snapshot.h5", config, "test_1", with_labels=False)
        with pytest.raises(SealedDataError):
            DataProvider(RUN / "market_snapshot.h5", as_of="2026-03-01")
        with pytest.raises(SealedDataError):
            Stage(RUN / "market_snapshot.h5", config, "validation", cutoff="2026-02-01",
                  with_labels=False)
    # the guard is not sticky
    assert not getattr(Stage.__init__, "_sealed_guard", False)
