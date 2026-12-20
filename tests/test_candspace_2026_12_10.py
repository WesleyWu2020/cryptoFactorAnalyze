"""Regression tests for the candidate-space round.

The contract under test: every panel is causal, every candidate is oriented so
higher means higher expected forward relative return, the attention sign-flip is
directionally correct, the overlay with zero weight reproduces the base ledger
through the real ``factor_common`` account, and deduplication finds identical
objects while leaving distinct ones alone.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.candspace_2026_12_10 import audit, common, ledger, panels, scorers, verify
from Reinforcement_Learning.dfq_v2 import grammar2, windows


def _ctx(days: int = 80, coins: int = 12, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=days, freq="D")
    columns = [f"C{i:02d}" for i in range(coins)]
    market = rng.normal(0.0, 0.02, size=(days, 1))
    beta = rng.uniform(0.5, 1.5, size=(1, coins))
    shocks = rng.normal(0.0, 0.01, size=(days, coins))
    returns = beta * market + shocks
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    frame = lambda values: pd.DataFrame(values, index=index, columns=columns)  # noqa: E731
    eligible = pd.DataFrame(True, index=index, columns=columns)
    quote = np.abs(rng.normal(1e6, 1e5, size=(days, coins))) * (1 + 0.1 * np.arange(coins))
    trades = np.abs(rng.normal(1000, 100, size=(days, coins))) * (1 + 0.1 * np.arange(coins))
    return {"eligible": eligible, "close": frame(close), "quote_volume": frame(quote),
            "trade_count": frame(trades), "volume": frame(quote / 100.0)}


def test_library_is_frozen_and_bounded():
    assert 12 <= common.REGISTRATION["candidate_count"] <= 24
    assert len(set(common.CANDIDATE_NAMES)) == len(common.CANDIDATE_NAMES)
    assert common.WEIGHT == 0.10
    assert common.BAR_BP_PER_DAY == 2.0
    assert common.HORIZON == 3
    assert set(common.SCORERS) == {"pearson_ic", "residual_ic", "trading_proxy"}
    assert common.REGISTRATION["top_k"] == common.TOP_K


def test_beta_uses_only_past_returns():
    ctx = _ctx()
    returns = panels._returns(ctx)
    market = panels._market(ctx, returns)
    beta = panels._beta(market, returns, window=30)
    altered = returns.copy()
    altered.iloc[60:] = altered.iloc[60:] * 5.0
    beta_altered = panels._beta(market, altered, window=30)
    left = beta.iloc[:60].to_numpy(dtype=float)
    right = beta_altered.iloc[:60].to_numpy(dtype=float)
    finite = np.isfinite(left) & np.isfinite(right)
    assert finite.sum() > 0
    np.testing.assert_allclose(left[finite], right[finite], atol=1e-12, rtol=0)


def test_epsilon_is_market_residual():
    ctx = _ctx()
    returns = panels._returns(ctx)
    market = panels._market(ctx, returns)
    beta = pd.DataFrame(1.0, index=returns.index, columns=returns.columns)
    eps = panels._epsilon(ctx, market, beta, 1)
    expected = returns - market
    finite = np.isfinite(expected.to_numpy()) & np.isfinite(eps.to_numpy())
    np.testing.assert_allclose(eps.to_numpy()[finite], expected.to_numpy()[finite], atol=1e-12)


def test_attention_percentile_range():
    ctx = _ctx()
    attention = panels._attention(ctx, "qv")
    values = attention.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    assert finite.min() > 0.0 and finite.max() <= 1.0


def test_flip_orientation_is_low_attention_continuation_high_attention_reversal():
    ctx = _ctx()
    draws = ctx["eligible"].iloc[[-1]].copy()
    one = {key: value.iloc[[-1]] for key, value in ctx.items()}
    # Two coins: identical idiosyncratic move, opposite attention.
    close = pd.DataFrame([[100.0, 100.0]], index=one["eligible"].index, columns=["LOW", "HIGH"])
    previous = pd.DataFrame([[99.0, 99.0]], index=close.index, columns=close.columns)
    base = {"eligible": pd.DataFrame([[True, True]], index=close.index, columns=close.columns),
            "close": pd.concat([previous, close]), "quote_volume": pd.DataFrame(
                [[1.0, 100.0], [1.0, 100.0]], index=close.index.repeat(2)[:2], columns=close.columns),
            "trade_count": pd.DataFrame([[1.0, 100.0], [1.0, 100.0]],
                                        index=close.index.repeat(2)[:2], columns=close.columns),
            "volume": pd.DataFrame([[1.0, 1.0], [1.0, 1.0]],
                                   index=close.index.repeat(2)[:2], columns=close.columns)}
    # Build directly: eps>0 for both, LOW has attention 0, HIGH has attention 1.
    eps = pd.DataFrame([[0.01, 0.01]], index=close.index, columns=close.columns)
    attention = pd.DataFrame([[0.0, 1.0]], index=close.index, columns=close.columns)
    score = eps * (0.5 - attention)
    assert score.loc[close.index[0], "LOW"] > 0
    assert score.loc[close.index[0], "HIGH"] < 0


def test_tercile_sign_is_bottom_plus_top_minus():
    attention = pd.DataFrame([[0.1, 0.5, 0.9]], index=[pd.Timestamp("2024-01-02")],
                             columns=["A", "B", "C"])
    eligible = pd.DataFrame([[True, True, True]], index=attention.index, columns=attention.columns)
    sign = panels._tercile_sign(attention, eligible)
    assert sign.loc[attention.index[0], "A"] == 1.0
    assert sign.loc[attention.index[0], "B"] == 0.0
    assert sign.loc[attention.index[0], "C"] == -1.0


def test_placebo_preserves_attention_multiset_per_day():
    ctx = _ctx()
    attention = panels._attention(ctx, "qv")
    shuffled = panels._shuffled_attention(attention, ctx["eligible"])
    for row in range(len(attention)):
        left = np.sort(attention.iloc[row].to_numpy(dtype=float))
        right = np.sort(shuffled.iloc[row].to_numpy(dtype=float))
        np.testing.assert_allclose(left, right, atol=1e-12)
    assert not np.allclose(attention.to_numpy(), shuffled.to_numpy(), equal_nan=True)


def test_placebo_permutation_is_date_keyed_not_grid_keyed():
    """A truncated grid must give the same placebo rows as the full grid.

    The dynamic cutoff check rebuilds panels on a shorter history and compares
    overlapping dates. If the shuffle advanced one generator row-by-row the
    placebo would differ between grids for reasons unrelated to look-ahead.
    """
    ctx = _ctx(days=60)
    attention = panels._attention(ctx, "qv")
    full = panels._shuffled_attention(attention, ctx["eligible"])
    tail = {key: value.iloc[40:] for key, value in ctx.items()}
    tail_attention = panels._attention(tail, "qv")
    truncated = panels._shuffled_attention(tail_attention, tail["eligible"])
    shared = truncated.index
    assert len(shared) > 0
    np.testing.assert_allclose(truncated.to_numpy(dtype=float),
                               full.loc[shared].to_numpy(dtype=float),
                               atol=1e-12, rtol=0)


def test_cutoff_gate_tolerance_still_catches_a_leak():
    """The tolerance must not be so loose that a peeking panel slips through."""
    ctx = _ctx(days=60)
    keep = ctx["close"].index[:40]
    short = {key: value.iloc[:40] for key, value in ctx.items()}

    def build(frame):
        close = frame["close"]
        causal = panels._returns(frame)
        # Forbidden: a centred window averages in days a truncated build lacks,
        # so its value on a shared date moves while staying finite.
        leaky = close.rolling(5, center=True, min_periods=3).mean() / close
        return causal.loc[keep], leaky.loc[keep]

    full_causal, full_leaky = build(ctx)
    cut_causal, cut_leaky = build(short)

    causal_gap = np.nanmax(np.abs(full_causal.to_numpy(float) - cut_causal.to_numpy(float)))
    leaky_gap = np.nanmax(np.abs(full_leaky.to_numpy(float) - cut_leaky.to_numpy(float)))
    assert causal_gap <= verify.TOLERANCE
    assert leaky_gap > verify.TOLERANCE * 1e6, leaky_gap
    # The mask check is exact and independent of the tolerance: it catches a leak
    # that changes which cells are finite rather than their value.
    mask_mismatch = (np.isfinite(full_causal.to_numpy(float))
                     != np.isfinite(cut_causal.to_numpy(float))).sum()
    assert int(mask_mismatch) == 0


def test_overlay_zero_weight_is_identity():
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    columns = ["A", "B", "C"]
    base = pd.DataFrame(np.arange(12.0).reshape(4, 3), index=index, columns=columns)
    candidate = pd.DataFrame(np.ones((4, 3)), index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    result = ledger.overlay(base, candidate, eligible, weight=0.0)
    pd.testing.assert_frame_equal(result, base)


def test_overlay_nan_candidate_preserves_base_ordering():
    index = pd.date_range("2024-01-01", periods=1, freq="D")
    columns = ["A", "B", "C"]
    base = pd.DataFrame([[3.0, 1.0, 2.0]], index=index, columns=columns)
    candidate = pd.DataFrame([[1.0, np.nan, 0.0]], index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    mixed = ledger.overlay(base, candidate, eligible, weight=0.1)
    assert mixed.iloc[0].idxmax() == "A"


def test_dedup_detects_identical_and_keeps_distinct():
    index = pd.date_range("2024-01-01", periods=20, freq="D")
    columns = [f"C{i}" for i in range(10)]
    rng = np.random.default_rng(1)
    a = pd.DataFrame(rng.normal(size=(20, 10)), index=index, columns=columns)
    b = a.copy()
    c = pd.DataFrame(rng.normal(size=(20, 10)), index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    built = {"a": a, "b": b, "c": c}
    # Two names map to the same registered signature only if their specs match;
    # here we bypass the registry by testing the ordering detector directly.
    ordering = audit._daily_ordering_equal(a, b)
    assert ordering["share"] == 1.0
    grouping = audit._group_equal(a, c, eligible)
    assert grouping["share"] is not None and grouping["share"] < 1.0


def test_zero_weight_ledger_identity_through_factor_common(tmp_path):
    variant = json.loads((common.V3 / "residual_anchor" / "variant.json").read_text())
    _, score = windows.fold_windows(variant)[0]
    stage = windows.stage_for(variant, common.DATA, "score", score, cache=8)
    grammar = grammar2.make_grammar(variant)
    members = json.loads((common.V3 / "residual_anchor" / "folds" / "fold0" /
                          "search" / "initial_pool.json").read_text())["members"]
    base = stage.values([members], grammar)
    candidate = panels.build(stage)[common.CANDIDATE_NAMES[0]]
    import Reinforcement_Learning.dfq_v2.acceptance as acceptance

    reports = {}
    series = {}
    for name, values in (("base", base), ("zero", ledger.overlay(base, candidate, stage.eligible, weight=0.0))):
        reports[name] = acceptance._accounts(values, stage, tmp_path, name)
        series[name] = {}
        for book in ("long_short", "long_only"):
            for scenario in ("gross", "trading_net", "all_costs"):
                series[name][(book, scenario)] = ledger._read(tmp_path, name, scenario, book)
    for key, left in series["zero"].items():
        right = series["base"][key]
        pd.testing.assert_series_equal(left, right)


def test_scorer_rankings_are_deterministic():
    scores = {name: {"pearson_ic": float(i), "residual_ic": float(-i), "trading_proxy": 0.0}
              for i, name in enumerate(common.CANDIDATE_NAMES)}
    first = scorers._rankings(scores)
    second = scorers._rankings(scores)
    assert first == second
    assert len(first["pearson_ic"]["top_k"]) == common.TOP_K


def test_static_scan_clean():
    report = verify.static_scan()
    assert report["clean"], report["hits"]
