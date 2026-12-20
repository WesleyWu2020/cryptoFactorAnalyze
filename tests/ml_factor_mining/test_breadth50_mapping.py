"""Mapping-layer endpoints, buffer band and forced-exit rules.

The two reproduction endpoints are the contract: ``λ = 0`` must equal the
baseline legs and ``λ = 0.5`` must equal the frozen ``map_pool_targets``.
Everything the buffer does beyond that is additive and must leave both
endpoints untouched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.breadth50_mapping import (
    _select_with_buffer, execution_signal_dates, map_targets, map_targets_buffered,
    pool_key,
)
from ML_factor_mining.residual_targets import map_pool_targets


def _fixture(n_dates=9, n_names=20, seed=7, slots=4, weight=0.05):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n_dates, freq="D", name="date")
    columns = [f"C{number:02d}" for number in range(n_names)]
    base = pd.DataFrame(rng.normal(size=(n_dates, n_names)), index=index, columns=columns)
    increment = pd.DataFrame(rng.normal(size=(n_dates, n_names)), index=index, columns=columns)
    groups = pd.DataFrame(
        np.tile(np.repeat(np.arange(1, 6), n_names // 5), (n_dates, 1)),
        index=index, columns=columns).astype("float64")
    targets = pd.DataFrame(0.0, index=index, columns=columns)
    for date in index:
        ranked = base.loc[date].sort_values(kind="mergesort")
        targets.loc[date, ranked.index[-slots:]] = weight
        targets.loc[date, ranked.index[:slots]] = -weight
    return base, increment, groups, targets


# --------------------------------------------------------------- 端点复现

def test_lambda_zero_reproduces_baseline_legs():
    base, increment, groups, targets = _fixture()
    control = map_pool_targets(targets, base, None, groups)
    pd.testing.assert_frame_equal(control, targets, check_exact=True)
    result = map_targets(targets, base, increment, groups, lam=0.0)
    pd.testing.assert_frame_equal(result, targets, check_exact=True)


def test_lambda_half_reproduces_frozen_mapping():
    base, increment, groups, targets = _fixture()
    frozen = map_pool_targets(targets, base, increment, groups)
    result = map_targets(targets, base, increment, groups, lam=0.5)
    pd.testing.assert_frame_equal(result, frozen, check_exact=True)


def test_missing_increment_falls_back_to_baseline_order():
    base, _increment, groups, targets = _fixture()
    blank = pd.DataFrame(np.nan, index=base.index, columns=base.columns)
    # λ = 1.0 is excluded on purpose: with no model output the baseline weight
    # is zero, so a neutral 0.5 percentile carries no ordering information.
    for lam in (0.0, 0.25, 0.5):
        result = map_targets(targets, base, blank, groups, lam=lam)
        pd.testing.assert_frame_equal(result, targets, check_exact=True)


# --------------------------------------------------------------- 缓冲端点

def test_delta_zero_buffered_equals_unbuffered():
    base, increment, groups, targets = _fixture()
    for lam in (0.0, 0.25, 0.5):
        plain = map_targets(targets, base, increment, groups, lam=lam)
        buffered, blocked, forced = map_targets_buffered(
            targets, base, increment, groups, lam=lam, delta=0.0,
            signal_dates=list(base.index))
        pd.testing.assert_frame_equal(buffered, plain, check_exact=True)
        assert blocked.empty


def test_buffered_advances_state_only_on_signal_dates():
    base, increment, groups, targets = _fixture()
    signals = list(base.index[::2])
    buffered, _blocked, _forced = map_targets_buffered(
        targets, base, increment, groups, lam=0.25, delta=0.05, signal_dates=signals)
    plain = map_targets(targets, base, increment, groups, lam=0.25)
    off_signal = [day for day in base.index if day not in set(signals)]
    pd.testing.assert_frame_equal(buffered.loc[off_signal], plain.loc[off_signal],
                                  check_exact=True)


# --------------------------------------------------------------- 缓冲带

def test_band_keeps_incumbent_when_margin_below_delta():
    order = ["new", "inc0", "inc1"]
    key = pd.Series({"new": 0.88, "inc0": 0.87, "inc1": 0.85})
    members = {"new", "inc0", "inc1"}
    kept, blocked, forced = _select_with_buffer(
        "2025-01-02", "long", order, key, ["inc0", "inc1"], members, 2, 0.05)
    assert set(kept) == {"inc0", "inc1"}
    assert len(blocked) == 1
    assert blocked[0]["candidate"] == "new" and blocked[0]["instrument"] == "inc1"
    assert blocked[0]["margin"] == pytest.approx(0.03)
    assert not any(row["reason"] == "slot_shrink" for row in forced)


def test_band_replaces_incumbent_when_margin_reaches_delta():
    order = ["new", "inc0", "inc1"]
    key = pd.Series({"new": 0.90, "inc0": 0.87, "inc1": 0.85})
    members = {"new", "inc0", "inc1"}
    kept, blocked, _forced = _select_with_buffer(
        "2025-01-02", "long", order, key, ["inc0", "inc1"], members, 2, 0.05)
    assert set(kept) == {"inc0", "new"}
    assert blocked == []


def test_delta_zero_band_always_replaces():
    order = ["new", "inc0", "inc1"]
    key = pd.Series({"new": 0.88, "inc0": 0.87, "inc1": 0.85})
    members = {"new", "inc0", "inc1"}
    kept, blocked, _forced = _select_with_buffer(
        "2025-01-02", "long", order, key, ["inc0", "inc1"], members, 2, 0.0)
    assert set(kept) == {"inc0", "new"}
    assert blocked == []


# --------------------------------------------------------------- 强制处理

def test_pool_exit_forces_replacement_and_is_recorded():
    order = ["a", "b", "c", "d"]
    key = pd.Series({"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6})
    kept, blocked, forced = _select_with_buffer(
        "2025-01-02", "long", order, key, ["gone", "a"], {"a", "b", "c", "d"}, 3, 0.05)
    assert "gone" not in kept
    assert len(kept) == 3
    assert [row["reason"] for row in forced] == ["pool_exit"]
    assert forced[0]["instrument"] == "gone"
    assert blocked == []


def test_slot_shrink_forces_lowest_ranked_incumbents():
    order = ["i0", "i1", "i2"]
    key = pd.Series({"i0": 0.9, "i1": 0.8, "i2": 0.7})
    members = {"i0", "i1", "i2"}
    kept, _blocked, forced = _select_with_buffer(
        "2025-01-02", "long", order, key, ["i0", "i1", "i2"], members, 1, 0.05)
    assert kept == ["i0"]
    assert {row["instrument"] for row in forced if row["reason"] == "slot_shrink"} == {"i1", "i2"}


def test_initial_build_is_recorded():
    order = ["a", "b"]
    key = pd.Series({"a": 0.9, "b": 0.8})
    kept, _blocked, forced = _select_with_buffer(
        "2025-01-02", "long", order, key, [], {"a", "b"}, 2, 0.05)
    assert set(kept) == {"a", "b"}
    assert [row["reason"] for row in forced] == ["initial_build"]


# --------------------------------------------------------------- 并列与参数

def test_tied_keys_keep_pool_order():
    pool = ["z", "a", "m"]
    base = pd.Series({"z": 0.5, "a": 0.5, "m": 0.5})
    increment = pd.Series({"z": 1.0, "a": 1.0, "m": 1.0})
    groups = pd.Series({"z": 1.0, "a": 1.0, "m": 1.0})
    names, _key = pool_key(base, increment, groups, pool, +1, 0.5)
    assert names == pool


@pytest.mark.parametrize("lam", [-0.1, 1.1, float("nan")])
def test_lambda_outside_unit_interval_is_rejected(lam):
    base, increment, groups, targets = _fixture(n_dates=2)
    with pytest.raises(ValueError):
        map_targets(targets, base, increment, groups, lam=lam)


def test_negative_delta_is_rejected():
    base, increment, groups, targets = _fixture(n_dates=2)
    with pytest.raises(ValueError):
        map_targets_buffered(targets, base, increment, groups, lam=0.25, delta=-0.01)


def test_execution_signal_dates_mirror_the_engine():
    index = pd.date_range("2024-12-30", "2025-01-10", freq="D")
    signals = execution_signal_dates(index, anchor="2024-01-01", rebalance_days=3,
                                     signal_start="2024-12-30", signal_end="2025-01-10")
    for day in signals:
        assert (day + pd.Timedelta(days=1) - pd.Timestamp("2024-01-01")).days % 3 == 0
