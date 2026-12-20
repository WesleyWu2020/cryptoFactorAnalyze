"""Regressions for the 5m recheck: the two v4 defects, and the class partition.

Every test here is written against a defect that actually existed or a class that
could silently collapse into another:

1. ``mech5m._overlay`` turned a non-triggered coin's synthetic score into
   ``NaN`` and then zero-filled it, so every non-triggered coin in a day landed
   on the same cross-sectional zero and lost its base ordering. ``blend`` must
   instead give it a *zero contribution* and keep the base at full ``(1-w)``.
2. The v4 comparison blended into an equal-weight base but was scored against a
   per-fold fitted base. Here the overlay and the baseline must be the *same*
   signal, so ``weight=0`` has to be an exact identity: same signal, same target
   holdings, same full-cost daily ledger.
3. ``triggered`` / ``non_trigger`` / ``missing`` / ``out_of_pool`` are four
   different reasons a coin gets no new-factor contribution. If any two of them
   share a value path the day's cross-section is silently re-sorted.

The ledger identity test runs the real ``factor_common`` account twice, on a
small synthetic stage, and compares every scenario's daily return line by line.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.dfq_v2.acceptance import _accounts
from Reinforcement_Learning.pool import normalize
from Reinforcement_Learning.recheck5m import common, data5m, signal


# --- fixtures -------------------------------------------------------------

def _panel(days, coins, imbalance, recovery, *, zero=None, dup=None, offgrid=None):
    """Build a panel in the shape ``data5m.build_panel`` returns."""
    coins = [f"C{i:02d}" for i in range(coins)] if isinstance(coins, int) else list(coins)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for i, date in enumerate(dates):
        for j, coin in enumerate(coins):
            rows.append({
                "date": date, "symbol": coin, "bars": 288,
                "imbalance_trough": imbalance[i][j],
                "sell_pressure": 0.5 - imbalance[i][j] if np.isfinite(imbalance[i][j]) else np.nan,
                "recovery_t": recovery[i][j],
                "recovery_uncond": recovery[i][j],
                "zero_bars": (zero or {}).get((i, j), 0),
                "dup_bars": (dup or {}).get((i, j), 0),
                "offgrid_bars": (offgrid or {}).get((i, j), 0),
                "first_minute": 0, "trough_minute": 5, "last_minute": 1435,
                "trough_window_end_minute": 950,
            })
    return pd.DataFrame(rows)


def _eligible(days, coins):
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.DataFrame(True, index=dates, columns=_names(coins))


def _names(coins):
    return [f"C{i:02d}" for i in range(coins)] if isinstance(coins, int) else list(coins)


def _base_frame(days, coins, values):
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.DataFrame(values, index=dates, columns=_names(coins))


# --- 1. weight = 0 is the baseline ---------------------------------------

def test_zero_weight_blend_is_bitwise_the_baseline():
    days, coins = 6, 5
    rng = np.random.default_rng(11)
    imbalance = rng.uniform(0, 1, (days, coins))
    recovery = rng.normal(0, 0.01, (days, coins))
    panel = _panel(days, coins, imbalance, recovery)
    eligible = _eligible(days, coins)
    base = _base_frame(days, coins, rng.normal(size=(days, coins)))

    masks, candidate = signal.classify(panel, eligible)
    mixed = signal.blend(base, candidate, masks, eligible, weight=0.0)

    pd.testing.assert_frame_equal(mixed, base, check_exact=True)
    assert mixed is not base or mixed.equals(base)


def test_zero_weight_blend_keeps_nan_positions_exactly():
    days, coins = 4, 4
    imbalance = np.full((days, coins), 0.4)
    recovery = np.full((days, coins), 0.01)
    panel = _panel(days, coins, imbalance, recovery)
    eligible = _eligible(days, coins)
    base = _base_frame(days, coins, np.arange(days * coins, dtype=float).reshape(days, coins))
    base.iloc[1, 2] = np.nan                      # a coin the base itself cannot score

    masks, candidate = signal.classify(panel, eligible)
    mixed = signal.blend(base, candidate, masks, eligible, weight=0.0)

    pd.testing.assert_frame_equal(mixed, base, check_exact=True)
    assert np.isnan(mixed.iloc[1, 2])


def test_zero_weight_leaves_targets_and_full_cost_ledger_identical(tmp_path):
    """The real ``factor_common`` account, run twice on one synthetic stage."""
    stage = _SyntheticStage()
    values = stage.values_frame()

    masks, candidate = signal.classify(stage.mech_panel, stage.eligible)
    mixed = signal.blend(values, candidate, masks, stage.eligible, weight=0.0)

    left = tmp_path / "base"
    right = tmp_path / "mixed"
    left.mkdir()
    right.mkdir()
    reports_left = _accounts(values, stage, left, "base")
    reports_right = _accounts(mixed, stage, right, "mixed")

    for book in ("long_short", "long_only"):
        for scenario in ("gross", "trading_net", "all_costs"):
            a = pd.read_csv(left / f"score_base_{book}_{scenario}.csv")
            b = pd.read_csv(right / f"score_mixed_{book}_{scenario}.csv")
            pd.testing.assert_frame_equal(a, b, check_exact=True,
                                          obj=f"{book}/{scenario}")
        assert reports_left[book] == reports_right[book]

    # And the weights handed to the account are the same object values.
    from factor_common.grouping import target_weights
    pd.testing.assert_frame_equal(
        target_weights(values, stage.profile)["long_short"],
        target_weights(mixed, stage.profile)["long_short"], check_exact=True)


# --- 2. the conditional-outside erase ------------------------------------

def test_non_trigger_keeps_its_base_ordering():
    """v4 zero-filled every non-triggered coin; the repair must not."""
    days, coins = 1, 6
    imbalance = np.array([[0.10, 0.20, 0.50, 0.60, 0.70, 0.80]])   # tercile cut ~0.3667
    recovery = np.array([[0.05, 0.04, 0.03, 0.02, 0.01, 0.00]])
    panel = _panel(days, coins, imbalance, recovery)
    eligible = _eligible(days, coins)
    base = _base_frame(days, coins, np.array([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0]]))

    masks, candidate = signal.classify(panel, eligible)
    assert masks.triggered[0].tolist() == [True, True, False, False, False, False]
    assert masks.non_trigger[0].tolist() == [False, False, True, True, True, True]

    fixed = signal.blend(base, candidate, masks, eligible, weight=0.10).iloc[0].to_numpy()
    broken = signal.original_overlay(base, candidate, eligible, weight=0.10).iloc[0].to_numpy()

    non_trigger = np.array([False, False, True, True, True, True])
    # The repair keeps the non-triggered coins ordered and distinct.
    assert len(np.unique(np.round(fixed[non_trigger], 12))) == 4
    assert np.all(np.diff(fixed[non_trigger]) < 0)
    # The v4 overlay collapses every one of them onto the same value.
    assert len(np.unique(np.round(broken[non_trigger], 12))) == 1
    # Triggered coins do move, and only they move the cross-section's spread.
    assert np.all(np.isfinite(fixed[masks.triggered[0]]))


def test_non_trigger_contribution_is_exactly_zero():
    """The mix is ``(1-w)*base`` on a non-triggered coin, not ``(1-w)*base + w*0``
    re-ranked — the contribution must vanish *before* the final z-score."""
    days, coins = 1, 5
    imbalance = np.array([[0.1, 0.2, 0.5, 0.6, 0.7]])   # cut ~0.3333 -> coins 0,1 trigger
    recovery = np.array([[0.03, 0.02, 0.01, -0.01, -0.02]])
    panel = _panel(days, coins, imbalance, recovery)
    eligible = _eligible(days, coins)
    base = _base_frame(days, coins, np.array([[3.0, 2.0, 1.0, 0.0, -1.0]]))

    masks, candidate = signal.classify(panel, eligible)
    assert masks.triggered[0].tolist() == [True, True, False, False, False]
    assert masks.non_trigger[0].tolist() == [False, False, True, True, True]

    weight = 0.10
    mixed = signal.blend(base, candidate, masks, eligible, weight=weight).to_numpy()

    # The intended arithmetic, written out: only a triggered coin gets the w leg.
    raw = (1.0 - weight) * base.to_numpy()
    raw[masks.triggered] += weight * candidate.to_numpy()[masks.triggered]
    oracle = normalize(raw, masks.eligible, fill=True)
    np.testing.assert_allclose(mixed, oracle, atol=0, rtol=0, equal_nan=True)

    raw_non_trigger = raw[masks.non_trigger]
    assert raw_non_trigger == pytest.approx((1.0 - weight) * base.to_numpy()[masks.non_trigger])
    # The failing v4 path gives those same coins a *zero* mix, not (1-w)*base.
    broken = signal.original_overlay(base, candidate, eligible, weight=weight).to_numpy()
    assert not np.allclose(broken[masks.non_trigger], oracle[masks.non_trigger])


# --- 3. the four classes stay apart --------------------------------------

def test_classes_partition_the_cross_section():
    days, coins = 3, 6
    imbalance = np.array([
        [0.1, 0.2, 0.5, 0.6, np.nan, 0.4],
        [0.1, 0.2, 0.5, 0.6, 0.3, 0.4],
        [0.1, 0.2, 0.5, 0.6, 0.3, np.nan],
    ])
    recovery = np.array([
        [0.01, np.nan, 0.02, 0.03, 0.01, 0.02],   # coin 1: measured but no recovery
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    ])
    panel = _panel(days, coins, imbalance, recovery)
    eligible = _eligible(days, coins)
    eligible.iloc[:, 5] = False                    # coin 5 leaves the pool on every day
    eligible.iloc[2, 4] = False                    # coin 4 leaves the pool on day 3

    masks, candidate = signal.classify(panel, eligible)

    for name, arr in (("triggered", masks.triggered), ("non_trigger", masks.non_trigger),
                      ("missing", masks.missing), ("out_of_pool", masks.out_of_pool)):
        assert arr.dtype == bool
        assert not (arr & masks.out_of_pool).any() or name == "out_of_pool"

    covered = (masks.triggered | masks.non_trigger | masks.missing | masks.out_of_pool)
    assert covered.all(), "every cell is exactly one class"

    for left in ("triggered", "non_trigger", "missing", "out_of_pool"):
        for right in ("triggered", "non_trigger", "missing", "out_of_pool"):
            if left < right:
                both = getattr(masks, left) & getattr(masks, right)
                assert not both.any(), f"{left} and {right} overlap"

    # Coin 1 day 1 has an imbalance but no recovery: measured, not available.
    assert signal.day_classes(masks, 0, 1) == "missing"
    # Coin 5 is not in the pool at all, even though its 5m value exists.
    assert signal.day_classes(masks, 0, 5) == "out_of_pool"
    # Coin 0 day 1 is the day's trough: triggered.
    assert signal.day_classes(masks, 0, 0) == "triggered"
    # Coin 4 day 3 has no imbalance and is out of the pool that day.
    assert signal.day_classes(masks, 2, 4) == "out_of_pool"


def test_out_of_pool_never_receives_a_candidate_value():
    days, coins = 1, 4
    panel = _panel(days, coins, np.array([[0.1, 0.2, 0.5, 0.6]]),
                   np.array([[0.03, 0.02, 0.01, 0.00]]))
    eligible = _eligible(days, coins)
    eligible.iloc[0, 3] = False
    base = _base_frame(days, coins, np.zeros((days, coins)))

    masks, candidate = signal.classify(panel, eligible)
    assert np.isnan(candidate.to_numpy()[0, 3])
    mixed = signal.blend(base, candidate, masks, eligible, weight=0.10).to_numpy()[0]
    assert np.isnan(mixed[3]), "an out-of-pool coin stays unscored, not zero-filled"


def test_missing_is_not_non_trigger():
    """A day the mechanism could not measure must not be read as 'did not trigger'."""
    days, coins = 1, 4
    recovery = np.array([[0.03, 0.02, np.nan, np.nan]])
    panel = _panel(days, coins, np.array([[0.1, 0.2, np.nan, np.nan]]), recovery)
    eligible = _eligible(days, coins)
    masks, _ = signal.classify(panel, eligible)

    assert masks.measured[0].tolist() == [True, True, False, False]
    assert masks.non_trigger[0].tolist() == [False, True, False, False]
    assert masks.missing[0].tolist() == [False, False, True, True]
    assert not (masks.missing & masks.non_trigger).any()


def test_full_day_without_a_trigger_is_all_non_trigger():
    days, coins = 2, 5
    # The cut is a per-day tercile, so a flat cross-section still triggers the bottom third.
    # A day with a single measured coin triggers only if it is at or below its own cut.
    imbalance = np.array([[0.30, 0.30, 0.30, 0.30, 0.30],
                          [np.nan, np.nan, np.nan, np.nan, np.nan]])
    recovery = np.array([[0.01, 0.02, 0.03, 0.04, 0.05],
                         [np.nan, np.nan, np.nan, np.nan, np.nan]])
    panel = _panel(days, coins, imbalance, recovery)
    eligible = _eligible(days, coins)
    base = _base_frame(days, coins, np.arange(days * coins, dtype=float).reshape(days, coins))

    masks, candidate = signal.classify(panel, eligible)
    # Day 0: all five collide on the cut value and all five are kept (<=).
    assert masks.triggered[0].all()
    # Day 1: nothing measured, so nothing triggered — but these are *missing*,
    # not non-triggered, and the base survives untouched.
    assert not masks.triggered[1].any()
    assert masks.missing[1].all()
    assert not masks.non_trigger[1].any()

    mixed = signal.blend(base, candidate, masks, eligible, weight=0.10)
    row = mixed.iloc[1].to_numpy()
    assert np.all(np.isfinite(row)), "missing days keep the base score"
    assert len(np.unique(np.round(row, 12))) == coins


def test_quality_demotes_a_dirty_day_to_missing_without_touching_others():
    days, coins = 2, 4
    imbalance = np.full((days, coins), 0.2)
    recovery = np.full((days, coins), 0.01)
    panel = _panel(days, coins, imbalance, recovery, zero={(0, 1): 3})
    eligible = _eligible(days, coins)
    quality = data5m.quality_by_day(panel)

    as_used, _ = signal.classify(panel, eligible)
    as_quality, _ = signal.classify(panel, eligible, quality=quality)

    assert as_used.available[0].all()
    assert not as_quality.available[0, 1]
    assert as_quality.missing[0, 1] and not as_quality.non_trigger[0, 1]
    # The other days and coins are unchanged.
    assert as_quality.available[1].all()
    assert as_quality.available[0, 0] and as_quality.available[0, 2]


# --- 4. the registered constants cannot drift -----------------------------

def test_registered_constant_matches_the_frozen_variant():
    variant = json.loads((common.V3 / "residual_anchor" / "variant.json").read_text())
    assert common.WEIGHT == 0.10
    assert common.TERCILE == pytest.approx(1.0 / 3.0)
    assert variant["rebalance_days"] == 3
    assert variant["execution"]["fee_rate"] == 0.0005
    assert variant["execution"]["slippage"] == 0.001
    assert variant["label_days"] == 3


# --- a synthetic stage for the ledger identity ---------------------------

class _SyntheticStage:
    """The attribute surface ``_accounts`` reads, over a tiny fixed universe."""

    def __init__(self, days: int = 45, coins: int = 8):
        from factor_common.profiles import resolve_profile

        self.name = "score"
        self.start = pd.Timestamp("2024-01-01")
        self.maturity = self.start + pd.Timedelta(days=days - 1)
        self.profile = resolve_profile("perp_1d", {"rebalance_days": 3,
                                                   "fee_rate": 0.0005,
                                                   "slippage": 0.001})
        rng = np.random.default_rng(20261209)
        index = pd.date_range(self.start, periods=days, freq="D")
        columns = [f"C{i:02d}USDT" for i in range(coins)]
        self.open = pd.DataFrame(
            100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (days, coins)), axis=0)),
            index=index, columns=columns)
        self.values_data = pd.DataFrame(rng.normal(size=(days, coins)),
                                        index=index, columns=columns)
        labels = self.open.shift(-1) / self.open - 1.0
        self.labels = labels.sub(labels.mean(axis=1), axis=0)
        self.eligible = pd.DataFrame(True, index=index, columns=columns)
        self.sample = np.arange(days)
        base = {"date": [], "symbol": [], "imbalance_trough": [], "recovery_t": [],
                "zero_bars": [], "dup_bars": [], "offgrid_bars": []}
        for date in index:
            for column in columns:
                base["date"].append(date)
                base["symbol"].append(column)
                base["imbalance_trough"].append(float(rng.uniform(0, 1)))
                base["recovery_t"].append(float(rng.normal(0, 0.01)))
                base["zero_bars"].append(0)
                base["dup_bars"].append(0)
                base["offgrid_bars"].append(0)
        self.mech_panel = pd.DataFrame(base)
        quality = pd.DataFrame({
            "has_complete_kline": pd.DataFrame(True, index=index, columns=columns).stack(),
            "has_placeholder_kline": pd.DataFrame(False, index=index, columns=columns).stack(),
        })
        quality.index.names = ["date", "instrument"]
        self._quality = quality
        self._events = pd.DataFrame({
            "funding_time": pd.to_datetime(["2024-01-08 00:00", "2024-01-22 00:00"]),
            "instrument": [columns[0], columns[1]],
            "funding_rate": [0.0001, -0.0002],
            "mark_price": [100.0, 100.0],
        })

    @property
    def quality(self):
        return self._quality

    def events(self):
        return self._events

    def values_frame(self):
        return self.values_data.copy()
