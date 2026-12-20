"""Regressions for the event-level funding round.

Each test pins one rule that could silently change what the registered candidate
means:

1. event selection inside the 24h window that ends at the cutoff
2. the cutoff is a hard right edge: an event after it never enters the score
3. a settlement interval change rescales each event by its *own* interval
4. a dropped settlement (a gap of two intervals) and a thin window both go to NaN
5. weight 0 is an exact identity through the real ``factor_common`` account
6. the package contains no forbidden look-ahead construction
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.funding_event_2026_12_10 import common, signal, verify


def _events(rows) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=["funding_time", "instrument", "funding_rate"])
    frame["funding_time"] = pd.to_datetime(frame["funding_time"], utc=True)
    frame["rate_type"] = "Regular"
    return frame


def _score(events, date="2024-01-02", symbol="AAAUSDT"):
    prepared = signal.prepare(events)
    matrices = signal.window_matrices(prepared, pd.DatetimeIndex([date]), [symbol])
    return matrices


# --- 1. event selection ----------------------------------------------------

def test_window_selects_only_events_between_start_and_cutoff():
    events = _events([
        ("2024-01-01 16:00", "AAAUSDT", 0.0001),   # before the window start
        ("2024-01-02 00:00", "AAAUSDT", 0.0002),   # inside
        ("2024-01-02 08:00", "AAAUSDT", 0.0001),   # inside
        ("2024-01-02 16:00", "AAAUSDT", -0.0005),  # inside, and last
    ])
    matrices = _score(events)
    assert matrices["count"].iloc[0, 0] == 3

    earlier = (0.0002 + 0.0001) / 2 * 24 / 8
    last = -0.0005 * 24 / 8
    expected = earlier - last
    assert matrices["score"].iloc[0, 0] == pytest.approx(expected, rel=1e-12)


def test_first_event_of_a_day_is_inside_the_window():
    """The window starts at ``D-1 23:50``, so ``D 00:00`` belongs to ``D``."""
    events = _events([
        ("2024-01-01 08:00", "AAAUSDT", 0.0003),
        ("2024-01-01 16:00", "AAAUSDT", 0.0003),
        ("2024-01-02 00:00", "AAAUSDT", 0.0003),
        ("2024-01-02 08:00", "AAAUSDT", 0.0003),
        ("2024-01-02 16:00", "AAAUSDT", -0.0004),
    ])
    matrices = _score(events)
    assert matrices["count"].iloc[0, 0] == 3
    assert matrices["daily_mean"].iloc[0, 0] == pytest.approx(
        (0.0003 + 0.0003 - 0.0004) / 3, rel=1e-12)


# --- 2. cutoff -------------------------------------------------------------

def test_event_after_the_cutoff_never_enters_the_score():
    events = _events([
        ("2024-01-01 16:00", "AAAUSDT", 0.0001),
        ("2024-01-02 00:00", "AAAUSDT", 0.0002),
        ("2024-01-02 08:00", "AAAUSDT", 0.0001),
        ("2024-01-02 16:00", "AAAUSDT", -0.0005),
        ("2024-01-02 23:55", "AAAUSDT", 0.0500),   # after the 23:50 cutoff
    ])
    matrices = _score(events)
    assert matrices["count"].iloc[0, 0] == 3
    clean = _score(_events([
        ("2024-01-01 16:00", "AAAUSDT", 0.0001),
        ("2024-01-02 00:00", "AAAUSDT", 0.0002),
        ("2024-01-02 08:00", "AAAUSDT", 0.0001),
        ("2024-01-02 16:00", "AAAUSDT", -0.0005),
    ]))
    assert matrices["score"].iloc[0, 0] == pytest.approx(clean["score"].iloc[0, 0], rel=1e-12)


# --- 3. settlement interval ------------------------------------------------

def test_interval_change_rescales_each_event_by_its_own_gap():
    """8h cadence until 2024-01-02 08:00, then 4h. The last event is a 4h one."""
    events = _events([
        ("2024-01-01 08:00", "AAAUSDT", 0.00008),
        ("2024-01-01 16:00", "AAAUSDT", 0.00008),
        ("2024-01-02 00:00", "AAAUSDT", 0.00008),
        ("2024-01-02 08:00", "AAAUSDT", 0.00008),
        ("2024-01-02 12:00", "AAAUSDT", 0.00004),
        ("2024-01-02 16:00", "AAAUSDT", -0.00004),
    ])
    matrices = _score(events)
    assert matrices["count"].iloc[0, 0] == 4
    # 00:00 and 08:00 are 8h events, 12:00 and 16:00 are 4h events; every rate
    # lands on one common per-24h scale of 0.00024.
    earlier = (0.00008 * 3 + 0.00008 * 3 + 0.00004 * 6) / 3
    last = -0.00004 * 6
    assert matrices["score"].iloc[0, 0] == pytest.approx(earlier - last, rel=1e-12)


def test_unknown_interval_takes_the_coin_day_to_nan():
    """A 3h gap is not a real cadence, so the window is not trusted."""
    events = _events([
        ("2024-01-02 00:00", "AAAUSDT", 0.0001),
        ("2024-01-02 03:00", "AAAUSDT", 0.0001),
        ("2024-01-02 08:00", "AAAUSDT", 0.0001),
        ("2024-01-02 16:00", "AAAUSDT", -0.0005),
    ])
    matrices = _score(events)
    assert matrices["bad_interval"].iloc[0, 0] >= 1
    assert np.isnan(matrices["score"].iloc[0, 0])
    assert not bool(matrices["gate"].iloc[0, 0])


# --- 4. missing handling ---------------------------------------------------

def test_dropped_settlement_is_a_gap_not_a_schedule_change():
    """8h cadence with the 08:00 event missing leaves a 16h gap."""
    events = _events([
        ("2024-01-01 16:00", "AAAUSDT", 0.0001),
        ("2024-01-02 00:00", "AAAUSDT", 0.0001),
        ("2024-01-02 16:00", "AAAUSDT", -0.0005),   # 16h after 00:00
        ("2024-01-03 00:00", "AAAUSDT", 0.0001),
    ])
    prepared = signal.prepare(events)
    gaps = prepared.set_index("funding_time")["gap_hours"]
    assert gaps.loc[pd.Timestamp("2024-01-02 16:00", tz="UTC")] == pytest.approx(16.0)
    matrices = _score(events)
    assert np.isnan(matrices["score"].iloc[0, 0])


def test_thin_window_goes_to_nan():
    events = _events([
        ("2024-01-02 00:00", "AAAUSDT", 0.0001),
        ("2024-01-02 08:00", "AAAUSDT", -0.0005),
    ])
    matrices = _score(events)
    assert matrices["count"].iloc[0, 0] == 2
    assert np.isnan(matrices["score"].iloc[0, 0])
    assert not bool(matrices["gate"].iloc[0, 0])


def test_missing_symbol_stays_nan_and_is_not_filled():
    events = _events([("2024-01-02 00:00", "AAAUSDT", 0.0001)])
    matrices = signal.window_matrices(signal.prepare(events),
                                      pd.DatetimeIndex(["2024-01-02"]), ["AAAUSDT", "BBBUSDT"])
    assert int(matrices["count"].iloc[0, 1]) == 0
    assert np.isnan(matrices["score"].iloc[0, 1])
    assert not matrices["gate"].iloc[0, 1]


def test_interpolated_rate_is_excluded_from_the_signal():
    events = _events([
        ("2024-01-02 00:00", "AAAUSDT", 0.0001),
        ("2024-01-02 08:00", "AAAUSDT", 0.0001),
        ("2024-01-02 16:00", "AAAUSDT", -0.0005),
    ])
    events.loc[events.index[-1], "rate_type"] = "Interpolated"
    matrices = _score(events)
    assert matrices["nonregular"].iloc[0, 0] == 1
    assert np.isnan(matrices["score"].iloc[0, 0])


# --- 5. zero weight is an exact identity -----------------------------------

class _SyntheticStage:
    """Just enough of ``market.Stage`` for ``_accounts``."""

    def __init__(self, days: int = 45, coins: int = 8):
        from factor_common.profiles import resolve_profile

        self.name = "score"
        self.start = pd.Timestamp("2024-01-01")
        self.maturity = self.start + pd.Timedelta(days=days - 1)
        self.profile = resolve_profile("perp_1d", {"rebalance_days": 3,
                                                   "fee_rate": 0.0005,
                                                   "slippage": 0.001})
        rng = np.random.default_rng(20261210)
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


def test_zero_weight_leaves_every_ledger_line_identical(tmp_path):
    from Reinforcement_Learning.dfq_v2.acceptance import _accounts

    stage = _SyntheticStage()
    base = stage.values_frame()
    rng = np.random.default_rng(7)
    candidate = pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)

    mixed = signal.overlay(base, candidate, stage.eligible, weight=0.0)

    left, right = tmp_path / "base", tmp_path / "mixed"
    left.mkdir()
    right.mkdir()
    reports_left = _accounts(base, stage, left, "base")
    reports_right = _accounts(mixed, stage, right, "mixed")

    for book in ("long_short", "long_only"):
        for scenario in ("gross", "trading_net", "all_costs"):
            a = pd.read_csv(left / f"score_base_{book}_{scenario}.csv")
            b = pd.read_csv(right / f"score_mixed_{book}_{scenario}.csv")
            pd.testing.assert_frame_equal(a, b, check_exact=True, obj=f"{book}/{scenario}")


def test_positive_weight_preserves_coins_without_a_candidate_value():
    """A coin with no funding window keeps its base ordering at full ``1-w`` weight.

    The mix is renormalised, so the values are not the base's values; what must
    survive is the ordering. Erasing a missing coin to the cross-sectional zero
    would collapse it onto ``rank 2`` instead of keeping it first.
    """
    index = pd.date_range("2024-01-01", periods=2, freq="D")
    columns = ["A", "B", "C"]
    base = pd.DataFrame([[2.0, 1.0, 0.0], [2.0, 1.0, 0.0]], index=index, columns=columns)
    candidate = pd.DataFrame([[np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]],
                             index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)

    mixed = signal.overlay(base, candidate, eligible, weight=0.10)

    assert mixed.iloc[0].idxmax() == "A"
    assert mixed.iloc[0].tolist() == pytest.approx([1.224744871391589, 0.0, -1.224744871391589], rel=1e-9)


# --- 6. registration and static scan ---------------------------------------

def test_registered_constants_are_frozen():
    assert common.WEIGHT == 0.10
    assert common.MIN_EVENTS == 3
    assert common.CUTOFF == "23:50:00"
    assert common.WINDOW_HOURS == 24.0
    assert common.SCALE_HOURS == 24.0
    assert tuple(common.TRUSTED_INTERVALS_HOURS) == (1.0, 2.0, 4.0, 8.0)
    assert common.BAR_BP_PER_DAY == 2.0
    assert common.EVENT_DIRECTION == 1 and common.DAILY_DIRECTION == -1
    assert len(common.SEGMENTS) == 4


def test_static_scan_is_clean():
    report = verify.static_scan()
    assert report["clean"], report["hits"]
