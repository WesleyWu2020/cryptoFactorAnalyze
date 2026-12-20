"""Unit tests for the acceptance rewrite.

Synthetic only, and deliberately about the rule's arithmetic: a band, a z, a beat
count, and the half clause. The one thing that must not drift is that an arm cannot
pass on z alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from Reinforcement_Learning.dfq_acceptance_2026_12_13 import band, common, exposure


def _panel(periods=20, width=10, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=periods, freq="D")
    columns = [f"C{position:02d}" for position in range(width)]
    eligible = pd.DataFrame(True, index=index, columns=columns)
    for position, column in enumerate(columns):
        if position >= width - 3:
            eligible.loc[index[: position % 4], column] = False
    values = rng.normal(size=(periods, width))
    return pd.DataFrame(values, index=index, columns=columns).where(eligible), eligible


def test_the_null_keeps_eligibility_so_no_account_can_halt_on_it():
    panel, eligible = _panel()
    null = band.null_panel(panel, eligible, shift=1)
    mask = eligible.to_numpy(dtype=bool)
    values = null.to_numpy(dtype=float)
    assert np.isfinite(values[mask]).all()
    assert np.isnan(values[~mask]).all()


def test_the_null_moves_the_score_and_is_reproducible():
    panel, eligible = _panel()
    first = band.null_panel(panel, eligible, shift=1)
    again = band.null_panel(panel, eligible, shift=1)
    other = band.null_panel(panel, eligible, shift=2)
    assert first.equals(again)
    assert not first.equals(other)
    mask = eligible.to_numpy(dtype=bool)
    assert not np.allclose(panel.to_numpy(dtype=float)[mask], first.to_numpy(dtype=float)[mask])


def test_halves_split_the_window_in_two_calendar_pieces():
    index = pd.date_range("2026-01-01", "2026-12-31", freq="D")
    series = pd.Series(1e-4, index=index)
    parts = band.halves(series, ("2026-01-01", "2026-12-31"))
    assert set(parts) == {"first", "second"}
    assert parts["first"]["days"] + parts["second"]["days"] == len(index)
    assert parts["first"]["window"][0] == "2026-01-01"
    assert parts["second"]["window"][1] == "2026-12-31"


def test_the_rule_requires_all_three_clauses():
    """An arm that clears z but fails the beat count, or the halves, must not pass."""
    assert band.decide(2.0, 8, True)["accepted"] is True
    assert band.decide(1.0, 8, True)["accepted"] is False
    assert band.decide(2.0, 5, True)["accepted"] is False
    assert band.decide(2.0, 8, False)["accepted"] is False
    assert band.decide(None, 8, True)["accepted"] is False
    # exactly at the seventh of eight nulls is the boundary the rule names
    assert band.decide(2.0, 7, True)["accepted"] is True


def test_the_beat_clause_matches_the_registered_fraction():
    k = common.K_NULLS
    assert round(common.RULE["empirical_beat_fraction"] * k) == 7
    assert common.RULE["z_min"] == pytest.approx(1.6448536269514722, abs=1e-12)
    assert common.RULE["requires_both_halves"] is True


def test_the_rewrite_table_covers_open_and_closed_and_names_a_replacement():
    for row in common.REWRITES:
        assert row["status"] in {"open", "closed"}
        assert row["old"] and row["new"] and row["why"]
    ids = [row["id"] for row in common.REWRITES]
    assert len(ids) == len(set(ids))
    assert any(row["status"] == "open" for row in common.REWRITES)
    assert any(row["id"] == "W1" for row in common.REWRITES)


def test_the_economic_anchor_is_stated_in_band_units():
    assert "+2 bp/day" in common.ECONOMIC_ANCHOR["old"]
    assert "band" in common.ECONOMIC_ANCHOR["new"]


def test_exposure_separates_panel_reads_from_reported_numbers():
    report = exposure.build()
    assert report["conclusion"]["clean_for_arms"] is True
    assert report["conclusion"]["clean_for_base"] is False
    months = report["months"]
    assert months
    touched = [name for name, row in months.items() if row["has_a_reported_number"]]
    assert touched, "the base pool's 2026 numbers should be found in the archive"
    assert all(isinstance(row["reads_panel_data"], list) for row in months.values())


def test_the_window_is_pinned_not_read_live():
    # A repo-local file rather than pytest's tmp dir: the sandbox shim cannot create sockets
    # for the tmp root and refuses rmdir here, but plain file write/unlink is fine.
    pin = Path(__file__).resolve().parent / "_scratch_window.json"
    try:
        assert not pin.exists() or pin.unlink()
        live = common.resolved_window(pin.parent)
        assert live[0] == common.OOS[0]
        pin.write_text('{"start": "2026-01-01", "end": "2026-12-12"}\n', encoding="utf-8")
        assert common.resolved_window(pin) == ["2026-01-01", "2026-12-12"]
        assert common.resolved_window(pin.parent) == ["2026-01-01", "2026-12-12"]
    finally:
        if pin.exists():
            pin.unlink()


def test_the_registration_declares_zero_label_reads():
    assert common.REGISTRATION["budget"]["labels_read"] == 0
    assert common.REGISTRATION["budget"]["confirmation_reads"] == 0
    assert common.REGISTRATION["nulls_per_arm"] == 8
