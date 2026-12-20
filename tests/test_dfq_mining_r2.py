"""Guard rails for the v2 DFQ re-computation (research/dfq_mining_2026_r2).

The central regression is the one that let the archived run leak the
confirmation half into the selection half: ``layered_gate`` copied
``full.quarters`` into ``select.checks["quarters"]``. These tests pin the
corrected contract, the label-maturity boundary, the direction semantics and
the artefacts that were frozen by the two-step run.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning.mining import gate, marginal as M
from Reinforcement_Learning.mining.guard import SealedDataError, sealed_guard
from Reinforcement_Learning.market import Stage
from Reinforcement_Learning.research.dfq_mining_2026_r2 import common as C

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "Reinforcement_Learning" / "research" / "dfq_mining_2026_r2" / "out"


def synthetic(seed: int = 0, days: int = 300, coins: int = 60):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days)
    symbols = [f"S{i:02d}" for i in range(coins)]
    eligible = pd.DataFrame(True, index=dates, columns=symbols)
    labels = pd.DataFrame(rng.normal(size=(days, coins)), index=dates, columns=symbols)
    base = pd.DataFrame(rng.normal(size=(days, coins)), index=dates, columns=symbols)
    return dates, eligible, labels, base


def informative(labels: pd.DataFrame, base: pd.DataFrame, strength: float = 0.30, seed: int = 7):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(strength * labels.to_numpy() + rng.normal(size=base.shape),
                        index=base.index, columns=base.columns)


def five_signals(base: pd.DataFrame, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    return {f"b{i}": pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)
            for i in range(5)}


# --------------------------------------------------- H1 selection contract
def test_select_rules_exclude_quarter_stability():
    assert gate.SELECT_RULES == ("marginal_ci", "residual_ci", "redundancy", "coverage")
    assert "quarters" not in gate.SELECT_RULES
    assert "quarters" in gate.ALL_RULES


def test_layered_gate_never_injects_full_window_quarters():
    """Regression: the selection half must not borrow the full window's quarters."""
    dates, eligible, labels, base = synthetic(1)
    candidate = informative(labels, base)
    signals = five_signals(base)
    members = list(signals.values())
    select_dates = dates[:150]           # 2025Q1 + Q2
    confirm_dates = dates[150:]          # 2025Q3 + Q4

    layered = gate.layered_gate("c", candidate, base, labels, signals, members, eligible,
                                select_dates, confirm_dates)
    direct = gate.selection_gate("c", candidate.loc[select_dates], base.loc[select_dates],
                                 labels.loc[select_dates],
                                 {k: v.loc[select_dates] for k, v in signals.items()},
                                 [m.loc[select_dates] for m in members],
                                 eligible.loc[select_dates])

    assert layered.full.quarters == 4, "full window should see four quarters"
    assert direct.quarters == 2, "selection half only has two quarters"
    assert layered.select.checks["quarters"] is False, "selection must not inherit full.quarters"
    assert layered.select.quarters == direct.quarters
    assert layered.select.verdict == direct.verdict
    assert layered.select.marginal == pytest.approx(direct.marginal, rel=0, abs=0)


def test_layered_gate_source_has_no_full_quarters_override():
    source = inspect.getsource(gate.layered_gate)
    assert "full.quarters >=" not in source, "the override must not come back"
    assert "select.checks = checks" not in source


def test_selection_gate_accepts_with_only_two_quarters():
    dates, eligible, labels, base = synthetic(2, days=120)
    candidate = informative(labels, base)
    signals = five_signals(base)
    members = list(signals.values())
    result = gate.selection_gate("c", candidate, base, labels, signals, members, eligible)
    legacy = gate.gate_candidate("c", candidate, base, labels, signals, members, eligible)
    assert result.checks["marginal_ci"] and result.checks["residual_ci"]
    assert result.quarters == 2
    assert result.verdict == "ACCEPT", "four rules only; two quarters cannot satisfy rule 5"
    assert legacy.verdict == "REJECT", "the archived five-rule gate still wants three quarters"


# ------------------------------------------------------ label boundary rule
def test_matured_window_respects_entry_and_exit():
    dates = pd.date_range("2025-06-20", "2025-07-06")
    h1 = C.matured(dates, C.H1_START, C.H1_END)
    assert h1[-1] == pd.Timestamp("2025-06-26"), "t+4 must stay inside 2025H1"
    assert pd.Timestamp("2025-06-27") not in set(h1)
    h2 = C.matured(dates, C.H2_START, C.H2_END)
    assert h2[0] == pd.Timestamp("2025-07-01"), "first confirmation signal is 07-01 (entry 07-02)"


def test_2026_stage_is_blocked_by_the_seal():
    config = json.loads((C.RUN / "config.json").read_text())
    with sealed_guard():
        with pytest.raises(SealedDataError):
            Stage(C.SNAP, config, "validation", cutoff="2026-02-01", with_labels=False)
        with pytest.raises(SealedDataError):
            Stage(C.SNAP, config, "test_1", with_labels=False)


# --------------------------------------------------------- direction rules
def test_negative_direction_rebuilds_instead_of_flipping():
    dates, eligible, labels, base = synthetic(3, days=150)
    rng = np.random.default_rng(9)
    candidate = pd.DataFrame(rng.normal(size=base.shape), index=base.index, columns=base.columns)
    signals = five_signals(base)

    forward = C.score(candidate, +1, base, labels, eligible, signals, [])
    reverse = C.score(candidate, -1, base, labels, eligible, signals, [])

    assert reverse["marginal_mean"] != pytest.approx(-forward["marginal_mean"], abs=1e-12), \
        "blending a negated signal is not the negative of the original blend"
    np.testing.assert_allclose(reverse["residual"], -forward["residual"].to_numpy(),
                               rtol=0, atol=1e-12, equal_nan=True)
    assert reverse["redundancy"] == pytest.approx(forward["redundancy"], rel=0, abs=1e-12)
    assert reverse["coverage"] == forward["coverage"]

    # the directed panel must reproduce the registered definition exactly
    assert reverse["marginal_mean"] == pytest.approx(
        M.marginal_ic(-candidate, base, labels, eligible=eligible), rel=0, abs=1e-15)


def test_positive_direction_columns_are_identical():
    metrics = pd.read_csv(OUT / "h1_metrics.csv")
    positive = metrics.loc[metrics["direction"] > 0]
    assert len(positive) == 251
    np.testing.assert_array_equal(positive["main_marginal"].to_numpy(),
                                  positive["ctrl_marginal"].to_numpy())
    np.testing.assert_array_equal(positive["main_residual"].to_numpy(),
                                  positive["ctrl_residual"].to_numpy())


# ------------------------------------------------------------ frozen ledger
def test_registry_reproduces_the_archive():
    frozen, config, _, _ = C.load_frozen()
    grammar = C.Grammar(config["max_tokens"], config["window_copies"])
    table = C.registry(frozen, config, grammar)
    archive = pd.read_csv(C.ARCHIVE / "A_marginal" / "candidates.csv")
    assert len(table) == 482
    assert int((table["direction"] < 0).sum()) == 231
    assert int((table["direction"] > 0).sum()) == 251
    assert set(table["formula"]) == set(archive["formula"])
    merged = table.merge(archive[["formula", "weight", "arm"]], on="formula", suffixes=("", "_old"))
    assert (merged["arm"] == merged["arm_old"]).all()
    assert float((merged["weight"] - merged["weight_old"]).abs().max()) < 1e-12


def test_h1_frozen_list_contains_no_confirmation_dates():
    frozen = json.loads((OUT / "h1_frozen.json").read_text())
    assert frozen["last_signal"] == "2025-06-26"
    assert frozen["boundary_excluded_dates"] == ["2025-06-27", "2025-06-28",
                                                 "2025-06-29", "2025-06-30"]
    assert frozen["selection_dates"] == 177
    assert frozen["candidates"] == 482
    assert frozen["roster_sha256"] == C.digest_records(
        frozen["nominations"],
        ("candidate", "direction", "nomination_rank", "main_marginal", "main_ci_low",
         "main_ci_high", "main_residual", "main_res_lo", "main_res_hi"))


def test_isolation_counterproofs_are_identical():
    payload = json.loads((OUT / "isolation.json").read_text())
    assert payload["all_identical"] is True
    for tag, comparison in payload["comparisons"].items():
        assert comparison["roster"] and comparison["metrics"], tag
    probe = payload["boundary_probe"]
    assert probe["last_h1_signal"] == "2025-06-26"
    assert probe["straddling_signal_dates"] == ["2025-06-27", "2025-06-28",
                                                "2025-06-29", "2025-06-30"]


def test_h2_confirmation_cannot_add_nominations():
    for roster in ("main", "ctrl"):
        frozen = json.loads((OUT / "h1_frozen.json").read_text())
        field = "nominations" if roster == "main" else "nominations_ctrl"
        confirmed = pd.read_csv(OUT / f"h2_confirm_{roster}.csv")
        assert list(confirmed["candidate"]) == [n["candidate"] for n in frozen[field]]
        assert confirmed["nomination_rank"].is_monotonic_increasing
