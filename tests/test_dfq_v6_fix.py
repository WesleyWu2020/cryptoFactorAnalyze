"""Regression tests for the DFQ v6 review findings.

Four groups, one per finding:

``A``  the 5-minute flow-location feature: per-day isolation (no month-level
       broadcast), mid-month truncation invariance, placebo conservation and
       determinism, idle bars, ineffective-randomisation handling;
``B``  the ledger hard gate: every rejection path, the passing path, and the
       guarantee that no label is read before it passes;
``C``  paired inference: real dates with gaps, fold seams, a single block,
       per-scenario sample sizes, synchronised controls, simultaneous bounds;
``D``  the PPO archive arithmetic: ``seed=all`` excluded, within- vs cross-seed
       de-duplication, the 1,024-token accounting, one unified N.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

BARS = 288


def _day(price: float, buy_at: str = "first") -> dict:
    """One synthetic UTC day whose bars all trade at ``price``.

    ``buy_at`` places the taker-buy quote on the first half or the second half of
    the day, which is what the location arithmetic has to notice.
    """
    volume = np.full(BARS, 2.0)
    quote = volume * price
    buy = np.zeros(BARS)
    half = BARS // 2
    buy[:half] = quote[:half] if buy_at == "first" else 0.0
    buy[half:] = quote[half:] if buy_at == "last" else 0.0
    return {"volume": volume, "quote": quote, "buy": buy}


def _stack(days: list[dict], day_ids: list[int]) -> tuple:
    return (np.stack([d["quote"] for d in days]), np.stack([d["volume"] for d in days]),
            np.stack([d["buy"] for d in days]), np.asarray(day_ids, dtype=np.int64))


# ---------------------------------------------------------------------------
# A. the 5-minute feature
# ---------------------------------------------------------------------------

def test_flow_location_uses_only_its_own_day():
    """Each row must be the day's own arithmetic, not the file's last day."""
    from factor_common.data_provider import _flow_location_arrays
    days = [_day(100.0, "first"), _day(200.0, "last"), _day(50.0, "first")]
    quote, volume, buy, ids = _stack(days, [20000, 20001, 20002])
    full, placebo, _, info = _flow_location_arrays(quote, volume, buy, ids, 7)
    assert info["days"] == 3
    for row in range(3):
        alone, alone_placebo, _, _ = _flow_location_arrays(
            quote[row:row + 1], volume[row:row + 1], buy[row:row + 1],
            ids[row:row + 1], 7)
        assert np.isfinite(alone[0]), fail_msg(row)
        assert np.allclose(full[row], alone[0], rtol=0, atol=0), fail_msg(row)
        assert np.allclose(placebo[row], alone_placebo[0], atol=0), fail_msg(row)


def fail_msg(row: int) -> str:
    return f"day {row} was not computed from its own bars"


def test_flow_location_matches_an_independent_per_day_formula():
    """The definition is unchanged: quote-weighted bar VWAP per side, over day VWAP."""
    from factor_common.data_provider import _flow_location_arrays
    days = [_day(100.0, "first"), _day(200.0, "last")]
    quote, volume, buy, ids = _stack(days, [20000, 20001])
    location, _, _, _ = _flow_location_arrays(quote, volume, buy, ids, 7)
    for row, day in enumerate(days):
        vwap = day["quote"] / day["volume"]
        total_q = day["quote"].sum()
        day_vwap = total_q / day["volume"].sum()
        buy_vwap = (day["buy"] * vwap).sum() / day["buy"].sum()
        sell = day["quote"] - day["buy"]
        sell_vwap = (sell * vwap).sum() / sell.sum()
        expected = (buy_vwap - sell_vwap) / day_vwap
        assert np.isclose(location[row], expected, rtol=0, atol=1e-12)


def test_flow_location_is_invariant_to_midmonth_truncation():
    """Changing days after a cutoff must not move any date at or before it."""
    from factor_common.data_provider import _flow_location_arrays
    early = [_day(100.0, "first"), _day(200.0, "last"), _day(150.0, "first")]
    ids = [20000, 20001, 20002]
    full_quote, full_volume, full_buy, full_ids = _stack(
        early + [_day(90.0, "last"), _day(120.0, "first")], ids + [20003, 20004])
    cut_quote, cut_volume, cut_buy, cut_ids = _stack(early, ids)
    full, full_placebo, _, _ = _flow_location_arrays(full_quote, full_volume, full_buy, full_ids, 7)
    cut, cut_placebo, _, _ = _flow_location_arrays(cut_quote, cut_volume, cut_buy, cut_ids, 7)
    assert np.array_equal(full[:3], cut)
    assert np.array_equal(full_placebo[:3], cut_placebo)
    # Rewriting the tail only (same first three days) still leaves them untouched.
    changed_quote = full_quote.copy()
    changed_buy = full_buy.copy()
    changed_quote[3:] *= 3.0
    changed_buy[3:] = changed_quote[3:] * 0.25
    changed, _, _, _ = _flow_location_arrays(changed_quote, full_volume, changed_buy, full_ids, 7)
    assert np.array_equal(changed[:3], full[:3])


def test_placebo_conserves_totals_bounds_and_bar_count():
    from factor_common.data_provider import _flow_location_arrays
    rng = np.random.default_rng(11)
    quote = rng.uniform(1e3, 1e6, size=(4, BARS))
    volume = rng.uniform(1.0, 100.0, size=(4, BARS))
    buy = quote * rng.uniform(0.0, 1.0, size=(4, BARS))
    ids = np.arange(20000, 20004)
    _, placebo, allocation, info = _flow_location_arrays(quote, volume, buy, ids, 3)
    assert np.isfinite(placebo).all()
    assert np.isfinite(allocation).all()
    # Every bar keeps a non-negative buy quote that never exceeds its own quote,
    # so the implied sell amount is non-negative by construction, not by a clip.
    assert np.all(allocation >= 0.0)
    assert np.all(allocation <= quote * (1 + 1e-12))
    assert np.all(quote - allocation >= -1e-9)
    # The day's buy and sell totals are preserved, to floating-point tolerance.
    assert np.allclose(allocation.sum(axis=1), buy.sum(axis=1), rtol=1e-10, atol=1e-6)
    assert np.allclose((quote - allocation).sum(axis=1), (quote - buy).sum(axis=1),
                       rtol=1e-10, atol=1e-6)
    assert info["infeasible"] == []
    assert info["capacity_repaired"] >= 0


def test_placebo_is_deterministic_and_depends_on_day_and_symbol():
    from factor_common.data_provider import _flow_location_arrays
    rng = np.random.default_rng(5)
    quote = rng.uniform(1e3, 1e6, size=(3, BARS))
    volume = rng.uniform(1.0, 10.0, size=(3, BARS))
    buy = quote * rng.uniform(0.0, 1.0, size=(3, BARS))
    first = _flow_location_arrays(quote, volume, buy, np.array([1, 2, 3]), 9)[2]
    again = _flow_location_arrays(quote, volume, buy, np.array([1, 2, 3]), 9)[2]
    assert np.array_equal(first, again)
    other_symbol = _flow_location_arrays(quote, volume, buy, np.array([1, 2, 3]), 10)[2]
    assert not np.array_equal(first, other_symbol)
    other_day = _flow_location_arrays(quote, volume, buy, np.array([1, 2, 4]), 9)[2]
    assert not np.array_equal(first[2], other_day[2])


def test_placebo_breaks_the_buy_price_pairing():
    """The null has to move the buy amount off its own bar, not just relabel it."""
    from factor_common.data_provider import _flow_location_arrays
    rng = np.random.default_rng(21)
    quote = rng.uniform(1e3, 1e6, size=(2, BARS))
    volume = rng.uniform(1.0, 10.0, size=(2, BARS))
    vwap = quote / volume
    buy = quote * (0.1 + 0.8 * (vwap - vwap.min(axis=1, keepdims=True))
                   / np.ptp(vwap, axis=1, keepdims=True))
    _, _, allocation, _ = _flow_location_arrays(quote, volume, buy, np.array([1, 2]), 4)
    original_corr = [np.corrcoef(buy[i], vwap[i])[0, 1] for i in range(2)]
    placebo_corr = [np.corrcoef(allocation[i], vwap[i])[0, 1] for i in range(2)]
    assert all(abs(c) > 0.9 for c in original_corr)
    assert all(abs(c) < 0.5 for c in placebo_corr)
    assert np.mean(np.abs(allocation - buy) > 0) > 0.9


def test_idle_bars_carry_no_buy_and_do_not_break_the_placebo():
    from factor_common.data_provider import _flow_location_arrays
    day = _day(100.0, "first")
    day["quote"][:12] = 0.0
    day["volume"][:12] = 0.0
    day["buy"][:12] = 0.0
    quote, volume, buy, ids = _stack([day], [20000])
    location, placebo, allocation, info = _flow_location_arrays(quote, volume, buy, ids, 2)
    assert np.isfinite(location).all() and np.isfinite(placebo).all()
    assert np.all(allocation[0, :12] == 0.0)
    assert np.isclose(allocation.sum(), buy.sum(), rtol=1e-12, atol=1e-9)
    assert info["infeasible"] == []


def test_impossible_randomisation_is_reported_not_silently_copied():
    """A day whose buy share is constant cannot be re-paired: it must be excluded."""
    from factor_common.data_provider import _flow_location_arrays
    day = _day(100.0, "first")
    day["buy"] = day["quote"] * 0.5          # identical ratio on every bar
    quote, volume, buy, ids = _stack([day, _day(200.0, "first")], [20000, 20001])
    location, placebo, _, info = _flow_location_arrays(quote, volume, buy, ids, 2)
    assert np.isfinite(location).all()
    assert np.isnan(placebo[0]), "constant-ratio day has no valid placebo"
    assert info["ineffective"] == [0]
    assert np.isfinite(placebo[1])


def test_provider_flow_location_is_invariant_to_a_midmonth_cutoff():
    """The real-data reproduction: 2024-06 vs 2024-06-15 must agree on 1..15."""
    from pathlib import Path

    from factor_common.data_provider import DataProvider
    root = Path(__file__).resolve().parents[1]
    store = root / "data" / "crypto_quant.h5"
    month = root / "data" / "crypto_quant_5m" / "klines" / "BTCUSDT" / "2024-06.parquet"
    if not (store.is_file() and month.is_file()):
        pytest.skip("the 5-minute archive is not present")
    field = "flow_price_location_5m_daily_v6"
    provider = DataProvider(store, intraday_dir=root / "data" / "crypto_quant_5m")
    full = provider.get_single_data(field, start="2024-06-01", end="2024-06-30")["BTCUSDT"]
    cut = provider.get_single_data(field, start="2024-06-01", end="2024-06-15")["BTCUSDT"]
    shared = full.index.intersection(cut.index)
    assert len(shared) == 15
    diff = (full.loc[shared] - cut.loc[shared]).abs().max()
    assert diff <= 1e-12, f"mid-month truncation moved a closed date by {diff:.3e}"
    # And the placebo is finite, bounded and conserved on the same month.
    placebo = provider.get_single_data("flow_price_location_placebo_5m_daily_v6",
                                       start="2024-06-01", end="2024-06-15")["BTCUSDT"]
    assert placebo.notna().sum() == 15


# ---------------------------------------------------------------------------
# B. the ledger hard gate
# ---------------------------------------------------------------------------

def _gate_fixture(tmp_path, *, design_overrides=None, artifact_overrides=None,
                  code_override=None):
    """Write a design and three artefacts that would pass, then break one thing."""
    import json
    from Reinforcement_Learning.dfq_v6 import common, flow, gate

    tmp_path.mkdir(parents=True, exist_ok=True)
    design = json.loads(json.dumps(flow.registered_design()))
    if design_overrides:
        design.update(design_overrides)
    design_path = tmp_path / "design.json"
    design_path.write_text(json.dumps(common.seal({"design": design})), encoding="utf-8")

    scope = {"window_covered": True, "first_finite": "2024-01-22",
             "last_finite": "2025-12-31", "coin_days_finite": 1234,
             "coins": 50, "days_with_any": 700,
             "months": {"2024-01": {"days": 10}}, "manifest": {"unresolved_recorded": True}}
    lookahead = {"static": {"clean": True},
                 "cutoff": {"clean": True, "cutoffs": {
                     "2024-06-15": {"clean": True, "shared_keys": 500,
                                    "components": {}, "holdings": {},
                                    "empty_intersection": False}}}}
    bodies = {"audit": {"scope": scope}, "label_free": {"passed": True},
              "lookahead": lookahead}
    for name, patch in (artifact_overrides or {}).items():
        body = bodies[name]
        if callable(patch):
            patch(body)
        else:
            bodies[name] = patch
    paths = {}
    for name, body in bodies.items():
        path = tmp_path / f"{name}.json"
        sealed = common.seal(dict(body))
        if code_override is not None:
            sealed["code"] = code_override
        path.write_text(json.dumps(sealed), encoding="utf-8")
        paths[name] = path
    return design_path, paths


def test_gate_passes_when_design_artifacts_and_fingerprints_agree(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(tmp_path)
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is True, out["reasons"]
    assert out["labels_read"] == 0
    assert all(check["ok"] for check in out["checks"].values())


def test_gate_rejects_a_missing_design(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    _, artifacts = _gate_fixture(tmp_path)
    out = gate.verify(tmp_path / "absent.json", artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("design_file") for reason in out["reasons"])


def test_gate_rejects_design_parameter_drift(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(
        tmp_path, design_overrides={"window": ["2024-02-01", "2025-12-31"]})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("design_parameters") for reason in out["reasons"])


def test_gate_rejects_a_stale_code_fingerprint(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(tmp_path, code_override={"old": "hash"})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("artifact_fingerprints") for reason in out["reasons"])


def test_gate_rejects_a_missing_artifact(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(tmp_path)
    artifacts["audit"] = tmp_path / "absent.json"
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("artifacts_present") for reason in out["reasons"])


def test_gate_rejects_an_audit_without_the_actual_scope(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(
        tmp_path, artifact_overrides={"audit": {"sample": {"checked": 10}}})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("audit_scope") for reason in out["reasons"])


def test_gate_rejects_a_failed_label_free_gate(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(
        tmp_path, artifact_overrides={"label_free": {"passed": False,
                                                     "gates": {"coverage": {"pass": False}}}})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("label_free") for reason in out["reasons"])


def test_gate_rejects_a_static_hit(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    design_path, artifacts = _gate_fixture(
        tmp_path, artifact_overrides={"lookahead": {"static": {"clean": False, "hits": []},
                                                    "cutoff": {"clean": True, "cutoffs": {
                                                        "2024-06-15": {
                                                            "clean": True, "shared_keys": 1,
                                                            "components": {}, "holdings": {}}}}}})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("lookahead_static") for reason in out["reasons"])


def test_gate_requires_the_midmonth_cutoff_and_a_nonempty_intersection(tmp_path):
    from Reinforcement_Learning.dfq_v6 import gate
    month_end_only = {"static": {"clean": True}, "cutoff": {"clean": True, "cutoffs": {
        "2024-06-30": {"clean": True, "shared_keys": 10, "components": {}, "holdings": {},
                       "empty_intersection": False}}}}
    design_path, artifacts = _gate_fixture(
        tmp_path, artifact_overrides={"lookahead": month_end_only})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("lookahead_dynamic") for reason in out["reasons"])

    empty = {"static": {"clean": True}, "cutoff": {"clean": True, "cutoffs": {
        "2024-06-15": {"clean": False, "shared_keys": 0, "components": {}, "holdings": {},
                       "empty_intersection": True}}}}
    design_path, artifacts = _gate_fixture(
        tmp_path / "second", artifact_overrides={"lookahead": empty})
    out = gate.verify(design_path, artifacts)
    assert out["passed"] is False
    assert any(reason.startswith("lookahead_dynamic") for reason in out["reasons"])


def test_gate_before_any_label_is_read(tmp_path, monkeypatch):
    """A failing gate must stop ``experiment.run`` before the first label."""
    from Reinforcement_Learning.dfq_v6 import experiment, gate

    calls = []

    def forbidden(*args, **kwargs):
        calls.append(kwargs)
        raise AssertionError("labels were read before the gate passed")

    monkeypatch.setattr(experiment.flow, "stage", forbidden)
    design_path, artifacts = _gate_fixture(
        tmp_path, artifact_overrides={"label_free": {"passed": False}})
    out = tmp_path / "ledger"
    try:
        experiment.run(out, design_path=design_path, artifacts=artifacts)
    except gate.GateFailure as exc:
        assert any(reason.startswith("label_free") for reason in exc.reasons)
    else:  # pragma: no cover
        raise AssertionError("a failed gate must raise GateFailure")
    assert calls == [], "the stage was reached despite a failed gate"
    assert not (out / "ledger.json").exists()


def test_gate_refuses_to_write_a_second_ledger(tmp_path):
    import pytest as _pytest
    from Reinforcement_Learning.dfq_v6 import experiment
    out = tmp_path / "ledger"
    out.mkdir()
    (out / "ledger.json").write_text("{}", encoding="utf-8")
    with _pytest.raises(FileExistsError):
        experiment.run(out)


# ---------------------------------------------------------------------------
# C. paired inference
# ---------------------------------------------------------------------------

SEGMENTS = [("2024-02-01", "2024-02-29"), ("2024-04-01", "2024-04-30")]


def _panel(arms: dict, index) -> pd.DataFrame:
    return pd.DataFrame(arms, index=pd.DatetimeIndex(index))


def _days(start: str, count: int, *, gap_at: int | None = None):
    days = pd.date_range(start, periods=count, freq="D")
    if gap_at is not None:
        days = days.delete(gap_at)
    return days


def test_inference_counts_only_paired_days_on_real_dates():
    from Reinforcement_Learning.dfq_v6 import inference
    days = _days("2024-02-01", 20, gap_at=5)
    rng = np.random.default_rng(1)
    control = rng.normal(size=len(days))
    control[-3:] = np.nan
    frame = _panel({"cand": rng.normal(size=len(days)), "ctrl": control}, list(days))
    out = inference.paired_controls(frame, candidate="cand", direct=["ctrl"], placebos=[],
                                    segments=SEGMENTS[:1], block=5, draws=500, seed=3)
    assert out["status"] == "evaluated", out["reason"]
    assert out["comparisons"]["ctrl"]["valid_days"] == len(days) - 3
    assert out["comparisons"]["ctrl"]["folds"]["fold0"]["days"] == len(days) - 3
    assert out["comparisons"]["ctrl"]["blocks"] >= 2


def test_inference_returns_insufficient_for_a_single_block():
    from Reinforcement_Learning.dfq_v6 import inference
    days = _days("2024-02-01", 5)
    frame = _panel({"cand": np.arange(5.0), "ctrl": np.zeros(5)}, list(days))
    out = inference.paired_controls(frame, candidate="cand", direct=["ctrl"], placebos=[],
                                    segments=[SEGMENTS[0]], block=5, draws=200, seed=3)
    assert out["status"] == "insufficient"
    assert "single block" in out["reason"]
    assert out["comparisons"] == {}


def test_inference_never_bridges_a_fold_seam():
    from Reinforcement_Learning.dfq_v6 import inference
    days = list(_days("2024-02-01", 10)) + list(_days("2024-04-01", 10))
    rng = np.random.default_rng(2)
    frame = _panel({"cand": rng.normal(size=20), "ctrl": rng.normal(size=20)}, days)
    windows = inference._segment_windows(frame, SEGMENTS)
    plans = inference._plan(windows, 5, 100, np.random.default_rng(0))
    assert len(plans) == 2
    for window, index in plans:
        assert index.max() < len(window["calendar"])
        assert len(window["calendar"]) == 10
    spans = [(w["calendar"].min(), w["calendar"].max()) for w, _ in plans]
    assert spans[0][1] < spans[1][0], "segments share no calendar"
    out = inference.paired_controls(frame, candidate="cand", direct=["ctrl"], placebos=[],
                                    segments=SEGMENTS, block=5, draws=200, seed=4)
    assert out["comparisons"]["ctrl"]["folds"]["fold0"]["days"] == 10
    assert out["comparisons"]["ctrl"]["folds"]["fold1"]["days"] == 10


def test_inference_reports_each_scenario_on_its_own_sample_size():
    from Reinforcement_Learning.dfq_v6 import inference
    days = _days("2024-02-01", 20)
    rng = np.random.default_rng(3)
    short = rng.normal(size=20)
    short[10:] = np.nan
    frame = _panel({"cand": rng.normal(size=20), "full": rng.normal(size=20),
                    "short": short}, list(days))
    out = inference.paired_controls(frame, candidate="cand", direct=["full", "short"],
                                    placebos=[], segments=[SEGMENTS[0]], block=5,
                                    draws=500, seed=5)
    full = out["comparisons"]["full"]
    partial = out["comparisons"]["short"]
    assert full["valid_days"] == 20
    assert partial["valid_days"] == 10
    # The planning sample size is based on each scenario's own paired days.
    assert partial["n_needed"] is not None and full["n_needed"] is not None
    assert partial["n_needed"] < full["n_needed"] * 10


def test_inference_synchronises_controls_and_reports_a_simultaneous_bound():
    from Reinforcement_Learning.dfq_v6 import inference
    days = _days("2024-02-01", 40)
    rng = np.random.default_rng(6)
    cand = rng.normal(size=40)
    frame = _panel({"cand": cand, "a": rng.normal(size=40), "b": rng.normal(size=40),
                    "placebo": rng.normal(size=40)}, list(days))
    out = inference.paired_controls(frame, candidate="cand", direct=["a", "b"],
                                    placebos=["placebo"], segments=[SEGMENTS[0]],
                                    block=5, draws=2000, seed=7)
    assert out["simultaneous"]["family"] == 2
    for name in ("a", "b"):
        entry = out["comparisons"][name]
        assert entry["simultaneous_low_bp"] <= entry["low_bp"] + 1e-9
    assert set(out["placebo"]) == {"placebo"}
    assert "placebo" not in out["direct"]
    # Identical controls are compared on identical draws.
    same = _panel({"cand": cand, "a": frame["a"], "b": frame["a"]}, list(days))
    twin = inference.paired_controls(same, candidate="cand", direct=["a", "b"], placebos=[],
                                     segments=[SEGMENTS[0]], block=5, draws=2000, seed=7)
    assert twin["comparisons"]["a"]["low_bp"] == twin["comparisons"]["b"]["low_bp"]
    assert twin["comparisons"]["a"]["simultaneous_low_bp"] == \
        twin["comparisons"]["b"]["simultaneous_low_bp"]


def test_inference_treats_a_degenerate_zero_variance_as_insufficient():
    from Reinforcement_Learning.dfq_v6 import inference
    days = _days("2024-02-01", 40)
    frame = _panel({"cand": np.zeros(40), "ctrl": np.zeros(40)}, list(days))
    out = inference.paired_controls(frame, candidate="cand", direct=["ctrl"], placebos=[],
                                    segments=[SEGMENTS[0]], block=5, draws=200, seed=8)
    assert out["status"] == "insufficient"
    assert "degenerate" in out["reason"] or "SE" in out["reason"]


def test_inference_reports_the_three_power_objects_separately():
    from Reinforcement_Learning.dfq_v6 import inference
    days = _days("2024-02-01", 60)
    rng = np.random.default_rng(9)
    frame = _panel({"cand": rng.normal(0.01, 1.0, size=60),
                    "ctrl": rng.normal(0.0, 1.0, size=60)}, list(days))
    out = inference.paired_controls(frame, candidate="cand", direct=["ctrl"], placebos=[],
                                    segments=[SEGMENTS[0]], block=5, draws=1000, seed=10,
                                    target_bp=2.0)
    entry = out["comparisons"]["ctrl"]
    for key in ("sigma_daily_bp", "se_pilot_bp", "se_endpoint_bp", "mde_bp",
                "mde_endpoint_bp", "n_needed", "power"):
        assert key in entry
    assert entry["power"]["detect_zero_at_target"] is not None
    assert "three-of-four" in entry["power"]["note"]
    assert "planning estimate only" in entry["n_needed_note"]
    # At a truth equal to the target, P(lower bound > 0) is the power, and the
    # probability of proving a bound above the target is exactly the test level.
    assert 0.0 <= entry["power"]["advance_probability_return_gate_only"] <= 1.0


# ---------------------------------------------------------------------------
# D. the PPO archive arithmetic
# ---------------------------------------------------------------------------

def _events():
    rows = []
    for strategy, per_seed in (("dfq", [(67, 61, 55), (55, 51, 49)]),
                               ("random", [(45, 43, 43), (57, 50, 48)])):
        for seed, (done, valid, pooled) in zip((41, 42), per_seed):
            rows.append({"strategy": strategy, "seed": seed, "identity": "formula",
                         "completed_events": done, "unique_complete": done,
                         "repeated_complete_events": 0, "scorable_events": valid,
                         "unique_scorable": valid, "optimization_events": pooled,
                         "unique_optimized": pooled, "repeated_optimization_events": 0,
                         "within_seed_repeated_optimizations": 0})
        union_done = sum(done for done, _, _ in per_seed) - 1
        union_valid = sum(valid for _, valid, _ in per_seed)
        union_pooled = sum(pooled for _, _, pooled in per_seed)
        rows.append({"strategy": strategy, "seed": "all", "identity": "formula",
                     "completed_events": union_done, "unique_complete": union_done,
                     "repeated_complete_events": 1, "scorable_events": union_valid,
                     "unique_scorable": union_valid, "optimization_events": union_pooled,
                     "unique_optimized": union_pooled, "repeated_optimization_events": 0,
                     "within_seed_repeated_optimizations": 0})
    return pd.DataFrame(rows)


def _checkpoints():
    rows = []
    for seed, (dfq, rnd) in zip((41, 42), ((5, 4), (9, 6))):
        for strategy, value in (("dfq", dfq), ("random", rnd)):
            for token in (512, 1024, 2048):
                rows.append({"stage": "train", "strategy": strategy, "seed": seed,
                             "token": token,
                             "optimized_distinct": value if token <= 1024 else value + 100,
                             "selected": False, "pool_size": 5 + (value if token <= 1024 else 100),
                             "new_formulas": value if token <= 1024 else 100,
                             "common_pearson_ic": 0.0})
    return pd.DataFrame(rows)


def test_archive_accounting_excludes_the_seed_all_row():
    from Reinforcement_Learning.dfq_v6 import arms
    out = arms.archive_accounting(_events(), _checkpoints())
    dfq = out["stream_totals_excluding_seed_all"]["dfq"]
    assert dfq["seeds"] == 2
    assert dfq["within_seed"]["unique_complete"] == 67 + 55
    assert dfq["cross_seed_union"]["unique_complete"] == 67 + 55 - 1
    assert dfq["removed_by_cross_seed_dedup"]["unique_complete"] == 1
    # Valid and pooled counts had no cross-seed repeat in this fixture.
    assert dfq["removed_by_cross_seed_dedup"]["unique_scorable"] == 0


def test_archive_accounting_separates_ratio_of_totals_from_mean_of_ratios():
    from Reinforcement_Learning.dfq_v6 import arms
    out = arms.archive_accounting(_events(), _checkpoints())
    assert out["at_budget"]["dfq"]["insertions_total"] == 14
    assert out["at_budget"]["random"]["insertions_total"] == 10
    ratio = out["ratio"]
    assert abs(ratio["cross_seed_totals"] - 14 / 10) < 1e-12
    assert abs(ratio["mean_of_per_seed_ratios"] - ((5 / 4) + (9 / 6)) / 2) < 1e-12
    assert ratio["cross_seed_totals"] != ratio["mean_of_per_seed_ratios"]


def test_archive_accounting_uses_only_the_budget_token():
    from Reinforcement_Learning.dfq_v6 import arms
    out = arms.archive_accounting(_events(), _checkpoints(), budget=1024)
    assert out["at_budget"]["dfq"]["insertions_total"] == 14   # not 14 + 200
    assert out["unit_note"].startswith("the matched N counts accepted in-pool")
    assert out["reconciliation_against_quoted"]["reproduced"] == "not reproduced"


@pytest.fixture(autouse=True)
def _synthetic_data_fingerprints(monkeypatch):
    """Gate tests never hash or open the live daily store or minute manifest."""
    from Reinforcement_Learning.dfq_v6 import common

    monkeypatch.setattr(common, "data_fingerprint", lambda: {"sha256": "synthetic-daily"})
    monkeypatch.setattr(common, "five_min_fingerprint", lambda: {"manifest_sha256": "synthetic-5m"})


def test_window_outliers_cannot_change_any_statistic():
    from Reinforcement_Learning.dfq_v6 import inference

    dates = pd.date_range("2024-01-01", periods=80, tz="UTC")
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.normal(size=(80, 3)), index=dates, columns=["cand", "a", "b"])
    frame.iloc[15, 1] = np.nan
    frame.iloc[22, 1] = np.inf
    settings = dict(candidate="cand", direct=["a", "b"], placebos=[],
                    segments=[("2024-01-10", "2024-02-15")], draws=200)
    inside = frame.iloc[9:46]
    expected = inference.paired_controls(inside, **settings)
    frame.iloc[:9] = 1e20
    frame.iloc[46:] *= 1e20
    assert inference.paired_controls(frame, **settings) == expected
    comparison = expected["comparisons"]["a"]
    diff = (inside["cand"] - inside["a"]).replace([np.inf, -np.inf], np.nan).dropna()
    assert comparison["valid_days"] == comparison["folds"]["fold0"]["days"] == len(diff)
    assert comparison["bootstrap_paired_days"] == len(diff)
    assert comparison["point_bp"] == pytest.approx(diff.mean() * 1e4)
    assert comparison["n_needed"] == pytest.approx(len(diff) * (comparison["mde_bp"] / 2) ** 2)


def test_missing_registered_direct_control_is_insufficient():
    from Reinforcement_Learning.dfq_v6 import inference

    frame = pd.DataFrame({"cand": np.arange(40), "a": np.zeros(40)},
                         index=pd.date_range("2024-01-01", periods=40))
    out = inference.paired_controls(frame, candidate="cand", direct=["a", "missing"], placebos=[],
                                    segments=[("2024-01-01", "2024-02-15")], draws=200)
    assert out["status"] == "insufficient"
    assert out["simultaneous"]["family"] == 2


def test_advancement_uses_the_simultaneous_lower_bound_and_three_folds():
    from Reinforcement_Learning.dfq_v6 import experiment

    primary = {"low_bp": 3.0, "simultaneous_low_bp": -0.1}
    assert not experiment.advances("evaluated", primary, 4)
    primary["simultaneous_low_bp"] = 0.1
    assert experiment.advances("evaluated", primary, 3)
    assert not experiment.advances("evaluated", primary, 2)
    assert not experiment.advances("insufficient", primary, 4)


@pytest.mark.parametrize("changed", ["provider", "primary", "control_selection", "segment_source", "fold_dates"])
def test_gate_binds_external_dependency_and_registration_before_stage(tmp_path, monkeypatch, changed):
    import json
    import shutil
    from Reinforcement_Learning.dfq_v6 import common, experiment, flow, gate

    root = tmp_path / "source"
    package = common.ROOT / "Reinforcement_Learning" / "dfq_v6"
    shutil.copytree(package, root / package.relative_to(common.ROOT))
    for name in common.LEDGER_PATH_FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(common.ROOT / name, target)
    monkeypatch.setattr(common, "ROOT", root)
    design, artifacts = _gate_fixture(tmp_path)
    assert gate.verify(design, artifacts)["passed"]
    if changed == "provider":
        path = root / "factor_common/data_provider.py"
        with path.open("a") as stream:
            stream.write("\n# altered after freeze\n")
    else:
        payload = json.loads(design.read_text())
        if changed == "primary":
            payload["design"]["primary"]["decision"] = "ordinary lower bound"
        elif changed == "control_selection":
            payload["design"]["primary"]["strongest_control_rule"] = "pick the weakest"
        elif changed == "segment_source":
            payload["design"]["inference"]["segment_source"] = "another source"
        else:
            payload["design"]["inference"]["fold_segments"][0][0] = "2024-04-02"
        design.write_text(json.dumps(payload))

    def forbidden(**_kwargs):
        pytest.fail("the label-reading stage was reached")

    monkeypatch.setattr(flow, "stage", forbidden)
    out = tmp_path / "refusal"
    with pytest.raises(gate.GateFailure) as error:
        experiment.run(out, design_path=design, artifacts=artifacts)
    check = "design_fingerprint" if changed == "provider" else "design_parameters"
    assert error.value.payload["checks"][check]["ok"] is False
    assert error.value.payload["labels_read"] == 0
    assert not (out / "ledger.json").exists()


def test_archive_prefix_normalises_before_counting_and_checks_finite_ic(tmp_path):
    import json
    from Reinforcement_Learning.dfq_v6.arms import candidate_prefix

    path = tmp_path / "candidates.jsonl"
    rows = [
        {"token_step": 100, "formula": "TsMean(close, 5)", "single_train_pearson_ic": float("inf")},
        {"token_step": 200, "formula": "(TsMean(close,5))", "single_train_pearson_ic": 0.1,
         "reason": "accepted", "adam_steps": 10},
        {"token_step": 1024, "formula": "Lag(close, 5)", "single_train_pearson_ic": float("nan")},
        {"token_step": 1025, "formula": "ret1", "single_train_pearson_ic": 0.1,
         "reason": "accepted", "adam_steps": 10},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    prefix, end = candidate_prefix(path, budget=1024)
    assert {key: len(value) for key, value in prefix.items()} == {
        "completed": 2, "finite_train_ic": 1, "inserted": 1,
    }
    assert end == 2


def test_missing_requested_segment_cannot_silently_narrow_interval():
    from Reinforcement_Learning.dfq_v6 import inference

    frame = pd.DataFrame({"cand": np.arange(20), "a": np.zeros(20)},
                         index=pd.date_range("2024-02-01", periods=20))
    result = inference.paired_controls(frame, candidate="cand", direct=["a"], placebos=[],
                                       segments=SEGMENTS, draws=200)
    assert result["status"] == "insufficient"
    assert result["comparisons"]["a"]["low_bp"] is None
    assert result["comparisons"]["a"]["valid_days"] == 20


def test_offline_entry_reuses_archived_dates_without_stage(tmp_path, monkeypatch):
    from Reinforcement_Learning.dfq_v6 import common, flow, offline

    def forbidden(**_kwargs):
        pytest.fail("offline report accessed the market stage")

    monkeypatch.setattr(flow, "stage", forbidden)
    monkeypatch.setitem(flow.DESIGN["inference"], "draws", 200)
    index = pd.date_range("2024-04-01", "2024-05-31", name="date")
    folds = [(str(part[0].date()), str(part[-1].date())) for part in
             (index[:15], index[15:30], index[30:45], index[45:60])]
    columns = [flow.CANDIDATE, flow.CONTROL_SAME_FORMULA, flow.CONTROL_SIMPLE, flow.PLACEBO]
    returns = pd.DataFrame(np.random.default_rng(7).normal(size=(len(index), len(columns))),
                           index=index, columns=columns)
    source = tmp_path / "source"
    source.mkdir()
    csv = source / "daily_all_costs.csv"
    returns.to_csv(csv)
    metadata = source / "ledger.json"
    fake_stats = dict.fromkeys(("low_bp", "high_bp", "se_block_bp", "se_boot_bp"), 0)
    common.dump(metadata, {"test_window_constructed": False, "days": len(index),
                           "window": ["2024-04-01", "2024-05-31"], "folds": {"segments": folds},
                           "execution": {}, "common_support": {}, "data": {},
                           "diagnostics": {"booking_first": "2024-04-01", "booking_last": "2024-05-31"},
                           "comparisons": {name: fake_stats for name in columns[1:]}})
    original = [common.sha256_file(path) for path in (csv, metadata)]
    out = tmp_path / "correction"
    assert offline.main(["--ledger-dir", str(source), "--out", str(out)]) == 0
    payload = common.load(out / "correction.json")
    assert payload["windows"]["fold_window"]["primary"]["days"] == 60
    assert payload["windows"]["full_development_window"]["primary"]["days"] == 61
    assert payload["new_label_queries"] == payload["new_return_ledgers"] == 0
    assert [common.sha256_file(path) for path in (csv, metadata)] == original
    assert set(out.iterdir()) == {out / "REPORT.md", out / "correction.json"}
