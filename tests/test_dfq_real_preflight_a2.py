"""A2 tests on synthetic panels and the sealed delisting declarations."""
import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import preflight_dfq_real as preflight
from data.crypto_quant.delistings import BEHAVIOUR_PROXY, DECLARATIONS, DelistingError, build_record, pit_audit
from factor_common.profiles import resolve_profile
from factor_common.validation import scan_future_leaks


def match(base, overlay, replacement, cov=None):
    return preflight.match_replacement(
        np.array(base, dtype=float), np.array(overlay, dtype=float),
        np.array(replacement, dtype=float), np.eye(len(base)) if cov is None else cov,
        gross_limit=1.,
    )


def test_replacement_convex_match_preserves_overlay_and_exposure():
    base = np.array([.5, -.5, 0.])
    overlay = np.array([.4, -.5, .1])
    replacement = np.array([0., -.5, .5])
    before = overlay.copy()
    matched, detail = match(base, overlay, replacement)
    np.testing.assert_array_equal(overlay, before)
    np.testing.assert_allclose(matched, overlay, rtol=0, atol=1e-12)
    assert detail["informative"] and detail["scale"] == pytest.approx(.2)
    assert detail["risk_difference"] <= 1e-12
    assert abs(matched.sum()) <= 1e-12 and np.abs(matched).sum() <= 1 + 1e-12


def test_double_zero_risk_uses_base_and_has_no_ratio():
    matched, detail = match([.5, -.5], [.5, -.5], [.5, -.5])
    np.testing.assert_array_equal(matched, [.5, -.5])
    assert not detail["informative"] and detail["ratio"] is None


@pytest.mark.parametrize(("o", "r", "cov", "decision"), [
    ([0., 0.], [.25, -.25], np.eye(2), "PRIMARY_ESTIMAND_CHANGED"),
    ([.25, -.25], [0., 0.], np.zeros((2, 2)), "RISK_NUMERIC_INVALID"),
])
def test_risk_stops_are_executable(o, r, cov, decision):
    with pytest.raises(preflight.DesignStop) as stop:
        match([.5, -.5], o, r, cov)
    assert stop.value.decision == decision


def test_eos_declaration_is_bounded_and_ignores_next_open():
    declaration = next(d for d in DECLARATIONS if d["symbol"] == "EOSUSDT")
    dates = pd.date_range("2025-05-20", periods=3)
    raw = pd.DataFrame({"open": [.8, .786, .777], "close": [.8, .746, 999.],
                        "volume": [1., 2., 3.]}, index=dates)
    raw["high"] = raw[["open", "close"]].max(axis=1)
    raw["low"] = raw[["open", "close"]].min(axis=1)
    record, _ = build_record(declaration, raw)
    assert record.decision_cutoff == record.last_valid_date == "2025-05-21"
    assert record.effective_date == "2025-05-22"
    assert record.settlement_price_basis == BEHAVIOUR_PROXY and record.settlement_price == .746
    assert record.to_dict()["settlement_price_is_exchange_published"] is False
    assert pit_audit(raw, record)["post_cutoff_rows_used"] == 0
    raw.loc[dates[1], "volume"] = 0.
    with pytest.raises(DelistingError):
        build_record(declaration, raw)


def test_eos_terminal_execution_and_zero_identity(tmp_path):
    from data.crypto_quant.delistings import build_record, settlement_panel
    from Reinforcement_Learning.dfq_preflight_costs import cost_dry_run, reconcile_cost_run

    dates = pd.date_range("2025-05-18", "2025-05-26", name="date")
    grid = preflight.schedule(dates[0], dates[-1], anchor="2025-05-19")
    raw = pd.DataFrame({"open": .786, "high": .794, "low": .715, "close": .746, "volume": 1.},
                       index=dates[:4])
    declaration = next(d for d in DECLARATIONS if d["symbol"] == "EOSUSDT")
    record, _ = build_record(declaration, raw)
    opens = pd.DataFrame({"EOSUSDT": .786, "OTHER": 100.}, index=dates)
    opens.loc["2025-05-22":, "EOSUSDT"] = np.nan
    targets = pd.DataFrame({"EOSUSDT": .5, "OTHER": -.5}, index=grid.signal)
    quality = pd.DataFrame(
        {"has_complete_kline": True, "has_placeholder_kline": False,
         "funding_coverage_status": "complete"},
        index=pd.MultiIndex.from_product([dates, opens.columns], names=["date", "instrument"]),
    )
    events = pd.DataFrame({"instrument": ["EOSUSDT"], "funding_rate": [.001],
                           "mark_price": [.78], "funding_time": pd.to_datetime(["2025-05-21T08:00Z"])})
    profile = resolve_profile("perp_1d", {**preflight.EXECUTION, "anchor_date": "2025-05-19"})
    panel = settlement_panel(dates, opens.columns, {"EOSUSDT": record})
    args = (grid, opens, events, quality, profile)
    base = cost_dry_run(targets, *args, settlement_prices=panel, audit_targets=True)
    zero = cost_dry_run(targets.copy(), *args, settlement_prices=panel, audit_targets=True)
    for key in ("positions", "orders", "funding", "cash", "target_actual"):
        pd.testing.assert_frame_equal(base[key], zero[key], check_exact=True)
        base[key].to_parquet(tmp_path / f"{key}.parquet")
    eos = base["orders"].query("instrument == 'EOSUSDT'")
    assert eos.reason.tolist() == ["rebalance", "contract_settlement"]
    assert eos.date.iloc[-1] == pd.Timestamp("2025-05-21") and eos.reference_price.iloc[-1] == .746
    assert base["positions"].loc["2025-05-21":, "EOSUSDT"].eq(0.).all()
    assert base["positions"].iloc[-1].eq(0.).all() and base["passed"]
    assert base["target_actual"].query("instrument == 'EOSUSDT' and lifecycle_blocked").shape[0] == 1
    assert reconcile_cost_run(tmp_path, profile)["passed"]


def test_run_and_new_tests_have_no_future_fill():
    assert scan_future_leaks([*preflight.SCAN_FILES, __file__]) == []


def test_matching_replays_targets_and_informative_mask():
    days = pd.date_range("2025-01-01", periods=3, name="date")
    columns = ["A", "B", "C"]
    base = pd.DataFrame([[.5, -.5, 0.]] * 3, index=days, columns=columns)
    overlay = base.copy()
    overlay.loc[days[1]] = [.4, -.5, .1]
    replacement = pd.DataFrame([[0., -.5, .5]] * 3, index=days, columns=columns)
    risk_days = pd.date_range(days[0] - pd.Timedelta(days=60), days[-1])
    history = pd.DataFrame(np.random.default_rng(10).normal(size=(62 + 1, 3)),
                           index=risk_days, columns=columns)
    support = base.notna()
    full = {"targets": {"base": base, "overlay": overlay, "replacement": replacement, "zero": base},
            "support": support, "history": history}
    result = preflight.risk_matched_targets(full, days)
    pd.testing.assert_frame_equal(result["targets"]["overlay"], overlay, check_exact=True)
    pd.testing.assert_frame_equal(result["targets"]["replacement_rm"].iloc[[0, 2]], base.iloc[[0, 2]])
    assert result["risk_matched"].informative.tolist() == [False, True, False]
    short = preflight.risk_matched_targets({**full, "history": history.loc[:days[1]]}, days[:2])
    pd.testing.assert_frame_equal(result["risk_matched"].iloc[:2], short["risk_matched"], check_exact=True)
