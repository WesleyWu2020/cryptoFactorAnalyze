"""Synthetic-only exercise of the B0 batch and precision seam."""
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from data.crypto_quant.delistings import load_manifest
from factor_common.profiles import resolve_profile


@pytest.fixture
def b0():
    return import_module("Reinforcement_Learning.dfq_real_return_measurement")


def test_four_arm_batch_uses_next_open_and_lifecycle(b0):
    dates = pd.date_range("2025-01-01", "2025-05-29", name="date")
    symbols = ["EOSUSDT", "FTMUSDT", "OTHER"]
    opens = pd.DataFrame(100. + np.arange(len(dates))[:, None] * .01, index=dates, columns=["OTHER"])
    opens["EOSUSDT"], opens["FTMUSDT"] = .786, .8281
    opens = opens[symbols]
    registry = load_manifest()
    quality = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                            "funding_coverage_status": "complete"},
                           index=pd.MultiIndex.from_product([dates, symbols], names=["date", "instrument"]))
    for coin, record in registry.items():
        quality.loc[(slice(record.effective_date, None), coin), "has_placeholder_kline"] = True
    events = pd.DataFrame({"funding_time": pd.to_datetime(["2025-01-02T08:00Z"]),
                           "instrument": ["FTMUSDT"], "funding_rate": [.003], "mark_price": [.83]})
    signal = dates[:-4:3]
    weights = pd.DataFrame([[.25, .25, -.5]] * len(signal), index=signal, columns=symbols)
    for coin, record in registry.items():
        weights.loc[record.effective_date:, coin] = 0.
    source = pd.DataFrame({f"target_{arm}": weights.stack() for arm in b0.ARMS})
    source.index = source.index.set_names(["date", "instrument"])
    profile = resolve_profile("perp_1d", {"rebalance_days": 3, "signal_delay_days": 1,
                                          "anchor_date": "2025-01-02", "n_groups": 5})
    targets = b0.restore_targets(source, opens, signal)
    end = signal[-1] + pd.Timedelta(days=4)
    assert targets["base"].loc[end - pd.Timedelta(days=1)].isna().all()
    books = b0.execute_batch(targets, opens, events, quality, profile, registry, signal)
    audit = b0.audit_batch(books, pd.date_range(signal[0] + pd.Timedelta(days=1), end),
                           profile, registry)
    assert audit["passed"] and audit["zero_weight"]["passed"]
    for account in books.values():
        arm = account["scenarios"]["all_costs"]
        assert account["status"] == arm["status"] == "complete"
        assert arm["orders"].date.min() == signal[0] + pd.Timedelta(days=1)
        assert arm["orders"].date.max() == end
        assert arm["positions"].iloc[-1].eq(0.).all()
        settlements = arm["orders"].query("reason == 'contract_settlement'")
        assert dict(zip(settlements.instrument, settlements.price)) == {"EOSUSDT": .746, "FTMUSDT": .7702}
        assert not arm["funding"].empty


def test_inference_uses_all_days_and_separate_folds(b0, monkeypatch):
    from Reinforcement_Learning.dfq_v6 import inference

    days = pd.date_range("2024-01-01", periods=124)
    folds = tuple((str(days[k].date()), str(days[k + 30].date())) for k in range(0, 124, 31))
    rng = np.random.default_rng(8)
    overlay = rng.normal(.0002, .0006, len(days))
    table = pd.DataFrame({"base": 0., "overlay": overlay, "replacement_rm": overlay / 2}, index=days)
    original = inference._plan
    call = []

    def verify_seams(windows, block, draws, generator):
        plans = original(windows, block, draws, generator)
        assert len(plans) == 4 and draws == 10000 and block == 5
        for i, (window, indexes) in enumerate(plans):
            calendar = window["calendar"]
            assert calendar.equals(pd.date_range(*folds[i]))
            assert indexes.min() >= 0 and indexes.max() < len(calendar)
        call.append(True)
        return plans

    monkeypatch.setattr(inference, "_plan", verify_seams)
    result = b0.measure_precision(table, days, segments=folds)
    assert call == [True]
    assert result["decision"] == "PRECISION_SUFFICIENT"
    assert result["primary"]["point_bp"] == pytest.approx(overlay.mean() * 1e4)
    assert result["diagnostic"]["point_bp"] == pytest.approx(overlay.mean() * 5e3)
    assert [r["full_blocks"] for r in result["folds"]] == [6] * 4


def test_degenerate_draws_are_insufficient(b0):
    days = pd.date_range("2025-01-01", periods=40)
    table = pd.DataFrame({"base": 0., "overlay": .001, "replacement_rm": .001}, index=days)
    result = b0.measure_precision(table, days, segments=(("2025-01-01", "2025-02-09"),))
    assert result["decision"] == "INFERENCE_INSUFFICIENT"
    assert result["primary"]["low_bp"] is None and result["primary"]["high_bp"] is None
