"""Delisting registry, forced settlement and cash-reconciliation guards."""
import inspect

import numpy as np
import pandas as pd
import pytest

from data.crypto_quant.delistings import (
    BEHAVIOUR_PROXY, Delisting, DelistingError, build_record, pit_audit, settlement_panel,
)
from factor_common.backtest import run_target_backtest
from factor_common.profiles import resolve_profile
ENGINE_REASON = "contract_settlement"
SETTLE_PRICE = 0.7702
EMPTY_EVENTS = pd.DataFrame(columns=["funding_time", "instrument", "funding_rate", "mark_price"])


def record(**overrides):
    payload = dict(symbol="FTMUSDT", last_valid_date="2025-01-06", last_valid_open=0.8281,
                   last_valid_close=0.7702, last_valid_volume=43_386_537.0,
                   settlement_price=SETTLE_PRICE, settlement_price_basis=BEHAVIOUR_PROXY,
                   effective_date="2025-01-07", decision_cutoff="2025-01-06",
                   source="binance_futures_delisting_notice", reason="contract_delisted")
    payload.update(overrides)
    return Delisting(**payload)


def klines():
    days = pd.date_range("2025-01-02", "2025-01-10", name="date")
    real = [0.85, 0.84, 0.83, 0.82, 0.8281]
    closes = [0.84, 0.83, 0.82, 0.8281, 0.7702]
    opens = real + [0.7702] * 4
    close = closes + [0.7702] * 4
    volume = [1e6] * 5 + [0.0] * 4
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, close),
                         "low": np.minimum(opens, close), "close": close, "volume": volume},
                        index=days)


def market():
    days = pd.date_range("2025-01-02", "2025-01-10", name="date")
    coins = ["FTMUSDT", "AAA", "BBB"]
    ftm = [0.85, 0.84, 0.83, 0.82, 0.8281, 0.7702, 0.7702, 0.7702, 0.7702]
    opens = pd.DataFrame({"FTMUSDT": ftm,
                          "AAA": [10 + 0.1 * i for i in range(len(days))],
                          "BBB": [20 + 0.2 * i for i in range(len(days))]}, index=days)
    placeholder = np.zeros(len(days), dtype=bool)
    placeholder[5:] = True
    flags = np.repeat(placeholder, len(coins))
    quality = pd.DataFrame({
        "has_complete_kline": ~flags,
        "has_placeholder_kline": flags,
        "funding_coverage_status": "complete",
    }, index=pd.MultiIndex.from_product([days, coins], names=["date", "instrument"]))
    targets = pd.DataFrame(np.nan, index=days, columns=coins)
    for day in days[:5]:
        targets.loc[day, ["FTMUSDT", "AAA"]] = [-0.2, 0.2]
    targets.loc[days[5], ["FTMUSDT", "AAA"]] = [-0.2, 0.2]  # would re-enter on days[6]
    targets.loc[days[6]] = 0.0  # explicit next-open liquidation
    events = EMPTY_EVENTS.copy()
    profile = resolve_profile("perp_1d", {"rebalance_days": 1, "n_groups": 2,
                                          "anchor_date": "2025-01-02"})
    return days, targets, opens, quality, events, profile


@pytest.fixture
def book():
    days, targets, opens, quality, events, profile = market()
    registry = {"FTMUSDT": record()}
    account = run_target_backtest(
        targets, opens, events, quality, profile, signal_start=days[0], signal_end=days[5],
        settlement_prices=settlement_panel(days, opens.columns, registry), strict_execution_prices=True)
    return account, days, targets, opens, quality, profile, registry


def test_effective_date_boundary_and_panel_stamp():
    days = pd.date_range("2025-01-02", "2025-01-10", name="date")
    panel = settlement_panel(days, ["FTMUSDT", "AAA"], {"FTMUSDT": record()})
    assert panel.loc[pd.Timestamp("2025-01-06"), "FTMUSDT"] == SETTLE_PRICE
    assert panel.drop(index=pd.Timestamp("2025-01-06"))["FTMUSDT"].isna().all()
    assert panel["AAA"].isna().all()
    with pytest.raises(DelistingError):
        record(effective_date="2025-01-08")
    with pytest.raises(DelistingError):
        record(settlement_price_basis="exchange_settlement", decision_cutoff="2025-01-05")


def test_forced_settlement_cashflow_matches_quantity_price_and_direction(book):
    account, days, _, opens, _, profile, registry = book
    payload = account["scenarios"]["all_costs"]
    orders = payload["orders"]
    forced = orders.loc[orders.reason.eq(ENGINE_REASON)]
    assert len(forced) == 1
    fill = forced.iloc[0]
    assert fill.date == pd.Timestamp("2025-01-06")
    assert fill.instrument == "FTMUSDT" and fill.price == pytest.approx(SETTLE_PRICE)
    quantity = -float(fill.order_quantity)
    inline = orders.loc[orders["date"].eq(pd.Timestamp("2025-01-06"))
                        & orders["instrument"].eq("FTMUSDT")
                        & ~orders["reason"].eq(ENGINE_REASON)]
    expected_quantity = (float(payload["positions"].loc[days[3], "FTMUSDT"])
                         + float(inline["order_quantity"].sum()))
    assert quantity == pytest.approx(expected_quantity, abs=1e-12)
    assert quantity < 0  # the frozen signal was short, so the close is a buy
    notional = abs(quantity) * SETTLE_PRICE
    assert fill.notional == pytest.approx(notional, abs=1e-12)
    assert fill.fee == pytest.approx(notional * profile.fee_rate, abs=1e-12)
    assert fill.slippage == pytest.approx(notional * profile.slippage, abs=1e-12)

    assert fill.side == "buy" and fill.order_quantity > 0
    daily = payload["ledger"].loc[fill.date]
    held_at_prior_close = payload["positions"].loc[days[3]]
    open_pnl = (held_at_prior_close * (opens.loc[fill.date] - opens.loc[days[3]])).sum()
    expected = quantity * (SETTLE_PRICE - 0.8281) - notional * (profile.fee_rate + profile.slippage)
    other_fills = orders.loc[orders.date.eq(fill.date) & ~orders.reason.eq(ENGINE_REASON)]
    settlement_net = daily.price_pnl - open_pnl - daily.fee - daily.slippage + (
        other_fills.fee + other_fills.slippage).sum()
    assert settlement_net == pytest.approx(expected, abs=1e-12)



def test_pit_audit_ignores_rows_after_the_decision_cutoff():
    frame = klines()
    first, _ = build_record({"symbol": "FTMUSDT", "settlement_price": SETTLE_PRICE,
                             "settlement_price_basis": BEHAVIOUR_PROXY,
                             "effective_date": "2025-01-07",
                             "source": "notice", "reason": "contract_delisted"}, frame)
    tampered = frame.copy()
    tampered.loc[tampered.index > pd.Timestamp("2025-01-06"), ["open", "close"]] = 999.0
    second, _ = build_record({"symbol": "FTMUSDT", "settlement_price": SETTLE_PRICE,
                              "settlement_price_basis": BEHAVIOUR_PROXY,
                              "effective_date": "2025-01-07",
                              "source": "notice", "reason": "contract_delisted"}, tampered)
    for field in ("last_valid_date", "settlement_price", "effective_date", "last_valid_open",
                  "last_valid_close"):
        assert getattr(first, field) == getattr(second, field)
    audit = pit_audit(tampered, first)
    assert audit["post_cutoff_rows_used"] == 0
    assert audit["last_valid_date_matches"] and audit["effective_date_matches"]
    assert audit["settlement_price_matches_truncated_close"]


def test_proxy_settlement_price_must_equal_the_last_traded_close():
    with pytest.raises(DelistingError):
        build_record({"symbol": "FTMUSDT", "settlement_price": 0.9,
                      "settlement_price_basis": BEHAVIOUR_PROXY,
                      "effective_date": "2025-01-07",
                      "source": "notice", "reason": "contract_delisted"}, klines())


def test_no_placeholder_price_reaches_a_held_position(book):
    account, days, _, _, quality, _, registry = book
    flags = quality["has_placeholder_kline"].unstack()

    def reject_placeholder_marks(payload):
        positions = payload["positions"]
        held = positions.ne(0.)
        marks = payload["valuation_prices"]
        bad = held & (flags.reindex_like(positions) | ~np.isfinite(marks))
        if bad.to_numpy().any():
            raise ValueError("held quantity has a placeholder or missing mark")

    for scenario, payload in account["scenarios"].items():
        reject_placeholder_marks(payload)
        after = payload["positions"].loc[payload["positions"].index >= pd.Timestamp("2025-01-07")]
        assert after["FTMUSDT"].fillna(0.0).eq(0.0).all(), scenario

    payload = account["scenarios"]["all_costs"]
    broken = dict(payload)
    positions = payload["positions"].copy()
    positions.loc[pd.Timestamp("2025-01-07"), "FTMUSDT"] = -0.01
    prices = payload["valuation_prices"].copy()
    prices.loc[pd.Timestamp("2025-01-07"), "FTMUSDT"] = 0.7702
    broken.update(positions=positions, valuation_prices=prices)
    with pytest.raises(ValueError):
        reject_placeholder_marks(broken)


def test_delisted_symbol_cannot_be_re_entered(book):
    account, days, _, _, _, _, _ = book
    for scenario, payload in account["scenarios"].items():
        orders = payload["orders"]
        late = orders.loc[pd.to_datetime(orders["date"]) >= pd.Timestamp("2025-01-07")]
        assert not late.instrument.eq("FTMUSDT").any(), scenario
        assert payload["diagnostics"]["contract_settlements"]


def test_ledger_and_settlement_cash_reconcile(book):
    account, _, _, opens, _, profile, registry = book
    for scenario, payload in account["scenarios"].items():
        ledger = payload["ledger"]
        previous = ledger.equity.shift(1, fill_value=profile.initial_equity)
        net = ledger.price_pnl + ledger.funding_cashflow - ledger.fee - ledger.slippage
        assert float((ledger.equity - previous - net).abs().max()) < 1e-12
        fills = payload["orders"].query("reason == 'contract_settlement'")
        assert len(fills) == 1
        fill = fills.iloc[0]
        previous = payload["positions"].loc[fill.date - pd.Timedelta(days=1), fill.instrument]
        trades = payload["orders"].loc[payload["orders"].date.eq(fill.date)
                                        & payload["orders"].instrument.eq(fill.instrument)
                                        & ~payload["orders"].reason.eq(ENGINE_REASON)]
        assert abs(previous + trades.order_quantity.sum() + fill.order_quantity) < 1e-10
        assert abs(fill.price - registry[fill.instrument].settlement_price) < 1e-10
        assert abs(fill.notional - abs(fill.order_quantity) * fill.price) < 1e-10
        fee = profile.fee_rate if scenario != "gross" else 0.
        slip = profile.slippage if scenario != "gross" else 0.
        assert max(abs(fill.fee - fill.notional * fee),
                   abs(fill.slippage - fill.notional * slip)) < 1e-10



def test_unknown_settlement_without_registry_halts_on_the_placeholder(book):
    """The pre-fix behaviour: a held delisted short cannot be valued."""
    _, days, targets, opens, quality, profile, _ = book
    result = run_target_backtest(targets, opens, EMPTY_EVENTS.copy(), quality, profile,
                                 signal_start=days[0], signal_end=days[5],
                                 strict_execution_prices=True)
    scenario = result["scenarios"]["all_costs"]
    assert scenario["status"] == "incomplete"
    assert scenario["diagnostics"]["halt_reason"] == "unpriceable_held_position"
    assert scenario["diagnostics"]["halt_date"] == "2025-01-07"
    assert "strict_execution_prices" in inspect.signature(run_target_backtest).parameters


def test_strict_masking_is_required_for_settlement():
    days, targets, opens, quality, events, profile = market()
    opts = dict(signal_start=days[0], signal_end=days[5], scenario_names=("all_costs",))
    strict = run_target_backtest(targets, opens, events, quality, profile,
                                 strict_execution_prices=True, **opts)
    relaxed = run_target_backtest(targets, opens, events, quality, profile,
                                  strict_execution_prices=False, **opts)
    assert strict["scenarios"]["all_costs"]["diagnostics"]["halt_reason"] == "unpriceable_held_position"
    assert relaxed["scenarios"]["all_costs"]["diagnostics"]["halt_reason"] != "unpriceable_held_position"

