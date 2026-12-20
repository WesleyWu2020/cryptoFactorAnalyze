"""Execution-policy regressions for ``factor_common.backtest``.

The working tree carries an uncommitted change set in ``factor_common/backtest.py``
whose three semantic edits must be pinned before any experiment quotes a number:

1. ``strict_execution_prices`` — placeholder-kline dates are quarantined *after*
   targets are built, so a position held into such a date halts the account
   instead of being marked at a placeholder open.
2. Forced-exit fees are debited exactly once. A position that cannot be priced
   at the boundary is closed at its last valid open; that fill's commission and
   slippage are charged once, not once before sizing and again after.
3. ``liquidation_reached`` is only true when no halt (including ``missing_tail``)
   occurred, so an incomplete account can never report a reached liquidation.

Every test below re-derives the day-level cash identity

    equity_t - equity_{t-1} == price_pnl + funding_cashflow - fee - slippage

from the published ledger. A double debit breaks that identity by exactly the
duplicated charge, which is why the identity — not a hand-computed total — is
the primary assertion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_common.backtest import run_backtest, run_target_backtest
from factor_common.profiles import resolve_profile

DAYS = pd.date_range("2025-01-01", "2025-01-08", name="date")
COINS = ["AAA", "BBB", "CCC", "DDD"]
EVENTS = pd.DataFrame(columns=["funding_time", "instrument", "funding_rate", "mark_price"])


def _opens(*, kill: str | None = None, kill_day: str | None = None) -> pd.DataFrame:
    base = {"AAA": 10.0, "BBB": 20.0, "CCC": 30.0, "DDD": 40.0}
    rows = {coin: [base[coin] * (1 + 0.001 * i) for i in range(len(DAYS))] for coin in COINS}
    frame = pd.DataFrame(rows, index=DAYS)
    if kill is not None:
        frame.loc[pd.Timestamp(kill_day):, kill] = np.nan
    return frame


def _quality(opens: pd.DataFrame) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([opens.index, opens.columns], names=["date", "instrument"])
    placeholder = ~np.isfinite(opens.to_numpy()).ravel()
    return pd.DataFrame(
        {"has_complete_kline": ~placeholder, "has_placeholder_kline": placeholder,
         "funding_coverage_status": "complete"},
        index=index,
    )


def _values() -> pd.DataFrame:
    """Constant cross-section: CCC/DDD long, AAA/BBB short under n_groups=2."""
    frame = pd.DataFrame({coin: [float(i) for i in range(len(DAYS))] for coin in COINS}, index=DAYS)
    for column, level in zip(COINS, [1.0, 2.0, 3.0, 4.0]):
        frame[column] = level
    return frame


def _profile(**overrides) -> object:
    payload = {"rebalance_days": 1, "n_groups": 2, "anchor_date": "2025-01-01",
               "fee_rate": 0.0005, "slippage": 0.001, "include_funding": False}
    payload.update(overrides)
    return resolve_profile("perp_1d", payload)


def _identity(ledger: pd.DataFrame, initial_equity: float) -> pd.Series:
    previous = ledger["equity"].shift(1)
    previous.iloc[0] = initial_equity
    expected = (ledger["price_pnl"] + ledger["funding_cashflow"] - ledger["fee"] - ledger["slippage"])
    return ledger["equity"] - previous - expected


def _run(opens, *, strict: bool, settlement=None, targets=None):
    quality = _quality(opens)
    profile = _profile()
    if targets is not None:
        return run_target_backtest(targets, opens, EVENTS, quality, profile,
                                   signal_start=DAYS[0], signal_end=DAYS[3],
                                   settlement_prices=settlement,
                                   strict_execution_prices=strict)
    return run_backtest(_values(), opens, EVENTS, quality, profile,
                        signal_start=DAYS[0], signal_end=DAYS[3],
                        strict_execution_prices=strict)


def test_cash_identity_holds_on_a_clean_run():
    account = _run(_opens(), strict=False)
    assert account["status"] == "complete"
    for name, payload in account["scenarios"].items():
        residual = _identity(payload["ledger"], _profile().initial_equity).abs()
        assert residual.max() < 1e-9, (name, residual.max())
        orders = payload["orders"]
        if not orders.empty:
            charged = float(orders.loc[orders["status"] == "filled", "fee"].sum())
            assert payload["ledger"]["fee"].sum() == pytest.approx(charged, abs=1e-12)


def test_forced_exit_charges_its_cost_once():
    """A held name whose open dies is closed at its last valid open, billed once."""
    opens = _opens(kill="DDD", kill_day="2025-01-04")
    account = _run(opens, strict=False)
    all_costs = account["scenarios"]["all_costs"]
    forced = all_costs["diagnostics"]["unpriceable_forced_exits"]
    assert [row["instrument"] for row in forced] == ["DDD"], forced
    exit_price = float(opens.loc[pd.Timestamp("2025-01-03"), "DDD"])
    assert forced[0]["price"] == pytest.approx(exit_price)

    orders = all_costs["orders"]
    forced_rows = orders.loc[orders["reason"] == "unpriceable_forced_exit"]
    assert len(forced_rows) == 1
    notional = abs(float(forced_rows["order_quantity"].iloc[0])) * exit_price
    assert float(forced_rows["fee"].iloc[0]) == pytest.approx(notional * 0.0005, abs=1e-12)

    # The duplicated debit the uncommitted diff removes: the day's ledger fee is
    # the single forced-exit charge plus any same-day rebalance, never twice it.
    residual = _identity(all_costs["ledger"], _profile().initial_equity).abs()
    assert residual.max() < 1e-9, residual.max()
    day = pd.Timestamp("2025-01-04")
    same_day = orders.loc[(orders["date"] == day) & (orders["status"] == "filled"), "fee"].sum()
    assert float(all_costs["ledger"].loc[day, "fee"]) == pytest.approx(float(same_day), abs=1e-12)


def test_strict_execution_halts_instead_of_marking_a_placeholder():
    opens = _opens(kill="DDD", kill_day="2025-01-04")
    account = _run(opens, strict=True)
    assert account["status"] == "incomplete"
    diagnostics = account["scenarios"]["all_costs"]["diagnostics"]
    assert diagnostics["halt_reason"] == "unpriceable_held_position"
    assert diagnostics["halt_date"] == "2025-01-04"
    assert diagnostics["liquidation_reached"] is False
    assert diagnostics["final_quantities"].get("DDD", 0.0) != 0.0
    assert account["scenarios"]["all_costs"]["diagnostics"]["unpriceable_forced_exits"] == []


def _book_targets() -> pd.DataFrame:
    targets = pd.DataFrame(np.nan, index=DAYS, columns=COINS)
    for day in DAYS[:4]:
        targets.loc[day] = {"AAA": -0.5, "BBB": -0.5, "CCC": 0.5, "DDD": 0.5}
    # Registered liquidation row: an explicit all-zero target immediately after
    # the signal window is executed at the next open and ends the account.
    targets.loc[DAYS[4]] = 0.0
    return targets


def test_verifiable_settlement_price_closes_the_position_at_that_price():
    opens = _opens()
    settlement = pd.DataFrame(np.nan, index=DAYS, columns=COINS)
    settlement.loc[pd.Timestamp("2025-01-05"), "DDD"] = 40.0 * 1.02
    account = _run(opens, strict=False, settlement=settlement, targets=_book_targets())
    all_costs = account["scenarios"]["all_costs"]
    rows = all_costs["orders"]
    settled = rows.loc[rows["reason"] == "contract_settlement"]
    assert len(settled) == 1
    assert settled["instrument"].iloc[0] == "DDD"
    assert float(settled["price"].iloc[0]) == pytest.approx(40.0 * 1.02)
    assert all_costs["positions"].loc[pd.Timestamp("2025-01-05"), "DDD"] == 0.0
    assert account["status"] == "complete"
    residual = _identity(all_costs["ledger"], _profile().initial_equity).abs()
    assert residual.max() < 1e-9, residual.max()


def test_missing_settlement_price_leaves_the_account_incomplete():
    """A dead price with no settlement source must never be certified complete."""
    opens = _opens(kill="DDD", kill_day="2025-01-04")
    account = _run(opens, strict=True, settlement=pd.DataFrame(np.nan, index=DAYS, columns=COINS))
    assert account["status"] == "incomplete"
    diagnostics = account["scenarios"]["all_costs"]["diagnostics"]
    assert diagnostics["halt_reason"] in {"unpriceable_held_position", "unliquidated_positions",
                                          "missing_tail"}
    assert diagnostics["liquidation_reached"] is False


def test_explicit_targets_never_redistribute_a_failed_entry():
    targets = pd.DataFrame(np.nan, index=DAYS, columns=COINS)
    targets.loc[DAYS[0]] = {"AAA": -0.5, "BBB": 0.0, "CCC": 0.5, "DDD": 0.0}
    opens = _opens()
    opens.loc[DAYS[1], "BBB"] = np.nan  # not held; irrelevant, kept for axis shape
    quality = _quality(opens)
    profile = _profile()
    account = run_target_backtest(targets, opens, EVENTS, quality, profile,
                                  signal_start=DAYS[0], signal_end=DAYS[3])
    orders = account["scenarios"]["all_costs"]["orders"]
    assert set(orders.loc[orders["status"] == "filled", "instrument"]) <= {"AAA", "CCC"}
    # Weights are never renormalised after a rejection.
    positions = account["scenarios"]["all_costs"]["positions"]
    first = positions.iloc[0]
    assert first["BBB"] == 0.0 and first["DDD"] == 0.0
