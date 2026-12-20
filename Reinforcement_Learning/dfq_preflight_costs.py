"""Next-open execution rehearsal with a fixed sizing notional and cost cash only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from factor_common.backtest import _execution_opens, _valid_price
from factor_common.funding import SETTLEMENT_COLUMNS, check_funding_coverage, settle_funding
from factor_common.value_engine import _quality_mask_from_frame


def cost_dry_run(targets, grid, opens, events, quality, profile, *, settlement_prices=None,
                 audit_targets=False):
    """Rehearse orders and funding without marking asset price changes to equity.

    The same frozen notional sizes every rebalance. Costs are separately tracked
    in cash, and cannot alter later order sizes. A missing executable open,
    settlement rate/mark or held-day coverage is retained as a failed check.
    """
    if grid.empty or not grid.signal.isin(targets.index).all():
        raise ValueError("dry run requires all scheduled target rows")
    opens = _execution_opens(opens, quality, True)
    eligible = _quality_mask_from_frame(quality, expected=(opens.index, opens.columns))
    one = pd.Timedelta(days=1)
    terminal_day = grid.exit.iloc[-1]
    dates = pd.date_range(grid.entry.iloc[0], terminal_day, name="date")
    scheduled = dict(zip(grid.entry, grid.signal, strict=True))
    closing = set()
    if settlement_prices is not None:
        settlement_prices = settlement_prices.reindex_like(opens)
    events = events.copy()
    events["funding_time"] = pd.to_datetime(events["funding_time"], utc=True)
    event_day = events["funding_time"].dt.tz_localize(None).dt.normalize()
    event_groups = dict(tuple(events.groupby(event_day)))
    positions, order_rows, funding_rows, cash_rows, intervals, missing = {}, [], [], [], [], []
    held = {}

    def record_order(day, inst, current, desired, price, weight, reason, filled):
        delta = desired - current if filled else np.nan
        notional = abs(delta) * price if filled else 0.0
        fee, slippage = notional * profile.fee_rate, notional * profile.slippage
        order_rows.append({
            "date": day, "signal_date": scheduled.get(day), "instrument": inst,
            "quantity_before": current, "target_quantity": desired, "order_quantity": delta,
            "side": ("buy" if delta > 0 else "sell") if filled else None,
            "target_weight": weight, "reference_price": price, "notional": notional,
            "fee": fee, "slippage": slippage, "reason": reason, "filled": filled,
        })
        return fee, slippage

    for day in dates:
        before = held.copy()
        price_row = opens.reindex([day]).iloc[0]
        missing.extend({"date": day, "instrument": inst, "reason": "unpriceable_held_position"}
                       for inst in before if not _valid_price(price_row[inst]))
        day_events = event_groups.get(day, events.iloc[:0])
        boundary = day_events.funding_time.eq(day.tz_localize("UTC"))
        pre_funding, _ = settle_funding(before, day_events[boundary], profile=profile, opens=opens)
        fees = slippage = 0.0
        if day in scheduled or day == terminal_day:
            signal = scheduled.get(day)
            weights = targets.loc[signal] if signal is not None else pd.Series(0., index=opens.columns)
            for inst, weight in weights.fillna(0.).items():
                current, price = held.get(inst, 0.), price_row[inst]
                weight = 0.0 if inst in closing else float(weight)
                if current == weight == 0.:
                    continue
                if not _valid_price(price):
                    record_order(day, inst, current, np.nan, price, weight, "invalid_price", False)
                    continue
                desired = weight * profile.initial_equity / price
                if desired == current:
                    continue
                allowed = (weight == 0. or abs(desired - current) <= abs(current) + 1e-15
                           or (day - one in eligible.index and bool(eligible.at[day - one, inst])))
                reason = "terminal_liquidation" if day == terminal_day else "rebalance"
                fee, slip = record_order(day, inst, current, desired, price, weight,
                                         reason if allowed else "prior_bar_quality", allowed)
                fees += fee
                slippage += slip
                if allowed:
                    if desired:
                        held[inst] = desired
                    else:
                        held.pop(inst, None)

        post_funding, _ = settle_funding(held, day_events[~boundary], profile=profile, opens=opens)
        covered = set(before) | set(held)
        intervals.extend((str(inst), day, day + one) for inst in sorted(covered, key=str))
        if settlement_prices is not None and day in settlement_prices.index:
            for inst, price in settlement_prices.loc[day].items():
                if _valid_price(price):
                    closing.add(inst)
                    if inst in held:
                        fee, slip = record_order(day, inst, held.pop(inst), 0., price, 0.,
                                                 "contract_settlement", True)
                        fees += fee
                        slippage += slip
        available = [frame for frame in (pre_funding, post_funding) if not frame.empty]
        funding_rows.extend(available)
        settled = sum(float(frame.cashflow.sum(skipna=False)) for frame in available)
        cash_rows.append({"date": day, "funding_cashflow": settled, "fee": fees,
                          "slippage": slippage, "cost_cashflow": settled - fees - slippage})
        positions[day] = held.copy()

    orders = pd.DataFrame(order_rows)
    positions = pd.DataFrame.from_dict(positions, orient="index").reindex(
        index=dates, columns=opens.columns).fillna(0.)
    funding = (pd.concat(funding_rows, ignore_index=True) if funding_rows
               else pd.DataFrame(columns=SETTLEMENT_COLUMNS))
    funding["settlement_notional"] = (funding.quantity * funding.settlement_price).abs()
    coverage, coverage_diag = check_funding_coverage(intervals, quality)
    cash = pd.DataFrame(cash_rows).set_index("date")
    filled = orders.loc[orders.filled] if not orders.empty else orders
    order_days = (filled.groupby("date")[["fee", "slippage"]].sum().reindex(dates, fill_value=0.)
                  if not filled.empty else pd.DataFrame(0., index=dates, columns=["fee", "slippage"]))
    if not funding.empty:
        funded = funding.groupby(funding.funding_time.dt.tz_localize(None).dt.normalize())
        funding_by_day = funded.cashflow.sum(min_count=1).where(funded.resolved.all()).reindex(dates, fill_value=0.)
    else:
        funding_by_day = pd.Series(0., index=dates)
    rebuilt = funding_by_day - order_days.fee - order_days.slippage
    cash_error = (cash.cost_cashflow - rebuilt).abs()
    cash_pass = bool(cash_error.notna().all() and cash_error.le(1e-12).all())
    filled_all = bool(not orders.empty and orders.filled.all())
    liquidation = not held and terminal_day in opens.index
    passed = bool(filled_all and liquidation and not missing
                  and coverage_diag["status"] == "complete" and funding.resolved.all() and cash_pass)
    result = {"passed": passed, "positions": positions, "orders": orders,
            "funding": funding, "coverage": coverage, "cash": cash,
            "checks": {"cash_pass": cash_pass,
                       "max_abs_cash_error": float(cash_error.max()) if cash_error.notna().any() else None,
                       "all_orders_filled": filled_all, "liquidation_reached": liquidation,
                       "actual_order_days": sorted(filled.date.unique()) if not filled.empty else [],
                       "missing_held_opens": missing, "coverage": coverage_diag,
                       "unresolved_funding_events": int((~funding.resolved.astype(bool)).sum()),
                       "approximated_funding_events": int(funding.price_approximated.sum())}}
    if audit_targets:
        result["target_actual"] = target_execution_audit(
            targets, grid, opens, positions, terminal_day, settlement_prices, profile)
        result["checks"]["terminal_residual_quantities"] = held
    return result


def target_execution_audit(targets, grid, opens, positions, terminal_day, settlements, profile):
    """Compare intended weights with post-boundary quantities at observed opens."""
    intended = targets.loc[grid.signal].set_axis(pd.DatetimeIndex(grid.entry, name="date"))
    intended.loc[terminal_day] = 0.
    intended = intended.rename_axis(columns="instrument").fillna(0.)
    actual_quantity = positions.reindex_like(intended)
    open_price = opens.reindex_like(intended)
    actual = (actual_quantity * open_price / profile.initial_equity).where(actual_quantity.ne(0.), 0.)
    settling = (settlements.notna() if settlements is not None
                else pd.DataFrame(False, index=opens.index, columns=opens.columns))
    ended = settling.cummax().shift(1, fill_value=False)
    return pd.DataFrame({
        "target_weight": intended.stack(),
        "actual_quantity": actual_quantity.stack(),
        "actual_weight_at_open": actual.stack(),
        "actual_minus_target_weight": (actual - intended).stack(),
        "lifecycle_blocked": (ended.reindex_like(intended) & intended.ne(0.)).stack(),
        "settlement_boundary": settling.reindex_like(intended).stack(),
    }).reset_index()


def reconcile_cost_run(folder, profile, *, tolerance=1e-12):
    """Independently rebuild saved quantities and costs from fills and events."""
    paths = ("positions", "orders", "funding", "cash", "target_actual")
    positions, orders, funding, cash, target = (
        pd.read_parquet(folder / f"{name}.parquet") for name in paths)
    fills = orders.loc[orders.filled] if not orders.empty else orders
    if fills.empty:
        return {"passed": False, "error": "no filled orders"}
    notional = fills.order_quantity.abs() * fills.reference_price
    fees, slippage = notional * profile.fee_rate, notional * profile.slippage
    funded = -(funding.quantity * funding.settlement_price * funding.funding_rate)
    funded = funded.where(funding.resolved.astype(bool))
    if funding.empty:
        funds = pd.Series(0., index=cash.index)
    else:
        day = funding.funding_time.dt.tz_localize(None).dt.normalize()
        funds = funded.groupby(day).sum(min_count=1).where(funding.resolved.groupby(day).all())
    rebuilt_cash = (funds.reindex(cash.index, fill_value=0.)
                    - fees.groupby(fills.date).sum().reindex(cash.index, fill_value=0.)
                    - slippage.groupby(fills.date).sum().reindex(cash.index, fill_value=0.))
    quantity_delta = (fills.groupby(["date", "instrument"]).order_quantity.sum().unstack()
                      .reindex_like(positions).fillna(0.))

    def max_error(actual, expected):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            return None
        finite = np.isfinite(a)
        return float(np.max(np.abs(a[finite] - b[finite]), initial=0.))

    ordinary = ~(target.lifecycle_blocked | target.settlement_boundary)
    expected_failures = int((~orders.filled).sum())
    errors = {
        "quantity_max_abs_diff": max_error(positions, quantity_delta.cumsum()),
        "cash_max_abs_diff": max_error(cash.cost_cashflow, rebuilt_cash),
        "fee_max_abs_diff": max_error(fills.fee, fees),
        "slippage_max_abs_diff": max_error(fills.slippage, slippage),
        "funding_max_abs_diff": max_error(funding.cashflow, funded),
        "ordinary_target_max_abs_diff": max_error(
            target.loc[ordinary, "actual_weight_at_open"], target.loc[ordinary, "target_weight"]),
    }
    relevant = positions.iloc[-1]
    return {**errors, "tolerance": tolerance, "failed_orders": expected_failures,
            "terminal_residual_quantities": relevant[relevant.ne(0.)].to_dict(),
            "settlements_by_symbol": fills.loc[fills.reason.eq("contract_settlement")]
            .instrument.value_counts().to_dict(),
            "target_lifecycle_blocked_rows": int(target.lifecycle_blocked.sum()),
            "target_weight_difference_rows": int(target.actual_minus_target_weight.abs().gt(tolerance).sum()),
            "passed": bool(expected_failures == 0 and relevant.eq(0.).all()
                           and all(error is not None and error <= tolerance for error in errors.values()))}
