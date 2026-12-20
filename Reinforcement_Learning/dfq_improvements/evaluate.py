"""Use the delivered daily account and paired calendar-block inference."""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from factor_common.backtest import run_backtest
from factor_common.grouping import target_weights

from . import protocol as p


def holdings(values, dates, start, end):
    prof = p.profile()
    return target_weights(values.loc[start:end], prof)["long_short"].loc[dates]


def account(stage, values, targets, start, end):
    prof = p.profile()
    opens = stage.open.loc[start:end]
    if not targets.fillna(0).ne(0).any(axis=None):
        return None, {"status": "no_active_target"}
    scores = values.loc[targets.index].reindex(index=opens.index)
    # With symmetric ties a zero score row closes the book on an unusable grid date.
    flat = targets.index[targets.isna().all(axis=1)]
    scores.loc[flat] = 0.0
    selected = stage.quality.index.get_level_values(0)
    quality = stage.quality.loc[(selected >= pd.Timestamp(start)) & (selected <= pd.Timestamp(end))]
    result = run_backtest(scores, opens, stage.events(), quality, prof, signal_start=start,
                          signal_end=targets.index[-1], strict_execution_prices=False)
    scenario = result["scenarios"]["all_costs"]
    ledger = scenario["ledger"]
    diagnostics = scenario["diagnostics"]
    info = {"status": scenario["status"], "halt_reason": diagnostics.get("halt_reason"),
            "halt_date": diagnostics.get("halt_date"), "halt_detail": diagnostics.get("halt_detail"),
            "target_dates": len(targets), "active_target_dates": int(targets.abs().sum(axis=1).gt(1e-12).sum()),
            "filled_orders": int(scenario["orders"]["status"].eq("filled").sum()),
            "skipped_orders": int(scenario["orders"]["status"].ne("filled").sum()),
            "forced_exits": len(diagnostics.get("unpriceable_forced_exits", [])),
            "contract_settlements": len(diagnostics.get("contract_settlements", [])),
            "forced_exit_policy": "last valid open when required by delivered missing-price policy"}
    if scenario["status"] != "complete" or ledger.empty:
        return None, info
    prev = ledger["equity"].shift(1).fillna(prof.initial_equity)
    components = pd.DataFrame({
        "net_bp": ledger["return"] * 1e4,
        "price_pnl_bp": ledger["price_pnl"] / prev * 1e4,
        "fee_bp": ledger["fee"] / prev * 1e4,
        "slippage_bp": ledger["slippage"] / prev * 1e4,
        "funding_bp": ledger["funding_cashflow"] / prev * 1e4,
        "turnover": ledger["trade_notional"].abs() / prev,
    })
    reconstructed = components.price_pnl_bp + components.funding_bp - components.fee_bp - components.slippage_bp
    np.testing.assert_allclose(components.net_bp, reconstructed, atol=1e-8, rtol=0)
    expected = pd.date_range(targets.index[0] + pd.Timedelta(days=1),
                             targets.index[-1] + pd.Timedelta(days=1 + p.HOLD))
    if not components.index.equals(expected):
        raise RuntimeError("account did not cover the frozen execution calendar")
    info.update(days=len(components), first=components.index[0], last=components.index[-1],
                decomposition=components.mean().to_dict(),
                max_accounting_difference_bp=float((components.net_bp - reconstructed).abs().max()))
    return components, info


def intervals(frame):
    """Resample joint time blocks, preserving missing windows on the civil calendar."""
    frame = frame.sort_index().asfreq("D")
    blocks = (frame.index - pd.Timestamp("2024-01-01")).days // p.BLOCK
    sums = frame.groupby(blocks).sum().to_numpy()
    counts = frame.groupby(blocks).count().to_numpy()
    rng = np.random.default_rng(p.SEED)
    indices = rng.integers(0, len(sums), size=(p.DRAWS, len(sums)))
    point = frame.mean()
    report = {}
    tail = 0.10 / (2 * p.FAMILY_SIZE)
    for i, name in enumerate(frame):
        n_days = int(frame[name].count())
        valid_blocks = int(np.count_nonzero(counts[:, i]))
        if valid_blocks < 2:
            report[name] = {"days": n_days, "blocks": valid_blocks, "status": "insufficient_blocks"}
            continue
        denominators = counts[indices, i].sum(axis=1)
        values = sums[indices, i].sum(axis=1)[denominators > 0] / denominators[denominators > 0]
        if len(values) < p.DRAWS * 0.95:
            report[name] = {"days": n_days, "blocks": valid_blocks, "status": "insufficient_draws"}
            continue
        low, high = np.quantile(values, [tail, 1 - tail])
        se = float(values.std(ddof=1))
        mde = float((norm.isf(tail) + norm.ppf(0.8)) * se)
        report[name] = {"days": n_days, "blocks": valid_blocks, "mean_bp_per_day": point[name],
                        "simultaneous_interval_bp": [low, high], "block_se_bp": se, "mde_bp": mde,
                        "est_days_for_2bp_at_same_variance": math.ceil(n_days * (mde / p.FLOOR_BP)**2)}
    return report
