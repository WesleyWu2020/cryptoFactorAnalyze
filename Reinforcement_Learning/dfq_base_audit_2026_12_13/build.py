"""Fourteen accounts on one grid, and the comparison that replaces ``arm - base``."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest
from Reinforcement_Learning.pool import normalize

from . import common


def null_panel(base: pd.DataFrame, eligible: pd.DataFrame, shift: int) -> pd.DataFrame:
    """The base score, handed to a different coin with a similar eligibility profile.

    A plain column permutation fails here and the failure is instructive: the panel
    encodes eligibility in its NaN pattern, so a permuted score lands on coins that
    cannot be traded that day and the ledger halts on the first rebalance (observed:
    ``status=incomplete, days=0``). The null therefore has to respect eligibility.

    Coins are ordered by their first eligible date and then by coverage, and each one
    receives the score history of its neighbour ``shift`` places along that order.
    Nearest-neighbour donors have the most similar lifetimes, so the receiving coin
    keeps its own price and eligibility and inherits a plausible score path: the
    turnover stays close to the base's, and the only thing destroyed is the mapping
    from signal to future return. Cells the donor leaves empty become neutral (0).
    """
    columns = list(base.columns)
    first = eligible.idxmax(axis=0)
    any_eligible = eligible.any(axis=0)
    coverage = eligible.sum(axis=0)
    far = pd.Timestamp.max
    order = sorted(range(len(columns)),
                   key=lambda position: (far if not any_eligible.iloc[position]
                                         else pd.Timestamp(first.iloc[position]),
                                         int(coverage.iloc[position]), columns[position]))
    donors = np.empty(len(columns), dtype=int)
    for rank, position in enumerate(order):
        donors[position] = order[(rank + shift) % len(order)]

    mask = eligible.to_numpy(dtype=bool)
    values = base.to_numpy(dtype=float)[:, donors]
    values = np.where(mask, values, np.nan)
    values = np.where(mask & np.isfinite(values), values, 0.0)
    values = np.where(mask, values, np.nan)
    return pd.DataFrame(normalize(values, mask, fill=True), index=base.index, columns=base.columns)


def scores(stage, members: list, seeds=common.NULL_SEEDS) -> dict:
    """Every arm as a panel where higher means a higher expected forward return."""
    grammar = common.grammar()
    eligible = stage.eligible
    out = {"base": stage.values([members], grammar)}
    for name in common.MEMBERS:
        out[f"member_{name}"] = stage.values([[common.member(members, name)]], grammar)
        out[f"loo_{name}"] = stage.values([common.without(members, name)], grammar)
    out["equal"] = stage.values([common.equal_weight(members)], grammar)

    base = out["base"]
    for seed in seeds:
        out[f"null_{seed}"] = null_panel(base, eligible.reindex(index=base.index,
                                                                columns=base.columns), shift=seed)
    return out


def accounts(stage, score_map: dict) -> dict:
    prof = common.profile()
    maturity = pd.Timestamp(common.WINDOW[1])
    end = maturity - pd.Timedelta(days=1 + prof.rebalance_days)
    opens = stage.open.loc[stage.start:maturity]
    events = stage.events()
    results = {}
    for name, values in score_map.items():
        aligned = values.reindex(index=opens.index, columns=opens.columns)
        account = run_backtest(aligned, opens, events, stage.quality, prof,
                               signal_start=stage.start, signal_end=end,
                               strict_execution_prices=common.STRICT_EXECUTION_PRICES)
        scenarios = {}
        for label, payload in account["scenarios"].items():
            ledger = payload["ledger"]
            scenarios[label] = {key: ledger[key].astype(float)
                                for key in ("return", "equity", "fee", "slippage", "funding_cashflow",
                                            "price_pnl")}
        results[name] = {"status": account["status"], "scenarios": scenarios,
                         "diagnostics": account["diagnostics"]}
    return results


def block_se(series: pd.Series) -> float:
    from Reinforcement_Learning.dfq_vol_reversal_2026_12_12 import stats as shared
    values = series.dropna().to_numpy(dtype=float)
    if len(values) < common.BLOCK * 2:
        return float("nan")
    means = shared._block_means(values[:, None], common.BLOCK, common.BOOTSTRAP, common.SEED)[:, 0]
    return float(means.std(ddof=1))


def by_half(series: pd.Series) -> dict:
    """Year means with their own block SE.

    The pooled SE must not be reused here: a one-year mean has roughly twice the
    variance of the two-year mean, so comparing a yearly mean to the pooled SE would
    declare a sign flip resolved whenever the yearly means happen to exceed the pooled
    error. Each year gets its own error, and the flip is only "resolved" when both
    yearly means clear their own.
    """
    out = {}
    for label, start, end in common.HALVES:
        block = series.loc[start:end].dropna()
        out[label] = {"mean_bp_per_day": float(block.mean()) if len(block) else None,
                      "block_se_bp_per_day": block_se(block) if len(block) else None,
                      "days": int(len(block))}
    return out


def execute(stage, score_map: dict, null_names=None) -> dict:
    started = time.perf_counter()
    results = accounts(stage, score_map)

    returns = {name: arm["scenarios"]["all_costs"]["return"] for name, arm in results.items()}
    index = None
    for value in returns.values():
        index = value.index if index is None else index.intersection(value.index)
    frame = pd.DataFrame({name: value.reindex(index) for name, value in returns.items()}).dropna()
    bp = frame * 1e4

    ledger_rows = {}
    for name, arm in results.items():
        ledger = arm["scenarios"]["all_costs"]
        sub = pd.DataFrame({key: ledger[key] for key in ("equity", "price_pnl", "funding_cashflow",
                                                         "fee", "slippage")})
        sub = sub.reindex(frame.index)
        closed = sub["equity"].diff() - (sub["price_pnl"] + sub["funding_cashflow"] - sub["fee"]
                                        - sub["slippage"])
        previous = sub["equity"].shift(1).fillna(sub["equity"].iloc[0])
        ledger_rows[name] = {
            "status": arm["status"],
            "days": int(len(sub)),
            "max_abs_cash_identity_error": float(np.abs(closed.iloc[1:]).max()) if len(sub) > 1 else 0.0,
            "mean_bp_per_day": float(bp[name].mean()),
            "block_se_bp_per_day": block_se(bp[name]),
            "turnover_per_day": float((sub["fee"] / 0.0005 / previous).mean()),
            "fee_bp_per_day": float((sub["fee"] / previous).mean() * 1e4),
            "slippage_bp_per_day": float((sub["slippage"] / previous).mean() * 1e4),
            "funding_bp_per_day": float((sub["funding_cashflow"] / previous).mean() * 1e4),
            "by_half": by_half(bp[name]),
        }

    null_names = null_names or [name for name in score_map if name.startswith("null_")]
    null_mean = bp[null_names].mean(axis=1)
    versus = {}
    for name in bp.columns:
        if name in null_names:
            continue
        rows = {}
        for reference, series in ([(f"null_{seed}", bp[f"null_{seed}"]) for seed in common.NULL_SEEDS]
                                  + [("null_mean", null_mean), ("base", bp["base"])]):
            if name == reference or (reference == "base" and name == "base"):
                continue
            difference = bp[name] - series
            rows[reference] = {
                "mean_bp_per_day": float(difference.mean()),
                "block_se_bp_per_day": block_se(difference),
                "by_half": by_half(difference),
                "sign_stable": bool(np.all([row["mean_bp_per_day"] is not None
                                            and np.sign(row["mean_bp_per_day"])
                                            == np.sign(difference.mean())
                                            for row in by_half(difference).values()])),
            }
        versus[name] = rows

    return {
        "labels_read": 0,
        "ledger_batch": 1,
        "window": list(common.WINDOW),
        "horizon_days": common.HORIZON,
        "common_days": int(len(frame)),
        "first": frame.index[0].date().isoformat(),
        "last": frame.index[-1].date().isoformat(),
        "accounts": ledger_rows,
        "null_names": null_names,
        "null_mean_bp_per_day": float(null_mean.mean()),
        "null_band": {
            "means": {name: float(bp[name].mean()) for name in null_names},
            "sd_bp_per_day": float(np.std([bp[name].mean() for name in null_names], ddof=1))
            if len(null_names) > 1 else None,
            "range_bp_per_day": float(max(bp[name].mean() for name in null_names)
                                      - min(bp[name].mean() for name in null_names)),
            "turnover": {name: ledger_rows[name]["turnover_per_day"] for name in null_names},
            "share_at_or_above_base": float(np.mean([bp[name].mean() >= bp["base"].mean()
                                                     for name in null_names])),
        },
        "versus": versus,
        "reconcile_clean": all(row["status"] == "complete"
                               and row["max_abs_cash_identity_error"] <= 1e-10
                               for row in ledger_rows.values()),
        "_frame": frame,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
