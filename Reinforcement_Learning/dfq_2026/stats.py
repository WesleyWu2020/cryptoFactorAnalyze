"""Paired inference and P&L attribution for the four-stage experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..market import _matched_account_prefix, completed_pair

DEFAULT_BLOCK = 5
DEFAULT_DRAWS = 10000
DEFAULT_SEED = 20261201
DEFAULT_LAG = 3
SENSITIVITY_BLOCKS = (3, 9)


def compare_accounts(left, right, *, label, periods_per_year):
    returns = completed_pair(left, right)
    if returns is not None:
        return paired_difference(*returns, label=label), returns
    return {
        "label": label, "days": 0, "cumulative_return_gap_pp": None,
        "error": "Full account is incomplete or the two certified calendars differ",
        "common_prefix": _matched_account_prefix(left["ledger"], right["ledger"], periods_per_year),
    }, None


def newey_west_se(values, lag: int = DEFAULT_LAG) -> float:
    """HAC standard error of a mean with Bartlett weights (overlapping 3-day holds)."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return float("nan")
    centered = x - x.mean()
    variance = float(centered @ centered) / n
    for offset in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - offset / (lag + 1.0)
        variance += 2.0 * weight * float(centered[offset:] @ centered[:-offset]) / n
    variance = max(variance, 0.0)
    return float(np.sqrt(variance / n))


def block_means(values, block: int, draws: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap of the sample mean (non-circular, shared index stream)."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0 or block < 1:
        return np.empty(0)
    block = min(block, n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(draws, int(np.ceil(n / block))))
    offsets = np.arange(block)
    index = (starts[:, :, None] + offsets).reshape(draws, -1)[:, :n]
    return x[index].mean(axis=1)


def paired_difference(left: pd.Series, right: pd.Series, *, label: str,
                      block: int = DEFAULT_BLOCK, draws: int = DEFAULT_DRAWS,
                      seed: int = DEFAULT_SEED, lag: int = DEFAULT_LAG) -> dict:
    """Daily paired difference of two compounded accounts on identical dates."""
    if not left.index.equals(right.index):
        raise ValueError(f"{label}: paired series must share the exact date index")
    diff = (left - right).astype(float)
    valid = diff.dropna()
    if valid.empty:
        return {"label": label, "days": 0}
    mean_bp = float(valid.mean() * 1e4)
    se = newey_west_se(valid.to_numpy(), lag=lag)
    z = 1.959963984540054
    ci = [mean_bp - z * se * 1e4, mean_bp + z * se * 1e4]
    boot = block_means(valid.to_numpy(), block, draws, seed) * 1e4
    lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) if boot.size else (None, None)
    sensitivity = {}
    for alternative in SENSITIVITY_BLOCKS:
        sample = block_means(valid.to_numpy(), alternative, draws, seed) * 1e4
        sensitivity[str(alternative)] = [float(np.percentile(sample, 2.5)), float(np.percentile(sample, 97.5))]
    cumulative = (float(np.prod(1.0 + left.dropna()) - 1.0)
                  - float(np.prod(1.0 + right.dropna()) - 1.0)) * 100.0
    return {
        "label": label,
        "days": int(valid.size),
        "first_day": valid.index[0].date().isoformat(),
        "last_day": valid.index[-1].date().isoformat(),
        "mean_bp_per_day": mean_bp,
        "hac_se_bp": se * 1e4,
        "hac_95_ci_bp": ci,
        "bootstrap_95_ci_bp": [lo, hi],
        "bootstrap_block_days": block,
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "bootstrap_sensitivity_bp": sensitivity,
        "cumulative_return_gap_pp": cumulative,
        "positive_days_share": float((valid > 0).mean()),
        "t_stat_hac": mean_bp / (se * 1e4) if se and np.isfinite(se) and se > 0 else None,
    }


def _funding_by_day(account: dict) -> pd.DataFrame:
    funding = account["scenarios"]["all_costs"]["funding"]
    if funding is None or len(funding) == 0:
        return pd.DataFrame()
    frame = funding.copy()
    frame["date"] = pd.to_datetime(frame["funding_time"], utc=True).dt.tz_localize(None).dt.normalize()
    return frame.groupby(["date", "instrument"])["cashflow"].sum().unstack(fill_value=0.0)


def _cost_by_day(account: dict) -> pd.DataFrame:
    orders = account["scenarios"]["all_costs"]["orders"]
    if orders is None or len(orders) == 0:
        return pd.DataFrame()
    frame = orders[orders["status"] == "filled"].copy()
    frame["cost"] = frame["fee"].astype(float) + frame["slippage"].astype(float)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frame.groupby(["date", "instrument"])["cost"].sum().unstack(fill_value=0.0)


def decompose(account: dict) -> dict:
    """Split the all-costs account into long, short, funding, fee and slippage.

    The identity used is the engine's own row accounting:
    ``return_t * equity_{t-1} = price_pnl_t + funding_t - fee_t - slippage_t``.
    Price P&L is re-derived from post-trade quantities against boundary opens so
    the long and short legs can be separated.
    """
    scenario = account["scenarios"]["all_costs"]
    ledger = scenario["ledger"]
    if scenario["status"] != "complete" or ledger.empty:
        return {"status": scenario["status"], "reconciled": False,
                "reason": "all-costs account did not complete", "ledger_days": int(len(ledger))}
    positions = scenario["positions"]
    prices = scenario["valuation_prices"]
    prices = prices.reindex(index=ledger.index, columns=positions.columns)
    delta = prices.diff()
    delta.iloc[0] = 0.0
    held = positions.shift(1).fillna(0.0)
    per_coin_price = held * delta.fillna(0.0)
    total_price = per_coin_price.sum(axis=1)
    long_price = per_coin_price.clip(lower=0.0).sum(axis=1)
    short_price = per_coin_price.clip(upper=0.0).sum(axis=1)
    residual = float(np.max(np.abs(total_price.to_numpy() - ledger["price_pnl"].to_numpy()), initial=0.0))
    scale = float(np.max(np.abs(ledger["price_pnl"].to_numpy()), initial=0.0))
    reconciled = residual <= max(1e-8, 1e-6 * max(scale, 1.0))

    funding = _funding_by_day(account)
    costs = _cost_by_day(account)
    index, columns = ledger.index, positions.columns
    funding = funding.reindex(index=index, columns=columns).fillna(0.0) if len(funding) else pd.DataFrame(0.0, index=index, columns=columns)
    costs = costs.reindex(index=index, columns=columns).fillna(0.0) if len(costs) else pd.DataFrame(0.0, index=index, columns=columns)
    per_coin_net = per_coin_price + funding - costs
    totals = {
        "price_pnl_long": float(long_price.sum()),
        "price_pnl_short": float(short_price.sum()),
        "funding_cashflow": float(ledger["funding_cashflow"].sum()),
        "fee": float(ledger["fee"].sum()),
        "slippage": float(ledger["slippage"].sum()),
        "trade_notional": float(ledger["trade_notional"].sum()),
        "net": float(ledger["return"].mul(ledger["equity"].shift(1).fillna(1.0)).sum()),
        "days": int(len(ledger)),
        "price_pnl_from_positions": float(total_price.sum()),
        "price_pnl_ledger": float(ledger["price_pnl"].sum()),
        "price_pnl_residual": residual,
    }
    return {"status": scenario["status"], "reconciled": bool(reconciled), "totals": totals,
            "per_coin_net": per_coin_net.sum().sort_values(),
            "daily_net": ledger["return"] * ledger["equity"].shift(1).fillna(1.0)}


def compare_attribution(left: dict, right: dict, top: int = 3) -> dict:
    """Difference of decompositions (left minus right) and the largest coin contributions."""
    if not left.get("reconciled") or not right.get("reconciled"):
        return {"reconciled": False}
    keys = ("price_pnl_long", "price_pnl_short", "funding_cashflow", "fee", "slippage", "net")
    difference = {key: left["totals"][key] - right["totals"][key] for key in keys}
    coin = (left["per_coin_net"] - right["per_coin_net"]).dropna().sort_values(ascending=False)
    return {
        "reconciled": True,
        "difference": difference,
        "top_positive_coins": [{"instrument": name, "contribution": float(value)} for name, value in coin.head(top).items()],
        "top_negative_coins": [{"instrument": name, "contribution": float(value)} for name, value in coin.tail(top).iloc[::-1].items()],
        "coin_sum": float(coin.sum()),
        "days": min(left["totals"]["days"], right["totals"]["days"]),
    }
