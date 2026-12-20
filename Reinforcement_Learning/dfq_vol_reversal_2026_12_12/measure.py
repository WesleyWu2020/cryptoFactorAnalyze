"""Build the five oriented scores, run the five accounts, and report beta and leg volatility."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest
from factor_common.grouping import target_weights
from Reinforcement_Learning.pool import normalize

from . import common


# --------------------------------------------------------------------------- #
# scores
# --------------------------------------------------------------------------- #
def _rank_z(panel: pd.DataFrame, eligible: pd.DataFrame) -> np.ndarray:
    ranked = panel.where(eligible).rank(axis=1, pct=True, method="average")
    return normalize(ranked.to_numpy(dtype=float), eligible.to_numpy(dtype=bool), fill=False)


def _residual_on(y: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-day OLS residual of ``y`` on ``[1, x]`` over the joint finite set."""
    out = np.full_like(y, np.nan)
    for row in range(y.shape[0]):
        joint = mask[row] & np.isfinite(y[row]) & np.isfinite(x[row])
        if joint.sum() < 8:
            continue
        design = np.column_stack([np.ones(int(joint.sum())), x[row][joint]])
        beta, *_ = np.linalg.lstsq(design, y[row][joint], rcond=None)
        out[row, joint] = y[row][joint] - design @ beta
    return out


def _frame(values: np.ndarray, stage) -> pd.DataFrame:
    return pd.DataFrame(values, index=stage.eligible.index, columns=stage.eligible.columns)


def scores(stage) -> dict:
    """Every arm as a panel where higher means a higher expected forward return."""
    grammar = common.pre.grammar_for()
    eligible = stage.eligible
    out = {}

    base = stage.values([common.pre.base_members()], grammar)
    out["base"] = base

    for name, formula in (("vol20d", "Neg(CsZ(Rank(TsStd(ret1, 20))))"),
                          ("absret1", "Neg(CsZ(Rank(Abs(ret1))))")):
        out[name] = stage.evaluator(grammar.parse_formula(formula))
        # The evaluator masks to eligible and drops non-finite cells, but it does not
        # re-centre; CsZ already did that on the same eligible set.
        out[name] = out[name].where(eligible)

    ext = common.ext_panels()
    rv = _rank_z(ext["rv_5m"].reindex(index=eligible.index, columns=eligible.columns), eligible)
    out["rv5m"] = _frame(-rv, stage).where(eligible)

    vol_panel = out["vol20d"]
    vol_z = normalize(np.abs(vol_panel.to_numpy(dtype=float)), eligible.to_numpy(dtype=bool), fill=False)
    residual = _residual_on(rv, vol_z, eligible.to_numpy(dtype=bool))
    residual_z = normalize(residual, eligible.to_numpy(dtype=bool), fill=False)
    out["rv5m_vol_neutral"] = _frame(-residual_z, stage).where(eligible)
    return out


# --------------------------------------------------------------------------- #
# accounts
# --------------------------------------------------------------------------- #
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
        for scenario, payload in account["scenarios"].items():
            ledger = payload["ledger"]
            scenarios[scenario] = {
                "return": ledger["return"].astype(float),
                "equity": ledger["equity"].astype(float),
                "turnover": ledger["trade_notional"].abs() / ledger["equity"].shift(1).fillna(
                    ledger["equity"].iloc[0]) if "trade_notional" in ledger else None,
                "fee": ledger["fee"].astype(float),
                "slippage": ledger["slippage"].astype(float),
                "funding": ledger["funding_cashflow"].astype(float),
                "price_pnl": ledger["price_pnl"].astype(float),
            }
        results[name] = {"status": account["status"], "scenarios": scenarios,
                         "diagnostics": account["diagnostics"]}
    return results


def reconcile(results: dict) -> dict:
    """The cash identity, stated in currency rather than in returns.

    ``ledger["return"]`` is ``equity_t / equity_{t-1} - 1`` while ``price_pnl``,
    ``funding_cashflow``, ``fee`` and ``slippage`` are currency amounts, so the
    identity has to be checked on ``equity``. Comparing the return column against
    the currency components is dimensionally wrong and reports a ~1e-2 error that
    looks like a defect but is not.
    """
    rows = {}
    for name, arm in results.items():
        ledger = arm["scenarios"]["all_costs"]
        frame = pd.DataFrame({key: ledger[key] for key in
                              ("equity", "return", "price_pnl", "funding", "fee", "slippage")})
        delta = frame["equity"].diff()
        closed = delta - (frame["price_pnl"] + frame["funding"] - frame["fee"] - frame["slippage"])
        base_equity = frame["equity"].shift(1).fillna(frame["equity"].iloc[0])
        rows[name] = {
            "status": arm["status"],
            "days": int(len(frame)),
            "max_abs_cash_identity_error": float(np.abs(closed.iloc[1:]).max()) if len(frame) > 1 else 0.0,
            "first": frame.index[0].date().isoformat(),
            "last": frame.index[-1].date().isoformat(),
            "halt_reason": arm["diagnostics"].get("halt_reason"),
            "liquidation_reached": arm["diagnostics"].get("liquidation_reached"),
            "mean_return_bp": float(frame["return"].mean() * 1e4),
            "fee_bp_per_day": float((frame["fee"] / base_equity).mean() * 1e4),
            "slippage_bp_per_day": float((frame["slippage"] / base_equity).mean() * 1e4),
            "funding_bp_per_day": float((frame["funding"] / base_equity).mean() * 1e4),
            "turnover_per_day": float((frame["fee"] / 0.0005 / base_equity).mean()),
        }
    return {"arms": rows, "identity_tolerance": 1e-10,
            "execution_policy": {"strict_execution_prices": common.STRICT_EXECUTION_PRICES},
            "clean": all(row["status"] == "complete" and row["max_abs_cash_identity_error"] <= 1e-10
                         for row in rows.values())}


# --------------------------------------------------------------------------- #
# beta and leg volatility
# --------------------------------------------------------------------------- #
def _daily_returns(stage) -> pd.DataFrame:
    eligible = stage.eligible
    close = stage.context["close"].reindex(index=eligible.index, columns=eligible.columns)
    usable = eligible & np.isfinite(close) & (close > 0)
    previous = close.shift(1)
    good = usable & np.isfinite(previous) & (previous > 0)
    return (close / previous - 1.0).where(good)


def beta_report(stage, results: dict) -> dict:
    returns = _daily_returns(stage)
    market = returns.mean(axis=1)
    btc = returns["BTCUSDT"] if "BTCUSDT" in returns.columns else None
    rows = {}
    for name, arm in results.items():
        series = arm["scenarios"]["all_costs"]["return"]
        index = series.index
        row = {}
        for label, factor in (("market", market.reindex(index)),
                              ("btc", btc.reindex(index) if btc is not None else None)):
            if factor is None:
                row[label] = None
                continue
            joint = np.isfinite(series.to_numpy(dtype=float)) & np.isfinite(factor.to_numpy(dtype=float))
            if joint.sum() < 60:
                row[label] = None
                continue
            y = series.to_numpy(dtype=float)[joint]
            x = factor.to_numpy(dtype=float)[joint]
            design = np.column_stack([np.ones(joint.sum()), x])
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            fitted = design @ beta
            ss_res = float(((y - fitted) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            row[label] = {"beta": float(beta[1]), "alpha_bp_per_day": float(beta[0] * 1e4),
                          "r_squared": float(1 - ss_res / ss_tot) if ss_tot > 0 else None,
                          "days": int(joint.sum())}
        rows[name] = row
    return {"arms": rows,
            "note": "the residual alpha is a descriptive regression intercept, not a hedged "
                    "account; the audit already recorded that a beta hedge is assumed to remove "
                    "variance without moving the mean, and that premise is unverified"}


def leg_volatility(stage, score_map: dict) -> dict:
    """Trailing 20-day realised vol of the long leg minus the short leg, per rebalance."""
    returns = _daily_returns(stage)
    realised = returns.rolling(20, min_periods=12).std()
    prof = common.profile()
    rows = {}
    for name, values in score_map.items():
        targets = target_weights(values, prof)["long_short"]
        dates = targets.index[(targets.index >= pd.Timestamp(common.WINDOW[0]))
                              & (targets.index <= pd.Timestamp(common.WINDOW[1])
                                 - pd.Timedelta(days=1 + prof.rebalance_days))
                              & targets.notna().any(axis=1)]
        dates = dates[(dates + pd.Timedelta(days=1) - pd.Timestamp(prof.anchor_date)).days
                      % prof.rebalance_days == 0]
        long_leg, short_leg = [], []
        for date in dates:
            row = targets.loc[date]
            volume = realised.loc[:date].iloc[-1] if date in realised.index else None
            if volume is None:
                continue
            positive = row[row > 0].index
            negative = row[row < 0].index
            if len(positive) and len(negative):
                long_leg.append(float(volume.reindex(positive).mean()))
                short_leg.append(float(volume.reindex(negative).mean()))
        if not long_leg:
            rows[name] = None
            continue
        spread = np.array(long_leg) - np.array(short_leg)
        rows[name] = {"rebalances": int(len(spread)),
                      "long_leg_vol_median": float(np.median(long_leg)),
                      "short_leg_vol_median": float(np.median(short_leg)),
                      "spread_median": float(np.median(spread)),
                      "spread_negative_share": float((spread < 0).mean())}
    return {"arms": rows,
            "note": "a volatility sort must show a negative spread: the long leg should be the "
                    "quieter one"}
