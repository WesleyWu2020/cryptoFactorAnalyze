"""Bounded quarterly search on the actual composite strategy's net Sharpe.

Weights become effective on execution dates. The preceding signal receives
the new weights, and training excludes ledger days not yet fully observable.
Factor selection and directions remain fixed retrospective research inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from factor_common.metrics import summarize_returns
from portfolio.walkforward_data import build_targets


@dataclass(frozen=True)
class SearchConfig:
    train_start: str = "2024-01-01"
    test_start: str = "2025-01-01"
    test_end: str = "2026-06-30"
    rolling_months: int = 12
    candidates: int = 16
    seed: int = 20261003
    min_weight: float = 0.01
    max_weight: float = 0.30
    min_training_days: int = 180
    workers: int = 4

    def __post_init__(self):
        for name in ("train_start", "test_start", "test_end"):
            d = pd.Timestamp(getattr(self, name))
            if pd.isna(d) or d.tzinfo is not None or d != d.normalize():
                raise ValueError(f"{name} must be a daily UTC-naive date")
        if not pd.Timestamp(self.train_start) < pd.Timestamp(self.test_start) <= pd.Timestamp(self.test_end):
            raise ValueError("require train_start < test_start <= test_end")
        if pd.Timestamp(self.test_start).day != 1 or pd.Timestamp(self.test_start).month not in (1, 4, 7, 10):
            raise ValueError("test_start must be a quarter start")
        for name in ("rolling_months", "candidates", "min_training_days", "workers"):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.candidates < 2:
            raise ValueError("at least two candidates required")
        if not np.isfinite([self.min_weight, self.max_weight]).all() or not 0 <= self.min_weight < self.max_weight <= 1:
            raise ValueError("invalid weight bounds")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


def quarterly_windows(config, mode, *, as_of=None):
    if mode not in ("expanding", "rolling"):
        raise ValueError("unknown window mode")
    end = pd.Timestamp(config.test_end)
    known = pd.Timestamp(as_of) if as_of is not None else end
    out = []
    for effective in pd.date_range(config.test_start, end, freq="QS"):
        signal = effective - pd.Timedelta(days=1)
        if signal > known:
            break
        start = pd.Timestamp(config.train_start)
        if mode == "rolling":
            start = max(start, effective - pd.DateOffset(months=config.rolling_months))
        # Ledger D includes funding during [D,D+1). D=signal_date is
        # deliberately excluded; no funding or open from effective_date enters.
        last_complete = signal - pd.Timedelta(days=1)
        out.append({
            "effective_date": effective.date().isoformat(),
            "signal_date": signal.date().isoformat(),
            "knowledge_date": signal.date().isoformat(),
            "train_start": start.date().isoformat(),
            "train_ledger_end": last_complete.date().isoformat(),
            # Leave two known boundaries to close each training account.
            "train_signal_end": (last_complete - pd.Timedelta(days=2)).date().isoformat(),
            "test_end": min(end, effective + pd.DateOffset(months=3) - pd.Timedelta(days=1)).date().isoformat(),
        })
    return out


def candidate_weights(n, config, *, seed, previous=None):
    if n * config.min_weight > 1 or n * config.max_weight < 1:
        raise ValueError("weight bounds are infeasible for the factor count")
    equal = np.full(n, 1 / n)
    rng = np.random.default_rng(seed)
    rows = [equal]
    if previous is not None:
        previous = np.asarray(previous, dtype=float)
        if (previous.shape != (n,) or not np.isfinite(previous).all()
                or (previous < config.min_weight).any() or (previous > config.max_weight).any()
                or not np.isclose(previous.sum(), 1, rtol=0, atol=1e-12)):
            raise ValueError("previous weights violate search constraints")
    if previous is not None and not np.allclose(previous, equal, rtol=0, atol=1e-12):
        rows.append(np.asarray(previous, dtype=float))
    if np.isclose(n * config.max_weight, 1) or np.isclose(n * config.min_weight, 1):
        return np.array([equal])
    attempts = 0
    while len(rows) < config.candidates:
        attempts += 1
        if attempts > 100000:
            # Rejection sampling can become stuck on an infeasible Dirichlet
            # branch. Project a fresh local proposal onto the bounded simplex
            # after the original deterministic sampling budget is exhausted.
            center = np.asarray(previous) if previous is not None else equal
            proposal = center + rng.normal(0, 0.035, n)
            w = _project_box_simplex(proposal, config.min_weight, config.max_weight)
            if not any(np.allclose(w, r, rtol=0, atol=1e-12) for r in rows):
                rows.append(w)
            continue
        # Both global allocations and local changes around previous/equal.
        if len(rows) % 2:
            w = rng.dirichlet(np.full(n, 3.0))
        else:
            center = np.asarray(previous) if previous is not None else equal
            w = center + rng.normal(0, 0.035, n)
            w -= (w.sum() - 1) / n
        if ((w >= config.min_weight).all() and (w <= config.max_weight).all()
                and not any(np.allclose(w, r, rtol=0, atol=1e-12) for r in rows)):
            rows.append(w)
    return np.asarray(rows)


def _project_box_simplex(values, lower, upper):
    """Project a vector onto ``sum(w)=1`` with per-coordinate bounds."""
    values = np.asarray(values, dtype=float)
    left = float(np.min(lower - values)) - 1.0
    right = float(np.max(upper - values)) + 1.0
    for _ in range(80):
        shift = (left + right) / 2.0
        total = np.clip(values + shift, lower, upper).sum()
        if total < 1.0:
            left = shift
        else:
            right = shift
    result = np.clip(values + (left + right) / 2.0, lower, upper)
    residual = 1.0 - result.sum()
    if abs(residual) > 1e-12:
        free = (result > lower + 1e-12) & (result < upper - 1e-12)
        if free.any():
            result[free] += residual / int(free.sum())
    return result


def account_targets(panel, targets, *, signal_start, signal_end, net_only=False):
    targets = targets.copy()
    cash_signal = pd.Timestamp(signal_end) + pd.Timedelta(days=1)
    if cash_signal in targets.index:
        targets.loc[cash_signal] = 0.0
    return run_target_backtest(
        targets, panel.opens, panel.events, panel.quality, panel.profile,
        signal_start=signal_start, signal_end=signal_end,
        settlement_prices=panel.settlements,
        scenario_names=("all_costs",) if net_only else ("gross", "trading_net", "all_costs"),
    )


_WORKER_INPUTS = None


def _worker_init(panel, window, min_days):
    global _WORKER_INPUTS
    _WORKER_INPUTS = (panel, window, min_days)


def _evaluate_candidate(item):
    ordinal, vector = item
    panel, window, min_days = _WORKER_INPUTS
    started = time.monotonic()
    weights = pd.DataFrame(np.tile(vector, (len(panel.opens), 1)), index=panel.opens.index, columns=panel.names)
    targets, signal_diagnostics, _ = build_targets(panel, weights)
    account = account_targets(panel, targets, signal_start=window["train_start"],
                              signal_end=window["train_signal_end"], net_only=True)
    net = account["scenarios"]["all_costs"]
    returns = net["ledger"]["return"]
    metrics = summarize_returns(returns, periods_per_year=365)
    eligible = (net["status"] == "complete" and len(returns) >= min_days
                and int(signal_diagnostics.valid_signal.sum()) >= min_days
                and metrics["sharpe"] is not None)
    return {
        "candidate": ordinal, "weights": vector.tolist(), "eligible": bool(eligible),
        "status": net["status"], "training_days": len(returns),
        "valid_signal_days": int(signal_diagnostics.valid_signal.sum()),
        "metrics": metrics, "halt_reason": net["diagnostics"]["halt_reason"],
        "halt_detail": net["diagnostics"]["halt_detail"],
        "seconds": time.monotonic() - started,
    }


def fit_window(panel, window, config, previous=None):
    training = panel.slice(window["train_start"], window["train_ledger_end"])
    if training.opens.empty or training.opens.index[-1] != pd.Timestamp(window["train_ledger_end"]):
        raise ValueError("training data does not cover the completed ledger window")
    seed = config.seed + int(pd.Timestamp(window["effective_date"]).strftime("%Y%m%d"))
    candidates = candidate_weights(len(panel.names), config, seed=seed, previous=previous)
    jobs = list(enumerate(candidates))
    rows = []
    if config.workers == 1:
        _worker_init(training, window, config.min_training_days)
        results = map(_evaluate_candidate, jobs)
        for row in results:
            rows.append(row)
            print(f"  candidate {row['candidate']}: {row['status']}, Sharpe={row['metrics']['sharpe']}, {row['seconds']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=config.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_worker_init,
                                 initargs=(training, window, config.min_training_days)) as pool:
            for row in pool.map(_evaluate_candidate, jobs):
                rows.append(row)
                print(f"  candidate {row['candidate']}: {row['status']}, Sharpe={row['metrics']['sharpe']}, {row['seconds']:.1f}s", flush=True)
    eligible = [row for row in rows if row["eligible"]]
    best = max(eligible, key=lambda row: (row["metrics"]["sharpe"], -row["candidate"])) if eligible else rows[0]
    return {**window, "weights": dict(zip(panel.names, best["weights"])),
            "selected_candidate": best["candidate"], "training_sharpe": best["metrics"]["sharpe"],
            "fallback_equal": not bool(eligible), "candidates": rows}


def daily_weights(panel, schedule):
    if not schedule:
        raise ValueError("no fitted quarterly schedule")
    weights = pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.names)
    for row in schedule:
        # Q1 execution uses the preceding Dec 31 signal.
        mask = (weights.index >= pd.Timestamp(row["signal_date"])) & (
            weights.index <= pd.Timestamp(row["test_end"]) - pd.Timedelta(days=1))
        weights.loc[mask] = [row["weights"][name] for name in panel.names]
    # Backtest tail is gated by signal_end; these rows are never used for entry.
    return weights.ffill().fillna(1 / len(panel.names))


def run_comparison(panel, config, *, as_of=None, on_fit=None, load_fit=None):
    schedules = {"equal": [], "expanding": [], "rolling": []}
    same_first_fit = None
    for mode in ("expanding", "rolling"):
        previous = None
        for window in quarterly_windows(config, mode, as_of=as_of):
            print(f"FIT {mode} {window['effective_date']} {window['train_start']}..{window['train_ledger_end']}", flush=True)
            if mode == "rolling" and same_first_fit is not None and all(
                    window[k] == same_first_fit[k] for k in ("effective_date", "train_start", "train_ledger_end")):
                fitted = same_first_fit
            else:
                fitted = load_fit(mode, window, previous) if load_fit else None
                if fitted is None:
                    fitted = fit_window(panel, window, config, previous)
            if mode == "expanding" and same_first_fit is None:
                same_first_fit = fitted
            schedules[mode].append(fitted)
            previous = np.array([fitted["weights"][name] for name in panel.names])
            if on_fit:
                on_fit(mode, fitted)
    signal_start = pd.Timestamp(config.test_start) - pd.Timedelta(days=1)
    execution_end = pd.Timestamp(config.test_end)
    test_panel = panel.slice(signal_start, execution_end)
    results = {}
    for mode in schedules:
        weights = (pd.DataFrame(1 / len(panel.names), index=test_panel.opens.index, columns=panel.names)
                   if mode == "equal" else daily_weights(test_panel, schedules[mode]))
        targets, diagnostics, risk = build_targets(test_panel, weights)
        # Last rebalance is end-1; terminal liquidation at end. June 30
        # values are excluded from June 30 trading and terminal costs are kept.
        signal_end = execution_end - pd.Timedelta(days=2)
        cash_signal = signal_end + pd.Timedelta(days=1)
        if cash_signal in targets.index:
            targets.loc[cash_signal] = 0.0
        account = account_targets(test_panel, targets, signal_start=signal_start, signal_end=signal_end)
        results[mode] = {"weights": weights, "targets": targets, "diagnostics": diagnostics,
                         "risk": risk, "accounting": account}
    return schedules, results
