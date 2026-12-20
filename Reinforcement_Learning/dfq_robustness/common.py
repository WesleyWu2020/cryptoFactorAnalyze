"""Inputs and account adapters for the registered five-day DFQ experiments."""
from functools import lru_cache
from pathlib import Path
from copy import copy

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from factor_common.grouping import target_weights
from factor_common.labels import label_dates
from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements.protocol import DATA, grid
from Reinforcement_Learning.grammar import Evaluator
from Reinforcement_Learning.market import Stage

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Reinforcement_Learning/runs/dfq_h5_ext_2024_2025_2026_2026_12_13"
START = pd.Timestamp("2024-01-01")
OUTER_STARTS = pd.date_range("2024-07-01", "2025-10-01", freq="QS")
FOLDS = [(f"F{i}", start - pd.offsets.MonthBegin(3), start,
          start + pd.offsets.QuarterEnd(startingMonth=3))
         for i, start in enumerate(OUTER_STARTS, 1)]
ARMS = ("dfq", "random")


def config():
    return runner.load(BASE / "training/config.json")


def source(end):
    if pd.Timestamp(end).year <= 2025:
        return BASE / "inputs/validation_ext.h5"
    return BASE / "inputs/test_ext.h5"


def stage(start, end, *, training=False, extended=True):
    cfg = config()
    role = "train" if training else "validation"
    cfg["stages"][role] = [str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())]
    return Stage(DATA, cfg, role, feature_set=cfg["feature_set"] if extended else "legacy",
                 ext_path=source(end) if extended else None)


def label_days(market, start, end):
    days = market.open.index
    _, exits = label_dates(days, 5)
    return days[(days >= start) & (exits <= end)]


def prefix(market, cutoff):
    """Recompute from truncated source panels with a fresh evaluator and labels."""
    cut = copy(market)
    cut.maturity = pd.Timestamp(cutoff)
    cut.context = {name: panel.loc[:cutoff] for name, panel in market.context.items()}
    cut.open = cut.context["open"]
    cut.eligible = market.eligible.loc[:cutoff]
    cut.quality = market.quality.loc[market.quality.index.get_level_values(0) <= cutoff]
    cut.evaluator = Evaluator(cut.context, cut.eligible, features=market.evaluator.feature_names)
    cut.labels, cut.score_dates = cut.label_panel(5)
    return cut


@lru_cache(maxsize=1)
def grammar():
    return runner.make_grammar(config())


def values(market, member, parser=None):
    node = (parser or grammar()).parse_rpn(("BEG", *member["rpn"], "SEP"))
    if node.record() != member["ast"]:
        raise ValueError("candidate AST and RPN differ")
    return market.evaluator(node)


def verify_inputs():
    for role in ("validation", "test"):
        runner.verify_artifact(BASE / "inputs", f"{role}_ext.h5",
                               runner.load(BASE / "inputs" / f"{role}_features.json")["snapshot_sha256"])
    runner.verify_artifact(BASE / "training", "frozen.json",
                           runner.load(BASE / "freeze_receipt.json")["frozen_sha256"])
    return {"sidecar_validation": runner.digest(source("2025-12-31")),
            "sidecar_test": runner.digest(source("2026-12-12")), "data": runner.digest(DATA)}


class Account:
    """Keep recurring targets and explicit flat rows on the same execution grid."""

    def __init__(self, market, start, end):
        self.opens = market.open.loc[start:end]
        self.profile = market.profile
        dates = market.quality.index.get_level_values(0)
        self.quality = market.quality[(dates >= start) & (dates <= end)]
        self.events = market.events()
        self.days = grid(self.opens.index, start, end)
        self.last = self.days[-1] + pd.Timedelta(days=5)
        self.calendar = pd.date_range(self.days[0] + pd.Timedelta(days=1), self.last + pd.Timedelta(days=1))

    def targets(self, scores):
        panel = scores.reindex(index=self.opens.index, columns=self.opens.columns)
        return target_weights(panel, self.profile)["long_short"].loc[self.days].fillna(0.0)

    def run(self, targets):
        if not targets.index.equals(self.days) or not targets.columns.equals(self.opens.columns):
            raise ValueError("targets do not match the account grid")
        gross = targets.abs().sum(axis=1)
        if gross.gt(1 + 1e-10).any() or targets.sum(axis=1).abs().gt(1e-10).any():
            raise ValueError("target exposure exceeds mandate")
        panel = targets.reindex(self.opens.index)
        panel.loc[self.last] = 0.0
        result = run_target_backtest(panel, self.opens, self.events, self.quality, self.profile,
                                     signal_start=self.days[0], signal_end=self.days[-1],
                                     scenario_names=("all_costs",), force_exit_on_missing_open=True)
        scenario = result["scenarios"]["all_costs"]
        ledger = scenario["ledger"]
        if result["status"] != "complete" or not ledger.index.equals(self.calendar):
            raise RuntimeError(f"incomplete account: {scenario['diagnostics']}")
        prior = ledger.equity.shift().fillna(self.profile.initial_equity)
        info = pd.DataFrame({"net_bp": ledger["return"] * 1e4,
                             "price_pnl_bp": ledger.price_pnl / prior * 1e4,
                             "funding_bp": ledger.funding_cashflow / prior * 1e4,
                             "fee_bp": ledger.fee / prior * 1e4,
                             "slip_bp": ledger.slippage / prior * 1e4,
                             "turnover": ledger.trade_notional.abs() / prior})
        np.testing.assert_allclose(info.net_bp, info.price_pnl_bp + info.funding_bp
                                   - info.fee_bp - info.slip_bp, atol=1e-8, rtol=0)
        info.attrs["forced_exits"] = len(scenario["diagnostics"]["unpriceable_forced_exits"])
        return info


def compare_frames(full, prefix):
    expected = full.loc[prefix.index, prefix.columns]
    np.testing.assert_allclose(expected, prefix, atol=1e-10, rtol=0, equal_nan=True)
    extra = full.columns.difference(prefix.columns)
    assert full.loc[prefix.index, extra].fillna(0).eq(0).all(axis=None)
    delta = (expected - prefix).abs().max().max()
    return float(delta) if np.isfinite(delta) else 0.0


def joint_intervals(frames, block=10, draws=10000):
    """Synchronized circular calendar-block resampling within each stratum."""
    rng = np.random.default_rng(20261213)
    n = sum(map(len, frames))
    stats = np.zeros((draws, frames[0].shape[1]))
    for frame in frames:
        if frame.isna().any(axis=None):
            raise ValueError("incomplete paired account")
        count = len(frame)
        starts = rng.integers(count, size=(draws, (count + block - 1) // block))
        ids = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :count] % count
        stats += frame.to_numpy()[ids].sum(axis=1) / n
    from scipy.stats import norm
    tail = .10 / (2 * stats.shape[1])
    low, high = np.quantile(stats, [tail, 1 - tail], axis=0)
    mde = (norm.isf(tail) + norm.ppf(.8)) * stats.std(axis=0, ddof=1)
    return {name: {"mean": float(value), "low90": float(left), "high90": float(right),
                   "mde80": float(detectable)}
            for name, value, left, right, detectable in zip(
                frames[0].columns, pd.concat(frames).mean(), low, high, mde, strict=True)}
