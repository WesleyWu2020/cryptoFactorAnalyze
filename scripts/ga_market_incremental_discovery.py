#!/usr/bin/env python
"""Bounded offline GP for the point-in-time perpetual premium hypothesis."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daily_pipeline.config import load_strategy_config
from factor_common.backtest import run_target_backtest
from factor_common.data_provider import DataProvider
from factor_common.grouping import assign_groups
from factor_common.labels import make_labels
from factor_common.metrics import _rebalance_signal_dates
from factor_common.profiles import resolve_profile
from factor_common.value_engine import value_pipeline_fingerprint
from Genetic_Algorithm.artifacts import freeze_candidates, read_verified_manifest, write_artifact
from Genetic_Algorithm.attempts import make_event
from Genetic_Algorithm.config import Stage
from Genetic_Algorithm.cost_fitness import funding_adverse_evidence
from Genetic_Algorithm.expression import Node
from Genetic_Algorithm.provenance import build_search_provenance, file_sha256
from Genetic_Algorithm.selection_ledger import assert_independent, build_ledger, interval_from_stage
from Genetic_Algorithm.validation_pipeline import evaluate_acceptance
from ML_factor_mining.breadth50_inputs import PANEL
from ML_factor_mining.breadth50_mapping import map_targets
from ML_factor_mining.comparison import score_targets
from ML_factor_mining.nonga_pool import BASELINE
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.main_walkforward import metric_block
from portfolio.portfolio_builder.composite import weighted_composite_score, zscore
from portfolio.walkforward import account_targets
from portfolio.walkforward_data import ResearchPanel

STRATEGY = ROOT / "daily_pipeline/configs/portfolio_composite_daily1.json"
BASIS = ROOT / "outputs/ga_perp_index_basis_20261124"
SOURCE = ROOT / "reports/portfolio/ml_nonga_pool_20261125T1017Z/arms/A_equal"
SNAPSHOT = ROOT / "outputs/ga_unified_inputs_20261124/inputs"
FIRST = "2024-07-01"
WINDOWS = (2, 3, 5, 7, 10, 14, 21)
FAMILIES = ("mean", "median", "transient")
HAND = ("level", 1)
SEED = 20261126
STAGES = {
    "T": Stage("T", FIRST, "2024-12-31"),
    "P": Stage("P", "2025-01-01", "2025-03-31"),
    "V": Stage("V", "2025-04-01", "2025-06-30"),
}
FOLDS = (Stage("T_Q3", FIRST, "2024-09-30"), Stage("T_Q4", "2024-10-01", "2024-12-31"))
P_GATE = {
    "fitness_mode": "all_costs_sharpe", "min_day_coverage": .65, "min_cell_coverage": .65,
    "min_quarter_days": 20, "min_all_costs_sharpe": 1., "cross_regime_elites": True,
    "min_trading_net_sharpe": 0., "max_adverse_funding_loss": .10, "frozen_limit": 1,
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_module(path):
    spec = importlib.util.spec_from_file_location("archived_basis_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_prices(end, out):
    """Reuse offline per-symbol/month ZIP verifier and point-in-time pairing."""
    preflight = load_module(BASIS / "preflight.py")
    provider = DataProvider(SNAPSHOT / "crypto_quant.h5", as_of=end)
    pit = provider.get_universe(start=FIRST, end=end)
    valid = pit.stack()
    pairs = valid[valid].index.to_frame(index=False, name=["date", "symbol"])
    detail, inventory = preflight.assess(pairs, pit.astype(float) * np.nan, offline=True)
    inventory.to_csv(out / "archives_checked.csv", index=False)
    detail.to_parquet(out / "paired_prices.parquet", index=False)
    return detail.pivot(index="date", columns="symbol", values="basis_score").reindex_like(pit)


def research_panel(start, end):
    """Forensic replay of sealed values, with bounded reads and hash checks.

    The original calculation-version guard remains in the production reader.
    Here no factor is recalculated under today's engine or mixed with its cache.
    """
    meta = json.loads((PANEL / "metadata.json").read_text())
    strategy = load_strategy_config(STRATEGY)
    if tuple(meta["names"]) != BASELINE:
        raise ValueError("frozen seven-factor identities do not match")
    for name, digest in meta["files"].items():
        if file_sha256(PANEL / name) != digest:
            raise ValueError(f"frozen panel bytes changed: {name}")
    for member in strategy.factors:
        if meta["diagnostics"][member.path.stem]["source_sha256"] != file_sha256(member.path):
            raise ValueError("strategy source differs from sealed A panel")
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    def read(name, key="date"):
        left, right = start, end + pd.Timedelta(days=1)
        if key == "funding_time":
            left, right = left.tz_localize("UTC"), right.tz_localize("UTC")
        frame = pd.read_parquet(PANEL / f"{name}.parquet", filters=[(key, ">=", left), (key, "<", right)])
        if isinstance(frame.index, pd.DatetimeIndex):
            frame.index.freq = "D"
        return frame

    values = {name: read(f"value_{name}") for name in BASELINE}
    standard = {name: zscore(frame) * meta["diagnostics"][name]["direction"]
                for name, frame in values.items()}
    profile = resolve_profile("perp_1d", {**meta["profile"], "rebalance_days": 3})
    return ResearchPanel(strategy, profile, values, standard, read("opens"), read("events", "funding_time"),
                         read("quality"), read("settlements"), meta["diagnostics"])


def baseline(panel):
    weight = pd.DataFrame(1 / len(BASELINE), index=panel.opens.index, columns=BASELINE)
    score = weighted_composite_score(panel.standardized, weight).where(common_universe(panel))
    targets = score_targets(panel, score)[0]
    for name, current in (("scores", score), ("targets", targets)):
        bounds = [("date", ">=", current.index.min()), ("date", "<=", current.index.max())]
        archived = pd.read_parquet(SOURCE / f"{name}.parquet", filters=bounds)
        # Older score exports may have axes reordered by reindex_like.
        pd.testing.assert_frame_equal(current, archived.reindex_like(current), check_freq=False,
                                      check_exact=True)
    return score, targets


def tree_for(key):
    family, window = key
    leaf = Node("prior_day_negative_perpetual_basis_bp")
    if family == "level":
        return leaf
    op = "rolling_median" if family == "median" else "rolling_mean"
    average = Node(op, (leaf,), window=window)
    return Node("subtract", (leaf, average)) if family == "transient" else average


def expression_hash(tree):
    # This grammar has no commutative operators. The research-only terminal is
    # intentionally outside the production grammar and export registry.
    return hashlib.sha256(json.dumps(asdict(tree), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def node_count(tree):
    return 1 + sum(node_count(child) for child in tree.children)


def evaluate_formula(basis, key):
    x = basis.shift(1)
    family, window = key
    if family == "level":
        return x
    windowed = x.rolling(window, min_periods=window)
    if family == "median":
        return windowed.median()
    mean = windowed.mean()
    return x - mean if family == "transient" else mean


def mature_dates(profile, stage):
    calendar = pd.date_range(stage.start, stage.end - pd.Timedelta(days=4), name="date")
    return _rebalance_signal_dates(calendar, profile)


def scores_by_date(candidate, a_score, labels, dates, common=None):
    valid = candidate.notna() & a_score.notna() & labels.notna()
    if common is not None:
        valid &= common
    arrays = [frame.loc[dates].where(valid).rank(axis=1) for frame in (candidate, a_score, labels)]
    x, a, y = (frame.sub(frame.mean(axis=1), axis=0) for frame in arrays)

    def residual(v):
        beta = (v * a).sum(axis=1) / a.pow(2).sum(axis=1).replace(0, np.nan)
        return v - a.mul(beta, axis=0)

    counts = valid.loc[dates].sum(axis=1)
    return pd.DataFrame({
        "n_assets": counts,
        "standalone_rank_ic": x.corrwith(y, axis=1).where(counts >= 20),
        "A_rank_ic_same_cells": a.corrwith(y, axis=1).where(counts >= 20),
        "incremental_rank_ic": residual(x).corrwith(residual(y), axis=1).where(counts >= 20),
    })


def combine(a_target, a_score, groups, candidate, dates):
    target = a_target.copy()
    parts = [frame.loc[dates] for frame in (a_target, a_score, candidate, groups)]
    mapped = map_targets(*parts, lam=.25)
    available = candidate.loc[dates].notna().any(axis=1)
    target.loc[dates] = mapped.where(available, a_target.loc[dates], axis=0)
    for side in (lambda x: x.clip(lower=0), lambda x: x.clip(upper=0)):
        old, new = side(a_target.loc[dates]), side(target.loc[dates])
        np.testing.assert_allclose(old.sum(axis=1), new.sum(axis=1), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(old.ne(0).sum(axis=1), new.ne(0).sum(axis=1))
    if (target.ne(0) & a_score.isna()).any().any():
        raise ValueError("candidate altered A's asset eligibility")
    return target


def period_account(panel, target, stage, *, all_scenarios=False):
    start = stage.start
    last_signal = mature_dates(panel.profile, stage)[-1]
    bounded = target.copy()
    bounded.loc[bounded.index > last_signal] = np.nan
    bounded.loc[last_signal + pd.Timedelta(days=3)] = 0.0
    receipt = run_target_backtest(
        bounded, panel.opens, panel.events, panel.quality, panel.profile,
        signal_start=start, signal_end=last_signal, settlement_prices=panel.settlements,
        scenario_names=("trading_net", "all_costs") if all_scenarios else ("all_costs",))
    if receipt["status"] != "complete":
        raise ValueError(f"uncertified {stage.name} account: {receipt['diagnostics']}")
    net = receipt["scenarios"]["all_costs"]
    if (net["positions"].iloc[-1].ne(0).any()
            or net["ledger"].index.max() != last_signal + pd.Timedelta(days=4)):
        raise ValueError("account did not liquidate at its full three-day exit")
    return receipt


def deduplicate(scores, targets, dates):
    """Outcome-blind equivalence, simplest first; manual is first representative."""
    representatives, audit = [], []
    for key in scores:
        for other in representatives:
            left, right = scores[key].loc[dates], scores[other].loc[dates]
            valid = left.notna() & right.notna()
            ranks = left.where(valid).rank(axis=1).corrwith(right.where(valid).rank(axis=1), axis=1)
            ranks = ranks.where(valid.sum(axis=1) >= 20).dropna()
            same = targets[key].loc[dates].eq(targets[other].loc[dates]).all(axis=1).mean()
            exact = {key, other} == {("mean", 2), ("median", 2)}
            if exact or (len(ranks) >= 40 and ranks.mean() >= .98) or same >= .95:
                audit.append({"key": key, "representative": other, "algebraic": exact,
                              "rank_pair_days": len(ranks), "rank_correlation": ranks.mean(),
                              "same_target_fraction": same})
                break
        else:
            representatives.append(key)
    return [key for key in representatives if key != HAND], audit


def rank_key(record):
    score = record["primary"]
    return (-score if np.isfinite(score) else float("inf"),
            record["nodes"], record["expression_id"])


def search_arm(arm, pool, evaluate):
    rng = np.random.default_rng(SEED)
    bank = sorted(pool)
    budget = min(12, len(bank))
    order = rng.permutation(len(bank))
    fallback = [bank[i] for i in order]
    finished, events, seen = [], [], set()
    for generation in range((budget + 3) // 4):
        parents = sorted(finished, key=rank_key)[:4]
        for _ in range(min(4, budget - len(finished))):
            ancestry = []
            key = None
            if arm == "GA" and parents:
                for _ in range(12):
                    choices = [min((parents[i] for i in rng.integers(0, len(parents), size=2)),
                                   key=rank_key) for _ in range(2)]
                    family = choices[0]["key"][0]
                    window = choices[1]["key"][1]
                    if rng.integers(2):
                        family = str(rng.choice([f for f in FAMILIES if f != family]))
                    else:
                        ix = WINDOWS.index(window)
                        window = int(rng.choice(WINDOWS[max(0, ix-1):ix+2]))
                    proposal = (family, window)
                    pids = [p["expression_id"] for p in choices]
                    if proposal in bank and proposal not in seen:
                        key, ancestry = proposal, list(dict.fromkeys(pids))
                        break
                    events.append(make_event("duplicate_expression" if proposal in seen else "formation_rejected",
                                             candidate_id=expression_hash(tree_for(proposal)),
                                             generation=generation, parents=pids, proposal=proposal))
            origin = "crossover" if key else ("initial_population" if not generation or arm == "random"
                                            else "random_exploration")
            if key is None:
                key = next(key for key in fallback if key not in seen)
            seen.add(key)
            record = evaluate(key, arm)
            record["lineage"] = {"expression_hash": record["expression_id"], "generation": generation,
                                 "origin": origin, "parents": ancestry}
            finished.append(record)
            events.append(make_event("evaluated", candidate_id=record["expression_id"],
                                     generation=generation, status="complete"))
    return finished, events


def report_json(path, payload, immutable=False):
    write_artifact(path, payload, immutable=immutable)


def verify_inputs():
    panel_meta = json.loads((PANEL / "metadata.json").read_text())
    snapshot = read_verified_manifest(SNAPSHOT / "snapshot.json")
    for file in ("crypto_quant.h5", "crypto_quant_5m/quality_exclusions.json"):
        if file_sha256(SNAPSHOT / file) != snapshot["files"][file]:
            raise ValueError(f"frozen input changed: {file}")
    prior = read_verified_manifest(BASIS / "plan.json")
    preflight = load_module(BASIS / "preflight.py")
    if file_sha256(preflight.REGISTRY) != prior["sources"]["registry_sha256"]:
        raise ValueError("contract registry changed")
    modules = [Path(__file__), STRATEGY, BASIS / "preflight.py",
               ROOT / "Genetic_Algorithm/validation_pipeline.py",
               ROOT / "Genetic_Algorithm/selection_ledger.py", ROOT / "Genetic_Algorithm/artifacts.py",
               ROOT / "ML_factor_mining/breadth50_mapping.py", ROOT / "portfolio/walkforward.py",
               ROOT / "factor_common/backtest.py", ROOT / "factor_common/labels.py"]
    modules += [m.path for m in load_strategy_config(STRATEGY).factors]
    return {
        "sealed_panel_files": panel_meta["files"], "sealed_panel_fingerprint": panel_meta["value_pipeline_fingerprint"],
        "current_value_pipeline_fingerprint": value_pipeline_fingerprint(),
        "snapshot_sha256": snapshot["sha256"], "basis_prior_plan_sha256": prior["sha256"],
        "contract_registry_sha256": prior["sources"]["registry_sha256"],
        "sealed_A": {str(f.relative_to(SOURCE)): file_sha256(f) for f in
                     [SOURCE / "scores.parquet", SOURCE / "targets.parquet",
                      SOURCE / "all_costs/ledger.parquet"]},
        "code": {str(path.relative_to(ROOT)): file_sha256(path) for path in modules},
    }


def register(out):
    data = {
        "version": "market-basis-gp-v4", "frozen_utc": utc(),
        "plan_sha256": file_sha256(out / "PLAN.md"), "window_use_sha256": file_sha256(out / "windows.csv"),
        "source": verify_inputs(),
        "windows": {k: [str(v.start.date()), str(v.end.date())] for k, v in STAGES.items()},
        "train_folds": [[str(f.start.date()), str(f.end.date())] for f in FOLDS],
        "raw_fields": ["perp_23_45_close", "index_23_45_close"], "signal_lag_days": 1,
        "operations": FAMILIES, "rolling_windows": WINDOWS, "direction": 1,
        "node_cap": 4, "depth_cap": 2, "min_assets": 20, "min_valid_cycles": 20, "min_fraction": .65,
        "start_gross": .5, "fee": .0005, "slippage": .001, "hold_days": 3, "groups": 5,
        "bootstrap": {"draws": 2000, "seed": SEED, "period_block": 10, "ledger_block": 30},
        "combination_weight": .25,
        "rank_dedup": .98, "target_dedup": .95, "rank_dedup_days": 40,
        "train_min_ic": .01, "promotion_min_ic": .02, "promotion_min_hand_edge": .005,
        "promotion_shared_config": P_GATE, "max_nominees_per_arm": 1, "hand": HAND,
        "search": {"seed": SEED, "population": 4, "generations": 3, "evals_per_arm": 12,
                   "retries_per_child": 12, "retry_runs": 0, "prospective_evaluations": 1},
        "prospective": {"cycles": 60, "min_valid_cycles": 45, "min_coverage": .65, "min_ic": .02},
        "historical_evidence_role": "selection_only_historical",
    }
    report_json(out / "design.json", data, True)


def get_basis(out, phase, panel):
    path = out / f"inputs_{phase}"
    path.mkdir()
    end = str((panel.opens.index.max() - pd.Timedelta(days=1)).date())
    data = read_prices(end, path)
    data.to_parquet(path / "basis.parquet")
    return data.reindex(index=pd.date_range(FIRST, panel.opens.index.max(), name="date"),
                        columns=panel.opens.columns)


def account_metrics(receipt):
    return metric_block(receipt["scenarios"]["all_costs"])["full"]


def paired_interval(a, b=None, block=10):
    values = pd.concat([a, b], axis=1).dropna().to_numpy() if b is not None else a.dropna().to_numpy()
    if len(values) < block * 2:
        return None
    rng = np.random.default_rng(SEED)
    size = len(values)
    starts = rng.integers(0, size-block+1, size=(2000, int(np.ceil(size/block))))
    indices = (starts[..., None] + np.arange(block)).reshape(2000, -1)[:, :size]
    sampled = values[indices]
    if b is None:
        draws = sampled.mean(axis=1)
    else:
        total = (1 + sampled).prod(axis=1) - 1
        draws = 100 * (total[:, 0] - total[:, 1])
    return np.quantile(draws, [.025, .975]).tolist()


def attribution(folder, panel, account, reference):
    net, a = account["scenarios"]["all_costs"], reference["scenarios"]["all_costs"]
    legs = price_attribution(panel, net)
    baseline_legs = price_attribution(panel, a)
    # Both start with the same one-unit equity. These contributions reconcile
    # to the difference of each account's cumulative net return.
    equity = panel.profile.initial_equity
    coin = (legs[2] - baseline_legs[2]) * (100 / equity)
    ret, a_ret = net["ledger"]["return"], a["ledger"]["return"]
    pd.testing.assert_index_equal(ret.index, a_ret.index)
    eq = 100 * ((1 + ret).prod() - (1 + a_ret).prod())
    np.testing.assert_allclose(coin.to_numpy().sum(), eq, rtol=0, atol=1e-8)
    leg_frame = pd.DataFrame({"long_price_delta_pp": (legs[0] - baseline_legs[0]).sum(axis=1) * (100 / equity),
                              "short_price_delta_pp": (legs[1] - baseline_legs[1]).sum(axis=1) * (100 / equity),
                              "net_delta_pp": coin.sum(axis=1)})
    for field in ("fee", "slippage", "funding_cashflow"):
        sign = 1 if field == "funding_cashflow" else -1
        leg_frame[field + "_delta_pp"] = (net["ledger"][field] - a["ledger"][field]) * (100 / equity * sign)
    leg_frame["return"] = ret
    leg_frame["A_return"] = a_ret
    leg_frame.to_csv(folder / "date_attribution.csv")
    coins = coin.sum().sort_values(ascending=False).rename("net_delta_pp")
    coins.to_csv(folder / "coin_attribution.csv")
    quarters = []
    for quarter, group in leg_frame.groupby(leg_frame.index.to_period("Q")):
        delta = 100 * ((1 + group["return"]).prod() - (1 + group["A_return"]).prod())
        quarters.append({"quarter": str(quarter), "net_compounded_difference_pp": delta,
                         "account_days": len(group), **group.filter(like="_pp").sum().to_dict()})
    pd.DataFrame(quarters).to_csv(folder / "quarter_attribution.csv", index=False)
    worst = coins.abs().idxmax()
    return {"difference_pp": float(eq), "ci_pp_95": paired_interval(ret, a_ret, 30),
            "largest_abs_coin": str(worst), "largest_abs_coin_net_delta_pp": float(coins[worst]),
            "legs": leg_frame.filter(like="_pp").sum().to_dict(), "quarters": quarters}


def train(out, panel, basis, a_score, a_target):
    phase = out / "T"
    phase.mkdir()
    stage = STAGES["T"]
    fold_dates = [mature_dates(panel.profile, fold) for fold in FOLDS]
    dates = mature_dates(panel.profile, stage)
    common = common_universe(panel)
    groups = assign_groups(a_score, 5)[0]
    keys = [HAND, *((family, window) for family in FAMILIES for window in WINDOWS)]
    scores = {key: evaluate_formula(basis, key).reindex_like(a_score).where(common) for key in keys}
    targets = {key: combine(a_target, a_score, groups, scores[key], dates) for key in keys}
    pool, aliases = deduplicate(scores, targets, dates)
    report_json(phase / "prelabel_bank.json", {"representatives": pool, "aliases": aliases,
                                                "planned_unique_per_arm": min(12, len(pool))}, True)
    # Dynamic cutoff does not use returns. Check all 22 syntactic hypotheses.
    cut = pd.Timestamp("2024-09-30")
    for key in keys:
        pd.testing.assert_frame_equal(evaluate_formula(basis, key).loc[:cut],
                                      evaluate_formula(basis.loc[:cut], key), check_exact=True)
    labels = make_labels(panel.opens, 3)
    baseline_account = period_account(panel, a_target, stage)
    base_metrics = account_metrics(baseline_account)
    baseline_account["scenarios"]["all_costs"]["ledger"].to_parquet(phase / "A_ledger.parquet")
    audit_folds = []

    def evaluate(key, arm):
        snapshots = [scores_by_date(scores[key], a_score, labels, date) for date in fold_dates]
        tree = tree_for(key)
        identifier = expression_hash(tree)
        increments = []
        reasons = []
        for fold, details in zip(FOLDS, snapshots):
            ic = details["incremental_rank_ic"]
            value = ic.mean()
            increments.append(value)
            details.assign(arm=arm, expression_id=identifier, fold=fold.name).reset_index().to_csv(
                phase / f"{arm}_{identifier}_{fold.name}.csv", index=False)
            audit_folds.append({"arm": arm, "expression_id": identifier, "fold": fold.name,
                                "dates": len(details), "valid_days": int(ic.notna().sum()),
                                "incremental_rank_ic": value,
                                "standalone_rank_ic": details["standalone_rank_ic"].mean(),
                                "A_rank_ic_same_cells": details["A_rank_ic_same_cells"].mean(),
                                "ci_95": paired_interval(ic)})
            if ic.count() < 20 or ic.count() / len(ic) < .65:
                reasons.append(f"{fold.name}: support")
            if not value > 0:
                reasons.append(f"{fold.name}: non-positive incremental RankIC")
        primary = float(np.mean(increments))
        if not primary >= .01:
            reasons.append("mean incremental RankIC < 0.01 or undefined")
        account = period_account(panel, targets[key], stage)
        net = account_metrics(account)
        delta = 100 * (net["total_return"] - base_metrics["total_return"])
        if not delta > 0:
            reasons.append("T combined all-cost increment nonpositive")
        folder = phase / f"{arm}_{identifier}"
        folder.mkdir()
        attr = attribution(folder, panel, account, baseline_account)
        return {"arm": arm, "key": key, "expression_id": identifier, "ast": asdict(tree),
                "direction": 1, "nodes": node_count(tree), "primary": primary,
                "qualified": not reasons, "reasons": reasons,
                "T_net": net, "T_A_net": base_metrics, "T_difference_pp": delta,
                "T_attribution": attr, "physical_backtest_calls": 1}

    hand = evaluate(HAND, "hand")
    records, attempts, candidates = {}, {}, {}
    for arm in ("GA", "random"):
        arm_records, events = search_arm(arm, pool, evaluate)
        records[arm] = sorted(arm_records, key=rank_key)
        attempts[arm] = events
        candidates[arm] = next((record for record in records[arm] if record["qualified"]), None)
        print("T", arm, len(arm_records), "eligible", sum(x["qualified"] for x in arm_records), flush=True)
    pd.DataFrame(audit_folds).to_csv(phase / "fold_summary.csv", index=False)
    report_json(phase / "search_ledger.json", {"records": records, "hand": hand, "attempts": attempts,
                                               "A_physical_calls": 1}, True)
    report_json(phase / "nominees.json", {"nominees": candidates, "created_utc": utc()}, True)
    return candidates


def eval_stage(out, phase, panel, basis, a_score, a_target, nominees):
    directory = out / phase
    directory.mkdir()
    stage = STAGES[phase]
    dates = mature_dates(panel.profile, stage)
    labels = make_labels(panel.opens, 3)
    groups = assign_groups(a_score, 5)[0]
    common = common_universe(panel)
    base_account = period_account(panel, a_target, stage)
    base_metrics = account_metrics(base_account)
    base_account["scenarios"]["all_costs"]["ledger"].to_parquet(directory / "A_ledger.parquet")
    hand = evaluate_formula(basis, HAND).reindex_like(a_score).where(common)
    results = {}
    keys = {"hand": HAND, **{arm: tuple(row["key"]) for arm, row in nominees.items() if row}}
    for name, key in keys.items():
        folder = directory / name
        folder.mkdir()
        score = evaluate_formula(basis, key).reindex_like(a_score).where(common)
        details = scores_by_date(score, a_score, labels, dates)
        both = score.notna() & hand.notna()
        paired = scores_by_date(score, a_score, labels, dates, both)["incremental_rank_ic"]
        paired_hand = scores_by_date(hand, a_score, labels, dates, both)["incremental_rank_ic"]
        difference = paired - paired_hand
        details = details.assign(paired_vs_hand=difference)
        details.to_csv(folder / "period_prediction.csv")
        target = combine(a_target, a_score, groups, score, dates)
        combo = period_account(panel, target, stage)
        neutral = score.rank(axis=1, pct=True).fillna(.5).where(common)
        independent_target = score_targets(panel, neutral)[0]
        single = period_account(panel, independent_target, stage, all_scenarios=True)
        metrics = account_metrics(single)
        accounts = {key: single["scenarios"][key] for key in ("all_costs", "trading_net")}
        adverse = funding_adverse_evidence({key: {"returns": acc["ledger"]["return"]}
                                           for key, acc in accounts.items()}, type("Gate", (), P_GATE))
        joint_dates = details["incremental_rank_ic"].notna()
        cell_coverage = int(score.loc[dates].notna().to_numpy().sum()) / int(common.loc[dates].to_numpy().sum())
        raw = {
            "direction": 1, "day_coverage": float(joint_dates.mean()), "cell_coverage": cell_coverage,
            "quarter_valid_days": {f"Q{stage.start.quarter}": int(joint_dates.sum())},
            "all_costs_cumulative_return": metrics["total_return"], "net_sharpe": metrics["sharpe"],
            "turnover": metrics["turnover"],
            "three_day_accounts": {"all_costs": metrics,
                                   "trading_net": metric_block(accounts["trading_net"])["full"],
                                   "adverse_funding": adverse},
        }
        tree = tree_for(key)
        identifier = expression_hash(tree)
        candidate = {"expression_id": identifier, "tree": tree, "direction": 1}
        selection = evaluate_acceptance([candidate], {identifier: raw}, P_GATE, window=stage)
        combo_metrics = account_metrics(combo)
        attr = attribution(folder, panel, combo, base_account)
        inc = details["incremental_rank_ic"].mean()
        hand_delta = difference.mean()
        reasons = list(selection.rejection_reasons.get(identifier, ()))
        if not inc >= .02:
            reasons.append("incremental RankIC < 0.02 or undefined")
        if name != "hand" and (difference.count() < 20 or not hand_delta > .005):
            reasons.append("insufficient paired edge > 0.005 vs hand")
        if not attr["difference_pp"] > 0:
            reasons.append("combined all-cost return increment nonpositive")
        results[name] = {"key": key, "expression_id": identifier, "predicted_dates": len(dates),
                         "valid_dates": int(joint_dates.sum()), "incremental_rank_ic": inc,
                         "ci_95": paired_interval(details["incremental_rank_ic"]),
                         "standalone_rank_ic": details["standalone_rank_ic"].mean(),
                         "A_rank_ic_same_cells": details["A_rank_ic_same_cells"].mean(),
                         "paired_incremental_rank_ic_vs_hand": hand_delta,
                         "paired_vs_hand_ci_95": paired_interval(difference),
                         "same_sample_days_vs_hand": int(difference.count()),
                         "A_net": base_metrics, "combination_net": combo_metrics, "single": raw,
                         "attribution": attr, "passed": not reasons, "reasons": reasons,
                         "physical_backtest_calls": 2}
        print(phase, name, "passed", not reasons, reasons, flush=True)
    report_json(directory / "results.json", {"arms": results, "A": base_metrics,
                                             "A_physical_calls": 1}, True)
    return results


def freeze_results(out, design, nominees, p, profile):
    t = read_verified_manifest(out / "T/nominees.json")
    p_document = read_verified_manifest(out / "P/results.json")
    windows = [interval_from_stage(STAGES[key], 3, purpose=purpose, source=source)
               for key, purpose, source in (
                   ("T", "search", "market_training"), ("P", "elite_promotion", "market_promotion"),
                   ("V", "previous_research", "prior_market_and_downstream_history"))]
    ledger = build_ledger(windows, run_id="market-basis-gp-v1", config_sha256=design["sha256"],
                          seed=SEED, search_strategy="genetic_and_random", hold_days=3)
    report_json(out / "selection_ledger.json", ledger, True)
    ancestry = {row["expression_id"]: row["lineage"] for row in nominees.values() if row}
    search_provenance = build_search_provenance(
        run_id="market-basis-gp-v1", config_sha256=design["sha256"],
        provenance_sha256=design["sha256"], training_archive_sha256=t["sha256"],
        generation_log_sha256=read_verified_manifest(out / "T/search_ledger.json")["sha256"],
        selection_ledger_sha256=read_verified_manifest(out / "selection_ledger.json")["sha256"],
        seed=SEED, search_strategy="genetic_and_random", operator_version="basis-small-grammar-v1",
        search_data={**windows[0].asdict(), "hold_days": 3},
        selection_intervals=[window.asdict() for window in windows], lineage=ancestry)
    report_json(out / "search_provenance.json", search_provenance, True)
    qualifiers = {arm: row for arm, row in nominees.items() if row and p[arm]["passed"]}
    ga = qualifiers.get("GA")
    frozen_utc = utc()
    candidates = ([{"expression_id": ga["expression_id"], "tree": tree_for(tuple(ga["key"])),
                    "direction": 1, "complexity": ga["nodes"]}] if ga else [])
    prospective = None
    if ga:
        day = pd.Timestamp(frozen_utc).tz_convert(None).normalize()
        grid = _rebalance_signal_dates(pd.date_range(day + pd.Timedelta(days=1), periods=182), profile)[:60]
        prospective = {
            "first_planned_signal": str(grid[0].date()), "last_planned_signal": str(grid[-1].date()),
            "first_eligible_rule": "First on-grid scored day with timely input; if later, shift 60-cycle endpoint",
            "absolute_earliest_fixed_evaluation": str((grid[-1] + pd.Timedelta(days=4)).date()),
            "rule": design["prospective"],
        }
    freeze_candidates(candidates, training_fingerprint=t["sha256"],
                      validation_fingerprint=p_document["sha256"], config=design, profile=asdict(profile),
                      runtime_source_hashes=design["source"]["code"], path=out / "frozen.json",
                      selection_results={
                          "accepted": [item["expression_id"] for item in candidates],
                          "frozen_utc": frozen_utc, "search_provenance_sha256":
                          read_verified_manifest(out / "search_provenance.json")["sha256"],
                          "bounded_market_input_hashes": {
                              str(path.relative_to(out)): file_sha256(path)
                              for phase in ("T", "P") for path in sorted((out / f"inputs_{phase}").glob("*"))
                          },
                          "historical_only": True, "prospective": prospective,
                          "separately_frozen_random_control": qualifiers.get("random"),
                      })
    report_json(out / "historical_replay_guard.json",
                assert_independent(ledger, interval_from_stage(STAGES["V"], 3,
                    purpose="bounded_historical_check", source="V"), allow_overlap=True), True)
    return qualifiers


def reproduce_A(out):
    # Independent integrity endpoint for A uses the original historical clock.
    panel = research_panel("2024-12-31", "2026-10-02")
    _, targets = baseline(panel)
    account = account_targets(panel, targets, signal_start="2024-12-31",
                              signal_end="2026-09-30", net_only=True)
    if account["status"] != "complete":
        raise ValueError("A historical endpoint replay incomplete")
    current = account["scenarios"]["all_costs"]["ledger"]
    archived = pd.read_parquet(SOURCE / "all_costs/ledger.parquet")
    fields = ["return", "equity", "price_pnl", "funding_cashflow", "fee", "slippage", "trade_notional"]
    pd.testing.assert_index_equal(current.index, archived.index)
    diff = (current[fields] - archived[fields]).abs().max()
    if diff.max() > 1e-10:
        raise ValueError(f"sealed A account differences {diff.to_dict()}")
    report_json(out / "A_reconciliation.json", {
        "score_and_target_exact": True, "ledger_days": len(current),
        "ledger_max_abs_diff": diff.to_dict(),
        "max_abs_diff_limit": 1e-10, "archived_start": str(current.index.min().date()),
        "archived_end": str(current.index.max().date()),
        "archived_return": float((1 + current["return"]).prod() - 1),
        "evidence_role": "historical_baseline_reconciliation_only",
    }, True)


def run(out, design_dir, prelabel=None):
    design = read_verified_manifest(design_dir / "design.json")
    if (file_sha256(design_dir / "PLAN.md") != design["plan_sha256"]
            or file_sha256(design_dir / "windows.csv") != design["window_use_sha256"]
            or verify_inputs() != design["source"]):
        raise ValueError("frozen design, code or data mismatched")
    out.mkdir(exist_ok=False)
    accesses = []

    def panel_for(phase):
        s = STAGES[phase]
        assert phase != "V" or (out / "frozen.json").exists()
        accesses.append({"stage": phase, "utc_before_read": utc(),
                         "start": str(s.start.date()), "label_exit_bound": str(s.end.date())})
        report_json(out / "access_log.json", accesses)
        panel = research_panel(s.start, s.end)
        score, targets = baseline(panel)
        basis = get_basis(out, phase, panel) if phase != "T" or prelabel is None else (
            pd.read_parquet(prelabel).reindex_like(panel.opens))
        return panel, basis, score, targets

    panel, basis, score, targets = panel_for("T")
    nominees = train(out, panel, basis, score, targets)
    p_panel, p_basis, a_score, a_target = panel_for("P")
    p = eval_stage(out, "P", p_panel, p_basis, a_score, a_target, nominees)
    qualifiers = freeze_results(out, design, nominees, p, p_panel.profile)
    v_panel, v_basis, v_a_score, v_a_target = panel_for("V")
    eval_stage(out, "V", v_panel, v_basis, v_a_score, v_a_target, qualifiers)
    accesses.append({"stage": "A_historical_endpoint", "utc_before_read": utc(),
                     "start": "2024-12-31", "label_exit_bound": "2026-10-02",
                     "uses": "baseline-only exact account reconciliation, no nomination"})
    report_json(out / "access_log.json", accesses)
    reproduce_A(out)


def decode_tree(data):
    return Node(**{**data, "children": tuple(decode_tree(x) for x in data["children"])})


def prospective_score(frozen, prices, as_of, output):
    """Score one new on-grid signal from independently time-stamped local inputs.

    Input CSV is a forward-capture file, one row per daily instrument, with
    date, instrument, perp_close, index_close, qualified and received_utc.
    qualified attests the same-symbol interval/contract/data-quality checks.
    """
    batch = read_verified_manifest(frozen)
    if len(batch["candidates"]) != 1:
        raise ValueError("no nominated GA candidate is eligible for forward scoring")
    day = pd.Timestamp(as_of).normalize()
    entry = (day + pd.Timedelta(days=1)).tz_localize("UTC")
    if pd.Timestamp.now(tz="UTC") >= entry:
        raise ValueError("a prospective signal must be scored before its entry open")
    config = batch["profile"]
    profile = resolve_profile("perp_1d", config)
    first = batch["selection_results"]["prospective"]["first_planned_signal"]
    if day < pd.Timestamp(first) or len(_rebalance_signal_dates(pd.DatetimeIndex([day]), profile)) != 1:
        raise ValueError("date precedes freeze or is outside the three-day grid")
    rows = pd.read_csv(prices, parse_dates=["date"])
    passed = rows["qualified"].eq(True)
    received = pd.to_datetime(rows["received_utc"], utc=True, errors="coerce")
    known = rows.date.lt(day) & received.lt(entry) & received.le(pd.Timestamp.now(tz="UTC"))
    received_after_bar = received.ge(rows.date.dt.tz_localize("UTC") + pd.Timedelta(hours=23, minutes=50))
    ratio = rows.perp_close / rows.index_close
    rows["basis"] = (10000 * (1-ratio)).where(passed & known & received_after_bar & ratio.between(.8, 1.2)
                                             & rows.perp_close.gt(0) & rows.index_close.gt(0))
    basis = rows.pivot(index="date", columns="instrument", values="basis").reindex(
        pd.date_range(day - pd.Timedelta(days=21), day))
    node = decode_tree(batch["candidates"][0]["ast"])
    key = next(key for key in [(f, w) for f in FAMILIES for w in WINDOWS] if tree_for(key) == node)
    scores = evaluate_formula(basis, key).loc[day]
    payload = {"signal_date": str(day.date()), "scored_utc": utc(),
               "latest_eligible_receipt_utc": str((day + pd.Timedelta(days=1)).tz_localize("UTC")),
               "frozen_sha256": batch["sha256"], "input_sha256": file_sha256(prices),
               "candidate_id": batch["candidates"][0]["expression_id"], "scores": scores.to_dict()}
    report_json(output, payload, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run", "prospective-score"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--design-dir", type=Path)
    parser.add_argument("--prelabel", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--as-of")
    args = parser.parse_args()
    if args.mode == "register":
        register(args.out)
    elif args.mode == "run":
        run(args.out, args.design_dir, args.prelabel)
    else:
        prospective_score(args.frozen, args.prices, args.as_of, args.out)


if __name__ == "__main__":
    main()
