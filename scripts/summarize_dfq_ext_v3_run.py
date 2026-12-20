"""Summarise the 2024 train / 2025 validation / 2026H1 test DFQ ext_v3 run.

Reads the frozen run + evaluation ledgers, reports per-stage IC and cost-aware
ledger metrics, paired seed-ensemble differences with moving-block bootstrap
CIs, external-field usage of selected pools, and a clearly-labelled diagnostic
for the validation accounting (strict policy halts on the FTMUSDT placeholder
on 2025-01-07; the diagnostic repeats the same frozen values with
``force_exit_on_missing_open=True`` for all arms and the benchmark).

Usage:
    ./.venv/bin/python scripts/summarize_dfq_ext_v3_run.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_common.backtest import run_target_backtest  # noqa: E402
from factor_common.grouping import target_weights  # noqa: E402
from factor_common.metrics import _ledger_summary, summarize_returns  # noqa: E402
from Reinforcement_Learning.grammar import EXTERNAL_FEATURES  # noqa: E402
from Reinforcement_Learning.market import Stage  # noqa: E402
from Reinforcement_Learning.mining.inference import white_reality_check  # noqa: E402
from Reinforcement_Learning.mining.selection import _daily_matrix  # noqa: E402
from Reinforcement_Learning.runner import read_config  # noqa: E402

RUN = ROOT / "outputs/dfq_ext_v3_2026h1_2026_12_20/run"
OUT = ROOT / "outputs/dfq_ext_v3_2026h1_2026_12_20/summary.json"
CONFIG = ROOT / "Reinforcement_Learning/configs/dfq_external_v1_2024_25_26h1.json"
DATA = ROOT / "data/crypto_quant.h5"
BLOCK = 5
DRAWS = 5000
SEED = 20261220


def _block_bootstrap(values: np.ndarray, block: int = BLOCK, draws: int = DRAWS,
                     seed: int = SEED) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "se": None, "ci95": [None, None]}
    if n <= block:
        mean = float(values.mean())
        return {"n": int(n), "mean": mean, "se": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    pieces = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, pieces))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    means = values[idx].mean(axis=1)
    mean = float(values.mean())
    return {"n": int(n), "mean": mean, "se": float(means.std(ddof=1)),
            "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def _paired(left: pd.Series, right: pd.Series, *, scale: float, label: str) -> dict:
    joined = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    diff = (joined["left"] - joined["right"]) * scale
    boot = _block_bootstrap(diff.to_numpy())
    mean, se = boot["mean"], boot["se"]
    return {"comparison": label, "n_days": boot["n"], "mean_diff": mean, "se": se,
            "t_circular": (mean / se) if se and se > 0 else None,
            "ci95": boot["ci95"], "positive_share": float((diff > 0).mean()) if len(diff) else None}


def _event_stats(values):
    vals = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(vals):
        return {"n": 0}
    return {"n": int(len(vals)), "mean": float(vals.mean()), "median": float(np.median(vals)),
            "min": float(vals.min()), "max": float(vals.max()),
            "positive_share": float((vals > 0).mean())}


def _search_surface(run: Path, frozen: dict) -> dict:
    out = {}
    for arm in frozen["arms"]:
        name = f"{arm['strategy']}_{arm['seed']}"
        path = run / name
        summary = json.loads((path / "summary.json").read_text())
        events = [json.loads(line) for line in (path / "candidates.jsonl").read_text().splitlines()
                  if line.strip()]
        reasons = summary.get("reasons", {})
        accepted = [e for e in events if (e.get("reason") or "").startswith("accepted")]
        paired = [e.get("paired_delta_train_pearson_ic") for e in accepted]
        z_raw = [(e.get("residual") or {}).get("z_raw", e.get("reward"))
                 for e in accepted if e.get("reward_basis") == "residual_z"]
        pool = json.loads((run / arm["selected_checkpoint"]["pool"]).read_text())["members"]
        out[name] = {
            "strategy": arm["strategy"], "seed": arm["seed"],
            "completed_formulas": summary.get("completed_formulas"),
            "unique_formulas": summary.get("unique_formulas"),
            "terminal_events": summary.get("terminal_events"),
            "length_incomplete": reasons.get("length_incomplete", 0),
            "accepted": len(accepted),
            "eviction_events": reasons.get("candidate_evicted", 0) + reasons.get("accepted_with_eviction", 0),
            "pool_adam_optimizations": summary.get("pool_adam_optimizations"),
            "ppo_rollout_updates": summary.get("ppo_rollout_updates"),
            "selected_step": arm["selected_checkpoint"]["step"],
            "selected_pool_size": len(pool),
            "reasons": reasons,
            "accepted_paired_delta": _event_stats(paired),
            "accepted_residual_z": _event_stats(z_raw),
            "rejected_residual_nonpositive": reasons.get("residual_nonpositive", 0),
            "rejected_gate": int(sum(v for k, v in reasons.items() if k.startswith("gate:"))),
            "gate_reasons": {k: v for k, v in reasons.items() if k.startswith("gate:")},
        }
    return out


def _wrc_summary(arm: dict) -> dict:
    candidates = arm.get("validation_checkpoints") or []
    scorable = [row for row in candidates
                if row.get("validation_combination_pearson_ic") is not None
                and row.get("validation_daily_ic")]
    base = {"selected_step": arm["selected_checkpoint"]["step"],
            "selected_validation_ic": arm["selected_checkpoint"].get("validation_combination_pearson_ic"),
            "n_checkpoints": len(candidates), "n_scorable": len(scorable)}
    if len(scorable) < 2:
        return {**base, "p_value": None, "statistic": None}
    daily = _daily_matrix(scorable)
    result = white_reality_check(daily)
    return {**base, "p_value": result["p_value"], "statistic": result["statistic"],
            "n_candidates": result["n_candidates"]}


def _train_infold(run: Path) -> dict:
    out = {}
    for tag, lo, hi in (("2024H1", "2024-01-01", "2024-06-30"),
                        ("2024H2", "2024-07-01", "2024-12-31")):
        out[tag] = {}
        for left, right in (("dfq", "initial"), ("random", "initial"), ("dfq", "random")):
            a = _ic_series(run, "train", left).loc[lo:hi]
            b = _ic_series(run, "train", right).loc[lo:hi]
            out[tag][f"{left}-{right}"] = _paired(a, b, scale=1.0, label=f"train {tag} daily IC")
    return out


def _gates(surface, wrc, ic_diffs, net_diffs):
    production = {
        "completed_formulas_each_arm_ge_200": all(
            (row["completed_formulas"] or 0) >= 200 for row in surface.values()),
        "length_incomplete_zero_each_arm": all(
            row["length_incomplete"] == 0 for row in surface.values()),
        "gate_rejections_observed": any(row["rejected_gate"] > 0 for row in surface.values()),
        "residual_nonpositive_observed": any(
            row["rejected_residual_nonpositive"] > 0 for row in surface.values()),
    }
    selection = {
        "wrc_p_le_0.05_and_step_gt_0_seed_ge_1": any(
            row["p_value"] is not None and row["p_value"] <= 0.05
            and row["selected_step"] > 0 for row in wrc.values()),
        "wrc_p_values": {name: row["p_value"] for name, row in wrc.items()},
    }
    t_ic = ic_diffs["test"]["dfq-initial"]
    t_ic_r = ic_diffs["test"]["dfq-random"]
    t_net = net_diffs.get("test", {}).get("dfq-initial")
    test = {
        "dfq_minus_initial_daily_ic_ci_positive": bool(
            t_ic["ci95"][0] is not None and t_ic["ci95"][0] > 0),
        "dfq_minus_random_daily_ic_ci_positive": bool(
            t_ic_r["mean_diff"] is not None and t_ic_r["mean_diff"] > 0
            and t_ic_r["ci95"][0] is not None and t_ic_r["ci95"][0] > 0),
        "dfq_minus_initial_net_bp_ci_positive": bool(
            t_net is not None and t_net["ci95"][0] is not None and t_net["ci95"][0] > 0),
    }
    passed = all(production.values()) and selection["wrc_p_le_0.05_and_step_gt_0_seed_ge_1"] and all(
        v for k, v in test.items() if isinstance(v, bool))
    return {"production": production, "selection": selection, "test": test, "all_pass": bool(passed)}


def _flow(metrics):
    """Per-stage per-arm headline numbers from evaluation/metrics.json."""
    out = {}
    for stage, payload in metrics["stages"].items():
        out[stage] = {}
        for arm, entry in payload["arms"].items():
            ic = entry["ic"]
            ls = entry["long_short"]
            lo = entry["long_only"]
            row = {
                "ic_mean": ic["ic_mean"], "rank_ic_mean": ic["rank_ic_mean"],
                "n_dates": ic["n_dates"],
                "long_short_status": ls["all_costs"]["status"],
                "halt": ls["all_costs"]["execution"].get("halt_reason"),
            }
            for scenario in ("gross", "trading_net", "all_costs"):
                full = ls[scenario]["full"]
                if full:
                    row[scenario] = {k: full.get(k) for k in
                                     ("total_return", "annual_return", "sharpe", "max_drawdown", "turnover")}
            long_full = lo["all_costs"]["full"]
            if long_full:
                row["long_only_all_costs_total_return"] = long_full["total_return"]
            excess = entry.get("long_excess", {}).get("all_costs")
            if isinstance(excess, dict):
                row["long_minus_benchmark_all_costs"] = excess.get("long_minus_benchmark_total_return")
            out[stage][arm] = row
    return out


def _ledger(run: Path, stage: str, arm: str, kind: str) -> pd.Series:
    path = run / "evaluation" / "ledgers" / f"{stage}_{arm}_{kind}.csv"
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return frame["return"]


def _ic_series(run: Path, stage: str, arm: str) -> pd.Series:
    path = run / "evaluation" / "ledgers" / f"{stage}_{arm}_ic.csv"
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return frame["ic"]


def _validation_force_exit(run: Path, config) -> dict:
    """Diagnostic accounting only: same frozen values, force exit on missing open."""
    stage = Stage(DATA, config, "validation", feature_set="ext_v3",
                  ext_path=run / "ext_features.h5", with_labels=False)
    profile = stage.profile
    opens = stage.open.loc[stage.start:stage.maturity]
    events = stage.events()
    end = stage.maturity - pd.Timedelta(days=1 + profile.rebalance_days)
    out = {}
    arms = ["initial", "dfq", "random"]
    anchor = pd.Timestamp(profile.anchor_date)
    delay = pd.Timedelta(days=profile.signal_delay_days)
    for arm in arms:
        values = pd.read_parquet(run / "evaluation" / f"validation_{arm}_values.parquet")
        values = values.loc[opens.index]
        targets = target_weights(values, profile)["long_short"]
        grid = ((targets.index + delay - anchor).days % profile.rebalance_days == 0)
        active = grid & (targets.index >= stage.start) & (targets.index <= end) & targets.notna().any(axis=1)
        dates = targets.index[np.asarray(active)]
        last = dates[-1]
        exit_signal = last + pd.Timedelta(days=profile.rebalance_days)
        signal_end = last
        if exit_signal + delay in opens.index:
            targets = targets.copy()
            targets.loc[targets.index > last] = np.nan
            targets.loc[exit_signal] = 0.0
        result = run_target_backtest(targets, opens, events, stage.quality, profile,
                                     signal_start=stage.start, signal_end=signal_end,
                                     strict_execution_prices=True,
                                     force_exit_on_missing_open=True,
                                     scenario_names=("all_costs",))
        scenario = result["scenarios"]["all_costs"]
        ledger = scenario["ledger"]
        summary = {"status": scenario["status"],
                   "halt_reason": scenario.get("execution", {}).get("halt_reason")
                   if isinstance(scenario.get("execution"), dict) else None,
                   "detail": result.get("diagnostics", {})}
        if scenario["status"] == "complete":
            summary.update(_ledger_summary(ledger, periods_per_year=profile.periods_per_year))
        out[arm] = summary
    eligible = stage.eligible.loc[opens.index]
    count = eligible.sum(axis=1)
    weights = eligible.astype(float).div(count.where(count >= profile.n_groups), axis=0)
    target = weights.copy()
    target.loc[target.index > end] = np.nan
    exit_signal = opens.index[opens.index <= end][-1]
    # mirror market.target_account grid termination: explicit zero row at next grid point
    grid = ((target.index + delay - anchor).days % profile.rebalance_days == 0)
    active = grid & (target.index >= stage.start) & (target.index <= end) & target.notna().any(axis=1)
    dates = target.index[np.asarray(active)]
    last = dates[-1]
    exit_signal = last + pd.Timedelta(days=profile.rebalance_days)
    signal_end = last
    target.loc[target.index > last] = np.nan
    if exit_signal + delay in opens.index:
        target.loc[exit_signal] = 0.0
    result = run_target_backtest(target, opens, events, stage.quality, profile,
                                 signal_start=stage.start, signal_end=signal_end,
                                 strict_execution_prices=True,
                                 force_exit_on_missing_open=True,
                                 scenario_names=("all_costs",))
    scenario = result["scenarios"]["all_costs"]
    bench = {"status": scenario["status"]}
    if scenario["status"] == "complete":
        bench.update(_ledger_summary(scenario["ledger"], periods_per_year=profile.periods_per_year))
    out["benchmark"] = bench
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    run = args.run
    metrics = json.loads((run / "evaluation/metrics.json").read_text())
    frozen = json.loads((run / "frozen.json").read_text())
    config = read_config(args.config)

    headline = _flow(metrics)
    stages = ["train", "validation", "test"]
    ic_diffs = {}
    net_diffs = {}
    for stage in stages:
        ic_diffs[stage] = {}
        for left, right in (("dfq", "random"), ("dfq", "initial"), ("random", "initial")):
            a, b = _ic_series(run, stage, left), _ic_series(run, stage, right)
            ic_diffs[stage][f"{left}-{right}"] = _paired(a, b, scale=1.0, label=f"{stage} daily IC")
        net_diffs[stage] = {}
        if headline[stage]["dfq"]["long_short_status"] == "complete":
            for left, right in (("dfq", "random"), ("dfq", "initial"), ("random", "initial")):
                a = _ledger(run, stage, left, "long_short_all_costs")
                b = _ledger(run, stage, right, "long_short_all_costs")
                net_diffs[stage][f"{left}-{right}"] = _paired(
                    a, b, scale=10000.0, label=f"{stage} daily net bp/day")

    usage = {}
    for arm_entry in frozen["arms"]:
        pool = json.loads((run / arm_entry["selected_checkpoint"]["pool"]).read_text())["members"]
        formulas = [m["formula"] for m in pool]
        def uses(formula):
            return sorted({name for name in EXTERNAL_FEATURES
                           if any(tok.strip("(),") == name for tok in formula.replace("(", " ").replace(")", " ").split())})
        members = [{"formula": f, "external_fields": uses(f)} for f in formulas]
        usage[f"{arm_entry['strategy']}_{arm_entry['seed']}"] = {
            "step": arm_entry["selected_checkpoint"]["step"],
            "members": len(formulas),
            "members_using_external": sum(bool(m["external_fields"]) for m in members),
            "distinct_external_fields": sorted({x for m in members for x in m["external_fields"]}),
            "formulas": members,
        }

    diagnostic = _validation_force_exit(run, config)
    surface = _search_surface(run, frozen)
    wrc = {f"{arm['strategy']}_{arm['seed']}": _wrc_summary(arm) for arm in frozen["arms"]}
    train_infold = _train_infold(run)
    gates = _gates(surface, wrc, ic_diffs, net_diffs)
    report = {
        "config": config["name"], "config_path": str(args.config), "feature_set": config["feature_set"],
        "stages": config["stages"], "seeds": config["seeds"], "steps": config["steps"],
        "headline": headline,
        "paired_ic": ic_diffs,
        "paired_net_bp_per_day": net_diffs,
        "train_infold": train_infold,
        "external_field_usage": usage,
        "search_surface": surface,
        "wrc_selection": wrc,
        "gates": gates,
        "validation_force_exit_diagnostic": {
            "note": "not certified: same frozen values, force_exit_on_missing_open=True; "
                    "strict policy halts all arms and benchmark on 2025-01-07 (FTMUSDT placeholder)",
            "long_short_all_costs": diagnostic,
        },
    }
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n",
                        encoding="utf-8")
    print(json.dumps({"headline_test": headline["test"],
                      "paired_net_test": net_diffs["test"],
                      "validation_force_exit": diagnostic}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
