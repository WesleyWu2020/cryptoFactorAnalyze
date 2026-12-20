#!/usr/bin/env python
"""Synthetic-only comparison of two final selectors on one frozen GA pool."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factor_common.labels import label_dates, make_labels
from factor_common.metrics import MIN_CROSS_SECTION, _daily_ic
from Genetic_Algorithm import cost_fitness as cf, evolution as ev
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash
from Genetic_Algorithm.evaluator import _frame_fingerprint
from Genetic_Algorithm.incremental import neighboring_trees
from Genetic_Algorithm.provenance import file_sha256
from Genetic_Algorithm.research import select_quality_diverse
from Genetic_Algorithm.search_budget import accounting_budget, backtest_category
from Genetic_Algorithm.selection_ledger import assert_independent, interval_from_stage
from Genetic_Algorithm.validation_pipeline import build_validation_outcomes, evaluate_acceptance
from scripts import ga_final_nomination_power as stats, ga_parent_selection_robustness as old
from scripts import ga_pilot_correction as pilot

ARMS = ("old", "new")
SCORING_QUARTERS = ("2024Q2", "2024Q3", "2024Q4")
PROBES = (old.TRUTH, Node("rolling_mean", (Node(old.FLASH),), window=7))
CUTOFF = pd.Timestamp("2024-09-30")
MODE = "ga_final_nomination_synthetic_v1"


class PhysicalLimit(RuntimeError):
    pass


class CallCounter:
    def __init__(self, **limits):
        self.limits = limits
        self.calls = Counter()
        self.totals = Counter()

    def invoke(self, scope, category, call, *args, **kwargs):
        if self.totals[scope] >= self.limits[scope]:
            raise PhysicalLimit(f"{scope} physical account cap reached")
        self.totals[scope] += 1
        self.calls[f"{scope}:{category}"] += 1
        return call(*args, **kwargs)

    def wrapper(self, scope, category):
        actual = cf.run_backtest
        return lambda *args, **kwargs: self.invoke(scope, category(), actual, *args, **kwargs)


def digest(payload):
    encoded = json.dumps(old.clean(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def values_for(tree, data):
    return evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]


def daily_rank_ic(values, data, cfg):
    dates = data.opens.index
    _, exits = label_dates(dates, cfg.hold_days)
    mature = (exits.to_period("Q") == dates.to_period("Q")) & (exits <= dates[-1])
    labels = make_labels(data.opens, cfg.hold_days).where(pd.Series(mature, index=dates), axis=0)
    signal = values.where(data.quality_eligible.fillna(False).astype(bool))
    daily = _daily_ic(signal, labels)
    return daily.loc[daily.n_pairs >= cfg.min_pairs].set_index("date").rank_ic.reindex(dates).astype(float)


def independent_ic(values, data, cfg):
    """Separate calculation using exact date lookup and rank-vector correlations."""
    returns = data.opens.reindex(data.opens.index + pd.Timedelta(days=1 + cfg.hold_days))
    entry = data.opens.reindex(data.opens.index + pd.Timedelta(days=1))
    rows = []
    for i, day in enumerate(data.opens.index):
        exit_day = day + pd.Timedelta(days=1 + cfg.hold_days)
        if exit_day > data.opens.index[-1] or exit_day.to_period("Q") != day.to_period("Q"):
            rows.append(np.nan)
            continue
        label = returns.iloc[i] / entry.iloc[i] - 1
        value = values.loc[day].where(data.quality_eligible.loc[day].fillna(False))
        valid = np.isfinite(label) & np.isfinite(value)
        x, y = value[valid].rank(method="average"), label[valid].rank(method="average")
        supported = len(x) >= max(MIN_CROSS_SECTION, cfg.min_pairs) and x.nunique() > 1 and y.nunique() > 1
        rows.append(float(np.corrcoef(x, y)[0, 1]) if supported else np.nan)
    return pd.Series(rows, index=data.opens.index, name="rank_ic")


def quarter_evidence(daily, direction):
    raw = daily[daily.index.quarter == 1].mean()
    calibration = {"valid_days": int(daily[daily.index.quarter == 1].count()),
                   "raw_mean_rank_ic": raw,
                   "direction": None if not np.isfinite(raw) or raw == 0 else (1 if raw > 0 else -1)}
    directed = daily * direction
    quarters = {}
    for quarter in SCORING_QUARTERS:
        segment = directed[directed.index.to_period("Q") == quarter]
        observed = segment.dropna()
        quarters[quarter] = {"valid_days": len(observed), "mean_rank_ic": observed.mean(),
                             "last_valid_signal": str(observed.index[-1].date()) if len(observed) else None,
                             "daily_sha256": _frame_fingerprint(segment.to_frame())}
    return old.clean(quarters), old.clean(calibration)


def nominate(candidates, evidence, training_fingerprint):
    eligible = sorted((c for c in candidates if c.eligible), key=ev._cost_key)
    rows = {}
    fallback = {}
    for rank, candidate in enumerate(eligible, 1):
        key = candidate.expression_id
        quarters = evidence.get(key, {})
        missing = [q for q in SCORING_QUARTERS if q not in quarters
                   or quarters[q]["valid_days"] < 45
                   or quarters[q]["mean_rank_ic"] is None
                   or not np.isfinite(quarters[q]["mean_rank_ic"])]
        if missing:
            fallback[key] = missing
        median = None if missing else float(np.median([quarters[q]["mean_rank_ic"] for q in SCORING_QUARTERS]))
        rows[key] = {"candidate": old.clean(asdict(candidate)), "quarters": quarters,
                     "median_rank_ic": median, "old_rank": rank}
    frozen_input = {"training_fingerprint": training_fingerprint,
                    "candidates": {key: {"candidate": row["candidate"], "quarters": row["quarters"]}
                                   for key, row in rows.items()}}
    fingerprint = digest(frozen_input)
    ordered = eligible if fallback else sorted(
        eligible, key=lambda c: (-rows[c.expression_id]["median_rank_ic"], *ev._cost_key(c)))
    for rank, candidate in enumerate(ordered, 1):
        rows[candidate.expression_id]["new_rank"] = rank
    return {"training_fingerprint": training_fingerprint,
            "input_fingerprints": dict.fromkeys(ARMS, fingerprint), "candidates": rows,
            "nominees": {"old": eligible[0].expression_id if eligible else None,
                         "new": ordered[0].expression_id if ordered else None},
            "fallback": fallback}


def behavior_signature(candidate, train):
    values = values_for(candidate.tree, train).where(train.quality_eligible)
    ranks = (candidate.direction * values.replace([np.inf, -np.inf], np.nan)).rank(axis=1, method="average")
    return _frame_fingerprint(ranks)


def add_probes(natural, identifiers, evaluate, signature, trade_dedup):
    pool = list(natural)
    existing = {c.expression_id: c for c in natural}
    signatures = {signature(c): c.expression_id for c in sorted(natural, key=ev._cost_key, reverse=True)}
    audit = {}
    for key in identifiers:
        if key in existing:
            audit[key] = {"status": "existing", "representative": key, "direction": existing[key].direction}
            continue
        candidate, details = evaluate(key)
        audit[key] = {**details, "direction": candidate.direction, "reasons": candidate.reasons}
        if not candidate.eligible:
            audit[key].update(status="ineligible", representative=None)
            continue
        behavior = signature(candidate)
        if behavior in signatures:
            audit[key].update(status="rank_alias", representative=signatures[behavior])
            continue
        audit[key].update(status="added", representative=key)
        signatures[behavior] = key
        pool.append(candidate)
    selected, comparisons = trade_dedup(pool)
    retained = {c.expression_id for c in selected}
    for record in audit.values():
        key = record["representative"]
        if key is not None and key not in retained:
            record.update(status="trading_deduplicated", representative=None, trading=comparisons.get(key))
    return selected, audit


def evaluate_probe(tree, train, cfg, search_result):
    key = expression_hash(tree)
    record = search_result.fitness_diagnostics.get(key, {})
    complete = record.get("training_evaluation", {}).get("status") == "complete"
    cached_neighbor = record.get("training_parameter_stability")
    if complete and "score" in record:
        score, reasons, direction = tuple(record["score"]), tuple(record["reasons"]), record["direction"]
        source = "search_reused"
    else:
        with backtest_category("base"):
            score, _, reasons, _, direction = ev._training_evaluate(tree, train, cfg)
        source = "probe_base"
        cached_neighbor = None
    eligible = not reasons
    if eligible and not cached_neighbor:
        with backtest_category("neighbors"):
            details = cf.training_parameter_stability(tree, direction, train, cfg,
                                                      train.fitness_diagnostics[key]["scoring_period"])
        score, eligible, reasons = cf.parameter_admission(score, eligible, reasons, details, cfg)
        cached_neighbor = details
        source += "+probe_neighbors"
    return ev.Candidate(tree, key, score, eligible, reasons, direction), {
        "source": source, "parameter_evidence": cached_neighbor}


def opportunity(available, old_hit, new_hit):
    if (old_hit or new_hit) and not available:
        raise ValueError("strict nominee must be in the frozen pool")
    return {"available": available, "recoverable": available and not old_hit,
            "recovered": new_hit and not old_hit, "lost": old_hit and not new_hit}


def truth_panel(seed, train):
    index = next(iter(train.features.values())).index
    latent, _, _ = old.latent(seed, pd.date_range(old.ORIGIN, index[-1], name="date"))
    features = {name: pd.DataFrame(latent[-len(index):, i], index=index, columns=train.opens.columns)
                for i, name in enumerate(old.FIELDS)}
    return SimpleNamespace(features=features, eligible=train.eligible,
                           opens=pd.DataFrame(index=train.opens.index))


def truth_evidence(candidates, seed, train, spec):
    panel = truth_panel(seed + spec["benchmark_seed_offset"], train)
    rows = {}
    for key, candidate in sorted(candidates.items()):
        benchmark = old.rank_benchmark(panel, candidate)
        rho = benchmark["rank_correlation"]
        supported = rho is not None and benchmark["matched_days"] >= spec["min_days"]
        dependencies = sorted(ev.terminal_fields(candidate.tree))
        rows[key] = {**benchmark, "strict": bool(supported and rho >= spec["strict_rank"]),
                     "exact_ast": key == expression_hash(old.TRUTH) and candidate.direction == 1,
                     "proxy_rank": bool(supported and spec["proxy_rank"] <= rho < spec["strict_rank"]),
                     "has_stable_input": old.STABLE in dependencies, "dependencies": dependencies}
    return rows


def score_frozen(path, candidates, evaluate):
    frozen = read_verified_manifest(path)
    cache, outcomes = {}, {}
    calls, hits = Counter(), 0
    for name, pool in frozen["pools"].items():
        fingerprint = digest({"training_fingerprint": pool["training_fingerprint"],
                              "candidates": {key: {"candidate": row["candidate"], "quarters": row["quarters"]}
                                             for key, row in pool["candidates"].items()}})
        if pool["input_fingerprints"] != dict.fromkeys(ARMS, fingerprint):
            raise ValueError("nomination pool changed after input fingerprint")
        outcomes[name] = {}
        for arm, key in pool["nominees"].items():
            if key is None:
                outcomes[name][arm] = None
                continue
            candidate = candidates[key]
            if old.clean(asdict(candidate)) != pool["candidates"][key]["candidate"]:
                raise ValueError("candidate changed after nomination freeze")
            identity = (key, candidate.direction)
            if identity not in cache:
                cache[identity] = evaluate(candidate, name)
                calls.update(cache[identity]["physical_calls"])
            else:
                hits += 1
            outcomes[name][arm] = cache[identity]
    return {"pools": outcomes, "cache_hits": hits, "physical_calls": dict(calls),
            "freeze_sha256": frozen["sha256"]}


def future_evaluator(seed, scenario, cfg, counter):
    stage_config = replace(cfg, cross_regime_elites=True)
    interval = lambda stage, purpose: interval_from_stage(
        stage, hold_days=cfg.hold_days, purpose=purpose, source="synthetic")
    ledger = pilot._ledger([interval(pilot.TRAIN, "search"), interval(pilot.PROMOTION, "elite_promotion")],
                          f"nomination_{scenario}_{seed}", seed, stage_config)
    independence = assert_independent(ledger, interval(pilot.ACCEPTANCE, "acceptance"))
    windows = {}

    def evaluate(candidate, pool):
        scope = "pv_" + pool
        before = counter.calls.copy()
        if not windows:
            windows["P"] = old.world(seed, scenario, pilot.PROMOTION, old.DEFAULT_STRENGTH)
            windows["V"] = old.world(seed, scenario, pilot.ACCEPTANCE, old.DEFAULT_STRENGTH)
        with patch.object(cf, "run_backtest", counter.wrapper(scope, lambda: "P")):
            p = pilot.promotion_decision(candidate, windows["P"], stage_config)
        if p["trading_net"] is None:
            raise RuntimeError(f"missing promotion account: {p['reasons']}")
        with patch.object(cf, "run_backtest", counter.wrapper(scope, lambda: "V")):
            data = windows["V"]
            metrics = pilot.metrics_for(candidate, data, stage_config)
            outcomes = build_validation_outcomes([candidate], data, stage_config,
                                                metrics_by_id={candidate.expression_id: metrics})
            v = evaluate_acceptance([candidate], outcomes, stage_config, window=pilot.ACCEPTANCE)
        return {"promotion": p, "V_evidence": outcomes[candidate.expression_id],
                "V_reasons": v.rejection_reasons.get(candidate.expression_id, ()),
                "v_pass_raw": bool(v.accepted), "accepted": bool(p["passed"] and v.accepted),
                "V_role": "acceptance" if p["passed"] else "diagnostic_P_rejected",
                "physical_calls": {phase: counter.calls[f"{scope}:{phase}"] - before[f"{scope}:{phase}"]
                                   for phase in ("P", "V")}}
    return evaluate, {"ledger": ledger, "independence": independence}


def verify_rank_ic(candidates, train, cutoff_train, cfg):
    quarters, calibration, audit = {}, {}, {}
    _, exits = label_dates(train.opens.index, cfg.hold_days)
    mature_prefix = train.opens.index[exits <= cutoff_train.opens.index[-1]]
    for key, candidate in sorted(candidates.items()):
        values = values_for(candidate.tree, train)
        daily = daily_rank_ic(values, train, cfg)
        reference = independent_ic(values, train, cfg)
        pd.testing.assert_series_equal(daily, reference, atol=1e-12, rtol=0)
        quarters[key], calibration[key] = quarter_evidence(daily, candidate.direction)
        if calibration[key]["direction"] != candidate.direction:
            raise AssertionError("frozen direction does not reproduce from Q1")
        cutoff_values = values_for(candidate.tree, cutoff_train)
        pd.testing.assert_frame_equal(values.loc[cutoff_values.index], cutoff_values, check_exact=True)
        cutoff_ic = daily_rank_ic(cutoff_values, cutoff_train, cfg)
        pd.testing.assert_series_equal(daily.loc[mature_prefix], cutoff_ic.loc[mature_prefix], check_exact=True)
        audit[key] = {"independent_daily_max_abs_diff": float((daily - reference).abs().max()),
                      "independent_missing_mask_equal": bool(daily.isna().equals(reference.isna())),
                      "cutoff_mature_signals": len(mature_prefix),
                      "cutoff_valid_days": int(cutoff_ic.loc[mature_prefix].count()),
                      "cutoff_missing_mask_equal": True, "cutoff_score_max_abs_diff": 0.}
    return quarters, calibration, audit


def run_search_once(folder, train, cfg, counter):
    searches = []
    original = ev._search

    def capture(*args, **kwargs):
        if searches:
            raise AssertionError("the same synthetic world must be searched only once")
        searches.append(original(*args, **kwargs))
        return searches[0]

    folder.mkdir()
    # Capture the result without rerunning or modifying the archived entry point.
    with patch.object(ev, "_search", capture), patch.object(
            cf, "run_backtest", counter.wrapper("search", lambda: "account")):
        legacy, summary = old.train_arm(train, cfg, "A", folder)
    if summary["actual_T_calls"] != counter.totals["search"]:
        raise AssertionError("physical search count differs from archived entry point")
    return searches[0], legacy, summary


def stage_attempts(decision, evaluation, truth):
    results = {}
    for arm in ARMS:
        key = decision["nominees"][arm]
        evidence = truth.get(key, {})
        row = {"nominated": key is not None, "strict_nomination": evidence.get("strict", False)}
        if evaluation is not None:
            future = evaluation[arm]
            accepted = bool(future and future["accepted"])
            row.update(P_pass=bool(future and future["promotion"]["passed"]), accepted=accepted,
                       V_diagnostic_pass=bool(future and future["v_pass_raw"]),
                       strict_discovery=accepted and evidence.get("strict", False),
                       proxy_discovery=accepted and evidence.get("proxy_rank", False),
                       unrelated_acceptance=accepted and not evidence.get("has_stable_input", False),
                       mechanism_unconfirmed=accepted and evidence.get("has_stable_input", False)
                       and not (evidence.get("strict", False) or evidence.get("proxy_rank", False)))
        results[arm] = row
    return results


def run_world(out, scenario, seed, settings, *, development):
    folder = out / f"{scenario}_{seed}"
    folder.mkdir()
    budgets = settings["budgets"]
    counter = CallCounter(search=budgets["search_per_world"], probe=budgets["probe_per_world"],
                          pv_natural=0 if development else budgets["pv_per_pool"],
                          pv_controlled=0 if development else budgets["pv_per_pool"])
    started = perf_counter()
    result = {"scenario": scenario, "seed": seed, "mode": "development" if development else "formal"}
    try:
        cfg = old.config(seed, "A")
        if cfg.parent_block_rank or cfg.min_quarter_days != 45:
            raise ValueError("unexpected frozen training configuration")
        train = old.world(seed, scenario, pilot.TRAIN, old.DEFAULT_STRENGTH)
        search, legacy, search_stats = run_search_once(folder / "search", train, cfg, counter)
        result.update(searches=1, search_stats=search_stats)
        natural = tuple(c for c in search.candidates if c.eligible)
        pools = {"natural": natural}
        probe_audit = {}
        if scenario != "null":
            probe_trees = {expression_hash(tree): tree for tree in PROBES}
            from Genetic_Algorithm.search_budget import current_budget

            def dedup(items):
                return select_quality_diverse(items, len(items), train.selection_evidence, {}, cfg)

            with accounting_budget(train, budgets["probe_per_world"]) as budget, patch.object(
                    cf, "run_backtest", counter.wrapper("probe", lambda: current_budget().category)):
                pools["controlled"], probe_audit = add_probes(
                    natural, probe_trees, lambda k: evaluate_probe(probe_trees[k], train, cfg, search),
                    lambda c: behavior_signature(c, train), dedup)
            if budget.used != counter.totals["probe"]:
                raise AssertionError("probe ledger and physical billing differ")
        candidates = {c.expression_id: c for pool in pools.values() for c in pool}
        cutoff = old.world(seed, scenario, replace(pilot.TRAIN, end=CUTOFF), old.DEFAULT_STRENGTH)
        scores, q1, cutoff_audit = verify_rank_ic(candidates, train, cutoff, cfg)
        decisions = {name: nominate(pool, scores, train.fingerprint) for name, pool in pools.items()}
        legacy_id = legacy.expression_id if legacy is not None else None
        if decisions["natural"]["nominees"]["old"] != legacy_id:
            raise AssertionError("original entry-point nomination changed")
        for name, pool in pools.items():
            expected = min(pool, key=ev._cost_key).expression_id if pool else None
            if decisions[name]["nominees"]["old"] != expected:
                raise AssertionError(f"{name}: original _cost_key order changed")
        path = write_artifact(folder / "T_frozen.json", old.clean({
            "scenario": scenario, "seed": seed, "world_T_fingerprint": train.fingerprint,
            "pools": decisions, "probe_audit": probe_audit, "legacy_entry_nominee": legacy_id,
            "q1": q1, "cutoff": str(CUTOFF.date()), "cutoff_audit": cutoff_audit,
        }), immutable=True)
        truth = truth_evidence(candidates, seed, train, settings["truth"]) if scenario == "weak" else {}
        for key, evidence in truth.items():
            if evidence["exact_ast"] and not evidence["strict"]:
                raise AssertionError(f"truth benchmark did not reproduce exact formula: {key}")
        future = None
        if not development:
            evaluator, ledger = future_evaluator(seed, scenario, cfg, counter)
            future = score_frozen(path, candidates, evaluator)
            write_artifact(folder / "PV.json", old.clean({**future, **ledger}), immutable=True)
        result["truth_evidence"] = truth
        result["pools"] = {}
        for name, decision in decisions.items():
            endpoints = stage_attempts(decision, None if future is None else future["pools"][name], truth)
            can_hit = any(truth.get(key, {}).get("strict", False) for key in decision["candidates"])
            summary = opportunity(can_hit, endpoints["old"]["strict_nomination"], endpoints["new"]["strict_nomination"])
            result["pools"][name] = {**summary, "nominees": decision["nominees"], "arms": endpoints,
                                     "pool_size": len(decision["candidates"]), "fallback": decision["fallback"],
                                     "fingerprints": decision["input_fingerprints"]}
        flash_probe = probe_audit.get(expression_hash(PROBES[1]), {})
        result.update(status="complete", probe_audit=probe_audit,
                      phase_probe_present=bool(flash_probe.get("representative") and flash_probe.get("direction") == 1),
                      T_freeze_sha256=read_verified_manifest(path)["sha256"],
                      cutoff_candidates=len(cutoff_audit), PV_cache_hits=None if future is None else future["cache_hits"],
                      PV_evaluated=future is not None)
    except Exception as exc:
        result.update(status="incomplete", error=repr(exc), traceback=traceback.format_exc())
    result.update(physical_calls=dict(counter.calls), actual_calls=sum(counter.calls.values()), wall_s=perf_counter()-started)
    write_artifact(folder / "receipt.json", old.clean(result), immutable=True)
    return result


def units_for(settings, development):
    if development:
        return [(scenario, seed) for scenario, seeds in settings["dev"].items() for seed in seeds]
    return [(scenario, seed) for scenario, (first, last) in settings["formal"].items()
            for seed in range(first, last + 1)]


def summarize(rows, design, *, development):
    settings = design["statistics"]
    complete = [r for r in rows if r["status"] == "complete"]
    weak = [r for r in complete if r["scenario"] == "weak"]
    calls = Counter()
    for row in rows:
        calls.update(row.get("physical_calls", {}))
    headline = {key: sum(r["pools"]["natural"][key] for r in weak)
                for key in ("available", "recoverable", "recovered", "lost")}
    headline.update(n=len(weak), planned_n=2 if development else settings["weak"]["planned"],
                    recoverable_rate=headline["recoverable"] / len(weak) if weak else None)
    result = {"design_sha256": design["sha256"], "mode": "development" if development else "formal",
              "complete": len(complete), "planned": len(units_for(settings, development)),
              "incomplete": [f'{r["scenario"]}_{r["seed"]}' for r in rows if r["status"] != "complete"],
              "physical_calls": dict(calls), "actual_calls": sum(calls.values()), "headline": headline}
    if development:
        return result

    def paired(records, pool, field):
        return stats.paired_summary([tuple(r["pools"][pool]["arms"][arm][field] for arm in ARMS)
                                     for r in records])

    eligible = [r for r in weak if r["pools"]["controlled"]["available"]]
    controlled = paired(eligible, "controlled", "strict_nomination")
    coeligible = [r for r in eligible if r["phase_probe_present"]]
    controlled["both_probes_available"] = len(coeligible)
    controlled["coeligible_result"] = paired(coeligible, "controlled", "strict_nomination")
    w = settings["weak"]
    controlled["pass"] = (len(eligible) >= w["controlled_min_truth"] and len(coeligible) >= w["controlled_min_both"]
                          and controlled["difference"] >= w["controlled_effect_min"]
                          and controlled["mcnemar_p"] < w["mcnemar_alpha"])
    natural = {endpoint: paired(weak, "natural", endpoint) for endpoint in
               ("strict_nomination", "strict_discovery", "proxy_discovery", "unrelated_acceptance",
                "mechanism_unconfirmed")}
    strict = natural["strict_discovery"]
    natural["pass"] = (len(weak) == w["planned"] and strict["difference"] >= w["natural_strict_effect_min"]
                       and strict["ci95"][0] > w["natural_ci_lower_strictly_above"])
    result.update(controlled=controlled, natural=natural, risk={}, stages={})
    for scenario in settings["formal"]:
        scenario_rows = [r for r in complete if r["scenario"] == scenario]
        pool_names = ("natural",) if scenario == "null" else ("natural", "controlled")
        result["stages"][scenario] = {}
        for pool in pool_names:
            result["stages"][scenario][pool] = {
                arm: {**{key: sum(r["pools"][pool]["arms"][arm][key] for r in scenario_rows)
                         for key in ("nominated", "P_pass", "accepted", "strict_discovery", "proxy_discovery")},
                      "n": len(scenario_rows)} for arm in ARMS}
            for arm in ARMS:
                counts = result["stages"][scenario][pool][arm]
                counts["acceptance_given_P"] = counts["accepted"] / counts["P_pass"] if counts["P_pass"] else None
            if scenario not in settings["risk"]:
                continue
            spec = settings["risk"][scenario]
            error = paired(scenario_rows, pool, "accepted")
            n = error["n"]
            absolute = error["both"] + error["new_only"]
            abs_upper, new_upper = stats.upper_bound(absolute, n), stats.upper_bound(error["new_only"], n)
            result["risk"].setdefault(scenario, {})[pool] = {
                "paired": error, "absolute_events": absolute, "absolute_upper95": abs_upper,
                "new_only_events": error["new_only"], "new_only_upper95": new_upper,
                "pass": n == spec["planned"] and abs_upper <= spec["absolute_cap"] and new_upper <= spec["new_only_cap"]}
    result["market_study_eligible"] = (result["complete"] == result["planned"] and controlled["pass"] and natural["pass"]
                                       and all(row["natural"]["pass"] for row in result["risk"].values()))
    return result


def finish_formal_report(summary, out):
    h = summary["headline"]
    data = summary["natural"]["strict_discovery"]
    lines = ["# GA 最终提名同池对照", "",
             f"自然 weak 的严格真提名机会界为 **{h['recoverable']}/{h['n']}**"
             f"（计划 80），新规则挽回 **{h['recovered']}**，丢失旧命中 **{h['lost']}**。",
             f"严格真发现经 P/V 通过，旧/新分别为 **{data['both'] + data['old_only']}**"
             f" 与 **{data['both'] + data['new_only']}**。", "",
             f"世界完成 {summary['complete']}/{summary['planned']}，"
             f"可对账物理调用 {summary['actual_calls']}。", "",
             f"受控主端点达标 {summary['controlled']['pass']}。"
             f"自然确认达标 {summary['natural']['pass']}。"
             f"达到另行申请市场研究条件 {summary['market_study_eligible']}。", "",
             "## 整轮风险", "",
             "| 场景与池 | 新臂误接纳 / 完整 | 绝对上界 | 仅新臂误接纳 / 完整 | 新增上界 |",
             "|---|---:|---:|---:|---:|"]
    def rate(value):
        return "NA" if value is None else f"{value:.2%}"

    for scenario, pools in summary["risk"].items():
        for pool, row in pools.items():
            n = row["paired"]["n"]
            lines.append(f"| {scenario} / {pool} | {row['absolute_events']}/{n}"
                         f" | {rate(row['absolute_upper95'])} | {row['new_only_events']}/{n}"
                         f" | {rate(row['new_only_upper95'])} |")
    lines.extend(["", "完整四格、区间、逐关分母及失败收据见 [batch.json](batch.json)。"])
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")


def source_hashes():
    paths = old.source_hashes()
    files = (Path(__file__), ROOT / "scripts/ga_final_nomination_power.py",
             ROOT / "Genetic_Algorithm/data.py", ROOT / "Genetic_Algorithm/incremental.py",
             ROOT / "Genetic_Algorithm/evaluator.py", ROOT / "Genetic_Algorithm/provenance.py",
             ROOT / "factor_common/profiles.py", ROOT / "factor_common/value_engine.py")
    paths.update({str(p.relative_to(ROOT)): file_sha256(p) for p in files})
    return paths


def verify_draft(folder):
    locked = dict(line.split(maxsplit=1)[::-1] for line in (folder / "preregistration.sha256").read_text().splitlines())
    if set(locked) != {"PLAN.md", "statistics_draft.json"}:
        raise ValueError("unexpected draft lock manifest")
    if any(file_sha256(folder / key) != value for key, value in locked.items()):
        raise ValueError("pre-registered statistical draft changed")
    return json.loads((folder / "statistics_draft.json").read_text()), locked


def seal(folder):
    settings, draft = verify_draft(folder)
    payload = {"mode": MODE, "sealed_utc": datetime.now(timezone.utc).isoformat(),
               "sources": source_hashes(), "draft": draft, "statistics": settings,
               "uses_market": False, "jobs": 4, "parent_block_rank": False,
               "search_config_seed0": asdict(old.config(0, "A")), "strength": old.DEFAULT_STRENGTH,
               "candidate_probes": [asdict(tree) for tree in PROBES],
               "windows": {key: [str(stage.start.date()), str(stage.end.date())] for key, stage in
                           (("T", pilot.TRAIN), ("P", pilot.PROMOTION), ("V", pilot.ACCEPTANCE))}}
    return write_artifact(folder / "design.json", old.clean(payload), immutable=True)


def verify_design(path):
    design = read_verified_manifest(path)
    settings, draft = verify_draft(path.parent)
    if (design["mode"] != MODE or design["uses_market"] is not False or design["parent_block_rank"] is not False
            or design["sources"] != source_hashes() or design["draft"] != draft
            or design["statistics"] != settings
            or design["search_config_seed0"] != old.clean(asdict(old.config(0, "A")))
            or design["strength"] != old.DEFAULT_STRENGTH):
        raise ValueError("design, configuration, or runtime differs from the commitment")
    dev, formal = (units_for(settings, x) for x in (True, False))
    dev_seeds, formal_seeds = ({seed for _, seed in units} for units in (dev, formal))
    b = settings["budgets"]
    probe_worlds = sum(s != "null" for s, _ in formal)
    formal_cap = len(formal) * b["search_per_world"] + probe_worlds * b["probe_per_world"]
    formal_cap += (len(formal) + probe_worlds) * b["pv_per_pool"]
    dev_cap = len(dev) * b["dev_t_only_per_world"]
    if (len(dev_seeds) != 4 or len(formal_seeds) != 192 or dev_seeds & formal_seeds
            or b["search_per_world"] != old.ACCOUNTS
            or b["dev_t_only_per_world"] != b["search_per_world"] + b["probe_per_world"]
            or dev_cap > b["dev_reserved"]
            or formal_cap != b["formal"] or formal_cap + b["dev_reserved"] != b["total"]):
        raise ValueError("seed allocation or hard budget mismatch")
    return design


def run_batch(path, design, *, development):
    batch = "development" if development else "formal"
    out = path.parent / batch
    out.mkdir(exist_ok=False)
    start, rows = perf_counter(), []
    planned = units_for(design["statistics"], development)
    with ProcessPoolExecutor(max_workers=design["jobs"]) as processes:
        futures = {processes.submit(run_world, out, scenario, seed, design["statistics"],
                                    development=development): (scenario, seed) for scenario, seed in planned}
        for future in as_completed(futures):
            scenario, seed = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                receipt = out / f"{scenario}_{seed}" / "receipt.json"
                row = read_verified_manifest(receipt) if receipt.is_file() else {
                    "scenario": scenario, "seed": seed, "status": "incomplete",
                    "error": repr(exc), "physical_calls_unknown": True}
            rows.append(row)
            print(scenario, seed, row["status"], row.get("actual_calls"), row.get("error", ""), flush=True)
    rows.sort(key=lambda row: (row["scenario"], row["seed"]))
    old.write_lines(out / "paired_worlds.jsonl", rows)
    summary = summarize(rows, design, development=development)
    summary.update(wall_s=perf_counter() - start,
                   unknown_call_worlds=sum(r.get("physical_calls_unknown", False) for r in rows))
    write_artifact(out / "batch.json", old.clean(summary), immutable=True)
    if not development:
        finish_formal_report(summary, out)
    return int(summary["complete"] != summary["planned"])


def verify_approval(path, design, approval):
    if approval != design["sha256"]:
        raise ValueError("formal requires approval tied to the exact design SHA-256")
    receipt = read_verified_manifest(path.parent / "development/batch.json")
    if (receipt["design_sha256"] != design["sha256"] or receipt["mode"] != "development"
            or receipt["complete"] != 4 or receipt["incomplete"] or receipt["unknown_call_worlds"]
            or receipt["actual_calls"] > design["statistics"]["budgets"]["dev_reserved"]
            or any(key.startswith("pv_") for key in receipt["physical_calls"])):
        raise ValueError("formal requires a complete matching T-only development receipt within budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    draft = commands.add_parser("seal")
    draft.add_argument("--folder", type=Path, required=True)
    for action in ("verify", "dev", "formal"):
        command = commands.add_parser(action)
        command.add_argument("--design", type=Path, required=True)
        if action == "formal":
            command.add_argument("--approved-design-sha256", required=True)
    args = parser.parse_args()
    if args.action == "seal":
        print(seal(args.folder))
        return 0
    path = args.design.resolve(strict=True)
    design = verify_design(path)
    if args.action == "verify":
        print(json.dumps({"design_sha256": design["sha256"], "status": "verified"}))
        return 0
    if args.action == "formal":
        verify_approval(path, design, args.approved_design_sha256)
    return run_batch(path, design, development=args.action == "dev")


if __name__ == "__main__":
    raise SystemExit(main())
