#!/usr/bin/env python
"""Offline three-arm synthetic pilot of the production elite tournament."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Genetic_Algorithm import cost_fitness as cf, evolution as ev
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.data import StageData, _fingerprint
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node, canonical_tree, expression_hash, node_count
from Genetic_Algorithm.incremental import neighboring_trees
from Genetic_Algorithm.provenance import file_sha256
from Genetic_Algorithm.research import select_quality_diverse
from Genetic_Algorithm.search_budget import accounting_budget, backtest_category, current_budget
from Genetic_Algorithm.selection_ledger import assert_independent, interval_from_stage
from Genetic_Algorithm.validation_pipeline import build_validation_outcomes, evaluate_acceptance
from scripts import ga_pilot_correction as pilot

FIELDS = ("volume_concentration_5m_daily_v3", "volume_return_corr_5m_daily_v3",
          "realized_vol_5m_daily_v3", "flow_price_corr_5m_daily_v3",
          "return_autocorr_5m_daily_v3", "late_flow_shift_5m_daily_v3")
STABLE, FLASH = FIELDS[:2]
ORIGIN = "2023-11-01"
ASSETS = 20
WARMUP = 25
WINDOWS = (3, 5, 7, 10, 14)
POPULATION, GENERATIONS, EXPRESSIONS, ACCOUNTS = 6, 5, 15, 64
SCENARIOS = ("null", "flash", "weak")
DEV_SEEDS = (43901, 43902)
# Trading-day deltas are assigned at the ending open, not at signal time.
DEFAULT_STRENGTH = {"flash_burst": .012, "flash_background": .0023,
                    "flash_comparator": .0032, "weak_persistent": .0027}
TRUTH = Node("rolling_mean", (Node(STABLE),), window=7)
INITIAL = tuple(Node(op, (Node(field),), window=w) for op, field, w in (
    ("rolling_mean", FLASH, 5), ("rolling_mean", STABLE, 5),
    ("rolling_mean", FLASH, 10), ("rolling_mean", STABLE, 10),
    ("rolling_median", FIELDS[2], 7), ("rolling_mean", FIELDS[3], 5)))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write(path, payload):
    path.write_text(json.dumps(clean(payload), sort_keys=True, indent=2, allow_nan=False) + "\n")


def write_lines(path, rows):
    path.write_text("".join(json.dumps(clean(row), sort_keys=True, allow_nan=False) + "\n" for row in rows))


def config(seed, arm):
    return replace(pilot.search_config(seed + 100000, population=POPULATION, generations=GENERATIONS,
                                       max_attempts=300, initial_trees=INITIAL),
                   n_groups=5, max_nodes=7, max_depth=3, max_history=WARMUP,
                   windows=WINDOWS, lags=(1, 3), search_space="intraday",
                   terminal_whitelist=FIELDS, intraday_daily_features=True,
                   intraday_aggregation_version="closed_utc_activity_v3",
                   constrained_templates=True, semantic_generation=True, structured_mutation=True,
                   legal_variation=True, quality_diversity_elites=True, robust_net_objective=True,
                   parameter_plateau_fitness=True, training_parameter_stability_top_k=EXPRESSIONS,
                   search_evaluation_budget=EXPRESSIONS, validation_limit=1, frozen_limit=1,
                   parent_block_rank=(arm == "B"))


def coefficients(scenario, dates, strength):
    flash = np.zeros(len(dates))
    stable = np.zeros(len(dates))
    if scenario != "null":
        # Open Jan 3 is the first move a Jan 1 signal could predict.
        train = (dates >= "2024-01-03") & (dates <= "2024-12-31")
        flash[train] = strength["flash_background"]
        flash[train & (dates.quarter == 2)] = strength["flash_burst"]
        if scenario == "flash":
            stable[train] = strength["flash_comparator"]
        else:
            stable[dates >= "2024-01-03"] = strength["weak_persistent"]
    return stable, flash


def latent(seed, dates):
    # Date-major generation from a fixed origin gives exact causal prefixes.
    z = np.random.default_rng(seed).standard_normal((len(dates), 8, ASSETS))
    path = z[:, :len(FIELDS)].copy()
    for t in range(1, len(dates)):
        path[t] = .70 * path[t - 1] + np.sqrt(1 - .70**2) * path[t]
    # Monotone bounded scales for concentration / correlation / proxy fields.
    feature = .5 + .4 * np.tanh(path)
    return feature, z[:, 6], z[:, 7]


def world(seed, scenario, stage, strength):
    dates = pd.date_range(ORIGIN, stage.end, name="date")
    instruments = pd.Index([f"SYN{i:02}USDT" for i in range(ASSETS)], name="instrument")
    feature, noise, funding_noise = latent(seed, dates)
    frame = {name: pd.DataFrame(feature[:, i], index=dates, columns=instruments)
             for i, name in enumerate(FIELDS)}
    effects = []
    for field in (STABLE, FLASH):
        base = frame[field].rolling(7).mean()
        ranked = (base.rank(axis=1) - (ASSETS + 1) / 2) / (ASSETS / 2)
        effects.append(ranked.shift(2).fillna(0).to_numpy())
    stable, flash = coefficients(scenario, dates, strength)
    log_delta = .016 * noise + stable[:, None] * effects[0] + flash[:, None] * effects[1]
    opens_all = pd.DataFrame(100 * np.exp(np.cumsum(log_delta, axis=0)), index=dates, columns=instruments)
    feature_dates = dates[dates >= stage.start - pd.Timedelta(days=WARMUP)]
    opens = opens_all.loc[stage.start:stage.end].copy()
    features = {k: v.loc[feature_dates].copy() for k, v in frame.items()}
    eligible = pd.DataFrame(True, index=feature_dates, columns=instruments)
    quality_index = pd.MultiIndex.from_product([opens.index, instruments], names=["date", "instrument"])
    quality = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                            "has_complete_funding": True, "funding_coverage_status": "complete",
                            "funding_invalid_price_count": 0}, index=quality_index)
    fund_dates = opens.index[opens.index.dayofweek == 2]
    rates = pd.DataFrame(.00001 + .00002 * funding_noise, index=dates, columns=instruments)
    events = pd.DataFrame({
        "funding_time": pd.to_datetime(np.repeat(fund_dates.to_numpy(), ASSETS), utc=True) + pd.Timedelta(hours=8),
        "instrument": np.tile(instruments.to_numpy(), len(fund_dates)),
        "funding_rate": rates.loc[fund_dates].to_numpy().ravel(),
        "mark_price": opens.loc[fund_dates].to_numpy().ravel(),
    })
    q_eligible = eligible.loc[opens.index].copy()
    fp = _fingerprint(features, eligible, q_eligible, opens, stage=stage)
    audit = {"synthetic_only": True, "accounting_fingerprint": fp + ":" + str(seed)}
    return StageData(stage, features, eligible, q_eligible, opens, fp, audit,
                     funding_events=events, accounting_quality=quality)


def family(tree):
    fields = ev.terminal_fields(tree)
    return "+".join(label for field, label in ((FLASH, "flash"), (STABLE, "stable"))
                    if field in fields) or "noise"


def initial_ids():
    return [expression_hash(canonical_tree(x)) for x in INITIAL]


def draw_random(train, cfg):
    """Draw independently from the GA's random/immigrant grammar, then use shared gates."""
    rng = np.random.default_rng(cfg.seed + 41000)
    records, trees, attempts = [], [], []
    seen = set()
    for _ in range(cfg.max_attempts):
        if len(trees) == EXPRESSIONS:
            break
        tree = canonical_tree(ev._random_tree(rng, cfg))
        ev._semantic_valid(tree, cfg)
        identifier = expression_hash(tree)
        attempts.append({"kind": "duplicate_proposal" if identifier in seen else "proposal",
                         "candidate_id": identifier, "generation": 0})
        if identifier not in seen:
            seen.add(identifier)
            trees.append(tree)
    if len(trees) != EXPRESSIONS:
        raise RuntimeError("random grammar exhausted before the fixed expression budget")

    for tree in trees:
        identifier = expression_hash(tree)
        with backtest_category("base_fitness", candidate_id=identifier):
            score, eligible, reasons, _, direction = ev._training_evaluate(tree, train, cfg)
        records.append(ev.Candidate(tree, identifier, score, eligible, reasons, direction))
        attempts.append({"kind": "evaluated", "candidate_id": identifier, "generation": 0, "status": "complete"})
    checked = []
    for candidate in sorted(records, key=ev._cost_key):
        tree, identifier, direction = candidate.tree, candidate.expression_id, candidate.direction
        diag = train.fitness_diagnostics[identifier]
        diag["lineage"] = {"expression_hash": identifier, "generation": 0, "origin": "random_control"}
        if candidate.eligible and current_budget().can_afford(
                2 * len(neighboring_trees(tree, cfg.parameter_perturbation))):
            with backtest_category("parameter_neighbors", candidate_id=identifier):
                evidence = cf.training_parameter_stability(tree, direction, train, cfg, diag["scoring_period"])
            score, eligible, reasons = cf.parameter_admission(
                candidate.score, candidate.eligible, candidate.reasons, evidence, cfg)
            diag["training_parameter_stability"] = evidence
            diag.update(score=list(score), reasons=list(reasons))
            checked.append(replace(candidate, score=score, eligible=eligible, reasons=reasons))
        elif candidate.eligible:
            diag["parameter_check_budget_deferred"] = True
    cap = POPULATION - min(POPULATION - 1, max(1, int(np.ceil(POPULATION * cfg.exploration_fraction))))
    survivors, _ = select_quality_diverse(checked, cap, train.selection_evidence, {}, cfg,
                                           diagnostics=train.fitness_diagnostics)
    return ev.SearchResult(tuple(survivors), (), len(records), fitness_diagnostics=train.fitness_diagnostics,
                           attempt_events=tuple(attempts))


def train_arm(train, cfg, arm, out):
    observed, calls, trees, tournaments = {}, Counter(), {}, []
    original_eval, original_backtest, original_select, original_variation = (
        ev._training_evaluate, cf.run_backtest, ev.parent_tournament_winner, ev._variation)
    original_quarters, original_random = cf.parent_quarter_sharpes, ev._random_tree
    timers = Counter()
    current_draws = []
    children = []
    generations = []
    random_proposals = []

    def progress(log):
        generations.append(dict(log))

    def observe(tree, data, config_):
        key = expression_hash(tree)
        trees[key] = tree
        observed[key] = observed.get(key, 0) + 1
        return original_eval(tree, data, config_)

    def account(*args, **kwargs):
        budget = current_budget()
        calls[budget.category if budget is not None else "stage"] += 1
        return original_backtest(*args, **kwargs)

    def choose(contenders, evidence, enabled, legacy):
        mark = perf_counter()
        selected = original_select(contenders, evidence, enabled, legacy)
        timers["tournament_s"] += perf_counter() - mark
        options = {c.expression_id: family(c.tree) for c in contenders if c.eligible}
        event = {"generation": len(generations), "contenders": [c.expression_id for c in contenders],
                 "options": options, "legacy": legacy.expression_id, "picked": selected.expression_id,
                 "legacy_family": family(legacy.tree), "picked_family": family(selected.tree),
                 "switched": selected.expression_id != legacy.expression_id,
                 "quarter_sharpes": {k: evidence.get(k, {}).get("parent_quarter_sharpes", {}) for k in options},
                 "adjusted_scores": {c.expression_id: c.score for c in contenders}}
        tournaments.append(event)
        current_draws.append(len(tournaments) - 1)
        return selected

    def variation(parent_a, parent_b, *args, **kwargs):
        child = original_variation(parent_a, parent_b, *args, **kwargs)
        children.append({"generation": len(generations), "child": expression_hash(child),
                         "draws": list(current_draws), "drawn_parents": [expression_hash(parent_a), expression_hash(parent_b)]})
        current_draws.clear()
        return child

    def quarter_evidence(*args, **kwargs):
        mark = perf_counter()
        result = original_quarters(*args, **kwargs)
        timers["quarter_evidence_s"] += perf_counter() - mark
        return result

    def random_proposal(*args, **kwargs):
        tree = original_random(*args, **kwargs)
        caller = sys._getframe(1).f_code.co_name
        if caller in {"fill", "_search"}:
            source = "random_fill" if caller == "fill" else "scheduled_immigrant"
            random_proposals.append({"generation": len(generations), "source": source,
                                     "child": expression_hash(canonical_tree(tree))})
        return tree

    started = perf_counter()
    with (accounting_budget(train, ACCOUNTS) as budget,
          patch.object(ev, "_training_evaluate", observe), patch.object(cf, "run_backtest", account),
          patch.object(ev, "parent_tournament_winner", choose), patch.object(ev, "_variation", variation),
          patch.object(ev, "_random_tree", random_proposal),
          patch.object(cf, "parent_quarter_sharpes", quarter_evidence)):
        # _search uses this same budget context as the public search wrapper.
        result = draw_random(train, cfg) if arm == "C" else ev._search(train, cfg, progress_callback=progress)
        budget_report = budget.report()
    elapsed = perf_counter() - started
    if budget_report["used"] != sum(calls.values()) or result.evaluations != sum(observed.values()):
        raise RuntimeError("physical or expression budget mismatch")
    attempted = [row for row in result.attempt_events if row["kind"] == "evaluated"]
    seen = {r["candidate_id"] for r in attempted}
    if seen != set(observed):
        raise RuntimeError("evaluated expressions do not match attempt events")
    kept = {c.expression_id for c in result.candidates if c.eligible}
    lineage = []
    for log in result.generation_log:
        for row in log.get("variation_lineage", []):
            par = [family(trees[k]) for k in row["parents"]]
            lineage.append({**row, "generation": log["generation"], "parent_families": par,
                            "flash_parent": any("flash" in p for p in par)})
    candidate_rows = []
    nominal = {}
    for row in attempted:
        key = row["candidate_id"]
        diag = result.fitness_diagnostics.get(key, {})
        matching = next((r for r in lineage if r["child"] == key and r["generation"] == row["generation"]
                         and r["first_evaluation"]), None)
        random_source = next((r["source"] for r in random_proposals
                              if r["generation"] == row["generation"] and r["child"] == key), None)
        source = ("child" if matching else "random" if arm == "C" else
                  "initial" if row["generation"] == 0 else random_source or "other_immigrant")
        nominal[key] = source
        candidate_rows.append({**row, "source": source, "ast": asdict(trees[key]), "family": family(trees[key]),
                               "retained_eligible": key in kept, "diagnostics": diag})

    def unique_in_generation(g):
        return [r["candidate_id"] for r in attempted if r["generation"] == g]

    if arm != "C" and unique_in_generation(0) != initial_ids():
        raise RuntimeError("GA initial population changed")
    finalists = [c for c in result.candidates if c.eligible]
    nominee = min(finalists, key=ev._cost_key) if finalists else None
    if nominee and not nominee.expression_id in seen:
        raise RuntimeError("nominee missing training provenance")
    flash_draws = sum("flash" in r["picked_family"] for r in tournaments)
    parent_choices = [r for r in tournaments if len(r["options"]) >= 2]
    genetic_new = [r for r in lineage if r["first_evaluation"] and r["ast_changed"]]
    stats = {
        "expressions": len(seen), "attempted_evaluations": len(attempted),
        "evaluator_calls": sum(observed.values()), "parents_drawn": len(tournaments),
        "parent_multi_choices": len(parent_choices), "parent_switches": sum(r["switched"] for r in tournaments),
        "flash_parent_draws": flash_draws, "flash_share_elite_draws": flash_draws / len(tournaments) if tournaments else None,
        "flash_parent_children": sum(r["flash_parent"] for r in genetic_new),
        "genetic_children": len(genetic_new), "flash_ancestry_children_share":
        sum(r["flash_parent"] for r in genetic_new) / len(genetic_new) if genetic_new else None,
        "actual_T_calls": sum(calls.values()), "physical_budget": budget_report,
        "T_call_categories": dict(calls), "retained_eligible": len(kept),
        "search_time_s": elapsed, "selector_time_s": timers["tournament_s"],
        "quarter_evidence_time_s": timers["quarter_evidence_s"], "nominee_source":
        nominal[nominee.expression_id] if nominee else None,
        "nominee": nominee.expression_id if nominee else None,
        "nominee_family": family(nominee.tree) if nominee else None,
        "proposal_events": len(result.attempt_events),
        "evaluated_and_cached_tree_submissions": (sum(l["attempted_trees"] for l in result.generation_log)
                                                  if arm != "C" else sum(r["kind"] != "evaluated" for r in result.attempt_events)),
        "candidate_cache_hits": sum(l["cache_hits"] for l in result.generation_log),
        "random_duplicate_proposals": sum(r["kind"] == "duplicate_proposal" for r in result.attempt_events),
        "formation_rejections": sum(r["kind"] == "formation_rejected" for r in result.attempt_events),
        "by_source": dict(Counter(nominal.values())),
        "random_proposals_by_source": dict(Counter(r["source"] for r in random_proposals)),
        "generations_evaluated": sorted({row["generation"] for row in attempted}),
    }
    write_lines(out / "candidates.jsonl", candidate_rows)
    write_lines(out / "attempts.jsonl", result.attempt_events)
    write_lines(out / "tournaments.jsonl", tournaments)
    write_lines(out / "children.jsonl", children)
    write_lines(out / "lineage.jsonl", lineage)
    write_lines(out / "random_proposals.jsonl", random_proposals)
    write(out / "generations.json", result.generation_log)
    return nominee, stats


def rank_benchmark(frame, candidate):
    values = evaluate_tree(candidate.tree, frame.features, frame.eligible)
    oracle = evaluate_tree(TRUTH, frame.features, frame.eligible)
    directed = (values * candidate.direction).loc[frame.opens.index].rank(axis=1)
    reference = oracle.loc[frame.opens.index].rank(axis=1)
    correlation = directed.corrwith(reference, axis=1)
    return {"rank_correlation": float(correlation.mean()) if correlation.notna().any() else None,
            "matched_days": int(correlation.notna().sum())}


def stage_eval(seed, scenario, strength, nominee, cfg):
    stage_config = replace(cfg, parent_block_rank=False, cross_regime_elites=True)
    calls = Counter()
    phase = "P"
    actual = cf.run_backtest

    def account(*args, **kwargs):
        calls[phase] += 1
        return actual(*args, **kwargs)

    p_stage, v_stage = pilot.PROMOTION, pilot.ACCEPTANCE
    interval = lambda stage, purpose: interval_from_stage(
        stage, hold_days=cfg.hold_days, purpose=purpose, source="synthetic")
    ledger = pilot._ledger([interval(pilot.TRAIN, "search"), interval(p_stage, "elite_promotion")],
                          f"parent_{scenario}_{seed}", seed, stage_config)
    independence = assert_independent(ledger, interval(v_stage, "acceptance"))
    if nominee is None:
        return {"promotion": None, "acceptance": None, "benchmark": None, "accepted": False,
                "true_discovery": False, "T_nominated_true": False,
                "ledger": ledger, "independence": independence, "physical_calls": {}}
    with patch.object(cf, "run_backtest", account):
        p_data = world(seed, scenario, p_stage, strength)
        p = pilot.promotion_decision(nominee, p_data, stage_config)
        if p["trading_net"] is None:
            raise RuntimeError(f"promotion accounting unavailable: {p['reasons']}")
        phase = "V"
        v_data = world(seed, scenario, v_stage, strength)
        m = pilot.metrics_for(nominee, v_data, stage_config)
        outcomes = build_validation_outcomes([nominee], v_data, stage_config,
                                              metrics_by_id={nominee.expression_id: m})
        result = evaluate_acceptance([nominee], outcomes, stage_config, window=v_stage)
    benchmark = None
    equivalent = False
    if scenario == "weak":
        # Fixed, separate, label-free features. No market score selects the
        # threshold or candidate, and the search never receives this panel.
        benchmark = rank_benchmark(world(43800, "null", v_stage, strength), nominee)
        equivalent = (benchmark["rank_correlation"] is not None and
                      benchmark["matched_days"] >= 150 and benchmark["rank_correlation"] >= .97)
    accepted = bool(p["passed"] and result.accepted)
    return {"promotion": p, "acceptance": {"passed": bool(result.accepted),
             "evidence": outcomes[nominee.expression_id],
             "reasons": list(result.rejection_reasons.get(nominee.expression_id, ())),
             "role": "independent_acceptance" if p["passed"] else "diagnostic_T_nominee_blocked_in_P"},
            "accepted": accepted, "T_nominated_true": equivalent, "true_discovery": accepted and equivalent,
            "wrong_acceptance": accepted and not equivalent, "benchmark": benchmark,
            "ledger": ledger, "independence": independence, "physical_calls": dict(calls)}


def run_world(payload, destination, scenario, seed, *, dev=False):
    out = destination / f"{scenario}_{seed}"
    out.mkdir(parents=True, exist_ok=False)
    strength = payload["strength"]
    summary = {"scenario": scenario, "seed": seed, "mode": "T_only_development" if dev else "formal"}
    started = perf_counter()
    try:
        train = world(seed, scenario, pilot.TRAIN, strength)
        summary["T_fingerprint"] = train.fingerprint
        nominees, config_by_arm = {}, {}
        summary["arms"] = {}
        for arm in (payload.get("arms") or ["A", "B", "C"]):
            arm_out = out / arm
            arm_out.mkdir()
            cfg = config(seed, arm)
            config_by_arm[arm] = cfg
            data = replace(train, fitness_diagnostics={}, selection_evidence={}, baseline_evidence={})
            nominee, row = train_arm(data, cfg, arm, arm_out)
            nominees[arm] = nominee
            summary["arms"][arm] = row
        manifest = {}
        for arm, nominee in nominees.items():
            if nominee is None:
                manifest[arm] = None
            else:
                assert nominee.eligible and nominee.direction in (-1, 1)
                assert expression_hash(nominee.tree) == nominee.expression_id
                manifest[arm] = {**asdict(nominee), "origin": summary["arms"][arm]["nominee_source"]}
        write_artifact(out / "T_frozen.json", {"phase": "T", "seed": seed, "scenario": scenario,
                       "design_sha256": payload.get("sha256"), "candidates": manifest,
                       "search_configuration_sha256": payload.get("sha256"), "data_sha256": train.fingerprint},
                       immutable=True)
        if not dev:
            for arm, nominee in nominees.items():
                mark = perf_counter()
                outcome = stage_eval(seed, scenario, strength, nominee, config_by_arm[arm])
                outcome["time_s"] = perf_counter() - mark
                summary["arms"][arm]["future"] = outcome
                write(out / arm / "future.json", outcome)
        summary["status"] = "complete"
    except Exception:
        summary["status"] = "infrastructure_failure"
        summary["error"] = traceback.format_exc()
    summary["wall_s"] = perf_counter() - started
    write(out / "world.json", summary)
    return clean(summary)


def source_hashes():
    paths = ["Genetic_Algorithm/" + name for name in (
        "config.py", "cost_fitness.py", "evolution.py", "selection.py", "temporal.py", "research.py",
        "search_budget.py", "selection_ledger.py", "validation_pipeline.py", "artifacts.py",
        "daily_intraday/evaluator.py", "daily_intraday/expression.py", "daily_intraday/operators.py")]
    paths += ["factor_common/backtest.py", "factor_common/labels.py", "factor_common/funding.py",
              "factor_common/metrics.py", "scripts/ga_pilot_correction.py", str(Path(__file__).relative_to(ROOT))]
    return {name: file_sha256(ROOT / name) for name in paths}


def freeze(out, seeds, jobs):
    path = out / "design.json"
    arm_configs = {arm: asdict(config(0, arm)) for arm in ("A", "B", "C")}
    return write_artifact(path, {"mode": "paired_synthetic_parent_block_rank_v1",
        "sources": source_hashes(), "plan_sha256": file_sha256(out / "PLAN.md"),
        "windows": {k: [str(v.start.date()), str(v.end.date())] for k, v in (
            ("T", pilot.TRAIN), ("P", pilot.PROMOTION), ("V", pilot.ACCEPTANCE))},
        "strength": DEFAULT_STRENGTH, "scenarios": SCENARIOS, "dev_seeds": DEV_SEEDS,
        "formal_seeds": seeds, "jobs": jobs, "arm_configs_seed0": arm_configs,
        "arms": ["A", "B", "C"], "train_cost_call_cap": ACCOUNTS,
        "unique_expr_cap": EXPRESSIONS, "generation_cap": GENERATIONS,
        "discovery_rank_threshold": .97, "discovery_rank_days": 150,
        "meaningful_mechanism_decrease": .10, "weak_noninferiority_margin": .15,
        "thresholds_unchanged_across_arms": True, "uses_market": False}, immutable=True)


def verify(path):
    design = read_verified_manifest(path)
    if design["sources"] != source_hashes() or design["plan_sha256"] != file_sha256(path.parent / "PLAN.md"):
        raise ValueError("formal code or plan differs from design commitment")
    if set(design["formal_seeds"]) & set(DEV_SEEDS) or len(set(design["formal_seeds"])) != len(design["formal_seeds"]):
        raise ValueError("the formal and development seed sets must be distinct")
    return design


def run_batch(payload, out, units, jobs, *, dev=False):
    out.mkdir(parents=True, exist_ok=False)
    started, rows = perf_counter(), []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_world, payload, out, scenario, seed, dev=dev) for scenario, seed in units]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["scenario"], row["seed"], row["status"], round(row["wall_s"], 2), flush=True)
    rows.sort(key=lambda row: (row["scenario"], row["seed"]))
    write_lines(out / "paired_worlds.jsonl", rows)
    write(out / "batch.json", {"wall_s": perf_counter() - started, "complete": sum(
        r["status"] == "complete" for r in rows), "infrastructure_failures": sum(
        r["status"] != "complete" for r in rows), "planned": len(units)})
    return not all(r["status"] == "complete" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    dev = commands.add_parser("dev")
    dev.add_argument("--out", type=Path, required=True)
    dev.add_argument("--scenario", choices=SCENARIOS, default="flash")
    dev.add_argument("--jobs", type=int, default=2)
    dev.add_argument("--arms", default="A,B")
    seal = commands.add_parser("freeze")
    seal.add_argument("--out", type=Path, required=True)
    seal.add_argument("--seeds", type=int, nargs="+", required=True)
    seal.add_argument("--jobs", type=int, required=True)
    for action in ("formal", "replay"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--design", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
        if action == "replay":
            cmd.add_argument("--seed", type=int, required=True)
            cmd.add_argument("--scenario", choices=SCENARIOS, required=True)
    args = parser.parse_args()
    if args.action == "dev":
        return run_batch({"strength": DEFAULT_STRENGTH, "arms": args.arms.split(",")}, args.out,
                         [(args.scenario, seed) for seed in DEV_SEEDS], args.jobs, dev=True)
    if args.action == "freeze":
        freeze(args.out, args.seeds, args.jobs)
        return 0
    design = verify(args.design)
    if args.action == "formal":
        units = [(s, seed) for s in design["scenarios"] for seed in design["formal_seeds"]]
        return run_batch(design, args.out, units, design["jobs"])
    if args.seed not in design["formal_seeds"]:
        raise ValueError("replay seed is not part of the formal batch")
    return run_batch(design, args.out, [(args.scenario, args.seed)], 1)


if __name__ == "__main__":
    raise SystemExit(main())
