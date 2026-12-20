"""Frozen search diagnostics: causal controls and a pooled multi-seed comparison.

Synthetic worlds diagnose the daily-feature boundary onward. They never enter
the real candidate bank. Every market search finishes before any promotion
prices are read; all strategies/seeds/budgets share the existing joint gate.
"""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from .artifacts import read_verified_manifest, write_artifact
from .config import SearchConfig, Stage, explicit_research_stage_plan
from .daily_intraday.features import stage_fields
from .evolution import Candidate, search
from .walk_forward import (_candidate_commitment, _chronological_source_snapshot,
    chronological_training_stages, fold_schedule, configured_research_folds, _screen_chronological_candidate)


def load_design(path):
    raw = json.loads(Path(path).read_text())
    required = {"base_config", "seeds", "backtest_budgets", "base_evaluation_safety_cap", "search_space", "generations",
                "first_outer", "last_outer", "synthetic"}
    if set(raw) - {"parameter_evidence_ablation", "route_account_ablation", "research_parent_ablation",
                   "prior_synthetic_evidence_sha256", "bounded_progress_ablation", "synthetic_only", "pending_state_ablation", "discovery_comparison", "cold_start_comparison"} != required:
        raise ValueError("unexpected or missing diagnostic experiment settings")
    if type(raw.get("synthetic_only", False)) is not bool:
        raise ValueError("synthetic_only must be boolean")
    if type(raw.get("cold_start_comparison", False)) is not bool:
        raise ValueError("cold_start_comparison must be boolean")
    if raw.get("cold_start_comparison") and (not raw.get("synthetic_only")
            or raw.get("discovery_comparison") or raw.get("pending_state_ablation")):
        raise ValueError("cold-start comparison requires a separate synthetic-only design")
    if type(raw.get("discovery_comparison", False)) is not bool:
        raise ValueError("discovery_comparison must be boolean")
    if raw.get("discovery_comparison") and (not raw.get("synthetic_only") or raw.get("pending_state_ablation")):
        raise ValueError("discovery comparison requires a separate synthetic-only design")
    if type(raw.get("pending_state_ablation", False)) is not bool:
        raise ValueError("pending_state_ablation must be boolean")
    if raw.get("pending_state_ablation") and not raw.get("synthetic_only"):
        raise ValueError("pending state ablation is synthetic-only")
    prior = raw.get("prior_synthetic_evidence_sha256")
    if prior is not None and (not isinstance(prior, str) or len(prior) != 64
                              or any(c not in "0123456789abcdef" for c in prior)):
        raise ValueError("invalid prior synthetic evidence commitment")
    if type(raw.get("parameter_evidence_ablation", False)) is not bool:
        raise ValueError("parameter_evidence_ablation must be boolean")
    if type(raw.get("route_account_ablation", False)) is not bool:
        raise ValueError("route_account_ablation must be boolean")
    if type(raw.get("research_parent_ablation", False)) is not bool:
        raise ValueError("research_parent_ablation must be boolean")
    if type(raw.get("bounded_progress_ablation", False)) is not bool:
        raise ValueError("bounded_progress_ablation must be boolean")
    if sum(bool(raw.get(k)) for k in ("parameter_evidence_ablation", "route_account_ablation",
                                      "research_parent_ablation", "bounded_progress_ablation")) > 1:
        raise ValueError("choose one precommitted ablation design")
    for key in ("seeds", "backtest_budgets"):
        values = raw[key]
        if (not isinstance(values, list) or not values or len(values) != len(set(values))
                or any(type(v) is not int or v < (512 if key == "backtest_budgets" else 0) for v in values)):
            raise ValueError("invalid precommitted seeds or budgets")
    if raw["search_space"] != "mixed" or type(raw["generations"]) is not int or raw["generations"] < 16:
        raise ValueError("comparison uses a fixed mixed grammar and sufficient generation ceiling")
    if (type(raw["base_evaluation_safety_cap"]) is not int
            or raw["base_evaluation_safety_cap"] < 4 * max(raw["backtest_budgets"])):
        raise ValueError("base evaluation safety cap must not bind before the real backtest budget")
    if Path(raw["base_config"]).name != raw["base_config"]:
        raise ValueError("base config must be a bundled configuration filename")
    base_path = Path(__file__).parent / "configs" / raw["base_config"]
    base = SearchConfig(**json.loads(base_path.read_text()))
    base = replace(base, search_space="mixed", generations=raw["generations"],
                   require_intraday_feature=False, intraday_sampling_probability=.5)
    if (base.hold_days != 3 or base.reference_factor != "GP_Factor"
            or base.return_correlation_limit != .6 or base.initial_trees
            or base.evaluate_candidate is not None or not base.baseline_guided_search):
        raise ValueError("expected current frozen 3-day GP_Factor configuration")
    synth = raw["synthetic"]
    if (set(synth) - {"state_schedule", "seed_counts_by_strength", "signal_kinds"} != {"seeds", "strengths", "backtest_budget", "signal_kind"}
            or not isinstance(synth.get("state_schedule", "none"), str)
            or synth.get("state_schedule", "none") not in {"none", "independent_periodic_v1"}
            or not synth["seeds"] or len(synth["seeds"]) != len(set(synth["seeds"]))
            or any(type(v) is not int or v < 0 for v in synth["seeds"])
            or type(synth["backtest_budget"]) is not int or synth["backtest_budget"] < 512
            or synth["signal_kind"] != "interaction"
            or len(synth["strengths"]) != len(set(synth["strengths"]))
            or 0 not in synth["strengths"] or (max(synth["strengths"]) < .01 and not raw.get("pending_state_ablation"))
            or any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= .02
                   for v in synth["strengths"])):
        raise ValueError("invalid fixed synthetic controls")
    kinds = synth.get("signal_kinds")
    if kinds is not None and not ((raw.get("discovery_comparison")
            and kinds == ["interaction", "path_simple", "pure_path_interaction"])
            or (raw.get("cold_start_comparison") and kinds == ["path_simple", "pure_path_interaction"])):
        raise ValueError("discovery comparison uses the frozen simple/additive/pure-interaction controls")
    if raw.get("discovery_comparison") and (not kinds or base.research_cycle_budget_fraction <= 0
            or not base.research_stage_plan):
        raise ValueError("discovery comparison requires enabled research cycles and explicit calendar")
    if raw.get("cold_start_comparison") and (not kinds or not base.research_stage_plan
            or not base.scheduled_discovery_continuation or base.pair_discovery_budget_fraction <= 0):
        raise ValueError("cold-start comparison requires explicit calendar, continuation and pair discovery")
    counts = synth.get("seed_counts_by_strength")
    if counts is not None and (not raw.get("pending_state_ablation") or not isinstance(counts, dict)
            or set(counts) != {str(float(x)) for x in synth["strengths"]}
            or any(type(n) is not int or not 1 <= n <= len(synth["seeds"]) for n in counts.values())):
        raise ValueError("invalid precommitted seed counts")
    if raw.get("pending_state_ablation") and (not base.pending_state_validation_limit
            or not base.research_stage_plan or raw.get("prior_synthetic_evidence_sha256")):
        raise ValueError("paired calibration needs an enabled explicit-calendar base and fresh controls")
    folds = configured_research_folds(base, raw["first_outer"], raw["last_outer"])
    if not explicit_research_stage_plan(base) and (len(folds) != 2 or raw["first_outer"] != "2025-07-01" or raw["last_outer"] != "2025-12-31"):
        raise ValueError("diagnostic market folds must remain the historical 2025 Q3/Q4 design")
    return raw, base


def comparison_configs(base, design):
    """One simple bank and independently budgeted random/genetic searches."""
    configs = {"fixed_baselines": replace(base, search_strategy="baseline", seed=design["seeds"][0],
        pair_discovery_budget_fraction=0.,
        search_backtest_budget=max(design["backtest_budgets"]),
        search_evaluation_budget=design["base_evaluation_safety_cap"])}
    for budget in design["backtest_budgets"]:
        for seed in design["seeds"]:
            for strategy in ("random", "genetic"):
                configs[f"{strategy}_s{seed}_b{budget}"] = replace(base, search_strategy=strategy,
                    pair_discovery_budget_fraction=base.pair_discovery_budget_fraction if strategy == "genetic" else 0.,
                    seed=seed, search_backtest_budget=budget,
                    search_evaluation_budget=design["base_evaluation_safety_cap"])
                if design.get("bounded_progress_ablation"):
                    if not base.bounded_pareto_progress or not explicit_research_stage_plan(base):
                        raise ValueError("progress ablation requires bounded feedback and an explicit frozen calendar")
                    if strategy == "genetic":
                        configs[f"genetic_s{seed}_b{budget}_legacy_progress"] = replace(
                            configs[f"{strategy}_s{seed}_b{budget}"], bounded_pareto_progress=False)
                if design.get("research_parent_ablation"):
                    if not (base.complete_state_coverage_preflight and base.separate_research_parent_pools):
                        raise ValueError("parent ablation requires complete preflight and separated parent pools")
                    if strategy == "genetic":
                        configs[f"genetic_s{seed}_b{budget}_legacy_parents"] = replace(
                            configs[f"{strategy}_s{seed}_b{budget}"], separate_research_parent_pools=False)
                if design.get("parameter_evidence_ablation"):
                    if base.separate_parameter_evidence or not base.state_evidence_selection:
                        raise ValueError("parameter ablation requires state-corrected base with joint parameters")
                    configs[f"{strategy}_s{seed}_b{budget}_absolute"] = replace(
                        configs[f"{strategy}_s{seed}_b{budget}"], separate_parameter_evidence=True)
                if design.get("route_account_ablation"):
                    if not base.separate_parameter_evidence or base.route_aware_variation_feedback or base.behavior_account_search:
                        raise ValueError("route/account ablation requires absolute-qualification base and disabled new switches")
                    route = replace(configs[f"{strategy}_s{seed}_b{budget}"], route_aware_variation_feedback=True)
                    configs[f"{strategy}_s{seed}_b{budget}_route"] = route
                    configs[f"{strategy}_s{seed}_b{budget}_accounts"] = replace(route, behavior_account_search=True)
    if design.get("route_account_ablation"):
        configs["fixed_complete_accounts"] = replace(configs["fixed_baselines"],
            route_aware_variation_feedback=True, behavior_account_search=True)
    from .baseline_protocol import _comparison_configs
    return _comparison_configs(base, configs)


def training_summary(result):
    """Counts are records within one search, never independent-factor claims."""
    records = result.fitness_diagnostics
    absolute_positive = dual_positive = paired_positive = 0
    quality, platform_quality, increments, platform_increments, time_scores = [], [], [], [], []
    positions, baseline_positions = set(), set()
    for d in records.values():
        q = d.get("exploration_score", [None])[0]
        absolute_positive += int(q is not None and np.isfinite(q) and q > 0)
        if q is not None and np.isfinite(q):
            quality.append(float(q))
            stability = d.get("training_parameter_stability", {})
            neighbor = stability.get("neighbor_absolute_objective_q25")
            if stability.get("all_absolute_neighbors_valid") and neighbor is not None and np.isfinite(neighbor):
                platform_quality.append(min(float(q), float(neighbor)))
        dual = d.get("three_day_accounts", {})
        dual_positive += int(all(dual.get(k, {}).get("total_return", 0) > 0
                                 for k in ("all_costs", "trading_net")))
        paired_positive += int(d.get("baseline_incremental", {}).get("passed", False))
        delta = d.get("baseline_incremental", {}).get("lower_bound")
        if d.get("baseline_incremental", {}).get("kind") == "incremental_child" and delta is not None and np.isfinite(delta):
            increments.append(float(delta))
            stability = d.get("training_parameter_stability", {})
            neighbor = stability.get("neighbor_increment_lower_bound_q25")
            if stability.get("all_neighbor_increments_valid") and neighbor is not None and np.isfinite(neighbor):
                platform_increments.append(min(float(delta), float(neighbor)))
        from .temporal import selection_time_score
        temporal = selection_time_score(d)
        if temporal is not None and np.isfinite(temporal):
            time_scores.append(float(temporal))
        if d.get("position_membership_id"):
            positions.add(d["position_membership_id"])
            if d.get("baseline_incremental", {}).get("kind") == "fixed_baseline":
                baseline_positions.add(d["position_membership_id"])
    outcomes = result.research_diagnostics.get("diagnostic_variation", {}).get("outcomes", [])
    return {"evaluations": result.evaluations, "checked_candidates": len(result.candidates),
        "formula_records": len(records), "positive_absolute_quality_records": absolute_positive,
        "positive_dual_return_records": dual_positive, "paired_pass_records": paired_positive,
        "unique_position_memberships": len(positions),
        "new_position_memberships_beyond_fixed_bank": len(positions - baseline_positions),
        "best_absolute_quality": max(quality, default=None),
        "best_checked_absolute_parameter_platform": max(platform_quality, default=None),
        "best_paired_increment_lower_bound": max(increments, default=None),
        "best_checked_paired_parameter_platform": max(platform_increments, default=None),
        "best_temporal_score": max(time_scores, default=None),
        "complete_incremental_feedback": sum(d.get("status") == "measured" for d in outcomes),
        "complete_absolute_feedback": sum(d.get("status") == "absolute_measured" for d in outcomes),
        "independent_novel_successes": sum(bool(d.get("independent_novel_success")) for d in outcomes),
        "unique_behavior_accounts": len({d["behavior_account_id"] for d in records.values() if d.get("behavior_account_id")}),
        "incremental_successes": sum(bool(d.get("incremental_novel_success")) for d in outcomes),
        "incremental_progress": sum(bool(d.get("progress")) for d in outcomes),
        "state_outcomes": {status: sum(d.get("cross_regime_selection", {}).get("status") == status
                                        for d in records.values())
                           for status in ("passed", "failed", "unverified", "invalid")},
        "qualification_routes": {route: sum(d.get("qualification", {}).get("route") == route
                                             for d in records.values())
                                 for route in ("fixed_baseline", "replacement", "independent")},
        "backtest_budget": result.research_diagnostics.get("backtest_budget"),
        **({"parent_quality_uses": result.research_diagnostics["parent_quality_uses"]}
           if "parent_quality_uses" in result.research_diagnostics else {}),
        **({"parent_pool_policy": result.research_diagnostics["parent_pool_policy"]}
           if "parent_pool_policy" in result.research_diagnostics else {}),
        "scope": "per-search records; formulas, holdings and returns are dependent"}


def _save_search(path, result, config):
    write_artifact(path, {"config": asdict(config), "evaluations": result.evaluations,
        "candidates": [_candidate_commitment(c) for c in result.candidates],
        "pending_candidates": [_candidate_commitment(c) for c in result.pending_candidates],
        "generations": result.generation_log, "fitness": result.fitness_diagnostics,
        "research": result.research_diagnostics, "summary": training_summary(result)}, immutable=True)


def _control_promotion(data, candidates, diagnostics, config, context, *, allow_unqualified_oracle=False, explicit_calendar=False):
    """Use real screening/dual ledgers for a frozen synthetic candidate bank."""
    from .cli import _tree
    from .cost_fitness import evaluate_dual_window
    from .daily_intraday.evaluator import evaluate_tree
    from .evidence import simultaneous_mean_gate
    accounts, records, cache, minimums = {}, {}, {}, {}

    def account(candidate):
        key = candidate.expression_id, candidate.direction
        if key not in cache:
            values = evaluate_tree(candidate.tree, data.features, data.eligible).loc[data.opens.index]
            cache[key] = evaluate_dual_window(values, data, config, candidate.direction,
                                             data.stage.start, data.stage.end)
        return cache[key]

    for c in candidates:
        inc = diagnostics.get(c.expression_id, {}).get("baseline_incremental", {})
        anchor = inc.get("anchor")
        from .baselines import requires_increment
        entry = {"anchor": anchor}
        if config.separate_parameter_evidence:
            qualification = diagnostics.get(c.expression_id, {}).get("qualification")
            if qualification is None:
                if not allow_unqualified_oracle:
                    raise ValueError("candidate lacks frozen training qualification")
                records[c.expression_id] = {
                    "status": "not_tested", "diagnostic_passed": False,
                    "qualification_status": "unavailable_after_training_rejection",
                    "reasons": ["oracle failed training before qualification was frozen"],
                    "training_reasons": list(diagnostics.get(c.expression_id, {}).get("reasons", [])),
                    "independent_evidence": {}}
                continue
            entry["qualification"] = qualification
        requires_increment(entry)  # Validate before any independent prices are assessed.
        records[c.expression_id] = _screen_chronological_candidate(c, data, config, context)
        dual = account(c)
        for scenario in ("all_costs", "trading_net"):
            key = c.expression_id + ":" + scenario
            accounts[key] = dual[scenario]["returns"]
            if requires_increment(entry):
                parent = Candidate(_tree(anchor["ast"]), anchor["expression_id"], (0.,),
                                   direction=anchor["direction"])
                accounts[key + ":increment"] = accounts[key] - account(parent)[scenario]["returns"]
                minimums[key + ":increment"] = config.baseline_min_daily_improvement
    joint = simultaneous_mean_gate(accounts, minimums=minimums, repeats=config.evidence_bootstrap_repeats,
        block_days=config.evidence_block_days, lags=config.net_hac_lags,
        alpha=config.evidence_alpha if (config.pending_state_validation_limit or explicit_calendar) else config.evidence_alpha / 2,
        seed=config.evidence_seed, min_days=config.min_quarter_days)
    for key, record in records.items():
        hypotheses = {k: v for k, v in joint["records"].items() if k.startswith(key + ":")}
        record["independent_evidence"] = hypotheses
        record["diagnostic_passed"] = (record["status"] == "accepted" and bool(hypotheses)
                                       and all(v["passed"] for v in hypotheses.values()))
    return {"records": records, "joint": joint, "synthetic_only": True,
            "business_admission_permitted": False}


def training_coverage_plan(h5, config, folds):
    """Audit the declared training dates without loading candidate returns."""
    from .data import load_stage
    from .cost_fitness import training_regime_context, complete_state_coverage, cost_profile
    records = []
    for number, (original, _, _) in enumerate(folds, 1):
        train, _ = chronological_training_stages(original, config)
        data = load_stage(h5, train, config.max_history, ("close", "quote_volume"),
                          include_accounting=False, bounded_intraday=True)
        context = training_regime_context(data, config)
        start = (train.start.to_period("Q") + 1).start_time
        coverage = complete_state_coverage(context, data.opens.loc[start:].index, config,
                                           profile=cost_profile(config, 1))
        records.append({"fold": number, "stage": asdict(train), "coverage": coverage})
    feasible = all(r["coverage"]["certification_feasible"] for r in records)
    return {"folds": records, "certification_feasible": feasible,
            "policy": config.state_coverage_policy, "candidate_independent": True,
            "uses_2026": False, "uses_candidate_returns": False,
            "classification": "coverage_feasible" if feasible else "research_only",
            "scope": "planned calendar support only; candidate risk and profitability still require measurement"}


def synthetic_control_cases(base, design):
    """One predeclared enumeration for coverage checks and actual searches."""
    from .diagnostic_controls import SyntheticControlSpec
    controls = design["synthetic"]
    cases = []
    for index, seed in enumerate(controls["seeds"]):
        for strength in controls["strengths"]:
            if index >= controls.get("seed_counts_by_strength", {}).get(str(float(strength)), len(controls["seeds"])):
                continue
            for kind in controls.get("signal_kinds", [controls["signal_kind"]]):
                path = kind in {"path_simple", "pure_path_interaction"}
                config = replace(base, search_space="intraday" if path else "daily",
                    intraday_daily_features=base.intraday_daily_features or path, intraday_sampling_probability=1. if path else 0.,
                    symmetric_interaction_templates=bool(design.get("discovery_comparison") or design.get("cold_start_comparison")),
                    feedback_batch_size=1 if design.get("discovery_comparison") or design.get("cold_start_comparison") else base.feedback_batch_size,
                    reference_factor="064185107a8f267e", search_strategy="genetic", seed=seed,
                    search_backtest_budget=controls["backtest_budget"],
                    search_evaluation_budget=design["base_evaluation_safety_cap"])
                spec = SyntheticControlSpec(seed=seed, strength=strength,
                    signal_kind=kind, state_schedule=controls.get("state_schedule", "none"))
                name = f"seed_{seed}_strength_{strength:g}"
                if design.get("cold_start_comparison"):
                    name += "_" + kind
                    for method, strategy, continuation, fraction in (
                            ("random", "random", False, 0.),
                            ("genetic_legacy", "genetic", False, 0.),
                            ("genetic_continuation", "genetic", True, 0.),
                            ("genetic_pairs", "genetic", True, base.pair_discovery_budget_fraction)):
                        cases.append((name + "_" + method, replace(config, search_strategy=strategy,
                            scheduled_discovery_continuation=continuation, pair_discovery_budget_fraction=fraction,
                            research_cycle_budget_fraction=base.research_cycle_budget_fraction if strategy == "genetic" else 0.), spec))
                elif design.get("discovery_comparison"):
                    name += "_" + kind
                    for method, strategy, fraction in (("fixed", "baseline", 0.), ("random", "random", 0.),
                            ("genetic_legacy", "genetic", 0.),
                            ("genetic_cycles", "genetic", base.research_cycle_budget_fraction)):
                        cases.append((name + "_" + method, replace(config, search_strategy=strategy,
                            research_cycle_budget_fraction=fraction), spec))
                elif design.get("pending_state_ablation"):
                    cases.append((name + "_pending_off", replace(config, pending_state_validation_limit=0), spec))
                    cases.append((name + "_pending_on", config, spec))
                else:
                    cases.append((name, config, spec))
    return tuple(cases)


def synthetic_coverage_plan(template, base, design, *, progress_callback=None):
    """Check every frozen world before spending any search backtest budget.

    Only generated features and calendar support are assessed, never oracle
    quality, candidate fitness or search outcomes. Failing cases stay reported.
    """
    from .diagnostic_controls import make_synthetic_stage
    from .cost_fitness import training_regime_context, complete_state_coverage, cost_profile
    records = []
    for name, config, spec in synthetic_control_cases(base, design):
        if progress_callback:
            progress_callback(name, len(records))
        data = make_synthetic_stage(template, spec)
        context = training_regime_context(data, config)
        start = (data.stage.start.to_period("Q") + 1).start_time
        coverage = complete_state_coverage(context, data.opens.loc[start:].index,
                                           config, profile=cost_profile(config, 1))
        records.append({"control": name, "spec": asdict(spec), "config": asdict(config),
            "stage": asdict(data.stage), "control_version": data.audit["control_version"],
            "data_fingerprint": data.fingerprint,
            "accounting_fingerprint": data.audit["accounting_fingerprint"], "coverage": coverage})
    feasible = bool(records) and all(r["coverage"]["certification_feasible"] for r in records)
    return {"controls": records, "control_count": len(records),
        "certification_feasible": feasible, "policy": base.state_coverage_policy,
        "status": "supported" if feasible else "unverified", "candidate_independent": True,
        "search_backtests_started": False, "oracle_performance_assessed": False,
        "selection_by_coverage": False, "uses_2026": False,
        "scope": "all predeclared synthetic worlds; coverage is necessary, not performance certification"}


def verify_synthetic_coverage(data, config, spec, record):
    """The world actually searched must match the pre-search commitment."""
    from .artifacts import _json_safe
    # Stage timestamps use the same JSON representation as immutable artifacts.
    expected = {"spec": asdict(spec), "config": asdict(config), "stage": asdict(data.stage),
        "control_version": data.audit["control_version"], "data_fingerprint": data.fingerprint,
        "accounting_fingerprint": data.audit["accounting_fingerprint"]}
    if any(record.get(key) != _json_safe(value) for key, value in expected.items()):
        raise ValueError("synthetic world/config differs from its frozen coverage preflight")


def run_experiment(h5, root, design_path):
    from .baseline_protocol import run_baseline_protocol
    from .cost_fitness import training_regime_context
    from .data import load_stage
    from .diagnostic_controls import (SyntheticControlSpec, make_synthetic_stage,
                                      cutoff_consistency, evaluate_oracle, oracle_tree)
    from .runtime_snapshot import verify_runtime_snapshot
    from .search_budget import accounting_budget
    design, base = load_design(design_path)
    configs = comparison_configs(base, design)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    runtime_root = Path(__file__).resolve().parents[1]
    runtime = verify_runtime_snapshot(runtime_root)
    if runtime is None:
        raise ValueError("diagnostic suite must run from an independent runtime snapshot")
    inputs = read_verified_manifest(Path(h5).resolve().parent / "snapshot.json")
    folds = configured_research_folds(base, design["first_outer"], design["last_outer"])
    if inputs["snapshot_stats"] != _chronological_source_snapshot(h5, base, folds):
        raise ValueError("diagnostic input snapshot differs from its commitment")
    synthetic_total = len(synthetic_control_cases(base, design))
    plan = write_artifact(root / "experiment.json", {"kind": "causal_controls_and_search_comparison_v1",
        "design": design, "base_config": asdict(base),
        "search_configurations": {k: asdict(v) for k, v in configs.items()},
        "runtime_sha256": runtime["sha256"], "inputs_sha256": inputs["sha256"],
        "market_searches": 0 if design.get("synthetic_only") else len(folds) * len(configs), "synthetic_searches": synthetic_total,
        "market_training_backtest_ceiling": 0 if design.get("synthetic_only") else len(folds) * sum(c.search_backtest_budget for c in configs.values()),
        "synthetic_training_backtest_ceiling": synthetic_total * design["synthetic"]["backtest_budget"],
        "budget_excludes": "separately reported oracle diagnostics and independent promotion/screen/outer ledgers",
        "search_comparison": "same grammar, features, costs; precommitted parameter-route ablation where declared; independent reference-cache charges",
        "parameter_evidence_ablation": design.get("parameter_evidence_ablation", False),
        "route_account_ablation": design.get("route_account_ablation", False),
        "research_parent_ablation": design.get("research_parent_ablation", False),
        "bounded_progress_ablation": design.get("bounded_progress_ablation", False),
        "research_stage_plan": asdict(base.research_stage_plan) if base.research_stage_plan else None,
        "coverage_policy": base.state_coverage_policy,
        "preparation_budget": {"separate_limit_per_account_arm": 4096,
            "extra_ceiling": len(folds) * 4096 * sum(c.behavior_account_search for c in configs.values()),
            "account_variants": "512 additional-search calls plus separately capped preparation; report actual calls and cache hits",
            "comparison_limit": "account variants change baseline coverage and budget scope together; not an equal-total-cost fitness comparison"},
        "candidate_evidence": "one frozen pooled market bank per fold across every strategy, seed and budget",
        "synthetic_scope": "daily-feature input through search, real cost ledgers and independent screening; built-in daily reference replaces the real GP_Factor bank; raw 5-minute aggregation is excluded",
        "uses_2026": False, "unseen_claim_permitted": False,
        "adaptive_changes_after_results": False, "synthetic_candidates_can_enter_market_bank": False}, immutable=True)
    plan_hash = read_verified_manifest(plan)["sha256"]
    (root / "status.txt").write_text("running\n")
    completed, synthetic_results = 0, []
    synthetic_coverage_commitment = None

    def guard():
        if (read_verified_manifest(plan)["sha256"] != plan_hash
                or verify_runtime_snapshot(runtime_root)["sha256"] != runtime["sha256"]
                or inputs["snapshot_stats"] != _chronological_source_snapshot(h5, base, folds)):
            raise ValueError("frozen diagnostic suite changed after commitment")
        if synthetic_coverage_commitment is not None:
            path, expected = synthetic_coverage_commitment
            if read_verified_manifest(path)["sha256"] != expected:
                raise ValueError("frozen synthetic coverage commitment changed")

    def progress(phase, **extra):
        write_artifact(root / "progress.json", {"phase": phase, "completed_synthetic_searches": completed,
            "total_synthetic_searches": synthetic_total, "market_progress": str(root / "market/progress.json"),
            "plan_sha256": plan_hash, **extra})

    try:
        if base.complete_state_coverage_preflight:
            progress("complete_state_coverage_preflight")
            guard()
            coverage = training_coverage_plan(h5, base, folds)
            write_artifact(root / "training_coverage_plan.json", coverage, immutable=True)
            guard()
            if not coverage["certification_feasible"] and base.state_coverage_policy == "require_complete":
                raise ValueError("training calendars cannot support complete certification; "
                                 "see training_coverage_plan.json; no search backtests started")
        if base.state_risk_separation:
            from .temporal import calibrate_state_risk
            progress("state_risk_calibration")
            calibration = calibrate_state_risk(base)
            write_artifact(root / "state_risk_calibration.json", calibration, immutable=True)
            if calibration["status"] != "passed":
                raise ValueError("precommitted training-state calibration failed; market thresholds remain frozen")
        # Loading a training calendar does not inspect promotion outcomes.
        train_stage, promotion_stage = chronological_training_stages(folds[0][0], base)
        progress("load_synthetic_calendar")
        template = load_stage(h5, train_stage, base.max_history, stage_fields(base),
                              include_accounting=True, bounded_intraday=True)
        # Synthetic names/membership are fixed independently of real survivors.
        axes = pd.DataFrame(True, index=template.eligible.index,
                            columns=[f"SYN{i:03d}" for i in range(50)])
        template = replace(template, features={"open": axes.astype(float)}, eligible=axes,
                           quality_eligible=axes.loc[train_stage.start:],
                           opens=axes.loc[train_stage.start:].astype(float))
        synthetic_coverage_records = {}
        if base.complete_state_coverage_preflight:
            guard()
            coverage = synthetic_coverage_plan(template, base, design,
                progress_callback=lambda name, count: progress("synthetic_coverage_preflight",
                    control=name, checked_synthetic_calendars=count))
            path = write_artifact(root / "synthetic_coverage_plan.json", coverage, immutable=True)
            synthetic_coverage_commitment = (path, read_verified_manifest(path)["sha256"])
            guard()
            if not coverage["certification_feasible"] and base.state_coverage_policy == "require_complete":
                raise ValueError("synthetic calendars cannot support complete certification; "
                                 "see synthetic_coverage_plan.json; no search backtests started")
            synthetic_coverage_records = {r["control"]: r for r in read_verified_manifest(path)["controls"]}
        for name, cfg, spec in synthetic_control_cases(base, design):
            guard()
            seed, strength = spec.seed, spec.strength
            folder = root / "synthetic" / name
            folder.mkdir(parents=True)
            data = make_synthetic_stage(template, spec)
            if synthetic_coverage_records:
                verify_synthetic_coverage(data, cfg, spec, synthetic_coverage_records[name])
            cutoff = train_stage.end - pd.Timedelta(days=90)
            causal = cutoff_consistency(template, spec, cutoff)
            if not causal["passed"]:
                raise ValueError("synthetic prefix consistency failed")
            write_artifact(folder / "causality.json", causal, immutable=True)
            guard()
            progress("synthetic_search", control=name)

            def search_progress(log):
                progress("synthetic_search", control=name, generation=log["generation"],
                         evaluations=log["cumulative_evaluations"])

            print(f"synthetic {completed + 1}/{synthetic_total}: {name}", flush=True)
            result = search(data, cfg, progress_callback=search_progress)
            if result.research_diagnostics.get("backtest_budget", {}).get(
                    "calls_by_category", {}).get("fixed_baselines", 0) == 0:
                raise ValueError("synthetic control did not reach real baseline accounting")
            _save_search(folder / "observed.json", result, cfg)
            pending_ids = {c.expression_id for c in result.pending_candidates}
            validation_candidates = (*result.candidates, *result.pending_candidates)
            from .daily_intraday.expression import expression_hash
            oracle_id = expression_hash(oracle_tree(spec))
            oracle_found = oracle_id in result.fitness_diagnostics
            # Oracle is evaluated after the search; it never supplies seeds or feedback.
            oracle = evaluate_oracle(data, cfg)
            write_artifact(folder / "oracle_training.json", oracle, immutable=True)
            oracle_direction = oracle.get("direction")
            oracle_candidate = Candidate(oracle_tree(spec), oracle["expression_id"],
                tuple(oracle.get("score", (0.,))), direction=oracle_direction)
            write_artifact(folder / "frozen_candidates.json", {
                "candidates": [_candidate_commitment(c) for c in validation_candidates],
                "pending_state_ids": sorted(pending_ids),
                "oracle": _candidate_commitment(oracle_candidate),
                "oracle_is_outside_search": True, "business_admission_permitted": False}, immutable=True)
            # Same synthetic world, extended calendar; no real promotion outcomes read.
            dates = pd.date_range(promotion_stage.start - pd.Timedelta(days=base.max_history), promotion_stage.end)
            axes = pd.DataFrame(True, index=dates, columns=template.eligible.columns)
            later_template = replace(template, stage=promotion_stage, eligible=axes,
                features={"open": axes.astype(float)}, quality_eligible=axes.loc[promotion_stage.start:],
                opens=axes.loc[promotion_stage.start:].astype(float))
            later = make_synthetic_stage(later_template, spec)
            context = {"thresholds": training_regime_context(data, cfg)["thresholds"]}
            screening = {}
            if cfg.research_stage_plan and (cfg.pending_state_validation_limit or design.get("pending_state_ablation") or design.get("discovery_comparison") or design.get("cold_start_comparison")):
                screen_stage = cfg.research_stage_plan.screening_stage
                screen_axes = pd.DataFrame(True, index=pd.date_range(
                    screen_stage.start - pd.Timedelta(days=cfg.max_history), screen_stage.end),
                    columns=template.eligible.columns)
                screen_data = make_synthetic_stage(replace(template, stage=screen_stage,
                    eligible=screen_axes, features={"open": screen_axes.astype(float)},
                    quality_eligible=screen_axes.loc[screen_stage.start:],
                    opens=screen_axes.loc[screen_stage.start:].astype(float)), spec)
                # Frozen candidates, no refill; Q3 rejects remain in Q4's family.
                for c in (*validation_candidates, oracle_candidate):
                    screening[c.expression_id] = _screen_chronological_candidate(c, screen_data, cfg, context)
                write_artifact(folder / "screening.json", screening, immutable=True)
            with accounting_budget(later, None, enabled=True) as promotion_budget:
                tested = _control_promotion(later, validation_candidates, result.fitness_diagnostics, cfg, context,
                    explicit_calendar=bool(design.get("pending_state_ablation") or design.get("discovery_comparison") or design.get("cold_start_comparison")))
                oracle_test = _control_promotion(later, (oracle_candidate,),
                {oracle_id: oracle["diagnostics"]}, cfg, context,
                allow_unqualified_oracle=not oracle["admission_checks"]["base_passed"],
                    explicit_calendar=bool(design.get("pending_state_ablation") or design.get("discovery_comparison") or design.get("cold_start_comparison")))
                calls = promotion_budget.used
            for test in (tested, oracle_test):
                for identifier, record in test["records"].items():
                    record["pipeline_passed"] = bool(record["diagnostic_passed"] and
                        (not screening or screening[identifier]["status"] == "accepted"))
            write_artifact(folder / "independent_diagnostics.json", {
                "search": tested, "oracle": oracle_test, "additional_backtest_calls": calls}, immutable=True)
            outcomes = {"pending_state_count": len(pending_ids),
                "pending_state_pipeline_pass_count": sum(
                    tested["records"][i]["pipeline_passed"] for i in pending_ids),
                "search_pipeline_pass_count": sum(r["pipeline_passed"] for r in tested["records"].values()),
                "oracle_pending_state_validation": oracle.get("pending_state_validation", False),
                "oracle_pending_pipeline_passed": bool(oracle.get("pending_state_validation") and
                    oracle_test["records"][oracle_id]["pipeline_passed"]),
                "control": name, "strength": strength, "seed": seed,
                **({"discovery_group": spec.signal_kind + ":" + ("genetic_pairs" if cfg.pair_discovery_budget_fraction
                    else "genetic_continuation" if cfg.scheduled_discovery_continuation else "genetic_legacy"
                    if design.get("cold_start_comparison") and cfg.search_strategy == "genetic" else "fixed" if cfg.search_strategy == "baseline"
                    else "random" if cfg.search_strategy == "random" else "genetic_cycles" if cfg.research_cycle_budget_fraction
                    else "genetic_legacy"),
                    "pipeline_pass_sources": pipeline_pass_sources(result, tested)} if design.get("discovery_comparison") or design.get("cold_start_comparison") else {}),
                **({"pending_arm": "on" if cfg.pending_state_validation_limit else "off"}
                   if design.get("pending_state_ablation") else {}),
                **training_summary(result), "oracle_expression_id": oracle_candidate.expression_id,
                "exact_oracle_evaluated": oracle_found,
                "exact_oracle_retained": any(c.expression_id == oracle_candidate.expression_id for c in result.candidates),
                "oracle_training": oracle,
                "search_independent_pass_count": sum(r["diagnostic_passed"] for r in tested["records"].values()),
                "oracle_independent_passed": oracle_test["records"][oracle_candidate.expression_id]["diagnostic_passed"],
                "oracle_pipeline_passed": bool(oracle["training_admission_passed"] and
                    oracle_test["records"][oracle_candidate.expression_id]["pipeline_passed"])}
            synthetic_results.append(outcomes)
            write_artifact(folder / "summary.json", outcomes, immutable=True)
            completed += 1
            write_artifact(root / "synthetic_summary.json", {"controls": synthetic_results,
                "synthetic_only": True, "small_sample_diagnostic": True,
                "results_change_market_configuration": False,
                "state_validation_calibration": state_validation_calibration(synthetic_results)})
        del template
        guard()
        if design.get("synthetic_only"):
            summary = {"status": "complete", "synthetic_only": True, "uses_2026": False,
                "market_search_started": False, "automatic_market_enablement": False,
                "state_validation_calibration": state_validation_calibration(synthetic_results)}
            write_artifact(root / "summary.json", summary, immutable=True)
            (root / "status.txt").write_text("complete\n")
            progress("complete")
            return root
        progress("market_comparison")
        market = run_baseline_protocol(h5, root / "market", base,
            first_outer=design["first_outer"], last_outer=design["last_outer"],
            diagnostic_repeats=0, search_configs=configs)
        market_report = summarize_market(root / "market")
        write_artifact(root / "market_comparison.json", market_report, immutable=True)
        guard()
        write_artifact(root / "summary.json", {"status": "complete", "experiment_sha256": plan_hash,
            "market_summary": str(market), "comparison": market_report,
            "synthetic_summary": str(root / "synthetic_summary.json"),
            "uses_2026": False, "unseen_claim_permitted": False,
            "coverage_policy": base.state_coverage_policy,
            "configuration_changed_from_results": False}, immutable=True)
        (root / "status.txt").write_text("complete\n")
        progress("complete")
    except Exception as exc:
        (root / "status.txt").write_text("failed\n")
        write_artifact(root / "failure.json", {"error": str(exc), "type": type(exc).__name__,
                                               "completed_synthetic_searches": completed})
        raise
    return root


def summarize_market(root):
    """Report every precommitted run, including zero-candidate outcomes."""
    root = Path(root)
    rows = []
    for path in sorted(root.glob("controls_*/observed_*.json")):
        d = read_verified_manifest(path)
        from types import SimpleNamespace
        summary = training_summary(SimpleNamespace(evaluations=d["evaluations"],
            candidates=d["candidates"], fitness_diagnostics=d["fitness"], research_diagnostics=d["research"]))
        rows.append({"fold": path.parent.name, "configuration": path.stem.removeprefix("observed_"),
                     **summary})
    return {"searches": rows, "all_predeclared_results_reported": True,
            "interpretation": "paired seed/budget diagnostics on previously inspected history; no best-seed success claim",
            "total_training_backtest_calls": sum(r["backtest_budget"].get("actual_calls", r["backtest_budget"]["used"]) for r in rows),
            "total_preparation_cache_hits": sum(r["backtest_budget"].get("certified_cache_hits", 0) for r in rows)}


def pipeline_pass_sources(result, tested):
    """Count training-defined origins and measured behavior, never formula independence."""
    records = [result.fitness_diagnostics[k] for k, v in tested['records'].items() if v.get('pipeline_passed')]
    return {"fixed_baseline_records": sum(r.get('baseline_incremental', {}).get('kind') == 'fixed_baseline' for r in records),
        "nonbaseline_records": sum(r.get('baseline_incremental', {}).get('kind') != 'fixed_baseline' for r in records),
        "measured_position_families": len({r['position_membership_id'] for r in records if r.get('position_membership_id')}),
        "missing_position_identity": sum(not r.get('position_membership_id') for r in records),
        "claim": "within-run identities only; nonbaseline does not itself prove incremental breeding value"}


def state_validation_calibration(controls):
    """Run-level detection, not dependent formula counts; no automatic tuning."""
    import math
    if any("discovery_group" in row for row in controls):
        return {"unit": "whole frozen search run, stratified by world and method",
            "groups": {group: state_validation_calibration([
                {k: v for k, v in row.items() if k != "discovery_group"}
                for row in controls if row.get("discovery_group") == group])
                for group in sorted({row["discovery_group"] for row in controls})},
            "automatic_market_enablement": False,
            "interpretation": "fixed baseline recovery is not attributed to breeding; compare within the same world, seed and budget"}
    if any("pending_arm" in row for row in controls):
        arms = {arm: state_validation_calibration([
            {k: v for k, v in row.items() if k != "pending_arm"}
            for row in controls if row.get("pending_arm") == arm]) for arm in ("off", "on")}
        pairs = {}
        for row in controls:
            pairs.setdefault((row["seed"], row["strength"]), {})[row["pending_arm"]] = row
        discordant = {}
        for strength in sorted({row["strength"] for row in controls}):
            paired = [p for (seed, value), p in pairs.items() if value == strength and set(p) == {"on", "off"}]
            outcome = lambda row: row.get("search_pipeline_pass_count", 0) > 0
            discordant[str(strength)] = {"completed_pairs": len(paired),
                "on_only": sum(outcome(p["on"]) and not outcome(p["off"]) for p in paired),
                "off_only": sum(outcome(p["off"]) and not outcome(p["on"]) for p in paired),
                "training_calls_on": sum(p["on"].get("backtest_budget", {}).get("actual_calls", 0) for p in paired),
                "training_calls_off": sum(p["off"].get("backtest_budget", {}).get("actual_calls", 0) for p in paired)}
        return {"unit": "whole search run; paired by frozen seed and strength", "arms": arms,
            "paired_comparison": discordant, "automatic_market_enablement": False}
    groups = {}
    for strength in sorted({r["strength"] for r in controls}):
        rows = [r for r in controls if r["strength"] == strength]
        successes = sum(r.get("search_pipeline_pass_count", r["search_independent_pass_count"]) > 0 for r in rows)
        n = len(rows); z = 1.959963984540054; rate = successes / n
        denominator = 1 + z*z/n
        center = (rate + z*z/(2*n)) / denominator
        half = z * math.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / denominator
        groups[str(strength)] = {"runs": n, "runs_with_pass": successes,
            "rate": rate, "zero_success_one_sided_95_upper": 1 - .05**(1/n) if successes == 0 else None,
            "wilson_95_interval": [max(0., center-half), min(1., center+half)],
            "pending_candidates": sum(r.get("pending_state_count", 0) for r in rows),
            "pending_pipeline_pass_records": sum(r.get("pending_state_pipeline_pass_count", 0) for r in rows)}
    return {"unit": "whole search run", "by_signal_strength": groups,
        "automatic_market_enablement": False,
        "interpretation": "zero strength measures false discovery; positive strengths measure detection; few seeds cannot certify error control"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", required=True)
    parser.add_argument("--design", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    print(run_experiment(args.h5, args.run_dir, args.design), flush=True)


if __name__ == "__main__":
    main()
