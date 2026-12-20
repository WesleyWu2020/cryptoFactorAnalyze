"""Fixed-baseline search followed by independent frozen-bank evidence.

All fold searches finish before any promotion account is examined. Promotion
is pass/reject only; directions, anchors and training rank cannot change.
Historical feature displacement is optional diagnostic evidence, not a gate.
"""
from dataclasses import asdict, replace
from contextlib import nullcontext
import json
from pathlib import Path

import pandas as pd

from .artifacts import read_verified_manifest, write_artifact
from .baselines import fixed_baselines, requires_increment
from .cost_fitness import evaluate_dual_window, regime_context, training_regime_context
from .daily_intraday.evaluator import evaluate_tree
from .daily_intraday.features import stage_fields
from .data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
from .evidence import MEAN_GATE_METHOD, calibrate_evidence_gate, simultaneous_mean_gate
from .evolution import search, _cost_key
from .config import explicit_research_stage_plan
from .walk_forward import (fold_schedule, configured_research_folds, chronological_training_stages,
    _chronological_runtime_hashes, _chronological_source_snapshot, _require_search_history,
    _candidate_commitment, _screen_chronological_candidate, run_chronological_walk_forward)


def _comparison_configs(base, configs):
    """Permit precommitted search and parameter-route ablations; freeze all arms."""
    import re
    from .config import SearchConfig
    if not isinstance(configs, dict) or not configs:
        raise ValueError("comparison needs named search configurations")
    allowed = {"seed", "search_strategy", "search_backtest_budget", "search_evaluation_budget",
               "separate_parameter_evidence", "route_aware_variation_feedback", "behavior_account_search",
               "separate_research_parent_pools", "bounded_pareto_progress", "research_cycle_budget_fraction",
               "scheduled_discovery_continuation", "pair_discovery_budget_fraction", "route_aware_parent_budget",
               "matched_template_prior"}
    fixed = {k: v for k, v in asdict(base).items() if k not in allowed}
    result = {}
    for name, cfg in configs.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", name)
                or not isinstance(cfg, SearchConfig)):
            raise ValueError("invalid comparison configuration identity")
        if {k: v for k, v in asdict(cfg).items() if k not in allowed} != fixed:
            raise ValueError("search comparison must preserve features, grammar, costs and admission gates")
        if not cfg.search_backtest_budget or not cfg.search_evaluation_budget:
            raise ValueError("comparison requires explicit finite search budgets")
        result[name] = cfg
    return result


def run_baseline_protocol(h5, root, config, *, first_outer="2025-07-01", last_outer="2025-12-31",
                          diagnostic_repeats=0, null_seed=1049, smoke=False,
                          search_configs=None, record_training_telemetry=False,
                          stop_after_training=False, total_backtest_limit=None,
                          preparation_backtest_limit=None, share_preparation=True):
    from .research_protocol import arm_configs, block_lags, placebo_data, best_checked_score, displacement_support
    from .incremental import reference_library_snapshot
    from .runtime_snapshot import verify_runtime_snapshot
    from .search_budget import backtest_telemetry, backtest_total_limit
    from .walk_forward import training_source_folds
    if type(record_training_telemetry) is not bool:
        raise TypeError('record_training_telemetry must be boolean')
    if type(stop_after_training) is not bool:
        raise TypeError('stop_after_training must be boolean')
    if total_backtest_limit is not None and (type(total_backtest_limit) is not int or total_backtest_limit < 1):
        raise ValueError('total backtest limit must be a positive integer')
    if preparation_backtest_limit is not None and (
            type(preparation_backtest_limit) is not int or preparation_backtest_limit < 1):
        raise ValueError('preparation backtest limit must be a positive integer')
    if type(share_preparation) is not bool:
        raise TypeError('share_preparation must be boolean')
    if not config.baseline_guided_search or type(diagnostic_repeats) is not int or diagnostic_repeats < 0:
        raise ValueError("invalid baseline protocol configuration")
    configs = arm_configs(config) if search_configs is None else _comparison_configs(config, search_configs)
    folds = configured_research_folds(config, first_outer, last_outer)
    stage_plan = explicit_research_stage_plan(config)
    signal_eligibility = CLOSED_BAR_SIGNAL_ELIGIBILITY if stage_plan else None
    if stop_after_training and (stage_plan is None or diagnostic_repeats):
        raise ValueError('training-only mode requires an explicit calendar and no displaced searches')
    source_folds = training_source_folds(config, folds) if stop_after_training else folds
    if 1 / (config.evidence_bootstrap_repeats + 1) > config.evidence_alpha / len(folds):
        raise ValueError("insufficient bootstrap resolution for the precommitted per-fold alpha")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    runtime = _chronological_runtime_hashes()
    sources = _chronological_source_snapshot(h5, config, source_folds)
    library = reference_library_snapshot(config)
    runtime_root = Path(__file__).resolve().parents[1]
    frozen_runtime = verify_runtime_snapshot(runtime_root)
    input_path = Path(h5).resolve().parent / "snapshot.json"
    frozen_inputs = read_verified_manifest(input_path) if input_path.is_file() else None
    if frozen_inputs and frozen_inputs["snapshot_stats"] != sources:
        raise ValueError("private baseline-protocol inputs changed before commitment")
    plan = write_artifact(root / "experiment.json", {
        "kind": "explicit_calendar_independent_evidence_v1" if stage_plan else "baseline_incremental_independent_evidence_v1",
        "research_stage_plan": asdict(stage_plan) if stage_plan else None,
        **({"signal_eligibility": signal_eligibility} if signal_eligibility else {}),
        "arms": {arm: asdict(cfg) for arm, cfg in configs.items()},
        **({'stop_after_training': True, 'total_backtest_limit_per_task': total_backtest_limit,
            'validation_outcomes_loaded': False} if stop_after_training else {}),
        **({'preparation_backtest_limit_per_task': preparation_backtest_limit,
            'shared_preparation_cache': share_preparation}
           if preparation_backtest_limit is not None or not share_preparation else {}),
        **({'training_telemetry': {'enabled': True, 'protocol': 'training_backtest_telemetry_v1',
                                   'files': 'controls_*/observed_*.telemetry.jsonl; optional placebo logs',
                                   'affects_selection': False}} if record_training_telemetry else {}),
        "folds": [{"train": asdict(chronological_training_stages(t, config)[0]),
                   "promotion": None if stage_plan else asdict(chronological_training_stages(t, config)[1]),
                   "screen": asdict(s), "outer": None if stage_plan else asdict(o),
                   **({"independent": asdict(o)} if stage_plan else {})} for t, s, o in folds],
        "fixed_baselines": {arm: [asdict(t) for t in fixed_baselines(cfg)] for arm, cfg in configs.items()},
        "baseline_selection": "complete training checks; no promotion/screen/outer feedback",
        "increment": "paired standalone 3-day net accounts, not portfolio optimization",
        "evidence": {"method": MEAN_GATE_METHOD, "stage": "independent" if stage_plan else "promotion",
                     "alpha": config.evidence_alpha, "repeats": config.evidence_bootstrap_repeats,
                     "per_fold_alpha": config.evidence_alpha / len(folds),
                     "across_folds": "Bonferroni allocation fixed before prices are loaded",
                     "block_days": config.evidence_block_days, "hac_lags": config.net_hac_lags,
                     "seed": config.evidence_seed, "minimum_daily_improvement": config.baseline_min_daily_improvement,
                     "joint_bank": "all precommitted searches; funded/trading-net plus frozen-anchor differences"},
        "comparison_design": {"custom_search_configs": search_configs is not None,
                              "independent_reference_cache_per_search": search_configs is not None,
                              "immutable_preparation_accounts_shared": (
                                  share_preparation and any(c.behavior_account_search for c in configs.values())
                              ),
                              "adaptive_state_shared": False,
                              "configuration_count": len(configs)},
        **({"certification_capacity": "every training-shortlisted bank entry is tested; frozen_limit is portfolio capacity, not a post-test factor filter",
            "independent_outcome_selection": "none; screening only rejects, no reranking/refill, no outer evaluation"}
           if stage_plan else {}),
        "past_displacement": {"repeats": diagnostic_repeats, "seed": null_seed,
                              "diagnostic_only": True, "affects_admission": False},
        "runtime_hashes": runtime, "source_stats": sources, "reference_library": library,
        "runtime_snapshot_sha256": frozen_runtime["sha256"] if frozen_runtime else None,
        "input_snapshot_sha256": frozen_inputs["sha256"] if frozen_inputs else None,
        "uses_2026": False, "unseen_claim_permitted": False, "smoke_only": smoke}, immutable=True)
    plan_hash = read_verified_manifest(plan)["sha256"]

    def guard():
        if (runtime != _chronological_runtime_hashes()
                or sources != _chronological_source_snapshot(h5, config, source_folds)
                or library != reference_library_snapshot(config)
                or read_verified_manifest(plan)["sha256"] != plan_hash):
            raise ValueError("baseline protocol runtime, inputs, library or plan changed")
        if frozen_runtime and verify_runtime_snapshot(runtime_root) != frozen_runtime:
            raise ValueError("private baseline protocol runtime changed")
        if frozen_inputs and read_verified_manifest(input_path)["sha256"] != frozen_inputs["sha256"]:
            raise ValueError("private baseline protocol input commitment changed")

    def load(stage):
        if stop_after_training and stage != stage_plan.training_stage:
            raise ValueError('training-only protocol cannot load a validation stage')
        guard()
        data = load_stage(h5, stage, config.max_history, stage_fields(config),
                          include_accounting=True, bounded_intraday=True,
                          **({"signal_eligibility": signal_eligibility} if signal_eligibility else {}))
        guard()
        return data

    finished = 0
    total = len(folds) * len(configs) * (diagnostic_repeats + 1)

    def phase(name, fold):
        write_artifact(root / "progress.json", {"phase": name, "fold": fold,
            "finished_searches": finished, "total_searches": total, "plan_sha256": plan_hash})

    (root / "status.txt").write_text("running\n")
    cached, banks, gate_paths, promotion_cache, screening_paths = {}, {}, [], {}, {}
    try:
        if stage_plan:
            from .diagnostic_experiment import training_coverage_plan
            phase("complete_state_coverage_preflight", 0)
            coverage = training_coverage_plan(h5, config, folds)
            write_artifact(root / "training_coverage_plan.json", coverage, immutable=True)
            if not coverage["certification_feasible"] and config.state_coverage_policy == "require_complete":
                raise ValueError("explicit training calendar cannot support complete certification; no search started")
        if not stop_after_training:
            phase("synthetic_evidence_calibration", 0)
            calibration = calibrate_evidence_gate(repeats=config.evidence_bootstrap_repeats,
                block_days=config.evidence_block_days, lags=config.net_hac_lags,
                alpha=config.evidence_alpha / len(folds), seed=config.evidence_seed)
            write_artifact(root / "evidence_calibration.json", calibration, immutable=True)
            if calibration["status"] != "passed":
                raise ValueError("predeclared synthetic evidence calibration failed; do not loosen the market gate")
        # Freeze every training bank before any promotion or outer loader runs.
        for number, (original, _, _) in enumerate(folds, 1):
            train, promotion = chronological_training_stages(original, config)
            folder = root / f"controls_{number:02d}"
            folder.mkdir()
            phase("load_training", number)
            training = load(train)
            _require_search_history(training, config)
            context = ({"thresholds": training_regime_context(training, config)["thresholds"]}
                       if config.cross_regime_elites else None)
            entries = {}
            representative_diagnostics = {}
            shared_training_accounts = {}

            def do_search(panel, cfg, label):
                nonlocal finished
                guard()
                phase(label, number)
                print(f"baseline controls fold {number}: {label}", flush=True)
                def progress(log):
                    write_artifact(root / "progress.json", {"phase": label, "fold": number,
                        "search_phase": log.get("phase", "evolution"),
                        "completed_generations": max(0, log["generation"] + 1),
                        "target_generations": cfg.generations, "evaluations": log["cumulative_evaluations"],
                        "finished_searches": finished, "total_searches": total, "plan_sha256": plan_hash})
                scope = (backtest_telemetry(folder / f'{label}.telemetry.jsonl', arm=label, seed=cfg.seed)
                         if record_training_telemetry else nullcontext())
                with backtest_total_limit(total_backtest_limit, preparation_limit=preparation_backtest_limit), scope as recorder:
                    result = search(panel, cfg, progress_callback=progress)
                if recorder is not None:
                    result = replace(result, research_diagnostics={**result.research_diagnostics,
                        'backtest_budget': {**result.research_diagnostics.get('backtest_budget', {}),
                                            'telemetry': recorder.report()}})
                guard()
                write_artifact(folder / f"{label}.json", {"fingerprint": panel.fingerprint,
                    "evaluations": result.evaluations, "generations": result.generation_log,
                    "research": result.research_diagnostics, "fitness": result.fitness_diagnostics,
                    "best_checked_score": best_checked_score(result),
                    "candidates": [_candidate_commitment(c) for c in result.candidates],
                    "pending_candidates": [_candidate_commitment(c) for c in result.pending_candidates]}, immutable=True)
                finished += 1
                return result

            for arm, cfg in configs.items():
                panel = replace(training, fitness_diagnostics={}, selection_evidence={}, baseline_evidence={},
                                training_account_cache=(shared_training_accounts
                                                        if cfg.behavior_account_search and share_preparation else {}),
                                **({"reference_evidence": {}} if search_configs is not None else {}))
                result = do_search(panel, cfg, "observed_" + arm)
                # Rank and capacity are training-only. No refill after evidence failures.
                from .research import training_order
                selected = tuple(training_order(result.candidates, result.fitness_diagnostics, cfg))[:cfg.validation_limit]
                pending_ids = {c.expression_id for c in result.pending_candidates}
                # Separate capacity: pending never displaces a certified candidate.
                selected = (*selected, *result.pending_candidates[:cfg.pending_state_validation_limit])
                result = replace(result, candidates=tuple(selected))
                cached[(str(train.start.date()), arm)] = (training.fingerprint, result)
                for c in selected:
                    incremental = result.fitness_diagnostics[c.expression_id].get("baseline_incremental", {})
                    anchor = incremental.get("anchor")
                    kind = incremental.get("kind")
                    valid_kinds = {"fixed_baseline", "incremental_child"}
                    if cfg.baseline_comparison_mode == "valid_accounts":
                        valid_kinds.add("independent_discovery")
                    if (kind not in valid_kinds or (kind == "incremental_child" and not anchor)
                            or (kind != "incremental_child" and anchor)):
                        raise ValueError("eligible candidate lacks valid baseline/anchor evidence")
                    key = c.expression_id + ":" + (anchor["expression_id"] if anchor else
                          "cash_discovery" if kind == "independent_discovery" else "baseline")
                    entry = {"candidate": _candidate_commitment(c), "anchor": anchor,
                             "kind": kind, "arms": [arm],
                             "training_certification": "pending_state_profit" if c.expression_id in pending_ids else "certified"}
                    if cfg.separate_parameter_evidence:
                        qualification = result.fitness_diagnostics[c.expression_id].get("qualification")
                        if qualification is None:
                            raise ValueError("candidate lacks frozen training qualification")
                        entry["qualification"] = qualification
                        requires_increment(entry)  # Validate before committing the bank.
                        key += ":" + qualification["route"]
                    if cfg.behavior_account_search:
                        key += ":behavior"
                        identity = result.fitness_diagnostics[c.expression_id].get("behavior_account_id")
                        if not identity:
                            raise ValueError("behavior candidate lacks certified training account identity")
                        entry["behavior_account_id"] = identity
                    representative_diagnostics[key] = result.fitness_diagnostics[c.expression_id]
                    if "comparison_spec" in incremental:
                        entry["comparison_spec"] = incremental["comparison_spec"]
                    if cfg.temporal_state_selection:
                        entry["temporal_state"] = result.fitness_diagnostics[c.expression_id].get("temporal_state", {})
                    if key in entries:
                        if {k: v for k, v in entries[key].items() if k != "arms"} != {k: v for k, v in entry.items() if k != "arms"}:
                            raise ValueError("conflicting frozen-bank candidate")
                        entries[key]["arms"].append(arm)
                    else:
                        entries[key] = entry
                del panel
            if any(cfg.behavior_account_search for cfg in configs.values()):
                from .baselines import deduplicate_behavior_bank
                from .cli import _tree
                from .evolution import Candidate
                original_entries = entries
                entries, aliases = deduplicate_behavior_bank(entries)
                # Replay each arm's own discovered families with the frozen
                # training representative, so promotion and outer use one AST.
                for arm in configs:
                    result_key = (str(train.start.date()), arm)
                    fingerprint, result = cached[result_key]
                    items, diag, vals = {}, dict(result.fitness_diagnostics), dict(result.values_by_id)
                    for key, old in original_entries.items():
                        if arm not in old["arms"]:
                            continue
                        rep = aliases[key]; item = entries[rep]["candidate"]
                        c = Candidate(_tree(item["ast"]), item["expression_id"], tuple(item["score"]),
                                      True, (), item["direction"])
                        items[c.expression_id] = c
                        diag[c.expression_id] = representative_diagnostics[rep]
                        if c.expression_id not in vals:
                            vals[c.expression_id] = {"values": evaluate_tree(c.tree, training.features, training.eligible).loc[training.opens.index]}
                    cached[result_key] = (fingerprint, replace(result, candidates=tuple(items.values()),
                                                              fitness_diagnostics=diag, values_by_id=vals))
            # Optional full displaced searches remain diagnostic, without vetoes.
            for replicate in range(diagnostic_repeats):
                lags = block_lags(training.eligible.index, seed=null_seed + number * 10000 + replicate)
                for arm, cfg in configs.items():
                    panel = placebo_data(training, lags)
                    displacement_support(panel, cfg)
                    do_search(panel, cfg, f"placebo_{replicate + 1:02d}_{arm}")
                    del panel
            bank_path = write_artifact(folder / "candidate_bank.json", {
                "entries": entries, "training_context": context, "training_fingerprint": training.fingerprint,
                "train": asdict(train), "promotion": None if stage_plan else asdict(promotion),
                **({"independent": asdict(promotion), "screen": asdict(stage_plan.screening_stage)} if stage_plan else {}),
                "plan_sha256": plan_hash,
                "ranking_feedback": False, "status": "frozen"}, immutable=True)
            banks[number] = (bank_path, read_verified_manifest(bank_path)["sha256"])
            del training
        if stop_after_training:
            guard()
            for path, expected in banks.values():
                if read_verified_manifest(path)['sha256'] != expected:
                    raise ValueError('training bank changed before training-only stop')
            output = write_artifact(root / 'summary.json', {
                'kind': 'frozen_training_only_telemetry_v1', 'status': 'training_complete',
                'plan_sha256': plan_hash, 'banks': {str(p): h for p, h in banks.values()},
                'searches_completed': finished, 'total_searches': total,
                'stop_after_training': True, 'validation_outcomes_loaded': False,
                'final_evidence_calibration': 'not executed: no final test in training-only mode',
                'uses_2026': False, 'automatic_export_or_admission': False,
            }, immutable=True)
            (root / 'status.txt').write_text('training_complete\n')
            phase('training_complete', len(folds))
            return output
        # Explicit calendars have one screening quarter, then one joint test.
        # Keep every frozen hypothesis in the test family, even screen failures.
        if stage_plan:
            for number, (_, screening, _) in enumerate(folds, 1):
                path, expected = banks[number]
                bank = read_verified_manifest(path)
                if bank["sha256"] != expected:
                    raise ValueError("training bank changed before screening")
                phase("frozen_bank_screening", number)
                records = {}
                if bank["entries"]:
                    data = load(screening)
                    from .cli import _tree
                    from .evolution import Candidate
                    for key, entry in bank["entries"].items():
                        item = entry["candidate"]
                        candidate = Candidate(_tree(item["ast"]), item["expression_id"],
                                              tuple(item["score"]), direction=item["direction"])
                        records[key] = _screen_chronological_candidate(
                            candidate, data, config, bank["training_context"])
                    fingerprint = data.fingerprint
                    del data
                else:
                    fingerprint = None
                guard()
                if read_verified_manifest(path)["sha256"] != expected:
                    raise ValueError("training bank changed during screening")
                screen_path = write_artifact(path.parent / "screening.json", {
                    "bank_sha256": expected, "stage": asdict(screening), "records": records,
                    "fingerprint": fingerprint, "status": "complete" if records else "no_candidates",
                    "ranking_feedback": False, "refill_permitted": False,
                    "joint_hypothesis_family": "all original training-bank entries, including screening failures",
                    "uses_2026": False}, immutable=True)
                screening_paths[number] = (screen_path, read_verified_manifest(screen_path)["sha256"])
        # Joint promotion evidence for legacy runs; the sole final test for explicit calendars.
        from .cli import _tree
        from .evolution import Candidate
        for number, (original, _, _) in enumerate(folds, 1):
            _, promotion = chronological_training_stages(original, config)
            folder = root / f"controls_{number:02d}"
            path, expected = banks[number]
            bank = read_verified_manifest(path)
            if bank["sha256"] != expected:
                raise ValueError("training bank changed before promotion")
            hypothesis_count = sum(4 if requires_increment(entry) else 2 for entry in bank["entries"].values())
            if hypothesis_count:
                phase("frozen_bank_sensitivity", number)
                sensitivity = calibrate_evidence_gate(repeats=config.evidence_bootstrap_repeats,
                    block_days=config.evidence_block_days, lags=config.net_hac_lags,
                    alpha=config.evidence_alpha / len(folds), seed=config.evidence_seed,
                    accounts_count=hypothesis_count, require_strong_control=False)
                write_artifact(folder / "bank_evidence_calibration.json", {
                    **sensitivity, "bank_sha256": expected, "uses_promotion_outcomes": False,
                    "weak_power_does_not_loosen_admission": True}, immutable=True)
                if sensitivity["status"] != "passed":
                    raise ValueError("frozen-bank synthetic null calibration failed")
            phase("independent_final_evidence" if stage_plan else "independent_promotion_evidence", number)
            screening_artifact = read_verified_manifest(screening_paths[number][0]) if stage_plan else None
            if stage_plan and screening_artifact["sha256"] != screening_paths[number][1]:
                raise ValueError("frozen screening changed before independent test")
            if screening_artifact and screening_artifact["bank_sha256"] != expected:
                raise ValueError("screening does not match frozen training bank")
            data = load(promotion) if bank["entries"] or not stage_plan else None
            if stage_plan and read_verified_manifest(screening_paths[number][0])["sha256"] != screening_paths[number][1]:
                raise ValueError("frozen screening changed during independent load")
            account_cache, accounts, minimums, full_records = {}, {}, {}, {}

            def account(item):
                key = (item["expression_id"], item["direction"])
                if key not in account_cache:
                    values = evaluate_tree(_tree(item["ast"]), data.features, data.eligible).loc[data.opens.index]
                    account_cache[key] = evaluate_dual_window(values, data, config, item["direction"],
                                                              promotion.start, promotion.end)
                return account_cache[key]

            for key, entry in bank["entries"].items():
                item = entry["candidate"]
                c = Candidate(_tree(item["ast"]), item["expression_id"], tuple(item["score"]), direction=item["direction"])
                full_records[key] = _screen_chronological_candidate(c, data, config, bank["training_context"])
                dual = account(item)
                for scenario in ("all_costs", "trading_net"):
                    name = key + ":" + scenario
                    accounts[name] = dual[scenario]["returns"]
                    if requires_increment(entry):
                        base = account(entry["anchor"])[scenario]["returns"]
                        if not base.index.equals(accounts[name].index):
                            raise ValueError("promotion child and anchor account dates differ")
                        accounts[name + ":increment"] = accounts[name] - base
                        minimums[name + ":increment"] = config.baseline_min_daily_improvement
            joint = simultaneous_mean_gate(accounts, minimums=minimums,
                repeats=config.evidence_bootstrap_repeats, block_days=config.evidence_block_days,
                lags=config.net_hac_lags, alpha=config.evidence_alpha / len(folds),
                seed=config.evidence_seed + number, min_days=config.min_quarter_days)
            if search_configs is not None:
                joint["multiple_comparisons_scope"] = (
                    "all original training-bank hypotheses across every strategy, seed and budget; includes screening failures; sole independent test"
                    if stage_plan else "all frozen hypotheses across all precommitted strategies, seeds and budgets in this promotion fold")
            records = {}
            for key, entry in bank["entries"].items():
                record = full_records[key]
                names = [key + ":" + scenario + suffix
                         for scenario in ("all_costs", "trading_net")
                         for suffix in (("", ":increment") if requires_increment(entry) else ("",))]
                evidence = {name: joint["records"][name] for name in names}
                passed = all(value["passed"] for value in evidence.values()) and bool(evidence)
                reasons = list(record["reasons"])
                if stage_plan and screening_artifact["records"][key]["status"] != "accepted":
                    reasons.append("precommitted screening quarter rejected candidate")
                if not passed:
                    reasons.append("independent joint net/delta evidence fails")
                if smoke:
                    reasons.append("smoke run cannot admit factors")
                record.update(independent_evidence={"passed": passed, "hypotheses": evidence,
                    "candidate_bank_sha256": expected, "anchor": entry["anchor"], "ranking_feedback": False,
                    "qualification": entry.get("qualification"), "increment_required": requires_increment(entry)},
                    business_status=record["status"],
                    status="rejected" if reasons else "accepted", reasons=reasons)
                records[key] = record
            if accounts:
                pd.DataFrame(accounts).to_csv(folder / ("independent_account_returns.csv" if stage_plan else "promotion_account_returns.csv"))
            guard()
            if read_verified_manifest(path)["sha256"] != expected:
                raise ValueError("training bank changed while evaluating promotion")
            if stage_plan and read_verified_manifest(screening_paths[number][0])["sha256"] != screening_paths[number][1]:
                raise ValueError("frozen screening changed during independent test")
            gate_path = write_artifact(folder / "independent_gate.json", {
                "bank_sha256": expected, "promotion_fingerprint": data.fingerprint if data else None,
                "accounting_fingerprint": data.audit["accounting_fingerprint"] if data else None,
                **({"stage_role": "sole_independent_test", "stage": asdict(promotion),
                    "screening_sha256": screening_artifact["sha256"], "outer_evaluation_performed": False}
                   if stage_plan else {}),
                "joint_test": joint, "records": records, "status": "complete",
                "smoke_only": smoke, "uses_2026": False, "ranking_feedback": False}, immutable=True)
            gate_paths.append(gate_path)
            promotion_cache[str(promotion.start.date())] = (number, data.fingerprint if data else None, records, bank["entries"])
            del data, account_cache, accounts
        commitments = write_artifact(root / "gates_commitment.json", {
            "plan_sha256": plan_hash, "banks": {str(p): h for p, h in banks.values()},
            "gates": {str(p): read_verified_manifest(p)["sha256"] for p in gate_paths},
            **({"screenings": {str(p): h for p, h in screening_paths.values()}}
               if stage_plan else {}),
            "calibration_sha256": read_verified_manifest(root / "evidence_calibration.json")["sha256"],
            "uses_2026": False}, immutable=True)

        def verify_commitments():
            guard()
            committed = read_verified_manifest(commitments)
            for label in ("banks", "gates", *(["screenings"] if stage_plan else [])):
                for path, expected in committed[label].items():
                    if read_verified_manifest(path)["sha256"] != expected:
                        raise ValueError("frozen independent evidence commitment changed")

        if stage_plan:
            verify_commitments()
            arms = {}
            for arm in configs:
                arm_entries, accepted, rejected = {}, {}, {}
                for number, (bank_path, expected) in banks.items():
                    bank = read_verified_manifest(bank_path)
                    gate = read_verified_manifest(gate_paths[number - 1])
                    for key, entry in bank["entries"].items():
                        if arm not in entry["arms"]:
                            continue
                        arm_entries[key] = entry["candidate"]
                        record = gate["records"][key]
                        (accepted if record["status"] == "accepted" else rejected)[key] = record
                artifact = write_artifact(root / ("arm_" + arm) / "summary.json", {
                    "kind": "single_independent_test", "status": "complete", "passed": bool(accepted),
                    "frozen_candidates": arm_entries, "certified_candidates": {
                        k: arm_entries[k] for k in accepted}, "records": {**accepted, **rejected},
                    "shortlist_count": len(arm_entries), "selected_count": len(accepted),
                    "candidate_order": "frozen from training; no independent-outcome ranking or refill",
                    "outer_evaluation_performed": False, "uses_2026": False,
                    "unseen_claim_permitted": False, "gates_commitment": str(commitments)}, immutable=True)
                arms[arm] = {"summary": str(artifact), "passed": bool(accepted),
                             "shortlist_count": len(arm_entries), "selected_count": len(accepted)}
            verify_commitments()
            output = write_artifact(root / "summary.json", {
                "kind": "explicit_calendar_independent_evidence_v1", "status": "complete",
                "research_stage_plan": asdict(stage_plan), "arms": arms,
                "gate_files": [str(p) for p in gate_paths], "plan_sha256": plan_hash,
                "gates_commitment": str(commitments), "outer_evaluation_performed": False,
                "calibration": str(root / "evidence_calibration.json"),
                "uses_2026": False, "unseen_claim_permitted": False, "smoke_only": smoke}, immutable=True)
            (root / "status.txt").write_text("complete\n")
            phase("complete", len(folds))
            return output
        results = {}
        for arm, cfg in configs.items():
            phase("quarterly_evaluation:" + arm, 0)
            def retrieve(data, requested, arm=arm):
                verify_commitments()
                fingerprint, result = cached[(str(data.stage.start.date()), arm)]
                if requested != configs[arm] or data.fingerprint != fingerprint:
                    raise ValueError("training result differs from committed search")
                return result
            def assess(c, data, requested, context, arm=arm):
                verify_commitments()
                number, fingerprint, records, entries = promotion_cache[str(data.stage.start.date())]
                if requested != configs[arm] or data.fingerprint != fingerprint:
                    raise ValueError("independent evidence differs from promotion inputs")
                matching = [key for key, entry in entries.items()
                            if arm in entry["arms"] and entry["candidate"]["expression_id"] == c.expression_id]
                if len(matching) != 1 or json.dumps(entries[matching[0]]["candidate"], sort_keys=True) != json.dumps(
                        _candidate_commitment(c), sort_keys=True):
                    raise ValueError("promotion candidate is not in the frozen joint bank")
                return dict(records[matching[0]])
            results[arm] = run_chronological_walk_forward(h5, root / ("arm_" + arm), cfg,
                first_test_start=first_outer, last_test_end=last_outer, search_runner=retrieve,
                promotion_assessor=assess, research_commitment=commitments)
        guard()
        summaries = {arm: read_verified_manifest(r["artifact"]) for arm, r in results.items()}
        output = write_artifact(root / "summary.json", {"status": "complete", "uses_2026": False,
            "kind": "baseline_incremental_independent_evidence_v1", "unseen_claim_permitted": False,
            "smoke_only": smoke, "plan_sha256": plan_hash,
            "arms": {arm: {"summary": results[arm]["artifact"], "passed": s["passed"],
                "all_costs_portfolio": s["all_costs_portfolio"],
                "folds": [{k: f[k] for k in ("shortlist_count", "promotion_count", "selected_count")} for f in s["folds"]]}
                for arm, s in summaries.items()}, "gate_files": [str(p) for p in gate_paths],
            "calibration": str(root / "evidence_calibration.json"),
            "past_displacement_is_diagnostic_only": True}, immutable=True)
        (root / "status.txt").write_text("complete\n")
        phase("complete", len(folds))
        return output
    except BaseException as exc:
        status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
        write_artifact(root / "failure.json", {"status": status, "error": str(exc),
            "error_type": type(exc).__name__,
            **({"details": exc.details} if hasattr(exc, 'details') else {})}, immutable=True)
        (root / "status.txt").write_text(status + "\n")
        raise
