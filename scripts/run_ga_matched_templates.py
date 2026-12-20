"""Freeze and run a three-arm training-only comparison of a shared template prior."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.baselines import fixed_baselines
from Genetic_Algorithm.baseline_protocol import run_baseline_protocol
from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
from Genetic_Algorithm.cost_fitness import cost_profile
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import required_fields
from Genetic_Algorithm.evolution import expression_hash, matched_template_plan
from Genetic_Algorithm.preparation_reuse_experiment import digest, experiment_config, verify_inputs
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot, verify_runtime_snapshot
from Genetic_Algorithm.source_snapshot import create_snapshot
from Genetic_Algorithm.temporal import calibrate_state_risk
from factor_common.grouping import target_weights
import numpy as np
import pandas as pd
from scripts.run_ga_pair_queue_ab import PREPARATION_CAP, SEARCH_CAP, summarize

ARMS = ("random", "matched_random", "matched_genetic")
KIND = "matched_template_prior_training_v1"
PRIMARY = "distinct positive absolute quality independent accounts per 100 actual search calls"


def configurations(base):
    genetic = replace(base, matched_template_prior=True)
    matched = replace(genetic, search_strategy="random", route_aware_parent_budget=False,
                      scheduled_discovery_continuation=False, research_cycle_budget_fraction=0.)
    random = replace(matched, pair_discovery_budget_fraction=0., matched_template_prior=False)
    return dict(zip(ARMS, (random, matched, genetic), strict=True))


def template_rows(config, fixed_ids):
    return [{"source": source, "expression_id": expression_hash(tree), "ast": asdict(tree)}
            for source, tree in matched_template_plan(config, fixed_ids)]


def inputs_by_name(manifest):
    return {row["path"]: (row["size"], row["sha256"]) for row in manifest["files"]}


def prepare(output, source_inputs):
    base = experiment_config(ROOT)
    stage_plan = base.research_stage_plan
    original_digest = digest(source_inputs / "snapshot.json")
    original = verify_inputs(source_inputs, original_digest)
    arms = configurations(base)
    fixed_ids = sorted(expression_hash(tree) for tree in fixed_baselines(base))
    prior = template_rows(arms["matched_genetic"], fixed_ids)
    if (base.search_backtest_budget != SEARCH_CAP or not base.behavior_account_search
            or {row["source"] for row in prior} != {"pair_discovery", "mechanism_template"}
            or prior != template_rows(arms["matched_random"], fixed_ids)):
        raise ValueError("matched arms must share a finite, identical template prior")

    output.mkdir(parents=True, exist_ok=False)
    h5 = create_snapshot(source_inputs / "crypto_quant.h5", output / "inputs", base,
                         stage_plan.independent_start, stage_plan.independent_end, training_only=True)
    inputs_sha = digest(h5.parent / "snapshot.json")
    inputs = verify_inputs(h5.parent, inputs_sha)
    if inputs_by_name(inputs) != inputs_by_name(original):
        raise ValueError("copied inputs differ from the original frozen bytes")
    driver_paths = (Path(__file__), ROOT / "scripts/run_ga_pair_queue_ab.py")
    design = write_artifact(output / "design.json", {
        "kind": KIND, "order": list(ARMS), "base": asdict(base),
        "arms": {name: asdict(config) for name, config in arms.items()},
        "fixed_baselines": fixed_ids, "template_prior": prior,
        "signal_eligibility": CLOSED_BAR_SIGNAL_ELIGIBILITY,
        "source_inputs": str(source_inputs), "source_inputs_manifest_file_sha256": original_digest,
        "inputs_manifest_file_sha256": inputs_sha,
        "drivers": {p.name: digest(p) for p in driver_paths},
        "budget": {"search_per_arm": SEARCH_CAP, "cold_preparation_per_arm": PREPARATION_CAP,
                   "aggregate": len(ARMS) * (SEARCH_CAP + PREPARATION_CAP)},
        "primary": PRIMARY, "seed": base.seed,
        "stop": "per-arm budget or existing generation, formation and admission stops; no refill or seed replacement",
        "scope": "historical training only through 2025-06-30; no screening, final evidence or export",
        "interpretation": "single seed; matched random vs plain random measures the shared template prior; "
                          "genetic vs matched random compares post-prior evolutionary search policy",
    }, immutable=True)
    runtime = create_runtime_snapshot(ROOT, output / "runtime", design)
    (runtime / "scripts").mkdir()
    for driver in driver_paths:
        dest = runtime / "scripts" / driver.name
        shutil.copyfile(driver, dest)
        dest.chmod(0o444)
    frozen = verify_runtime_snapshot(runtime)
    write_artifact(output / "prepared.json", {
        "kind": KIND, "design_sha256": read_verified_manifest(design)["sha256"],
        "runtime_sha256": frozen["sha256"], "inputs_sha256": inputs["sha256"],
        "input_files": len(inputs["files"]),
    }, immutable=True)
    print(f"Frozen comparison ready: {output}", flush=True)


def source_summary(observed, fixed_ids, events):
    sources = dict(observed["research"]["proposal_sources"])
    physical = Counter()
    for event in events:
        category = event.get("category")
        identifier = event.get("candidate_id")
        if event["event"] != "call_start" or event["phase"] != "search" or not identifier:
            continue
        physical[identifier] += 1
        if category in {"random_control", "pair_discovery", "mechanism_template",
                        "initial_population", "random_exploration", "parent_variation", "mechanism_discovery"}:
            sources.setdefault(identifier, category)
    by_source = {}
    for identifier in (set(sources) | set(observed["fitness"]) | set(physical)) - fixed_ids:
        source = sources.get(identifier, "unattributed")
        row = by_source.setdefault(source, Counter())
        row["proposed_or_evaluated"] += 1
        row["attributed_physical_calls"] += physical[identifier]
        if identifier not in observed["fitness"]:
            continue
        record = observed["fitness"][identifier]
        row["fitness_records"] += 1
        row["rank_aliases"] += int(bool(record.get("rank_alias_of")))
        row["positive_absolute_quality"] += int((record.get("absolute_quality") or 0) > 0)
        row["positive_independent"] += int((record.get("absolute_quality") or 0) > 0
                                           and record.get("qualification", {}).get("route") == "independent")
    return {source: dict(row) for source, row in sorted(by_source.items())}


def cutoff_check(h5, config, fixed_ids):
    templates = matched_template_plan(config, fixed_ids)
    fields = set().union(*(required_fields(tree) for _, tree in templates))
    options = {"bounded_intraday": True, "signal_eligibility": CLOSED_BAR_SIGNAL_ELIGIBILITY}
    cutoff = pd.Timestamp("2024-09-30")
    stage = Stage("template_prior_cutoff", "2024-08-23", "2024-10-04")
    full = load_stage(h5, stage, config.max_history, sorted(fields), **options)
    prefix = load_stage(h5, replace(stage, end=cutoff), config.max_history, sorted(fields), **options)
    kept = prefix.eligible.columns
    extra = full.market_membership.columns.difference(kept)
    if full.market_membership.loc[:cutoff, extra].to_numpy().any():
        raise ValueError("cutoff lost historical PIT members")
    for name in ("market_membership", "eligible"):
        pd.testing.assert_frame_equal(
            getattr(full, name).loc[:cutoff, kept], getattr(prefix, name), check_exact=True,
        )
    profile = cost_profile(config, 1)
    rows = []
    for source, tree in templates:
        left = evaluate_tree(tree, full.features, full.eligible).loc[stage.start:cutoff, kept]
        right = evaluate_tree(tree, prefix.features, prefix.eligible).loc[stage.start:cutoff]
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        left_weights = target_weights(left, profile)["long_short"]
        right_weights = target_weights(right, profile)["long_short"]
        pd.testing.assert_frame_equal(left_weights, right_weights, check_exact=True)
        finite_pairs = int(np.isfinite(right.to_numpy()).sum())
        if not finite_pairs:
            raise ValueError(f"cutoff has no finite template values for {expression_hash(tree)}")
        rows.append({"source": source, "expression_id": expression_hash(tree),
                     "finite_value_pairs": finite_pairs, "nan_masks_equal": True,
                     "factor_max_abs_diff": 0., "target_weight_max_abs_diff": 0.})
    return {"status": "passed", "cutoff": str(cutoff.date()), "templates": rows,
            "market_returns_used": False, "signal_eligibility": CLOSED_BAR_SIGNAL_ELIGIBILITY}


def run(output, session):
    if ROOT != output / "runtime":
        raise ValueError("execute the copied driver from the private runtime")
    design = read_verified_manifest(output / "design.json")
    prepared = read_verified_manifest(output / "prepared.json")
    runtime = verify_runtime_snapshot(ROOT)
    inputs = verify_inputs(output / "inputs", design["inputs_manifest_file_sha256"])
    if (design["kind"] != KIND or design["order"] != list(ARMS)
            or prepared["design_sha256"] != design["sha256"]
            or prepared["runtime_sha256"] != runtime["sha256"]
            or prepared["inputs_sha256"] != inputs["sha256"]
            or runtime["config_sha256"] != digest(output / "design.json")
            or any(digest(ROOT / "scripts" / name) != expected for name, expected in design["drivers"].items())):
        raise ValueError("frozen runtime, design or inputs differ")

    base = SearchConfig(**design["base"])
    arms = {name: SearchConfig(**design["arms"][name]) for name in ARMS}
    stage_plan = base.research_stage_plan
    fixed_ids = set(design["fixed_baselines"])
    if (base.search_backtest_budget != SEARCH_CAP or arms != configurations(base)
            or fixed_ids != {expression_hash(t) for t in fixed_baselines(base)}):
        raise ValueError("unfrozen search configuration or baseline bank")

    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    pointer = Path("/tmp/ga_current_training_latest.json")
    identity = {"kind": KIND, "run_dir": str(output), "tmux_session": session,
                "started_at": started, "design_sha256": design["sha256"],
                "runtime_sha256": runtime["sha256"], "inputs_sha256": inputs["sha256"],
                "exit_code_path": str(output / "exit_code"), "console_log": str(output / "console.log"),
                "progress": str(output / "training/progress.json")}
    write_artifact(output / "started.json", identity, immutable=True)
    write_artifact(pointer, {**identity, "status": "running", "phase": "template_cutoff"})
    try:
        h5 = output / "inputs/crypto_quant.h5"
        write_artifact(output / "cutoff.json", cutoff_check(h5, arms["matched_genetic"], fixed_ids), immutable=True)
        write_artifact(pointer, {**identity, "status": "running", "phase": "synthetic_state_calibration"})
        calibration = calibrate_state_risk(base)
        write_artifact(output / "state_risk_calibration.json", calibration, immutable=True)
        if calibration["status"] != "passed":
            raise ValueError("state risk calibration failed before search")
        write_artifact(pointer, {**identity, "status": "running", "phase": "training"})
        summary_path = run_baseline_protocol(
            h5, output / "training", base, search_configs=arms,
            first_outer=stage_plan.independent_start, last_outer=stage_plan.independent_end,
            record_training_telemetry=True, stop_after_training=True, share_preparation=False,
            preparation_backtest_limit=PREPARATION_CAP, total_backtest_limit=PREPARATION_CAP + SEARCH_CAP,
        )
        summary = read_verified_manifest(summary_path)
        protocol = read_verified_manifest(output / "training/experiment.json")
        if (summary["status"] != "training_complete" or summary["validation_outcomes_loaded"]
                or summary["uses_2026"] or summary["searches_completed"] != len(ARMS)
                or protocol["signal_eligibility"] != design["signal_eligibility"]):
            raise ValueError("training boundary did not close")
        results, priors, fingerprints = {}, {}, set()
        for arm in ARMS:
            path = output / "training/controls_01" / f"observed_{arm}.json"
            observed = read_verified_manifest(path)
            fingerprints.add(observed["fingerprint"])
            events = [json.loads(line) for line in path.with_suffix(".telemetry.jsonl").read_text().splitlines()]
            result = summarize(observed, fixed_ids, events)
            prior = observed["research"].get("matched_template_prior")
            if prior is not None:
                priors[arm] = prior
                expected = [row["expression_id"] for row in design["template_prior"]]
                if prior["proposals"] != design["template_prior"] or prior["evaluated_expression_ids"] != expected:
                    raise ValueError("evaluated template prefix differed from the frozen design")
            result["by_proposal_source"] = source_summary(observed, fixed_ids, events)
            result["observed_sha256"] = observed["sha256"]
            results[arm] = result
        if (set(priors) != {"matched_random", "matched_genetic"} or len(fingerprints) != 1
                or len({row["budget"]["preparation_used"] for row in results.values()}) != 1
                or any(row["budget"]["used"] > SEARCH_CAP or row["budget"]["preparation_used"] > PREPARATION_CAP
                       for row in results.values())):
            raise ValueError("matched arms, input fingerprint or physical budgets did not reconcile")
        verify_inputs(output / "inputs", design["inputs_manifest_file_sha256"])
        verify_runtime_snapshot(ROOT)
        finished = {"status": "training_complete_verified", "exit_code": 0,
                    "finished_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}
        write_artifact(output / "completion.json", {
            **identity, **finished, "arms": results, "primary": PRIMARY,
            "training_summary_sha256": summary["sha256"],
            "matched_prefix_count": len(design["template_prior"]),
            "validation_outcomes_loaded": False, "uses_2026": False,
        }, immutable=True)
        write_artifact(pointer, {**identity, **finished})
    except BaseException as exc:
        failure = {"status": "failed", "exit_code": 1, "error": str(exc), "error_type": type(exc).__name__}
        write_artifact(output / "failure.json", {**identity, **failure}, immutable=True)
        write_artifact(pointer, {**identity, **failure})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-inputs", type=Path)
    parser.add_argument("--session")
    args = parser.parse_args()
    if args.action == "prepare" and args.source_inputs:
        prepare(args.output.resolve(), args.source_inputs.resolve())
    elif args.action == "run" and args.session:
        run(args.output.resolve(), args.session)
    else:
        parser.error("prepare requires --source-inputs; run requires --session")


if __name__ == "__main__":
    main()
