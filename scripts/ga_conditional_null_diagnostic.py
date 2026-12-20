#!/usr/bin/env python
"""Training attrition and paired, synthetic-only GA validation diagnostics."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import partial
import json
import math
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Genetic_Algorithm import cost_fitness, evolution  # noqa: E402
from Genetic_Algorithm.artifacts import write_artifact  # noqa: E402
from Genetic_Algorithm.daily_intraday.expression import expression_hash  # noqa: E402
from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, make_synthetic_stage  # noqa: E402
from Genetic_Algorithm.provenance import file_sha256  # noqa: E402
from Genetic_Algorithm.selection import trading_similarity  # noqa: E402
from Genetic_Algorithm.selection_ledger import assert_independent, interval_from_stage  # noqa: E402
from Genetic_Algorithm.validation_pipeline import (  # noqa: E402
    EvidenceIncomplete, build_validation_outcomes, evaluate_acceptance,
)
from scripts import ga_pilot_correction as pilot  # noqa: E402

DEV_SEEDS = (3090, 3091)
DEV_STRENGTHS = (.003, .006, .01)
SEEDS = {"A": tuple(range(3100, 3108)), "B": tuple(range(3200, 3208))}
SIGNAL_OPEN_WINDOW = ("2024-01-03", "2024-12-31")
ARMS = ("overlap", "isolated")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def config_for(scenario, seed):
    if scenario == "B":
        return replace(pilot.search_config(seed, initial_trees=(pilot.ORACLE,)), search_evaluation_budget=4)
    config = pilot.search_config(seed, population=12, generations=2, max_attempts=600)
    return replace(config, search_evaluation_budget=24) if scenario == "A" else config


def world(scenario, seed, stage, strength):
    if scenario != "B":
        return pilot.world(seed, stage, 0.)
    spec = SyntheticControlSpec(seed, strength, signal_kind="simple",
                                signal_open_window=SIGNAL_OPEN_WINDOW)
    return make_synthetic_stage(pilot.template(stage), spec)


def observed_search(train, config):
    """Observe real calls and failed expressions without changing search decisions."""
    records, account_calls = {}, 0
    base_evaluate = evolution._training_evaluate
    evaluate_window = cost_fitness.evaluate_cost_window
    daily_ic = cost_fitness._daily_ic
    backtest = cost_fitness.run_backtest

    def count_backtest(*args, **kwargs):
        nonlocal account_calls
        account_calls += 1
        return backtest(*args, **kwargs)

    def observe(tree, data, cfg):
        identifier = expression_hash(tree)
        record = records.setdefault(identifier, {"expression_id": identifier, "ast": asdict(tree),
                                                 "invocations": 0, "accounts": {}})
        record["invocations"] += 1

        def capture_account(values, data, config, direction, start, end, **kwargs):
            result = evaluate_window(values, data, config, direction, start, end, **kwargs)
            returns = result[1]
            record["accounts"][str(start.date())] = {
                "metrics": result[0],
                "quarters": {str(q): {
                    "days": len(group), "total_return": float((1 + group).prod() - 1),
                } for q, group in returns.groupby(returns.index.to_period("Q"))},
            }
            return result

        def capture_ic(values, labels):
            daily = daily_ic(values, labels)
            quarter_one = pd.to_datetime(daily.date).dt.quarter == 1
            record["calibration_rank_ic"] = finite(daily.loc[
                quarter_one & (daily.n_pairs >= cfg.min_pairs), "rank_ic"].mean())
            return daily

        try:
            with (patch.object(cost_fitness, "evaluate_cost_window", capture_account),
                  patch.object(cost_fitness, "_daily_ic", capture_ic)):
                score, eligible, reasons, values, direction = base_evaluate(tree, data, cfg)
        except evolution.CandidateInvalidError as exc:
            record.update(base_reasons=[str(exc)], base_eligible=False, evaluator_error=str(exc))
            raise
        record.update(base_score=list(score), base_eligible=eligible, base_reasons=list(reasons),
                      direction=direction)
        return score, eligible, reasons, values, direction

    with (patch.object(evolution, "_training_evaluate", observe),
          patch.object(cost_fitness, "run_backtest", count_backtest)):
        result = evolution.search(train, config)
    attempted = {e["candidate_id"] for e in result.attempt_events if e["kind"] == "evaluated"}
    if attempted != records.keys():
        raise RuntimeError("training observer disagrees with evaluated events")
    kept = {c.expression_id for c in result.candidates}
    for identifier, record in records.items():
        diagnostics = result.fitness_diagnostics.get(identifier, {})
        record["final_reasons"] = list(diagnostics.get("reasons", record["base_reasons"]))
        record["retained"] = identifier in kept
        record["gates"] = gate_values(record, diagnostics, config)
    return result, list(records.values()), account_calls


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def gate_values(record, diagnostics, config):
    """Read actual gates in order, preserving short circuits and available margins."""
    rows = {}
    reasons = record["base_reasons"]

    def add(gate, value=None, threshold=None, operator=">", *, status=None, message=None,
            kind="numeric_below_threshold", evaluated=True):
        value = finite(value)
        if status is None:
            if not evaluated:
                status = "not_evaluated"
            elif value is None:
                status = "evidence_missing"
            else:
                passed = value > threshold if operator == ">" else value >= threshold
                status = "passed" if passed else kind
        rows[gate] = {"gate": gate, "status": status, "actual": value, "threshold": threshold,
                      "operator": operator if threshold is not None else None,
                      "margin": value - threshold if value is not None and threshold is not None else None,
                      "reason": message}

    error = record.get("evaluator_error")
    add("expression_evaluator", status="metric_undefined" if error else "passed", message=error)
    direction_reason = "direction calibration unavailable"
    add("direction_calibration", abs(record["calibration_rank_ic"])
        if record.get("calibration_rank_ic") is not None else None, 0.,
        status=("metric_undefined" if direction_reason in reasons else "passed") if not error
        else "not_evaluated", message=direction_reason if direction_reason in reasons else None)
    counts = diagnostics.get("quarter_valid_days", {})
    add("quarterly_ic_days", min(counts.values(), default=None), config.min_quarter_days, ">=",
        evaluated=not error, kind="coverage_insufficient")
    for key, cut in (("day_coverage", config.min_day_coverage), ("cell_coverage", config.min_cell_coverage)):
        add(key, diagnostics.get(key), cut, ">=", evaluated=not error, kind="coverage_insufficient")

    coverage_ok = all(r["status"] == "passed" for r in rows.values())
    scoring = record["accounts"].get("2024-04-01", {})
    stability = diagnostics.get("continuous_stability") or {}
    account_days = min((q["days"] for q in scoring.get("quarters", {}).values()), default=None)
    account_failure = next((reason for reason in reasons if "accounting" in reason
                            or reason == "all_costs fitness requires bounded funding and quality data"), None)
    add("scoring_account", status="passed" if scoring else
        ("evidence_missing" if coverage_ok else "not_evaluated"),
        message=account_failure)
    add("quarterly_account_days", account_days, config.min_quarter_days, ">=",
        evaluated=bool(scoring), kind="coverage_insufficient")

    concentration_error = "continuous profit concentration is undefined"
    closed = diagnostics.get("scoring_period")
    add("continuous_profit_concentration", stability.get("positive_quarter_profit_concentration"), 0., ">=",
        status="metric_undefined" if concentration_error in reasons else None,
        message=concentration_error if concentration_error in reasons else None,
        evaluated=bool(closed))
    known_reasons = {
        direction_reason, "insufficient quarterly IC coverage", "insufficient signal coverage",
        concentration_error, "insufficient continuous stability quarter days",
        "training all_costs return is not positive",
        "training all_costs Sharpe does not exceed threshold",
        "not a majority of positive all_costs quarters",
        "risk-adjusted all_costs objective is not positive", error, account_failure,
    }
    other = [reason for reason in reasons if reason not in known_reasons]
    add("other_account_or_stability_evidence", status=(
        ("metric_undefined" if any("non-finite" in reason or "undefined" in reason for reason in other)
         else "evidence_missing") if other else ("passed" if closed else "not_evaluated")),
        message=" | ".join(other) or None)
    metrics = scoring.get("metrics", {})
    quarterly_returns = scoring.get("quarters", {})
    add("all_costs_return", metrics.get("total_return"), 0., evaluated=bool(closed))
    add("all_costs_sharpe", metrics.get("sharpe"), config.min_all_costs_sharpe, evaluated=bool(closed))
    add("positive_quarters", sum(q["total_return"] > 0 for q in quarterly_returns.values())
        if quarterly_returns else None, 1.5, evaluated=bool(closed))
    score = record.get("base_score") or (None,)
    add("risk_adjusted_objective", score[0], 0., evaluated=bool(closed))
    parameter = diagnostics.get("training_parameter_stability")
    add("parameter_adjusted_objective", parameter["adjusted_score"][0] if parameter else None,
        0., evaluated=bool(parameter))

    failed = [row for row in rows.values() if row["status"] not in ("not_evaluated", "passed")]
    if bool(failed) == record["base_eligible"] and not (
            record["base_eligible"] and all(r["gate"] == "parameter_adjusted_objective" for r in failed)):
        raise RuntimeError(f"unmapped training result: {record['expression_id']} {reasons}")
    return list(rows.values())


def gate_tables(records):
    names = list(dict.fromkeys(g["gate"] for r in records for g in r["gates"]))
    summary, details = [], []
    for record in records:
        gates = record["gates"]
        failed = [g["gate"] for g in gates if g["status"] not in ("passed", "not_evaluated")]
        unchecked = [g["gate"] for g in gates if g["status"] == "not_evaluated"]
        for gate in gates:
            details.append({"seed": record["seed"], "expression_id": record["expression_id"],
                            **gate, "first_rejection": bool(failed and failed[0] == gate["gate"]),
                            "only_failed_evaluated_gate": failed == [gate["gate"]],
                            "one_gate_short_of_full_pass": failed == [gate["gate"]] and not unchecked})
    for name in names:
        group = [row for row in details if row["gate"] == name]
        statuses = Counter(row["status"] for row in group)
        failures = [row for row in group if row["status"] not in ("passed", "not_evaluated")]
        margins = [row["margin"] for row in failures if row["margin"] is not None]
        shadow = [row["margin"] for row in group if row["status"] == "not_evaluated"
                  and row["margin"] is not None]
        summary.append({
            "gate": name, "unique_evaluated_seed_expression_pairs": len(group),
            "computable": sum(row["actual"] is not None and row["status"] != "not_evaluated"
                              or row["status"] == "passed" for row in group),
            "passed": statuses["passed"], "first_rejection": sum(row["first_rejection"] for row in group),
            "all_failed": len(failures), "coverage_insufficient": statuses["coverage_insufficient"],
            "metric_undefined": statuses["metric_undefined"], "evidence_missing": statuses["evidence_missing"],
            "numeric_below_threshold": statuses["numeric_below_threshold"],
            "not_evaluated": statuses["not_evaluated"],
            "only_failed_evaluated_gate": sum(row["only_failed_evaluated_gate"] for row in group),
            "one_gate_short_of_full_pass": sum(row["one_gate_short_of_full_pass"] for row in group),
            "failed_margin_min": min(margins, default=None),
            "failed_margin_median": float(np.median(margins)) if margins else None,
            "failed_margin_max": max(margins, default=None),
            "unevaluated_with_margin": len(shadow),
            "unevaluated_margin_min": min(shadow, default=None),
            "unevaluated_margin_max": max(shadow, default=None),
        })
    return summary, details


def run_training(scenario, seed, strength):
    config = config_for(scenario, seed)
    train = world(scenario, seed, pilot.TRAIN, strength)
    result, records, calls = observed_search(train, config)
    for record in records:
        record.update(seed=seed, scenario=scenario, strength=strength)
    eligible = [c for c in result.candidates if c.eligible]
    summary = {
        "scenario": scenario, "seed": seed, "strength": strength,
        "train_fingerprint": train.fingerprint,
        "unique_expressions_evaluated": len(records),
        "evaluator_invocations": sum(r["invocations"] for r in records),
        "distinct_expressions_with_base_score": sum(finite((r.get("base_score") or [None])[0])
                                                    is not None for r in records),
        "T_physical_run_backtest_calls": calls,
        "training_eligible": len(eligible),
        "oracle_training_eligible": any(c.expression_id == pilot.ORACLE_ID for c in eligible),
        "eligible_ids": [c.expression_id for c in eligible],
        "attempt_events": list(result.attempt_events),
    }
    return config, train, result, records, eligible, summary


def training_unit(out, scenario, seed, strength):
    _, _, _, records, _, summary = run_training(scenario, seed, strength)
    write_jsonl(out / "training_candidates.jsonl", records)
    return summary


def safe_unit(worker, scenario, seed, strength, out):
    started = time.monotonic()
    unit_dir = out / f"{scenario}_{seed}"
    unit_dir.mkdir(exist_ok=False)
    try:
        row = worker(unit_dir, scenario, seed, strength)
        row["status"] = "complete"
    except Exception as exc:
        row = {"scenario": scenario, "seed": seed, "strength": strength,
               "status": "failed", "error_type": type(exc).__name__,
               "error": str(exc), "traceback": traceback.format_exc(),
               "evidence_error": isinstance(exc, EvidenceIncomplete)}
    row["duration_s"] = round(time.monotonic() - started, 4)
    write_json(unit_dir / "round.json", row)
    return row


def execute(out, units, worker, jobs):
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    call = partial(safe_unit, worker, out=out)
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(call, *unit) for unit in units]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["scenario"], row["seed"], row["status"], row["duration_s"],
                  row.get("error", ""), flush=True)
    rows.sort(key=lambda row: (row["scenario"], row["seed"]))
    write_jsonl(out / "rounds.jsonl", rows)
    write_json(out / "runtime.json", {"workers": jobs, "wall_s": round(time.monotonic() - started, 4),
                                     "finished_utc": datetime.now(timezone.utc).isoformat()})
    return rows


def diagnose(out, jobs):
    units = [("old_null", seed, 0.) for seed in pilot.PAIRED_SEEDS]
    rows = execute(out, units, training_unit, jobs)
    if any(row["status"] != "complete" for row in rows):
        raise RuntimeError("training diagnostic has failed worlds")
    records = [record for scenario, seed, _ in units
               for record in read_jsonl(out / f"{scenario}_{seed}" / "training_candidates.jsonl")]
    summary, details = gate_tables(records)
    write_csv(out / "training_gates.csv", summary)
    write_csv(out / "training_gate_candidates.csv", details)
    write_json(out / "summary.json", {
        "worlds": len(rows), "seed_expression_pairs": len(records),
        "globally_distinct_expressions": len({r["expression_id"] for r in records}),
        "candidate_evaluator_invocations": sum(row["evaluator_invocations"] for row in rows),
        "candidate_base_scores_available": sum(row["distinct_expressions_with_base_score"] for row in rows),
        "physical_backtest_calls": sum(row["T_physical_run_backtest_calls"] for row in rows),
    })


def calibrate(out, jobs):
    for strength in DEV_STRENGTHS:
        rows = execute(out / str(strength), [("B", seed, strength) for seed in DEV_SEEDS],
                       training_unit, jobs)
        if any(row["status"] != "complete" for row in rows):
            raise RuntimeError("T-only calibration has failed worlds")
        if all(row["oracle_training_eligible"] for row in rows):
            write_json(out / "selected.json", {"strength": strength, "dev_seeds": DEV_SEEDS})
            return
    raise RuntimeError("seeded expression failed the predeclared T-only calibration grid")


def formal_unit(out, scenario, seed, strength):
    config, train, result, records, eligible, row = run_training(scenario, seed, strength)
    write_jsonl(out / "training_candidates.jsonl", records)
    if scenario == "A":
        frozen = pilot.weak_eligible_candidates(eligible, pilot.CONDITIONAL_FREEZE)
    else:
        # Stress the known training signal when qualified. Keep the T-only
        # deterministic top candidate when an unrelated formula alone qualifies.
        frozen = sorted(pilot.ranked_candidates(eligible),
                        key=lambda c: c.expression_id != pilot.ORACLE_ID)[:1]
    acceptance_config = replace(config, cross_regime_elites=True)
    evidence = pilot.training_trading_evidence(frozen, train, acceptance_config)
    lineage = pilot.lineage_from(result, frozen)
    evaluated = {r["expression_id"] for r in records}
    manifest_entries = []
    for candidate in frozen:
        identifier = candidate.expression_id
        record = lineage[identifier]
        if (identifier not in evaluated or identifier != expression_hash(candidate.tree)
                or candidate.direction not in (-1, 1) or record["generation"] is None
                or not set(record["parents"]).issubset(evaluated)
                or (record["origin"] in {"mutation", "crossover"} and not record["parents"])):
            raise RuntimeError(f"unverified training lineage for {identifier}")
        files = {}
        for name, frame in zip(("returns", "positions"), evidence[identifier]):
            path = out / f"{identifier}_{name}.parquet"
            if isinstance(frame, pd.Series):
                frame = frame.to_frame()
            frame.to_parquet(path)
            files[name] = {"file": path.name, "sha256": file_sha256(path)}
        manifest_entries.append({"expression_id": identifier, "direction": candidate.direction,
                                 "score": list(candidate.score), "ast": asdict(candidate.tree),
                                 "lineage": record, "training_trading_evidence": files})
    comparisons = [
        {"ids": [left.expression_id, right.expression_id],
         **trading_similarity(*[evidence[c.expression_id][0] for c in (left, right)],
                              *[evidence[c.expression_id][1] for c in (left, right)], acceptance_config)}
        for i, left in enumerate(frozen) for right in frozen[i + 1:]
    ]
    write_artifact(out / "frozen_candidates.json", {
        "seed": seed, "scenario": scenario, "train_fingerprint": train.fingerprint,
        "candidates": manifest_entries, "training_similarity": comparisons,
    }, immutable=True)

    # Register the promotion window before reading any post-training return.
    # Isolated runs can skip V generation when P rejects the whole shortlist.
    row["frozen_ids"] = [c.expression_id for c in frozen]
    row["additional_T_dedup_ledger_calls"] = len(frozen)
    row["arms"] = {}
    candidate_rows = []
    interval = partial(interval_from_stage, hold_days=config.hold_days)
    validation_interval = interval(pilot.ACCEPTANCE, purpose="acceptance", source="acceptance")
    for arm in ARMS:
        promotion_stage = pilot.ACCEPTANCE if arm == "overlap" else pilot.PROMOTION
        ledger = pilot._ledger([
            interval(pilot.TRAIN, purpose="search", source="training"),
            interval(promotion_stage, purpose="elite_promotion", source="promotion_window"),
        ], f"{scenario}_{seed}_{arm}", seed, config)
        independence = assert_independent(ledger, validation_interval, allow_overlap=(arm == "overlap"))
        arm_row, stage_rows = evaluate_arm(
            arm, frozen, scenario, seed, strength, promotion_stage, acceptance_config,
            evidence, independence)
        arm_row["selection_ledger"] = ledger
        row["arms"][arm] = arm_row
        candidate_rows.extend(stage_rows)
        write_jsonl(out / "candidates.jsonl", candidate_rows)
    return row


def evaluate_arm(arm, frozen, scenario, seed, strength, promotion_stage, config, evidence, independence):
    promotion_data = world(scenario, seed, promotion_stage, strength) if frozen else None
    promoted, accepted, rows = [], [], []
    for candidate in frozen:
        decision = pilot.promotion_decision(candidate, promotion_data, config)
        if decision["trading_net"] is None:
            raise EvidenceIncomplete(f"promotion account unavailable: {decision['reasons']}")
        rows.append({"arm": arm, "scenario": scenario, "seed": seed,
                     "expression_id": candidate.expression_id, "direction": candidate.direction,
                     "stage": "promotion", **decision})
        if decision["passed"]:
            promoted.append(candidate)
    if promoted:
        acceptance = (promotion_data if arm == "overlap" else
                      world(scenario, seed, pilot.ACCEPTANCE, strength))
        metrics = {c.expression_id: pilot.metrics_for(c, acceptance, config) for c in promoted}
        outcomes = build_validation_outcomes(promoted, acceptance, config, metrics_by_id=metrics)
        selection = evaluate_acceptance(promoted, outcomes, config,
                                        trading_evidence=evidence, window=pilot.ACCEPTANCE)
        accepted = [c.expression_id for c in selection.accepted]
        for candidate in promoted:
            identifier = candidate.expression_id
            rows.append({"arm": arm, "scenario": scenario, "seed": seed,
                         "expression_id": identifier, "direction": candidate.direction,
                         "stage": "acceptance", "window": pilot.ACCEPTANCE.name,
                         "passed": identifier in accepted,
                         "reasons": list(selection.rejection_reasons.get(identifier, ())),
                         "evidence_role": independence["evidence_role"], "evidence": outcomes[identifier]})
    return {
        "promotion_window": promotion_stage.name,
        "promoted": [c.expression_id for c in promoted], "entered_validation": bool(promoted),
        "accepted": accepted, "independence": independence,
        "window_allows_formal_export": independence["independent"],
        "formal_export_allowed": False, "formal_exports": [],
    }, rows


def summarize_rounds(rows):
    def fraction(numerator, denominator):
        return {"numerator": numerator, "denominator": denominator,
                "rate": numerator / denominator if denominator else None,
                "wilson95": pilot.wilson(numerator, denominator)}

    summary = {}
    for scenario in sorted({row["scenario"] for row in rows}):
        relevant = [row for row in rows if row["scenario"] == scenario]
        complete = [row for row in relevant if row["status"] == "complete"]
        capable = [row for row in complete if row["training_eligible"] > 0]
        item = summary[scenario] = {
            "attempted": len(relevant), "complete": len(complete), "T_qualified": len(capable),
            "infrastructure_failures": [row for row in relevant if row["status"] != "complete"],
            "evaluated": sum(row["unique_expressions_evaluated"] for row in complete),
            "T_qualification_rate": fraction(len(capable), len(complete)),
            "median_world_s": float(np.median([row["duration_s"] for row in complete])) if complete else None,
        }
        for arm in ARMS:
            entered = sum(row["arms"][arm]["entered_validation"] for row in complete)
            accepted = sum(bool(row["arms"][arm]["accepted"]) for row in complete)
            item[arm] = {
                "entered_V": entered, "accepted_in_V": accepted,
                "candidates_entered_V": sum(len(row["arms"][arm]["promoted"]) for row in complete),
                "candidate_acceptances": sum(len(row["arms"][arm]["accepted"]) for row in complete),
                "entire_round_acceptance": fraction(accepted, len(complete)),
                "conditional_on_T": fraction(accepted, len(capable)),
                "conditional_on_V": fraction(accepted, entered),
                "V_arrival_rate": fraction(entered, len(complete)),
                "formal_exports": sum(len(row["arms"][arm]["formal_exports"]) for row in complete),
            }
        for key, denominator_rows in (("paired_all_complete", complete), ("paired_T_qualified", capable)):
            cells = {
                (True, True): "both", (True, False): "overlap_only",
                (False, True): "isolated_only", (False, False): "neither",
            }
            counts = Counter(tuple(bool(row["arms"][arm]["accepted"]) for arm in ARMS)
                             for row in denominator_rows)
            item[key] = {name: counts[flags] for flags, name in cells.items()}
    return summary


def formal(out, units, jobs):
    rows = execute(out, units, formal_unit, jobs)
    write_json(out / "summary.json", summarize_rounds(rows))
    records = []
    for scenario, seed, _ in units:
        path = out / f"{scenario}_{seed}" / "candidates.jsonl"
        if path.exists():
            records.extend(read_jsonl(path))
    write_jsonl(out / "candidates.jsonl", records)


def compare_records(reference, replay, output, *, previous=False, scenario=None, seed=None):
    """Compare decision and numeric leaves exactly, retaining metadata changes separately."""
    comparison, metadata = [], []
    nondeterministic = {"duration_s", "created_at", "created_utc", "finished_utc",
                        "wall_s", "generated_at", "frozen_at", "path"}

    def walk(a, b, path, is_metadata=False):
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for key in sorted(a):
                walk(a[key], b[key], f"{path}/{key}", is_metadata or key in nondeterministic)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for index, (left, right) in enumerate(zip(a, b)):
                walk(left, right, f"{path}/{index}", is_metadata)
        else:
            (metadata if is_metadata else comparison).append(
                {"field": path, "reference": a, "replay": b, "exact_equal": a == b})

    scenarios = ["null_conditional", "positive_control"] if previous else [scenario]
    seed = 3003 if previous else seed

    def select(path, file, wanted):
        rows = [row for row in read_jsonl(path / file)
                if row["scenario"] == wanted and row["seed"] == seed]
        if file == "rounds.jsonl" and (len(rows) != 1 or rows[0]["status"] != "complete"):
            raise RuntimeError(f"missing completed {wanted}/{seed} world at {path}")
        return rows

    for name in scenarios:
        for file in ("rounds.jsonl", "candidates.jsonl"):
            walk(select(reference, file, name), select(replay, file, name), f"{name}/{file}")
        prefix = "runs" if previous else ""
        filenames = ["frozen_candidates.json"]
        if not previous:
            filenames.append("training_candidates.jsonl")
        for file in filenames:
            left, right = [path / prefix / f"{name}_{seed}" / file for path in (reference, replay)]
            decode = read_jsonl if file.endswith("jsonl") else lambda p: json.loads(p.read_text())
            walk(decode(left), decode(right), f"{name}/{file}")
    for field in ["finished_utc", "wall_s", "workers"]:
        runtime_file = "summary.json" if previous else "runtime.json"
        left, right = [json.loads((path / runtime_file).read_text()).get(field)
                       for path in (reference, replay)]
        if left is not None or right is not None:
            walk(left, right, f"runtime/{field}", True)
    metadata.append({"field": "run_root_path", "reference": str(reference),
                     "replay": str(replay), "exact_equal": reference == replay})
    write_jsonl(output / "decision_numeric_reconciliation.jsonl", comparison)
    write_jsonl(output / "non_decision_metadata.jsonl", metadata)
    result = {"seed": seed, "scenarios": scenarios, "compared_items": len(comparison),
              "decision_or_numeric_differences": [row for row in comparison if not row["exact_equal"]],
              "metadata_items": len(metadata)}
    write_json(output / "reconciliation_summary.json", result)
    if result["decision_or_numeric_differences"]:
        raise RuntimeError("same-seed replay differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnose", "calibrate", "formal", "replay", "compare"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--scenario", choices=SEEDS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    if args.mode == "diagnose":
        diagnose(args.out, args.jobs)
    elif args.mode == "calibrate":
        calibrate(args.out, args.jobs)
    elif args.mode == "compare":
        args.out.mkdir(parents=True, exist_ok=False)
        compare_records(args.reference, args.comparison, args.out, previous=args.scenario is None,
                        scenario=args.scenario, seed=args.seed)
    else:
        if not (args.out.parent / "PLAN.md").is_file():
            parser.error("formal and replay require the frozen PLAN.md in the parent directory")
        plan = json.loads((args.out.parent / "design.json").read_text())
        if args.strength != plan["B_strength"] or plan["formal_seeds"] != {
                scenario: list(seeds) for scenario, seeds in SEEDS.items()}:
            parser.error("strength and seeds must match the frozen design")
        if args.mode == "replay":
            if args.scenario is None or args.seed not in SEEDS[args.scenario]:
                parser.error("replay requires a registered formal scenario and seed")
            units = [(args.scenario, args.seed, args.strength if args.scenario == "B" else 0.)]
        else:
            units = [(scenario, seed, args.strength if scenario == "B" else 0.)
                     for scenario, seeds in SEEDS.items() for seed in seeds]
        formal(args.out, units, args.jobs)


if __name__ == "__main__":
    main()
