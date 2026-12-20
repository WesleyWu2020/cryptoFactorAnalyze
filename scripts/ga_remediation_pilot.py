#!/usr/bin/env python
"""Paired synthetic pilot for the GA source-level overfitting remediation.

Runs the complete search -> screen -> freeze -> formal-export pipeline on a
causal synthetic world. Two arms differ in exactly one selection decision:

* ``legacy_overlap``: the 2025 validation stage is fed into elite promotion and
  then used for acceptance (the historical, pre-remediation behaviour).
* ``isolated``: elites are promoted on training data only; 2025 is an
  independent acceptance window and the overlap guard is enforced.

Nothing here reads real market data, the 2026 stage or any holdout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Genetic_Algorithm.artifacts import (  # noqa: E402
    _manifest_payload, freeze_candidates, read_verified_manifest, write_artifact,
)
from Genetic_Algorithm.attempts import summarize  # noqa: E402
from Genetic_Algorithm.cli import _all_costs_validation_metrics, _validation_evidence  # noqa: E402
from Genetic_Algorithm.config import STAGES, SearchConfig, Stage  # noqa: E402
from Genetic_Algorithm.cost_fitness import evaluate_cost_window  # noqa: E402
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree  # noqa: E402
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash  # noqa: E402
from Genetic_Algorithm.data import StageData  # noqa: E402
from Genetic_Algorithm.diagnostic_controls import (  # noqa: E402
    SyntheticControlSpec, make_synthetic_stage,
)
from Genetic_Algorithm.evolution import search  # noqa: E402
from Genetic_Algorithm.export import export_factor  # noqa: E402
from Genetic_Algorithm.provenance import build_search_provenance, verify_formal_ingestion  # noqa: E402
from Genetic_Algorithm.selection import select_validation  # noqa: E402
from Genetic_Algorithm.selection_ledger import (  # noqa: E402
    SelectionDataOverlap, assert_independent, build_ledger, interval_from_stage,
)

INSTRUMENTS = 50
PILOT_ORACLE = Node("rank", (Node("rolling_mean", (Node("quote_per_trade"),), window=10),))
PILOT_ORACLE_ID = expression_hash(PILOT_ORACLE)
BASE_SEED = 2000


def search_config(seed: int, *, cross_regime: bool) -> SearchConfig:
    return SearchConfig(
        seed=seed, population=4, generations=1, max_nodes=8, max_attempts=200,
        max_history=60, fitness_mode="all_costs_sharpe", hold_days=3,
        stability_mode="continuous_leave_best_out", layered_elites=True,
        quality_diversity_elites=False, training_parameter_stability=True,
        training_parameter_stability_top_k=1, exploration_fraction=0.3,
        cross_regime_elites=cross_regime,
        training_reference_objective="similarity_only",
        validation_limit=4, frozen_limit=2,
        min_all_costs_sharpe=1.0, min_quarter_days=45,
        min_day_coverage=0.8, min_cell_coverage=0.8,
        correlation_limit=0.95, return_correlation_limit=0.99,
        position_overlap_limit=0.99, min_overlap_days=60,
        initial_trees=() if cross_regime is None else (),
    )


def template(stage: Stage, max_history: int) -> StageData:
    dates = pd.date_range(stage.start - pd.Timedelta(days=max_history), stage.end, name="date")
    columns = pd.Index([f"PILOT{index:02d}USDT" for index in range(INSTRUMENTS)], name="instrument")
    unused = pd.DataFrame(np.nan, index=dates, columns=columns)
    return StageData(stage, {"close": unused}, unused, unused, unused.loc[stage.start:], "axes-only", {})


def config_identity(config: SearchConfig) -> dict:
    payload = {name: value for name, value in config.__dict__.items()
               if name not in {"initial_trees", "evaluate_candidate"}}
    payload["initial_trees"] = [PILOT_ORACLE_ID] if config.initial_trees else []
    return payload


def validation_outcomes(candidates, validation: StageData, config: SearchConfig) -> dict:
    outcomes = {}
    for candidate in candidates:
        values = evaluate_tree(candidate.tree, validation.features, validation.eligible).loc[validation.opens.index]
        metrics, _returns, _positions = evaluate_cost_window(
            values, validation, config, candidate.direction,
            validation.stage.start, validation.stage.end, include_positions=True,
        )
        evidence = _validation_evidence(
            {"tree": candidate.tree, "direction": candidate.direction}, validation, config)
        evidence.update(_all_costs_validation_metrics(metrics))
        outcomes[candidate.expression_id] = evidence
    return outcomes


def lineage_from(result, candidates) -> dict:
    records = {}
    diagnostics = getattr(result, "fitness_diagnostics", None) or {}
    for candidate in candidates:
        line = (diagnostics.get(candidate.expression_id) or {}).get("lineage") or {}
        records[candidate.expression_id] = {
            "expression_hash": candidate.expression_id,
            "generation": line.get("generation"),
            "parents": list(line.get("parents", ())),
            "origin": str(line.get("origin", "search_result")),
        }
    return records


def admit(candidates, outcomes, config, run_dir: Path, stage: Stage):
    selection = select_validation(candidates, outcomes, config)
    accepted_ids = {item.expression_id for item in selection.accepted}
    accepted = [candidate for candidate in candidates if candidate.expression_id in accepted_ids]

    config_payload = config_identity(config)
    config_document = _manifest_payload(config_payload)
    write_artifact(run_dir / "config.json", config_payload, immutable=True)
    run_provenance = {"seed": config.seed, "stage_content_hashes": {"train": "pilot-train"}}
    write_artifact(run_dir / "provenance.json", run_provenance, immutable=True)
    archive_entries = [{"expression_id": candidate.expression_id, "training_only": True}
                       for candidate in candidates]
    archive_payload = {"training_only": True, "candidates": archive_entries}
    archive_document = _manifest_payload(archive_payload)
    write_artifact(run_dir / "training_candidates.json", archive_payload, immutable=True)

    window = interval_from_stage(stage, config.hold_days, purpose="search", source="training")
    document = build_search_provenance(
        run_id=run_dir.name,
        config_sha256=str(config_document["sha256"]),
        provenance_sha256=str(_manifest_payload(run_provenance)["sha256"]),
        training_archive_sha256=str(archive_document["sha256"]),
        generation_log_sha256="0" * 64,
        selection_ledger_sha256=None,
        seed=config.seed,
        search_strategy=config.search_strategy,
        operator_version="daily-gp-search-v2",
        search_data={
            "stage": window.stage, "signal_start": window.signal_start,
            "signal_end": window.signal_end, "label_exit": window.label_exit,
            "hold_days": config.hold_days,
        },
        selection_intervals=[window.asdict()],
        lineage=lineage_from(_LAST_RESULT["result"], candidates),
    )
    write_artifact(run_dir / "search_provenance.json", document, immutable=True)

    if not accepted:
        # A zero-admission round is a recorded outcome, not an infrastructure
        # failure: the pipeline ran and rejected every candidate.
        write_artifact(run_dir / "frozen.json", {
            "workflow_version": 1,
            "candidates": [],
            "selection_results": {"accepted": []},
            "note": "zero admission; no formal ingestion performed",
        }, immutable=True)
        return {
            "accepted": [],
            "frozen": 0,
            "exported": [],
            "rejection_reasons": dict(selection.rejection_reasons),
        }

    frozen_path = run_dir / "frozen.json"
    freeze_candidates(
        [{"expression_id": c.expression_id, "tree": c.tree, "direction": c.direction}
         for c in accepted],
        training_fingerprint="pilot-train",
        validation_fingerprint="pilot-validation",
        config=config_payload,
        profile={"group_tie_policy": "symmetric_fractional"},
        runtime_source_hashes={},
        selection_results={"accepted": sorted(accepted_ids)},
        path=frozen_path,
        search_provenance=document,
    )
    evidence = verify_formal_ingestion(read_verified_manifest(frozen_path), run_dir)
    exports = [
        export_factor({"expression_id": c.expression_id, "tree": c.tree}, run_dir / "exports",
                      direction=c.direction, provenance=evidence)
        for c in accepted
    ]
    return {
        "accepted": sorted(accepted_ids),
        "frozen": len(accepted),
        "exported": [
            {"identifier": item.identifier, "expression_hash": item.expression_hash}
            for item in exports
        ],
        "rejection_reasons": dict(selection.rejection_reasons),
    }


_LAST_RESULT: dict = {}


def wilson(successes: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, centre - spread), min(1.0, centre + spread)]


def run_rep(arm: str, scenario: str, seed: int, out_dir: Path) -> dict:
    started = time.time()
    cross_regime = arm == "legacy_overlap"
    config = search_config(seed, cross_regime=cross_regime)
    strength = 0.0 if scenario == "null" else 0.01
    initial = () if scenario == "null" else (PILOT_ORACLE,)
    config = replace(config, initial_trees=initial)
    spec = SyntheticControlSpec(seed, strength, signal_kind="simple")

    train_stage = STAGES["train"]
    validation_stage = STAGES["validation"]
    train = make_synthetic_stage(template(train_stage, config.max_history), spec)
    validation = make_synthetic_stage(template(validation_stage, config.max_history), spec)

    result = search(train, config, selection_data=(validation if cross_regime else None))
    _LAST_RESULT["result"] = result

    candidates = list(result.candidates)
    outcomes = validation_outcomes(candidates, validation, config)
    run_dir = out_dir / "runs" / f"{arm}_{scenario}_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    admission = admit(candidates, outcomes, config, run_dir, train_stage)

    # The overlap guard is a new protection. For the legacy arm we record that
    # it *would* refuse the acceptance window; the isolated arm must pass.
    selection_intervals = [interval_from_stage(
        train_stage, config.hold_days, purpose="search", source="training")]
    if cross_regime:
        selection_intervals.append(interval_from_stage(
            validation_stage, config.hold_days,
            purpose="elite_promotion", source="cross_regime_elites"))
    ledger = build_ledger(selection_intervals, run_id=run_dir.name, config_sha256=None,
                          seed=seed, search_strategy=config.search_strategy,
                          hold_days=config.hold_days)
    window = interval_from_stage(validation_stage, config.hold_days,
                                 purpose="acceptance", source="validation")
    try:
        assert_independent(ledger, window)
        guard = {"would_refuse": False, "independent": True}
    except SelectionDataOverlap as exc:
        guard = {"would_refuse": True, "independent": False, "reason": str(exc)}

    exported_hashes = {item["expression_hash"] for item in admission["exported"]}
    exported_identifiers = sorted(item["identifier"] for item in admission["exported"])
    true_detected = PILOT_ORACLE_ID in exported_hashes
    unrelated = sorted(identifier for identifier in exported_hashes if identifier != PILOT_ORACLE_ID)
    physical = summarize(
        getattr(result, "attempt_events", ()),
        identity={"run_id": run_dir.name, "seed": seed, "search_strategy": config.search_strategy},
        physical_calls=None,
    )
    return {
        "pilot_version": "ga-remediation-pilot-v1",
        "arm": arm,
        "scenario": scenario,
        "seed": seed,
        "status": "complete",
        "pilot_oracle_id": PILOT_ORACLE_ID,
        "search_candidates": len(candidates),
        "training_eligible": sum(1 for c in candidates if c.eligible),
        "screen_entrants": min(len(candidates), config.validation_limit),
        "accepted": admission["accepted"],
        "frozen": admission["frozen"],
        "exported": exported_identifiers,
        "exported_hashes": sorted(exported_hashes),
        "true_signal_detected": true_detected,
        "unrelated_admitted": unrelated,
        "guard": guard,
        "attempt_summary": {
            "evaluated_events": physical["attempt_counts"]["evaluated_events"],
            "cache_hit_events": physical["attempt_counts"]["cache_hit_events"],
            "failed_events": physical["attempt_counts"]["failed_events"],
            "retry_events": physical["attempt_counts"]["retry_events"],
            "unique_expressions_evaluated": physical["candidate_counts"]["unique_expressions_evaluated"],
            "physical_backtest_calls": "unavailable (non-chronological search has no physical budget ledger)",
        },
        "duration_s": round(time.time() - started, 2),
    }


def aggregate(rounds: list[dict]) -> dict:
    summary = {}
    for scenario in ("null", "weak_signal"):
        for arm in ("legacy_overlap", "isolated"):
            rows = [row for row in rounds
                    if row["scenario"] == scenario and row["arm"] == arm]
            complete = [row for row in rows if row.get("status") == "complete"]
            failed = [row for row in rows if row.get("status") != "complete"]
            admitted = sum(1 for row in complete if row.get("exported"))
            detected = sum(1 for row in complete if row.get("true_signal_detected"))
            unrelated_rounds = sum(1 for row in complete if row.get("unrelated_admitted"))
            summary[f"{scenario}/{arm}"] = {
                "rounds": len(rows),
                "complete": len(complete),
                "failed": len(failed),
                "admitted_rounds": admitted,
                "admission_rate": admitted / len(complete) if complete else None,
                "admission_rate_wilson95": wilson(admitted, len(complete)),
                "detected_rounds": detected,
                "detection_rate": detected / len(complete) if complete else None,
                "detection_rate_wilson95": wilson(detected, len(complete)),
                "unrelated_admission_rounds": unrelated_rounds,
                "total_unrelated_admitted": sum(len(row.get("unrelated_admitted") or ()) for row in complete),
                "total_exported": sum(len(row.get("exported") or ()) for row in complete),
            }
    pairs = {}
    for scenario in ("null", "weak_signal"):
        legacy = {row["seed"]: row for row in rounds
                  if row["scenario"] == scenario and row["arm"] == "legacy_overlap"}
        isolated = {row["seed"]: row for row in rounds
                    if row["scenario"] == scenario and row["arm"] == "isolated"}
        discordant = 0
        for seed in sorted(set(legacy) & set(isolated)):
            left, right = legacy[seed], isolated[seed]
            if bool(left.get("exported")) != bool(right.get("exported")):
                discordant += 1
            elif sorted(left.get("exported") or ()) != sorted(right.get("exported") or ()):
                discordant += 1
        pairs[scenario] = {"paired": len(set(legacy) & set(isolated)), "discordant": discordant}
    summary["paired_discordance"] = pairs
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--scenarios", default="null,weak_signal")
    parser.add_argument("--arms", default="legacy_overlap,isolated")
    parser.add_argument("--seeds", default=None, help="comma-separated seeds; overrides --reps")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    (out_dir / "rounds").mkdir(parents=True, exist_ok=True)
    scenarios = [item for item in args.scenarios.split(",") if item]
    arms = [item for item in args.arms.split(",") if item]
    if args.seeds:
        seeds = [int(item) for item in args.seeds.split(",") if item]
    else:
        seeds = [BASE_SEED + index for index in range(args.reps)]

    rounds = []
    log_path = out_dir / "rounds.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for scenario in scenarios:
            for seed in seeds:
                for arm in arms:
                    try:
                        row = run_rep(arm, scenario, seed, out_dir)
                    except Exception as exc:  # failures are counted, never zero admissions
                        row = {
                            "pilot_version": "ga-remediation-pilot-v1",
                            "arm": arm, "scenario": scenario, "seed": seed,
                            "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
                    rounds.append(row)
                    log.write(json.dumps(row, sort_keys=True) + "\n")
                    log.flush()
                    print(f"{scenario:11s} {arm:15s} seed={seed} "
                          f"status={row.get('status')} exported={len(row.get('exported') or ())} "
                          f"{row.get('duration_s', 0)}s", flush=True)

    summary = aggregate(rounds)
    finished = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_artifact(out_dir / "summary.json", {
        "pilot_version": "ga-remediation-pilot-v1",
        "finished_utc": finished,
        "reps_per_scenario": len(seeds),
        "arms": arms,
        "scenarios": scenarios,
        "pilot_oracle_id": PILOT_ORACLE_ID,
        "metrics": summary,
    })
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
