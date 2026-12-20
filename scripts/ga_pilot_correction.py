#!/usr/bin/env python
"""Corrected synthetic pilot for the GA source-level overfitting remediation.

Two modes:

``reconcile``
    Re-runs the *original* legacy-arm search (weak signal, seeds 2000-2019) to
    recover candidate identity and direction, then supplies the
    ``three_day_accounts`` evidence the first harness forgot. Reports the old
    decision, the reason the old code produced, the real trading-net and
    adverse-funding evidence, and the corrected decision. Nothing else changes.

``paired``
    A three-window design on one synthetic world:

    * ``T`` = 2024 training / search window,
    * ``P`` = 2025-01-01..2025-06-30 promotion window,
    * ``V`` = 2025-07-01..2025-12-28 acceptance window (same length as ``P``).

    Both arms run the same search on ``T`` and share the same acceptance
    function and evidence. The only difference is which window promoted the
    candidate: ``overlap`` promotes on ``V`` and then scores acceptance on the
    same ``V``; ``isolated`` promotes on ``P`` and scores acceptance on ``V``.

Nothing here reads real market data or the 2026 stage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Genetic_Algorithm.artifacts import (  # noqa: E402
    _manifest_payload, freeze_candidates, read_verified_manifest, write_artifact,
)
from Genetic_Algorithm.attempts import summarize  # noqa: E402
from Genetic_Algorithm.cli import _validation_evidence  # noqa: E402
from Genetic_Algorithm.config import STAGES, SearchConfig, Stage  # noqa: E402
from Genetic_Algorithm.cost_fitness import (  # noqa: E402
    evaluate_cost_window, evaluate_dual_window, funding_adverse_evidence,
)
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
from Genetic_Algorithm.validation_pipeline import (  # noqa: E402
    EvidenceIncomplete, acceptance_decision, assert_evidence_complete,
    build_validation_outcomes, evaluate_acceptance,
)

PILOT_VERSION = "ga-pilot-correction-v1"
INSTRUMENTS = 50
ORACLE = Node("rank", (Node("rolling_mean", (Node("quote_per_trade"),), window=10),))
ORACLE_ID = expression_hash(ORACLE)

TRAIN = STAGES["train"]
PROMOTION = Stage("promotion", "2025-01-01", "2025-06-30")
ACCEPTANCE = Stage("acceptance", "2025-07-01", "2025-12-28")
LEGACY_VALIDATION = STAGES["validation"]

PAIRED_SEEDS = tuple(range(3000, 3008))
CONDITIONAL_FREEZE = 3


def search_config(seed: int, *, population: int = 4, generations: int = 1,
                  max_attempts: int = 200, cross_regime: bool = False,
                  initial_trees: tuple = ()) -> SearchConfig:
    return SearchConfig(
        seed=seed, population=population, generations=generations, max_nodes=8,
        max_attempts=max_attempts, max_history=60,
        fitness_mode="all_costs_sharpe", hold_days=3,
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
        initial_trees=initial_trees,
    )


def template(stage: Stage, max_history: int = 60) -> StageData:
    dates = pd.date_range(stage.start - pd.Timedelta(days=max_history), stage.end, name="date")
    columns = pd.Index([f"PILOT{index:02d}USDT" for index in range(INSTRUMENTS)],
                       name="instrument")
    unused = pd.DataFrame(np.nan, index=dates, columns=columns)
    return StageData(stage, {"close": unused}, unused, unused,
                     unused.loc[stage.start:], "axes-only", {})


def world(seed: int, stage: Stage, strength: float) -> StageData:
    spec = SyntheticControlSpec(seed, strength, signal_kind="simple", origin="2023-01-01")
    return make_synthetic_stage(template(stage), spec)


def metrics_for(candidate, data: StageData, config: SearchConfig):
    values = evaluate_tree(candidate.tree, data.features, data.eligible).loc[data.opens.index]
    metrics, _returns, _positions = evaluate_cost_window(
        values, data, config, candidate.direction,
        data.stage.start, data.stage.end, include_positions=True)
    return metrics


def training_trading_evidence(candidates, data: StageData, config: SearchConfig) -> dict:
    evidence = {}
    for candidate in candidates:
        values = evaluate_tree(candidate.tree, data.features, data.eligible).loc[data.opens.index]
        _, returns, positions = evaluate_cost_window(
            values, data, config, candidate.direction,
            data.stage.start, data.stage.end, include_positions=True)
        evidence[candidate.expression_id] = (returns, positions)
    return evidence


def promotion_decision(candidate, window_data: StageData, config: SearchConfig) -> dict:
    """Shared promotion screen: could this candidate clear the accounting gates?

    Both arms call this same function; only ``window_data`` differs. The GA's
    internal cross-regime check is not used because it is hard-wired to the
    2025 stage and its six-state sample minimum cannot be met by a half-year
    window. The accounting gates are the mechanism this experiment isolates.
    """
    try:
        values = evaluate_tree(
            candidate.tree, window_data.features, window_data.eligible
        ).loc[window_data.opens.index]
        dual = evaluate_dual_window(
            values, window_data, config, candidate.direction,
            window_data.stage.start, window_data.stage.end, include_positions=True)
    except ValueError as exc:
        return {"passed": False, "reasons": [f"promotion evidence unavailable: {exc}"],
                "trading_net": None, "all_costs": None, "adverse_funding": None,
                "window": window_data.stage.name}
    trading = dual["trading_net"]["metrics"]
    adverse = funding_adverse_evidence(dual, config)
    reasons = []
    total = trading.get("total_return")
    sharpe = trading.get("sharpe")
    if not isinstance(total, (int, float)) or not math.isfinite(total) or total <= 0:
        reasons.append("promotion trading-net total return is not positive")
    if not isinstance(sharpe, (int, float)) or not math.isfinite(sharpe) \
            or sharpe <= config.min_trading_net_sharpe:
        reasons.append("promotion trading-net Sharpe is insufficient")
    if adverse.get("passed") is not True:
        reasons.extend(adverse.get("reasons") or ["promotion adverse-funding loss exceeds limit"])
    return {
        "passed": not reasons, "reasons": reasons,
        "window": window_data.stage.name,
        "trading_net": trading, "all_costs": dual["all_costs"]["metrics"],
        "adverse_funding": adverse,
    }


def ranked_candidates(candidates):
    def key(candidate):
        score = candidate.score or ()
        mean = score[0] if len(score) > 0 else None
        worst = score[1] if len(score) > 1 else None
        return (-(worst if isinstance(worst, (int, float)) else -1e9),
                -(mean if isinstance(mean, (int, float)) else -1e9),
                candidate.expression_id)
    return sorted(candidates, key=key)


def weak_eligible_candidates(candidates, limit):
    """Pre-declared conditional-null rule: the weakest training-eligible trees.

    Only training information (score/eligibility) is used, and the frozen set
    is written before P or V is read.
    """
    ranked = ranked_candidates(candidates)
    return ranked[-limit:]


def _ledger(intervals, run_id, seed, config):
    return build_ledger(intervals, run_id=run_id, config_sha256=None, seed=seed,
                        search_strategy=config.search_strategy, hold_days=config.hold_days)


def _round_record(**payload):
    payload.setdefault("pilot_version", PILOT_VERSION)
    return payload


def reconcile_seed(seed: int, out_dir: Path) -> dict:
    """Reproduce the legacy weak-signal round and correct only the evidence."""
    started = time.time()
    config = search_config(seed, cross_regime=True, initial_trees=(ORACLE,))
    train = world(seed, TRAIN, 0.01)
    validation = world(seed, LEGACY_VALIDATION, 0.01)

    result = search(train, config, selection_data=validation)
    candidates = list(result.candidates)
    round_dir = out_dir / "runs" / f"reconcile_{seed}"
    round_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for candidate in candidates:
        old_evidence = _validation_evidence(
            {"tree": candidate.tree, "direction": candidate.direction}, validation, config)
        from Genetic_Algorithm.validation_pipeline import all_costs_validation_metrics
        old_evidence.update(all_costs_validation_metrics(
            metrics_for(candidate, validation, config)))
        old = select_validation([candidate], {candidate.expression_id: old_evidence}, config)

        metrics = metrics_for(candidate, validation, config)
        corrected_outcomes = build_validation_outcomes(
            [candidate], validation, config,
            metrics_by_id={candidate.expression_id: metrics})
        assert_evidence_complete(corrected_outcomes, config)
        corrected = evaluate_acceptance(
            [candidate], corrected_outcomes, config, window=LEGACY_VALIDATION)

        accounts = corrected_outcomes[candidate.expression_id]["three_day_accounts"]
        rows.append({
            "seed": seed,
            "expression_id": candidate.expression_id,
            "direction": candidate.direction,
            "training_eligible": bool(candidate.eligible),
            "old_decision": "accepted" if old.accepted else "rejected",
            "old_reasons": list(old.rejection_reasons.get(candidate.expression_id, ())),
            "old_reason_source": "按旧代码重建" ,
            "trading_net_total_return": accounts["trading_net"].get("total_return"),
            "trading_net_sharpe": accounts["trading_net"].get("sharpe"),
            "adverse_funding_passed": accounts["adverse_funding"].get("passed"),
            "adverse_funding_days": accounts["adverse_funding"].get("days"),
            "all_costs_total_return": corrected_outcomes[candidate.expression_id].get(
                "all_costs_cumulative_return"),
            "net_sharpe": corrected_outcomes[candidate.expression_id].get("net_sharpe"),
            "corrected_decision": "accepted" if corrected.accepted else "rejected",
            "corrected_reasons": list(
                corrected.rejection_reasons.get(candidate.expression_id, ())),
        })
    return _round_record(
        mode="reconcile", seed=seed, status="complete",
        search_candidates=len(candidates),
        training_eligible=sum(1 for c in candidates if c.eligible),
        candidate_rows=rows,
        duration_s=round(time.time() - started, 2),
    )


def paired_round(scenario: str, seed: int, out_dir: Path) -> dict:
    """One paired unit: one search on T, both arms derived from it."""
    started = time.time()
    strength = 0.0 if scenario.startswith("null") else 0.01
    initial = () if scenario.startswith("null") else (ORACLE,)
    population, generations, attempts = (12, 2, 600) if scenario == "null_conditional" \
        else (4, 1, 200)
    search_conf = search_config(seed, population=population, generations=generations,
                                max_attempts=attempts, initial_trees=initial)
    acceptance_conf = replace(search_conf, cross_regime_elites=True)

    train = world(seed, TRAIN, strength)
    result = search(train, search_conf)
    candidates = list(result.candidates)

    if scenario == "null_conditional":
        frozen = weak_eligible_candidates(candidates, CONDITIONAL_FREEZE)
        promotion_limit = len(frozen)
    else:
        frozen = ranked_candidates(candidates)[:1]
        promotion_limit = 1

    round_dir = out_dir / "runs" / f"{scenario}_{seed}"
    round_dir.mkdir(parents=True, exist_ok=True)
    write_artifact(round_dir / "frozen_candidates.json", {
        "scenario": scenario, "seed": seed,
        "rule": ("weakest training-eligible trees" if scenario == "null_conditional"
                 else "top training candidate"),
        "candidates": [
            {"expression_id": c.expression_id, "direction": c.direction,
             "score": list(c.score or ())}
            for c in frozen
        ],
    }, immutable=True)

    # Promotion and acceptance worlds are generated only after the candidate
    # set and directions are frozen. Generation is deterministic and cannot
    # depend on candidates, but the order keeps the audit trail unambiguous.
    promotion = world(seed, PROMOTION, strength)
    acceptance = world(seed, ACCEPTANCE, strength)

    trading_evidence = training_trading_evidence(frozen, train, acceptance_conf)
    arms = {}
    candidate_rows = []
    for arm in ("overlap", "isolated"):
        promotion_window = acceptance if arm == "overlap" else promotion
        promotion_results = []
        promoted = []
        for candidate in frozen[:promotion_limit]:
            decision = promotion_decision(candidate, promotion_window, acceptance_conf)
            promotion_results.append({"candidate_id": candidate.expression_id, **decision})
            candidate_rows.append({
                "mode": "paired", "scenario": scenario, "seed": seed, "arm": arm,
                "candidate_id": candidate.expression_id, "direction": candidate.direction,
                "stage": "promotion", "window": decision["window"],
                "passed": decision["passed"], "reasons": decision["reasons"],
                "trading_net_total_return": (decision.get("trading_net") or {}).get("total_return"),
                "trading_net_sharpe": (decision.get("trading_net") or {}).get("sharpe"),
                "adverse_funding_passed": (decision.get("adverse_funding") or {}).get("passed"),
                "adverse_funding_days": (decision.get("adverse_funding") or {}).get("days"),
            })
            if decision["passed"]:
                promoted.append(candidate)

        # The overlap guard runs before any acceptance return is read. Both
        # arms register their promotion window: P for the isolated arm, V for
        # the overlap arm. Only V is the acceptance window.
        intervals = [interval_from_stage(TRAIN, search_conf.hold_days,
                                         purpose="search", source="training")]
        intervals.append(interval_from_stage(
            promotion_window.stage, search_conf.hold_days,
            purpose="elite_promotion", source="promotion_window"))
        ledger = _ledger(intervals, f"{scenario}_{seed}_{arm}", seed, search_conf)
        acceptance_window = interval_from_stage(
            ACCEPTANCE, search_conf.hold_days, purpose="acceptance", source="acceptance")
        independence = assert_independent(
            ledger, acceptance_window, allow_overlap=(arm == "overlap"))

        accepted = []
        decisions = []
        if promoted:
            metrics_by_id = {c.expression_id: metrics_for(c, acceptance, acceptance_conf)
                             for c in promoted}
            outcomes = build_validation_outcomes(
                promoted, acceptance, acceptance_conf, metrics_by_id=metrics_by_id)
            assert_evidence_complete(outcomes, acceptance_conf)
            selection = evaluate_acceptance(
                promoted, outcomes, acceptance_conf,
                trading_evidence={k: v for k, v in trading_evidence.items()
                                  if k in metrics_by_id},
                window=ACCEPTANCE)
            accepted_ids = {item.expression_id for item in selection.accepted}
            for candidate in promoted:
                decision = acceptance_decision(
                    candidate, outcomes[candidate.expression_id], acceptance_conf,
                    window=ACCEPTANCE)
                decisions.append(decision)
                candidate_rows.append({
                    "mode": "paired", "scenario": scenario, "seed": seed, "arm": arm,
                    "candidate_id": candidate.expression_id, "direction": candidate.direction,
                    "stage": "acceptance", "window": ACCEPTANCE.name,
                    "passed": decision["accepted"], "reasons": decision["reasons"],
                    "evidence_role": independence.get("evidence_role"),
                    "trading_net_total_return": decision["evidence"].get(
                        "three_day_accounts", {}).get("trading_net", {}).get("total_return"),
                    "net_sharpe": decision["evidence"].get("net_sharpe"),
                })
                if candidate.expression_id in accepted_ids:
                    accepted.append(candidate)

        exported = []
        if accepted and arm == "isolated":
            exported = export_accepted(
                accepted, round_dir / arm, acceptance_conf, search_conf,
                train, acceptance, seed, scenario,
                lineage_from(result, accepted))
        arms[arm] = {
            "promotion_window": promotion_window.stage.name,
            "promotion": promotion_results,
            "promoted": [c.expression_id for c in promoted],
            "entered_validation": len(promoted),
            "acceptance": decisions,
            "accepted": [c.expression_id for c in accepted],
            "formally_exported": exported,
            "independence": independence,
            "would_refuse_acceptance": independence.get("independent") is False,
        }

    oracle_accepted = {
        arm: ORACLE_ID in [row["candidate_id"] for row in data["acceptance"] if row["accepted"]]
        for arm, data in arms.items()
    }
    unrelated = {
        arm: sorted(row["candidate_id"] for row in data["acceptance"]
                    if row["accepted"] and row["candidate_id"] != ORACLE_ID)
        for arm, data in arms.items()
    }
    attempts = summarize(
        getattr(result, "attempt_events", ()),
        identity={"run_id": f"{scenario}_{seed}", "seed": seed,
                  "search_strategy": search_conf.search_strategy},
        physical_calls=None)
    return _round_record(
        mode="paired", scenario=scenario, seed=seed, status="complete",
        search_candidates=len(candidates),
        training_eligible=sum(1 for c in candidates if c.eligible),
        frozen_candidates=[c.expression_id for c in frozen],
        arms=arms,
        oracle_id=ORACLE_ID,
        oracle_accepted=oracle_accepted,
        unrelated_accepted=unrelated,
        attempt_summary={
            "evaluated_events": attempts["attempt_counts"]["evaluated_events"],
            "cache_hit_events": attempts["attempt_counts"]["cache_hit_events"],
            "failed_events": attempts["attempt_counts"]["failed_events"],
            "retry_events": attempts["attempt_counts"]["retry_events"],
            "unique_expressions_evaluated": attempts["candidate_counts"][
                "unique_expressions_evaluated"],
            "physical_backtest_calls": "unavailable (non-chronological search has no physical budget ledger)",
        },
        candidate_rows=candidate_rows,
        duration_s=round(time.time() - started, 2),
    )


def lineage_from(result, candidates) -> dict:
    diagnostics = getattr(result, "fitness_diagnostics", None) or {}
    records = {}
    for candidate in candidates:
        line = (diagnostics.get(candidate.expression_id) or {}).get("lineage") or {}
        records[candidate.expression_id] = {
            "expression_hash": candidate.expression_id,
            "generation": line.get("generation"),
            "parents": list(line.get("parents", ())),
            "origin": str(line.get("origin", "search_result")),
        }
    return records


def export_accepted(accepted, arm_dir: Path, acceptance_conf: SearchConfig,
                    search_conf: SearchConfig, train: StageData, acceptance: StageData,
                    seed: int, scenario: str, lineage: dict) -> list[dict]:
    """Formal ingestion for the isolated arm only.

    The overlap arm's acceptance returns are selection data, so its result is a
    synthetic historical diagnosis and never produces a formal certificate.
    """
    arm_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {name: value for name, value in acceptance_conf.__dict__.items()
                      if name not in {"initial_trees", "evaluate_candidate"}}
    config_payload["initial_trees"] = []
    config_document = _manifest_payload(config_payload)
    write_artifact(arm_dir / "config.json", config_payload, immutable=True)
    run_provenance = {"seed": seed, "stage_content_hashes": {"train": train.fingerprint}}
    write_artifact(arm_dir / "provenance.json", run_provenance, immutable=True)
    archive_payload = {"training_only": True, "candidates": [
        {"expression_id": c.expression_id, "training_only": True} for c in accepted]}
    archive_document = _manifest_payload(archive_payload)
    write_artifact(arm_dir / "training_candidates.json", archive_payload, immutable=True)
    window = interval_from_stage(TRAIN, search_conf.hold_days,
                                 purpose="search", source="training")
    document = build_search_provenance(
        run_id=arm_dir.name,
        config_sha256=str(config_document["sha256"]),
        provenance_sha256=str(_manifest_payload(run_provenance)["sha256"]),
        training_archive_sha256=str(archive_document["sha256"]),
        generation_log_sha256="0" * 64,
        selection_ledger_sha256=None,
        seed=seed,
        search_strategy=search_conf.search_strategy,
        operator_version="daily-gp-search-v2",
        search_data={"stage": window.stage, "signal_start": window.signal_start,
                     "signal_end": window.signal_end, "label_exit": window.label_exit,
                     "hold_days": search_conf.hold_days},
        selection_intervals=[window.asdict()],
        lineage={c.expression_id: {"expression_hash": c.expression_id,
                                   "generation": 0, "parents": [],
                                   "origin": "initial_population"} for c in accepted},
    )
    write_artifact(arm_dir / "search_provenance.json", document, immutable=True)
    frozen_path = arm_dir / "frozen.json"
    freeze_candidates(
        [{"expression_id": c.expression_id, "tree": c.tree, "direction": c.direction}
         for c in accepted],
        training_fingerprint=train.fingerprint,
        validation_fingerprint=acceptance.fingerprint,
        config=config_payload,
        profile={"group_tie_policy": "symmetric_fractional"},
        runtime_source_hashes={},
        selection_results={"accepted": sorted(c.expression_id for c in accepted)},
        path=frozen_path,
        search_provenance=document,
    )
    evidence = verify_formal_ingestion(read_verified_manifest(frozen_path), arm_dir)
    exported = []
    for candidate in accepted:
        item = export_factor(
            {"expression_id": candidate.expression_id, "tree": candidate.tree},
            arm_dir / "exports", direction=candidate.direction, provenance=evidence)
        exported.append({"identifier": item.identifier,
                         "expression_hash": item.expression_hash})
    return exported


def wilson(successes: int, total: int):
    if total <= 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, centre - spread), min(1.0, centre + spread)]


def aggregate_paired(rounds: list[dict]) -> dict:
    summary = {}
    scenarios = sorted({row["scenario"] for row in rounds})
    for scenario in scenarios:
        rows = [row for row in rounds if row["scenario"] == scenario]
        complete = [row for row in rows if row.get("status") == "complete"]
        failed = [row for row in rows if row.get("status") != "complete"]
        for arm in ("overlap", "isolated"):
            admitted = sum(1 for row in complete
                           if row["arms"][arm]["accepted"])
            entered = sum(row["arms"][arm]["entered_validation"] for row in complete)
            accepted_total = sum(len(row["arms"][arm]["accepted"]) for row in complete)
            summary[f"{scenario}/{arm}"] = {
                "rounds": len(rows), "complete": len(complete), "failed": len(failed),
                "rounds_with_entrant": sum(1 for row in complete
                                           if row["arms"][arm]["entered_validation"] > 0),
                "entered_validation": entered,
                "accepted_candidates": accepted_total,
                "admitted_rounds": admitted,
                "admission_rate": admitted / len(complete) if complete else None,
                "admission_rate_wilson95": wilson(admitted, len(complete)),
                "oracle_accepted_rounds": sum(
                    1 for row in complete if row["oracle_accepted"][arm]),
                "unrelated_accepted": sum(
                    len(row["unrelated_accepted"][arm]) for row in complete),
                "formally_exported": sum(
                    len(row["arms"][arm]["formally_exported"]) for row in complete),
            }
        discordant = 0
        for row in complete:
            left = sorted(row["arms"]["overlap"]["accepted"])
            right = sorted(row["arms"]["isolated"]["accepted"])
            if left != right:
                discordant += 1
        summary[f"{scenario}/paired_discordance"] = {
            "paired": len(complete), "discordant": discordant}
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=["reconcile", "paired"], required=True)
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seeds; defaults per mode")
    parser.add_argument("--scenarios", default="null_unconditional,null_conditional,positive_control")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    seeds = ([int(item) for item in args.seeds.split(",") if item] if args.seeds
             else (list(range(2000, 2020)) if args.mode == "reconcile" else list(PAIRED_SEEDS)))

    rounds, candidate_rows = [], []
    log_path = out_dir / "rounds.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        if args.mode == "reconcile":
            units = list(seeds)
        else:
            scenarios = [item for item in args.scenarios.split(",") if item]
            units = [(scenario, seed) for scenario in scenarios for seed in seeds]
        for unit in units:
            try:
                if args.mode == "reconcile":
                    row = reconcile_seed(unit, out_dir)
                else:
                    row = paired_round(unit[0], unit[1], out_dir)
            except Exception as exc:
                if isinstance(unit, int):
                    row = _round_record(mode=args.mode, seed=unit, status="failed",
                                        error=f"{type(exc).__name__}: {exc}",
                                        traceback=traceback.format_exc())
                else:
                    row = _round_record(mode=args.mode, scenario=unit[0], seed=unit[1],
                                        status="failed",
                                        error=f"{type(exc).__name__}: {exc}",
                                        traceback=traceback.format_exc())
            candidate_rows.extend(row.pop("candidate_rows", []))
            rounds.append(row)
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            print(f"{row.get('mode')} {row.get('scenario', '')} "
                  f"seed={row.get('seed', '')} status={row.get('status')} "
                  f"{row.get('duration_s', 0)}s", flush=True)

    with (out_dir / "candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row in candidate_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    if args.mode == "reconcile":
        summary = reconcile_summary(rounds, candidate_rows)
        write_reconcile_csv(candidate_rows, out_dir / "legacy_reconciliation.csv")
    else:
        summary = aggregate_paired(rounds)
    windows = ({"train": [str(TRAIN.start.date()), str(TRAIN.end.date())],
                "validation": [str(LEGACY_VALIDATION.start.date()),
                               str(LEGACY_VALIDATION.end.date())]}
               if args.mode == "reconcile" else
               {"train": [str(TRAIN.start.date()), str(TRAIN.end.date())],
                "promotion": [str(PROMOTION.start.date()), str(PROMOTION.end.date())],
                "acceptance": [str(ACCEPTANCE.start.date()), str(ACCEPTANCE.end.date())]})
    write_artifact(out_dir / "summary.json", {
        "pilot_version": PILOT_VERSION,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "seeds": seeds,
        "windows": windows,
        "metrics": summary,
    })
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def reconcile_summary(rounds: list[dict], candidate_rows: list[dict]) -> dict:
    rows = list(candidate_rows)
    changed = sum(1 for row in rows
                  if row["old_decision"] == "rejected" and row["corrected_decision"] == "accepted")
    still = sum(1 for row in rows if row["corrected_decision"] == "rejected")
    empty = [round_["seed"] for round_ in rounds
             if round_.get("status") == "complete" and round_["search_candidates"] == 0]
    return {
        "complete_rounds": sum(1 for round_ in rounds if round_.get("status") == "complete"),
        "failed_rounds": sum(1 for round_ in rounds if round_.get("status") != "complete"),
        "rounds_with_candidates": sum(1 for round_ in rounds
                                      if round_.get("status") == "complete"
                                      and round_["search_candidates"] > 0),
        "zero_candidate_seeds": sorted(empty),
        "candidates_reconsidered": len(rows),
        "changed_to_accepted": changed,
        "still_rejected": still,
        "still_rejected_reasons": sorted({
            reason for row in rows if row["corrected_decision"] == "rejected"
            for reason in row["corrected_reasons"]}),
    }


def write_reconcile_csv(candidate_rows: list[dict], path: Path) -> None:
    fields = ["seed", "expression_id", "direction", "training_eligible", "old_decision",
              "old_reasons", "old_reason_source", "trading_net_total_return",
              "trading_net_sharpe", "adverse_funding_passed", "adverse_funding_days",
              "all_costs_total_return", "net_sharpe", "corrected_decision",
              "corrected_reasons"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in candidate_rows:
            writer.writerow({key: ("; ".join(value) if isinstance(value, list) else value)
                             for key, value in row.items() if key in fields})


if __name__ == "__main__":
    raise SystemExit(main())
