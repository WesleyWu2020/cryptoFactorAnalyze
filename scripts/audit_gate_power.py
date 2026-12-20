#!/usr/bin/env python
"""S3.1 offline audit of the training admission gates of one GA run.

Reads ``artifacts/cost_fitness.json`` (config + per-candidate diagnostics) and
``artifacts/validation.json`` when present. Produces:

1. the gate funnel over all evaluated candidates;
2. per-gate pass counts and the in-sample temporal profile of pass vs fail
   among fully scored candidates (explanatory only; no holdout labels are used
   to choose thresholds);
3. the 2025 outcome for every candidate that reached validation.

Usage:
    ./.venv/bin/python scripts/audit_gate_power.py \
        --artifacts Genetic_Algorithm/runs/<run>/artifacts \
        --output outputs/ga_gate_power_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    wins = 0.0
    for left in positive:
        for right in negative:
            wins += 1.0 if left > right else 0.5 if left == right else 0.0
    return wins / (len(positive) * len(negative))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    artifacts = Path(args.artifacts)
    payload = json.loads((artifacts / "cost_fitness.json").read_text(encoding="utf-8"))
    config = payload["config"]
    candidates = payload["candidates"]
    scored = {key: value for key, value in candidates.items() if value.get("segments")}

    min_sharpe = float(config.get("min_all_costs_sharpe", 0.5))
    max_quarter_loss = float(config.get("validation_max_quarter_loss", 0.10))
    min_remaining_return = float(config.get("validation_min_remaining_return", 0.0))
    min_remaining_sharpe = float(config.get("validation_min_remaining_sharpe", 0.0))

    records: dict[str, dict] = {}
    for identifier, value in scored.items():
        full = value["full_training_period"]
        stability = value["continuous_stability"]
        components = stability.get("objective_components", {})
        segments = value["segments"]
        quarter_sharpes = [float(metrics["sharpe"]) for metrics in segments.values()]
        remaining = stability.get("leave_best_quarter_out", {}) or {}
        incremental = value.get("training_incremental") or {}
        comparisons = (value.get("reference_comparison") or {}).get("comparisons", [])
        records[identifier] = {
            "score_primary": float(value["score"][0]),
            "full_return": float(full["total_return"]),
            "full_sharpe": float(full["sharpe"]),
            "aggregate_primary": float(components.get("primary", 0.0)),
            "positive_quarters": int(sum(m["total_return"] > 0 for m in segments.values())),
            "quarter_count": len(segments),
            "worst_quarter_sharpe": min(quarter_sharpes),
            "q4_sharpe": float(segments[sorted(segments)[-1]]["sharpe"]),
            "worst_quarter_return": float(stability.get("worst_quarter_return", 0.0)),
            "leave_best_out_sharpe": float(remaining.get("sharpe", 0.0)),
            "leave_best_out_return": float(remaining.get("total_return", 0.0)),
            "lower_bound": float(stability.get("net_uncertainty", {}).get("lower_bound", 0.0)),
            "sharpe_increment": incremental.get("sharpe_increment"),
            "too_similar": any(item.get("too_similar") for item in comparisons),
            "reasons": list(value.get("reasons") or []),
        }

    has_incremental = any(
        record["sharpe_increment"] is not None for record in records.values()
    )
    for identifier, record in records.items():
        record["gates"] = {
            "full_return_positive": record["full_return"] > 0,
            "full_sharpe_above_min": record["full_sharpe"] > min_sharpe,
            "majority_positive_quarters": (
                record["positive_quarters"] > record["quarter_count"] / 2),
            "aggregate_primary_positive": record["aggregate_primary"] > 0,
            "worst_quarter_loss_within": (
                record["worst_quarter_return"] >= -max_quarter_loss),
            "leave_best_out_positive": (
                record["leave_best_out_return"] > min_remaining_return
                and record["leave_best_out_sharpe"] > min_remaining_sharpe),
            # Under training_reference_objective=similarity_only there is no
            # incremental-Sharpe objective, so this gate is not applicable.
            "incremental_positive": (
                (record["sharpe_increment"] is not None
                 and float(record["sharpe_increment"]) > 0)
                if has_incremental else True),
            "not_too_similar": not record["too_similar"],
        }

    gate_names = list(next(iter(records.values()))["gates"])
    gate_summary = {}
    for name in gate_names:
        passed = [r for r in records.values() if r["gates"][name]]
        failed = [r for r in records.values() if not r["gates"][name]]

        def median(rows: list[dict], key: str) -> float | None:
            return round(statistics.median(row[key] for row in rows), 4) if rows else None

        gate_summary[name] = {
            "pass": len(passed),
            "fail": len(failed),
            "median_worst_quarter_sharpe_pass": median(passed, "worst_quarter_sharpe"),
            "median_worst_quarter_sharpe_fail": median(failed, "worst_quarter_sharpe"),
            "median_q4_sharpe_pass": median(passed, "q4_sharpe"),
            "median_q4_sharpe_fail": median(failed, "q4_sharpe"),
            "median_leave_best_out_sharpe_pass": median(passed, "leave_best_out_sharpe"),
            "median_leave_best_out_sharpe_fail": median(failed, "leave_best_out_sharpe"),
            "auc_worst_quarter_positive": _auc(
                [r["worst_quarter_sharpe"] for r in passed if r["worst_quarter_sharpe"] > 0],
                [r["worst_quarter_sharpe"] for r in failed if r["worst_quarter_sharpe"] > 0],
            ),
        }

    # Sequential funnel among scored candidates, in gate order.
    funnel = {}
    remaining_ids = set(records)
    funnel["scored"] = len(remaining_ids)
    for name in gate_names:
        remaining_ids = {key for key in remaining_ids if records[key]["gates"][name]}
        funnel[f"after_{name}"] = len(remaining_ids)
    funnel["all_eight_gates"] = len(remaining_ids)
    gate_pass_ids = {key for key, value in candidates.items() if not value.get("reasons")}
    funnel["reasons_empty_in_cost_fitness"] = len(gate_pass_ids)
    funnel["scored_and_reasons_empty"] = len(set(records) & gate_pass_ids)

    dedup_path = artifacts / "deduplication.json"
    shortlist = []
    if dedup_path.is_file():
        dedup = json.loads(dedup_path.read_text(encoding="utf-8"))
        shortlist = list(dedup.get("accepted", []))
    funnel["training_shortlist"] = len(shortlist)

    validation_summary = {}
    validation_path = artifacts / "validation.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        accepted_ids = [item if isinstance(item, str) else item[0]
                        for item in validation.get("accepted", [])]
        rejected_ids = [item if isinstance(item, str) else item[0]
                        for item in validation.get("rejected", [])]
        for identifier in rejected_ids + accepted_ids:
            result = (validation.get("results") or {}).get(identifier) or {}
            record = records.get(identifier, {})
            incremental = result.get("incremental") or {}
            validation_summary[identifier] = {
                "train_score": record.get("score_primary"),
                "train_full_sharpe": record.get("full_sharpe"),
                "train_worst_quarter_sharpe": record.get("worst_quarter_sharpe"),
                "validation_net_sharpe": result.get("net_sharpe"),
                "validation_cumulative_return": result.get("all_costs_cumulative_return"),
                "validation_incremental_sharpe": incremental.get("sharpe_increment"),
                "validation_mean_ic": result.get("mean_ic"),
                "accepted": identifier in accepted_ids,
                "validation_reasons": (validation.get("rejection_reasons") or {}).get(identifier, []),
            }
        funnel["validation_accepted"] = len(accepted_ids)
        funnel["validation_rejected"] = len(rejected_ids)

    report = {
        "artifacts": str(artifacts),
        "config_subset": {
            "min_all_costs_sharpe": min_sharpe,
            "validation_max_quarter_loss": max_quarter_loss,
            "validation_min_remaining_return": min_remaining_return,
            "validation_min_remaining_sharpe": min_remaining_sharpe,
            "quarter_dispersion_penalty": config.get("quarter_dispersion_penalty"),
            "training_reference_objective": config.get("training_reference_objective"),
            "rank_ic_objective": config.get("rank_ic_objective"),
            "training_gate_mode": config.get("training_gate_mode"),
            "has_incremental_diagnostics": has_incremental,
        },
        "funnel": funnel,
        "objective_summary": {
            "scored": len(records),
            "score_positive": sum(1 for r in records.values() if r["score_primary"] > 0),
            "reasons_empty": len(gate_pass_ids),
            "score_positive_and_reasons_empty": sum(
                1 for key, r in records.items()
                if r["score_primary"] > 0 and key in gate_pass_ids),
            "positive_rank_ic_objective_primary": sum(
                1 for value in scored.values()
                if (value.get("rank_ic_objective") or {}).get("objective_primary", 0) > 0),
            "training_shortlist": len(shortlist),
        },
        "gate_summary": gate_summary,
        "validation_outcomes": validation_summary,
        "note": (
            "Gate columns are computed from the same 2024 diagnostics that the "
            "gates condition on: they are explanatory (how much temporal "
            "robustness each gate buys) and are NOT out-of-sample power. "
            "2025 outcomes exist only for candidates that reached validation. "
            "For configs with rank_ic_objective=true or training_reference_objective="
            "similarity_only, the legacy aggregate_primary_positive column shows the "
            "retained cost-based component (diagnostic only; incremental_positive is "
            "not applicable) -- use objective_summary for the actual admission counts."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("funnel:", json.dumps(funnel, ensure_ascii=False))
    print("objective:", json.dumps(report["objective_summary"], ensure_ascii=False))
    for name, row in gate_summary.items():
        print(f"{name}: pass={row['pass']} fail={row['fail']} "
              f"worst_q_med(pass/fail)={row['median_worst_quarter_sharpe_pass']}/"
              f"{row['median_worst_quarter_sharpe_fail']} "
              f"q4_med={row['median_q4_sharpe_pass']}/{row['median_q4_sharpe_fail']}")
    for identifier, row in validation_summary.items():
        train_score = row["train_score"]
        train_sharpe = row["train_full_sharpe"]
        net_sharpe = row["validation_net_sharpe"]
        print(f"2025 {identifier[:12]} "
              f"accepted={row['accepted']} "
              f"train_score={'n/a' if train_score is None else f'{train_score:.4f}'} "
              f"train_sharpe={'n/a' if train_sharpe is None else f'{train_sharpe:.3f}'} "
              f"2025_net_sharpe={'n/a' if net_sharpe is None else f'{net_sharpe:.3f}'} "
              f"2025_delta={row['validation_incremental_sharpe']}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
