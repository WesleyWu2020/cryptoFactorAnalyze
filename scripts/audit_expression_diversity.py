#!/usr/bin/env python
"""S2.1 offline audit: how many *independent* hypotheses did a GA run evaluate?

Reads ``artifacts/cost_fitness.json`` (per-candidate expression AST, reasons,
lineage) and reports, for every funnel stage, the distinct terminal fields,
operator skeletons (windows collapsed, ``*_available`` merged) and distinct
(skeleton, field, direction) hypotheses. No data or backtest is touched.

Usage:
    ./.venv/bin/python scripts/audit_expression_diversity.py \
        --artifacts Genetic_Algorithm/runs/<run>/artifacts \
        --output outputs/ga_expression_diversity_<tag>.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROLLING = frozenset({
    "rolling_mean", "rolling_median", "rolling_std", "rolling_min", "rolling_max",
    "rolling_skew", "rolling_kurt", "rolling_iqr", "rolling_mad", "rolling_corr",
    "ts_rank", "ts_zscore", "ts_argmax", "ts_argmin",
})


def terminal_fields(node: dict) -> frozenset[str]:
    children = node.get("children") or []
    if not children:
        name = node.get("field") or node.get("op")
        return frozenset({str(name)}) if name else frozenset()
    result: set[str] = set()
    for child in children:
        result |= terminal_fields(child)
    return frozenset(result)


def skeleton(node: dict) -> str:
    children = node.get("children") or []
    if not children:
        return "leaf"
    op = str(node.get("op"))
    name = op[:-len("_available")] if op.endswith("_available") else op
    if name in ROLLING:
        name = "ROLL"
    return f"{name}(" + ",".join(skeleton(child) for child in children) + ")"


def windows(node: dict) -> tuple[int, ...]:
    found: list[int] = []
    if node.get("window") is not None:
        found.append(int(node["window"]))
    for child in node.get("children") or []:
        found.extend(windows(child))
    return tuple(sorted(found))


def summarize(items: dict[str, dict]) -> dict:
    if not items:
        return {"n": 0}
    fields = collections.Counter()
    skeletons = collections.Counter()
    hypotheses = collections.Counter()
    field_sets = collections.Counter()
    for item in items.values():
        ast = item["ast"]
        leaves = terminal_fields(ast)
        sk = skeleton(ast)
        for name in leaves:
            fields[name] += 1
        skeletons[sk] += 1
        hypotheses[(sk, tuple(sorted(leaves)), int(item.get("direction") or 0))] += 1
        field_sets[tuple(sorted(leaves))] += 1
    single_field = sum(1 for item in items.values() if len(terminal_fields(item["ast"])) == 1)
    return {
        "n": len(items),
        "unique_terminal_fields": len(fields),
        "unique_single_fields": fields.most_common(),
        "unique_skeletons": len(skeletons),
        "skeleton_histogram": skeletons.most_common(),
        "unique_field_sets": len(field_sets),
        "unique_hypotheses_skeleton_fields_direction": len(hypotheses),
        "single_field_share": round(single_field / len(items), 4),
        "top_field_share": round(fields.most_common(1)[0][1] / len(items), 4),
    }


def apply_quota(items: dict[str, dict], *, field_limit: int, skeleton_limit: int,
                order: list[str]) -> list[str]:
    """Replay the selection.py quota rule over an ordered candidate list."""
    accepted: list[str] = []
    accepted_fields: list[frozenset[str]] = []
    accepted_skeleton: list[str] = []
    for identifier in order:
        item = items.get(identifier)
        if item is None:
            continue
        ast = item["ast"]
        leaves = terminal_fields(ast)
        sk = skeleton(ast)
        if field_limit:
            if any(sum(name in prior for prior in accepted_fields) >= field_limit for name in leaves):
                continue
        if skeleton_limit:
            if sum(prior == sk for prior in accepted_skeleton) >= skeleton_limit:
                continue
        accepted.append(identifier)
        accepted_fields.append(leaves)
        accepted_skeleton.append(sk)
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--field-limit", type=int, default=2)
    parser.add_argument("--skeleton-limit", type=int, default=3)
    args = parser.parse_args()

    artifacts = Path(args.artifacts)
    payload = json.loads((artifacts / "cost_fitness.json").read_text(encoding="utf-8"))
    candidates = payload["candidates"]
    items = {
        identifier: {"ast": value["candidate_expression"], "direction": value.get("direction"),
                     "reasons": list(value.get("reasons") or []),
                     "score": value.get("score")}
        for identifier, value in candidates.items()
    }
    scored = {k: v for k, v in items.items() if v["score"] is not None}
    gate_pass = {k: v for k, v in items.items() if not v["reasons"]}
    frozen_like: dict[str, dict] = {}
    dedup_path = artifacts / "deduplication.json"
    if dedup_path.is_file():
        dedup = json.loads(dedup_path.read_text(encoding="utf-8"))
        for identifier in dedup.get("accepted", []):
            if identifier in items:
                frozen_like[identifier] = items[identifier]

    # Deterministic replay order: the training shortlist sorts by (score, id).
    ordered = sorted(
        gate_pass,
        key=lambda key: (-(float(gate_pass[key]["score"][0]) if gate_pass[key]["score"] else 0.0), key),
    )
    quota_kept = apply_quota(
        gate_pass, field_limit=args.field_limit, skeleton_limit=args.skeleton_limit, order=ordered)
    positive = {k: v for k, v in scored.items()
                if v["score"] and float(v["score"][0]) > 0}

    report = {
        "artifacts": str(artifacts),
        "stages": {
            "all_evaluated": summarize(items),
            "fully_scored": summarize(scored),
            "positive_score": summarize(positive),
            "passed_training_gates": summarize(gate_pass),
            "training_shortlist_accepted": summarize(frozen_like),
        },
        "quota_replay": {
            "terminal_field_limit": args.field_limit,
            "skeleton_limit": args.skeleton_limit,
            "input_gate_passers": len(gate_pass),
            "kept_after_quota": len(quota_kept),
            "kept": quota_kept,
        },
        "training_shortlist": {
            "ids": sorted(frozen_like),
            "fields_and_skeletons": {
                identifier: {
                    "fields": sorted(terminal_fields(item["ast"])),
                    "skeleton": skeleton(item["ast"]),
                    "windows": list(windows(item["ast"])),
                    "direction": item["direction"],
                }
                for identifier, item in frozen_like.items()
            },
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"evaluated={len(items)} scored={len(scored)} positive={len(positive)} gate_pass={len(gate_pass)}")
    for stage, summary in report["stages"].items():
        if summary.get("n"):
            print(f"{stage}: n={summary['n']} fields={summary['unique_terminal_fields']} "
                  f"skeletons={summary['unique_skeletons']} hypotheses={summary['unique_hypotheses_skeleton_fields_direction']} "
                  f"single_field_share={summary['single_field_share']}")
    print(f"quota replay: {len(gate_pass)} -> {len(quota_kept)} kept")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
