"""Compare fixed P5 arms and historical P4 using train and validation artifacts only."""
import argparse
from collections import Counter
import json
import pandas as pd
from Genetic_Algorithm.evaluator import _frame_fingerprint
from pathlib import Path
from statistics import median

from Genetic_Algorithm.artifacts import read_verified_manifest
from scripts.run_ga_p5_comparison import ARMS, P4


def summarize(arm):
    folder = arm / "artifacts"
    def read(name):
        return read_verified_manifest(folder / (name + ".json"))

    val = read("validation")
    frozen = {c["expression_id"] for c in read("frozen")["candidates"]}
    data = read("cost_fitness")["candidates"]
    shortlist = [c["expression_id"] for c in read("training_candidates")["candidates"]]
    rows = val["results"]
    assert set(rows) == set(shortlist) and frozen <= set(val["accepted"])
    archive = read("search_research").get("checked_archive", {})
    generation = json.loads((folder / "generations.jsonl").read_text().splitlines()[-1])
    details = {}
    for key, record in rows.items():
        residual = record.get("exposure_residual", {})
        cost = record.get("cost_stability", {})
        residual_book = residual.get("residual_net", {})
        files = folder / "factor_results"
        prefix = f"gp_{key[:16]}.evaluation.all_costs__"
        validation_ids = {}
        for part in (("positions", "ledger") if files.is_dir() else ()):
            frame = pd.read_parquet(files / f"{prefix}{part}.parquet")
            if frame.index.max() > pd.Timestamp("2025-12-31"):
                raise ValueError("unexpected validation dates")
            validation_ids[part] = _frame_fingerprint(frame)
        details[key] = dict(
            ast=data[key]["candidate_expression"], direction=record["direction"],
            training_ids=data[key].get("selection_identities", {}),
            sharpe=record["net_sharpe"], net=record["all_costs_cumulative_return"],
            mean_ic=record["mean_ic"], worst_quarter=cost.get("worst_quarter_return"),
            residual_sharpe=residual_book.get("sharpe"), residual_net=residual_book.get("total_return"),
            residual_pass=residual.get("passed", False), cost_pass=cost.get("passed", False),
            frozen=key in frozen, accepted=key in val["accepted"],
            reasons=val.get("rejection_reasons", {}).get(key, []),
            recovered=key in archive.get("recovered_ids", []))
        if validation_ids:
            details[key]["validation_ids"] = validation_ids

    def unique(field, keys):
        identities = [details[k]["training_ids"].get(field) for k in keys]
        return None if None in identities else len(set(identities))
    def med(field):
        items = [row[field] for row in details.values() if row[field] is not None]
        return median(items) if items else None

    independent = [key for key, row in details.items()
                   if row["frozen"] and row["residual_pass"] and row["cost_pass"]]
    budget = arm / "budget.json"
    return dict(training=read("provenance")["stage_content_hashes"]["train"],
                validation=val["validation_fingerprint"],
                evaluations=generation["cumulative_evaluations"],
                calls=json.loads(budget.read_text())["calls_started"] if budget.exists() else None,
                parameter_calls=generation["cumulative_parameter_stability_backtests"],
                shortlisted=len(rows), accepted=len(val["accepted"]), frozen=len(frozen),
                unique={name: unique(name, rows) for name in ("signal", "positions", "returns")},
                median_sharpe=med("sharpe"), median_residual=med("residual_sharpe"),
                median_net=med("net"), median_worst_quarter=med("worst_quarter"),
                passed_residual=sum(r["residual_pass"] for r in details.values()),
                passed_cost=sum(r["cost_pass"] for r in details.values()),
                recovered=sum(r["recovered"] for r in details.values()),
                independent_ids=independent, independent=unique("returns", independent),
                failures=dict(Counter(reason for r in details.values() for reason in r["reasons"])),
                details=details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = {"P4": summarize(args.folder.parent / P4.name)}
    for name in ARMS:
        report[name] = summarize(args.folder / name)
    for field in ("training", "validation"):
        assert len({report[name][field] for name in ARMS}) == 1, field
    for high, low in (("A", "P4"), ("CH", "A"), ("H", "A"), ("CH", "C"), ("C", "A"), ("B", "A")):
        added = set(report[high]["details"]) - set(report[low]["details"])
        dropped = set(report[low]["details"]) - set(report[high]["details"])
        report[high].setdefault("changes", {})[low] = {"added": sorted(added), "dropped": sorted(dropped)}
    for source, repeat in [("P4", "A"), ("A", "H"), ("C", "CH")]:
        left = report[source]["details"]
        right = report[repeat]["details"]
        assert left.keys() == right.keys()
        for key, row in left.items():
            assert all(value == right[key][field] for field, value in row.items()
                       if field not in ("training_ids", "recovered")), (source, repeat, key)
    for arm, row in report.items():
        print(arm, {k: v for k, v in row.items() if k not in
                    ("details", "failures", "changes", "training", "validation")})
    identities = {}
    for name in ARMS:
        for key, row in report[name]["details"].items():
            ledger = row.get("validation_ids", {}).get("ledger")
            if ledger is not None:
                identities.setdefault(ledger, {}).setdefault(key, []).append(name)
    if identities:
        report["ledger_groups"] = identities
    (args.folder / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
