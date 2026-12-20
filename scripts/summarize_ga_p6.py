"""Measure P6 outcomes by distinct validation ledgers, including aliases across seeds."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.daily_intraday.expression import expression_hash
from Genetic_Algorithm.economic_bank import simple_bank
from Genetic_Algorithm.evolution import _economic_bank, search_terminals
from scripts.run_ga_p6 import ARMS
from scripts.summarize_ga_p5 import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    cfg = load_config(folder / "ga45/config.json")
    economics = {expression_hash(tree): name.split("/")[0] for tree, name in _economic_bank(cfg).items()}
    singles = {expression_hash(t) for t in simple_bank(search_terminals(cfg), cfg.windows)}
    summaries = {}
    registries = defaultdict(list)
    for name in ARMS:
        summary = summarize(folder / name)
        artifacts = folder / name / "artifacts"
        candidates = read_verified_manifest(artifacts / "cost_fitness.json")["candidates"]
        if name == "simple" and set(candidates) != singles:
            raise ValueError("enumeration drift")
        summary["evaluated_templates"] = dict(Counter(economics[k] for k in candidates if k in economics))
        summary["template_shortlist"] = [k for k in summary["details"] if k in economics]
        summary["template_frozen"] = [k for k in summary["template_shortlist"] if summary["details"][k]["frozen"]]
        for key, row in summary["details"].items():
            registries[row["validation_ids"]["ledger"]].append((name, key))
        summaries[name] = summary
    for field in ("training", "validation"):
        if len({row[field] for row in summaries.values()}) != 1:
            raise ValueError(f"unmatched {field} panels")
    for name, row in summaries.items():
        print(name, {k: v for k, v in row.items() if k in (
            "evaluations", "calls", "shortlisted", "passed_cost", "passed_residual", "frozen",
            "independent", "median_sharpe", "median_residual", "evaluated_templates", "template_shortlist")})
    pooled = {}
    for label, arms in (("ga", ARMS[2:]), ("simple", ["simple"]), ("scale", ["scale"])):
        unique = {}
        for name in arms:
            for key, row in summaries[name]["details"].items():
                ledger = row["validation_ids"]["ledger"]
                item = unique.setdefault(ledger, dict(sharpe=row["sharpe"], net=row["net"],
                                                      frozen=False, independent=False))
                item["frozen"] |= row["frozen"]
                item["independent"] |= key in summaries[name]["independent_ids"]
        pooled[label] = dict(ledgers=len(unique), frozen=sum(v["frozen"] for v in unique.values()),
                             independent=sum(v["independent"] for v in unique.values()),
                             median_sharpe=median(v["sharpe"] for v in unique.values()) if unique else None,
                             positive=sum(v["net"] > 0 for v in unique.values()))
    print(pooled)
    output = dict(arms=summaries, pooled=pooled, validation_ledger_groups=registries)
    (folder / "comparison.json").write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
