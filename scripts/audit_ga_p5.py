"""Bounded P5 attribution, paired library review and real-data prefix checks."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from Genetic_Algorithm.cli import _tree
from Genetic_Algorithm.config import STAGES, load_config
from Genetic_Algorithm.cost_fitness import evaluate_dual_window
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.features import stage_fields
from Genetic_Algorithm.daily_intraday.operators import xs_beta_neutral
from Genetic_Algorithm.data import load_stage
from Genetic_Algorithm.exposure import training_residual, with_training_styles
from Genetic_Algorithm.incremental import reference_specs
from factor_common.labels import make_labels
from factor_common.metrics import _daily_ic


def account(panel, data, cfg, direction):
    start = max(data.stage.start, pd.Timestamp("2024-04-01"))
    book = evaluate_dual_window(panel, data, cfg, direction, start, data.stage.end)["all_costs"]
    ledger = book["ledger"]
    metrics = book["metrics"]
    quarterly = (1 + ledger["return"]).groupby(ledger.index.to_period("Q")).prod() - 1
    return dict(sharpe=metrics["sharpe"], net=metrics["total_return"],
                turnover=metrics["turnover"], quarters={str(k): v for k, v in quarterly.items()},
                fees=float(ledger.fee.sum()), slippage=float(ledger.slippage.sum()),
                funding=float(ledger.funding_cashflow.sum()))


def paired(candidate, reference, direction, ref_direction, data, cfg):
    mask = candidate.notna() & reference.notna() & data.quality_eligible
    residual = xs_beta_neutral(candidate, reference, mask)
    residual.loc[residual.std(axis=1, ddof=0) <= 1e-10] = np.nan
    mask &= residual.notna()
    start = max(data.stage.start, pd.Timestamp("2024-04-01"))
    labels = make_labels(data.opens, cfg.hold_days).where(mask)
    dates = labels.index
    labels.loc[dates + pd.Timedelta(days=1 + cfg.hold_days) > dates.to_period("Q").end_time] = np.nan
    daily = _daily_ic(residual.loc[start:], labels.loc[start:])
    daily = daily.loc[daily.n_pairs >= cfg.min_pairs]
    a = account(candidate.where(mask), data, cfg, direction)
    b = account(reference.where(mask), data, cfg, ref_direction)
    delta = {q: v - b["quarters"][q] for q, v in a["quarters"].items()}
    ic = float(daily.rank_ic.mean() * direction) if len(daily) else None
    sufficient = all((pd.to_datetime(daily.date).dt.to_period("Q") == pd.Period(q)).sum()
                     >= cfg.min_quarter_days for q in delta)
    result = dict(candidate=a, reference=b, delta=a["net"] - b["net"],
                  quarter_delta=delta, residual_ic=ic, days=len(daily), passed=False)
    if sufficient and ic is not None and np.isfinite(ic):
        result["residual"] = account(residual, data, cfg, direction)
        result["passed"] = bool(ic > 0 and result["delta"] > 0 and min(delta.values()) > 0
                                and result["residual"]["net"] > 0 and result["residual"]["sharpe"] > 0)
    return result


def panel(tree, data):
    return evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index].where(data.quality_eligible)


def load(h5, stage, cfg):
    if stage.end > pd.Timestamp("2025-12-31"):
        raise ValueError("outside P5 development period")
    data = load_stage(h5, stage, cfg.max_history, stage_fields(cfg), include_accounting=True)
    return with_training_styles(data, cfg, h5)


def review_training(folder, h5, cfg, out):
    """Use the most correlated reference first. Every trigger must pass."""
    from Genetic_Algorithm.artifacts import read_verified_manifest

    data = load(h5, STAGES["train"], cfg)
    short = load(h5, replace(data.stage, name="cutoff", end=pd.Timestamp("2024-09-30")), cfg)
    refs = {k: (panel(tree, data), sign) for k, tree, sign in reference_specs(cfg)}
    report = {"cutoffs": {}, "training_review": {}}
    for name in ("A", "H", "B", "C", "CH"):
        artifacts = folder / name / "artifacts"
        candidates = read_verified_manifest(artifacts / "training_candidates.json")["candidates"]
        for item in candidates:
            key = item["expression_id"]
            if key in report["cutoffs"]:
                continue
            tree = _tree(item["ast"])
            full, early = panel(tree, data), panel(tree, short)
            report["cutoffs"][key] = {
                "signal": check(full, early),
                "residual": check(training_residual(full, data.training_styles, cfg.min_pairs),
                                  training_residual(early, short.training_styles, cfg.min_pairs)),
            }
        out.write_text(json.dumps(report, indent=2, allow_nan=False))
    print("cutoffs", len(report["cutoffs"]), flush=True)
    for name in ("A", "H", "B", "C", "CH"):
        records = read_verified_manifest(folder / name / "artifacts/cost_fitness.json")["candidates"]
        for key, row in records.items():
            if row["reasons"] != ["training candidate too similar to fixed reference"]:
                continue
            seen = report["training_review"]
            if key in seen:
                seen[key]["arms"].append(name)
                continue
            triggers = [c for c in row["reference_comparison"]["comparisons"] if c["too_similar"]]
            triggers.sort(key=lambda c: (-c["return_correlation"], c["reference_id"]))
            assert triggers
            entry = seen[key] = {"arms": [name], "count": len(triggers), "checks": {}, "passed": True}
            candidate = panel(_tree(row["candidate_expression"]), data)
            for comp in triggers:
                ref = comp["reference_id"]
                reference, sign = refs[ref]
                try:
                    result = paired(candidate, reference, row["direction"], sign, data, cfg)
                except ValueError as exc:
                    result = {"passed": False, "unavailable": str(exc)}
                entry["checks"][ref] = result
                if not result["passed"]:
                    entry["passed"] = False
                    break
            print(name, len(seen), key[:12], entry["passed"], flush=True)
            out.write_text(json.dumps(report, indent=2, allow_nan=False))
    out.write_text(json.dumps(report, indent=2, allow_nan=False))


def check(left, right):
    prefix = left.loc[:right.index.max()]
    symbols = prefix.columns.union(right.columns)
    prefix = prefix.reindex(columns=symbols)
    right = right.reindex(columns=symbols)
    pd.testing.assert_frame_equal(prefix, right, check_exact=False, rtol=0, atol=1e-10)
    return float((prefix - right).abs().max().max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("h5", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--attribution", action="store_true")
    parser.add_argument("--training-review", action="store_true")
    args = parser.parse_args()
    cfg = replace(load_config(args.config), residual_ic_weight=1.0)
    if args.training_review:
        return review_training(args.artifacts, args.h5, cfg, args.out)

    def read(name):
        return json.loads((args.artifacts / name).read_text())
    candidates = read("training_candidates.json")["candidates"]
    validation = read("validation.json")["results"]
    refs = {k: (tree, sign) for k, tree, sign in reference_specs(cfg)}
    report = {}
    for stage in ("train", "validation"):
        data = load(args.h5, STAGES[stage], cfg)
        print(stage, data.opens.index.max(), flush=True)
        styles = data.training_styles
        if stage == "train":
            short = load(args.h5, replace(data.stage, name="cutoff", end=pd.Timestamp("2024-09-30")), cfg)
        for item in candidates:
            key = item["expression_id"]
            tree = _tree(item["ast"])
            direction = item["training_direction"]
            signal = panel(tree, data)
            row = report.setdefault(key, {})
            if stage == "train":
                early = panel(tree, short)
                row["cutoff"] = check(signal, early)
                row["residual_cutoff"] = check(
                    training_residual(signal, styles, cfg.min_pairs),
                    training_residual(early, short.training_styles, cfg.min_pairs))
                if args.attribution and key.startswith(("92b279", "01a5dd")):
                    name = "volatility" if key.startswith("92b279") else "funding"
                    def neutral(x, d):
                        return xs_beta_neutral(x, d.training_styles[name].reindex_like(x), d.quality_eligible)
                    template = neutral(signal, data)
                    row["template"] = dict(style=name, cutoff=check(template, neutral(early, short)),
                                           account=account(template, data, cfg, direction))
            elif args.attribution and key.startswith(("92b279", "01a5dd")):
                full = training_residual(signal, styles, cfg.min_pairs)
                original = validation[key]["exposure_residual"]["residual_net"]
                results = row["attribution"] = {"full": account(full, data, cfg, direction)}
                np.testing.assert_allclose(results["full"]["net"], original["total_return"], atol=1e-9)
                for name in styles:
                    subset = {k: v for k, v in styles.items() if k != name}
                    reduced = training_residual(signal, subset, cfg.min_pairs).where(full.notna())
                    if not reduced.notna().equals(full.notna()):
                        raise ValueError("unmatched leave-one-out cells")
                    results[name] = account(reduced, data, cfg, direction)
            for comp in validation[key].get("reference_similarity", {}).get("comparisons", []):
                if not comp["too_similar"]:
                    continue
                ref = comp["reference_id"]
                ref_tree, sign = refs[ref]
                review = row.setdefault("review", {}).setdefault(ref, {})
                review[stage] = paired(signal, panel(ref_tree, data), direction, sign, data, cfg)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
            print(stage, key[:12], flush=True)


if __name__ == "__main__":
    main()
