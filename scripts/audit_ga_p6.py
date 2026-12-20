"""P6 prefix and equivalence checks for the two historical top-LSR representations."""
from dataclasses import replace
from pathlib import Path
import argparse
import json

import pandas as pd

from Genetic_Algorithm.config import load_config, STAGES
from Genetic_Algorithm.cost_fitness import parameter_admission, training_parameter_stability
from Genetic_Algorithm.daily_intraday.expression import Node
from Genetic_Algorithm.economic_bank import simple_bank
from Genetic_Algorithm.evolution import _economic_bank, _training_evaluate, search_terminals
from Genetic_Algorithm.exposure import assess_exposure_residual, training_residual
from scripts.audit_ga_p5 import check, load, panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--validation", action="store_true")
    folder = (args := parser.parse_args()).folder
    cfg = load_config(folder / "ga45/config.json")
    h5 = folder / "inputs/crypto_quant.h5"
    raw = Node("rolling_std_available", (Node("top_sum_lsr_mean_1d"),), window=10)
    trees = [raw, Node("rank", (raw,))]
    if args.validation:
        if not all((p.parent / "search.done").exists() for p in folder.glob("*/config.json")):
            raise ValueError("finish searches before validation")
        stage = load(h5, STAGES["validation"], cfg)
        rows = [assess_exposure_residual(panel(t, stage), stage, cfg, -1, stage.training_styles)
                for t in trees]
        for field in ("residual_net", "residual_ic", "mean_r2", "matched_cells"):
            if rows[0][field] != rows[1][field]:
                raise ValueError(f"differing validation {field}")
        (folder / "scale_validation.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        return
    train = load(h5, STAGES["train"], cfg)
    short = load(h5, replace(train.stage, name="cutoff", end=pd.Timestamp("2024-09-30")), cfg)
    bank = [*simple_bank(search_terminals(cfg), cfg.windows), *_economic_bank(cfg)]
    maximum = max(check(panel(t, train), panel(t, short)) for t in bank)
    rows = []
    for tree in trees:
        score, eligible, reasons, _, direction = _training_evaluate(tree, train, cfg)
        from Genetic_Algorithm.daily_intraday.expression import expression_hash
        diagnostic = train.fitness_diagnostics[expression_hash(tree)]
        evidence = training_parameter_stability(tree, direction, train, cfg, diagnostic["scoring_period"])
        adjusted, passed, _ = parameter_admission(score, eligible, reasons, evidence, cfg)
        rows.append(dict(primary=score[0], adjusted=adjusted[0], passed=passed, direction=direction,
                         objective=diagnostic["rank_ic_objective"], neighbor=evidence["neighbor_objective_q25"]))
    if rows[0] != rows[1]:
        raise ValueError(f"training scores differ: {rows}")
    def residual(t, data):
        return training_residual(panel(t, data), data.training_styles, cfg.min_pairs,
                                 scale=cfg.residual_input_scale)
    deltas = [check(residual(t, train), residual(t, short)) for t in trees]
    alias = check(residual(raw, train), residual(trees[1], train))
    report = dict(training=train.fingerprint, formulas=len(bank), cutoff="2024-09-30",
                  max_abs_diff=maximum, residual_cutoff=deltas, alias_diff=alias, training_scores=rows)
    (folder / "scale_train.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
