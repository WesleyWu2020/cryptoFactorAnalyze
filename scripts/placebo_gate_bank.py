#!/usr/bin/env python
"""S3.4 placebo null-calibration bank for a GA search configuration.

Reuses ``research_protocol``: epoch-anchored past-block displacement
(``block_lags`` / ``placebo_data``) shifts every feature panel backwards by
31-60 days in 30-day blocks so a factor keeps its time-series structure but
loses alignment with forward returns. The same (optionally reduced) genetic
search is run on each null panel; the maximum positive training score per
null world forms the empirical null distribution, and ``empirical_gate``
maps a candidate score to an exceedance rate.

No 2025/2026 label is read. Usage:
    # one reduced-budget run on the real panel (same budget as null worlds)
    ./.venv/bin/python scripts/placebo_gate_bank.py --mode real \
        --input-dir Genetic_Algorithm/runs/<run>.inputs \
        --config Genetic_Algorithm/configs/<config>.json \
        --output-dir outputs/placebo_bank_<tag> --population 16 --generations 4 --seed 45
    # null worlds (repeat index r=0..R-1)
    ./.venv/bin/python scripts/placebo_gate_bank.py --mode placebo --repeats 6 \
        --input-dir ... --config ... --output-dir ... --population 16 --generations 4
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from Genetic_Algorithm.config import STAGES, load_config
from Genetic_Algorithm.daily_intraday.features import stage_fields
from Genetic_Algorithm.data import load_stage
from Genetic_Algorithm.evolution import search
from Genetic_Algorithm.research_protocol import block_lags, empirical_gate, placebo_data


def _best_score(result) -> float | None:
    scores = []
    for candidate in result.candidates:
        if not candidate.eligible or not candidate.score:
            continue
        value = candidate.score[0]
        if value is not None and np.isfinite(float(value)):
            scores.append(float(value))
    return max(scores) if scores else None


def _reduced(config, args):
    return replace(
        config,
        population=int(args.population),
        generations=int(args.generations),
        seed=int(args.seed),
        training_parameter_stability_top_k=int(args.stability_top_k),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("real", "placebo"), required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--stability-top-k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=20261219)
    args = parser.parse_args()

    config = _reduced(load_config(args.config), args)
    h5 = Path(args.input_dir) / "crypto_quant.h5"
    train = load_stage(h5, STAGES["train"], config.max_history, stage_fields(config),
                       include_accounting=True)
    if config.residual_ic_weight:
        from Genetic_Algorithm.exposure import with_training_styles
        train = with_training_styles(train, config, h5)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if args.mode == "real":
        started = time.time()
        panel = replace(train, fitness_diagnostics={}, selection_evidence={})
        result = search(panel, config)
        record = {
            "mode": "real", "population": config.population, "generations": config.generations,
            "seed": config.seed, "best_score": _best_score(result),
            "eligible": int(sum(1 for c in result.candidates if c.eligible)),
            "evaluations": int(result.evaluations),
            "attempted_trees": int(sum(entry.get("attempted_trees", 0) for entry in result.generation_log)),
            "seconds": round(time.time() - started, 1),
        }
        if config.residual_ic_weight or config.nominate_checked_archive:
            record.update(
                train_end=str(train.opens.index.max().date()),
                training_fingerprint=train.fingerprint,
                residual_ic_weight=config.residual_ic_weight,
                checked_archive=result.research_diagnostics.get("checked_archive"),
                objectives={
                    key: detail["rank_ic_objective"]
                    for key, detail in result.fitness_diagnostics.items()
                    if "rank_ic_objective" in detail
                },
            )
        (output / "real.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(record, ensure_ascii=False))
        return

    worlds_dir = output / "worlds"
    worlds_dir.mkdir(exist_ok=True)
    for index in range(int(args.repeats)):
        target = worlds_dir / f"null_{index + 1:02d}.json"
        if target.is_file():
            print(f"skip existing {target.name}")
            continue
        started = time.time()
        lags = block_lags(train.eligible.index, seed=int(args.seed_base) + index)
        panel = placebo_data(train, lags)
        result = search(panel, config)
        record = {
            "replicate": index + 1, "lag_seed": int(args.seed_base) + index,
            "best_score": _best_score(result),
            "eligible": int(sum(1 for c in result.candidates if c.eligible)),
            "seconds": round(time.time() - started, 1),
        }
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    maxima = []
    for index in range(int(args.repeats)):
        record = json.loads((worlds_dir / f"null_{index + 1:02d}.json").read_text())
        value = record.get("best_score")
        maxima.append(float(value) if value is not None and float(value) > 0 else None)
    summary = {
        "mode": "placebo", "population": config.population, "generations": config.generations,
        "seed": config.seed, "repeats": len(maxima), "maxima": maxima,
        "positive_maxima": [value for value in maxima if value is not None],
    }
    real_path = output / "real.json"
    if real_path.is_file():
        real = json.loads(real_path.read_text())
        observed = real.get("best_score")
        if observed is not None and observed > 0 and maxima:
            summary["real_best_score"] = observed
            summary["empirical_gate_alpha_0.05"] = empirical_gate(
                float(observed), maxima, alpha=0.05, expected_repeats=len(maxima))
            summary["empirical_gate_alpha_0.10"] = empirical_gate(
                float(observed), maxima, alpha=0.10, expected_repeats=len(maxima))
    (output / "bank.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
