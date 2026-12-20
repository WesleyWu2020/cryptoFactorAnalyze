"""Command line entry point for the 2026 four-stage DFQ run."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import pipeline, precheck, protocol, report

ROOT = protocol.ROOT
DEFAULT_DATA = ROOT / "data" / "crypto_quant.h5"

DESIGN = {
    "id": "dfq_2026_four_stage_v1",
    "evidence_class": "single_frozen_four_stage_historical_run",
    "question": ("Only formulas mined on 2024, with 2025 full-year checkpoint selection, "
                 "does DFQ beat the refit initial five-formula pool and an equal-budget random search "
                 "on after-cost performance in both 2026 test windows?"),
    "calendar_utc_inclusive": {
        "train": ["2024-01-01", "2024-12-31"],
        "validation": ["2025-01-01", "2025-12-31"],
        "test_1": ["2026-01-01", "2026-06-30"],
        "test_2": ["2026-07-01", "2026-12-01"],
    },
    "arms": {
        "initial": "v1 five formulas, weights refit once on 2024, shared start of both generated arms",
        "random": "same grammar, legal-action mask, initial pool and token budget; uniform legal actions",
        "dfq": "Maskable PPO, shared Transformer, same pool optimiser, checkpoint scoring and ensembling",
    },
    "budget": {"seeds": [41, 42, 43, 44, 45], "tokens_per_seed": 4096,
               "checkpoints": [0, 1024, 2048, 3072, 4096],
               "transformer": {"layers": 2, "d_model": 64, "heads": 4, "ffn": 256, "dropout": 0.1},
               "ppo": {"n_steps": 512, "n_epochs": 4, "batch_size": 64},
               "pool": {"capacity": 200, "adam_steps": 256}},
    "checkpoint_selection": {
        "window": ["2025-01-01", "2025-12-31"],
        "criterion": "mean daily cross-sectional Pearson IC over mature validation days",
        "tie_break": "earliest step",
        "allow_step_zero": True,
        "quarterly_2025_used_for_selection": False,
    },
    "ensembling": "standardise each selected sub-pool per day, then equal-weight the five seeds; no renorm after",
    "evaluation": {
        "frequency": "UTC daily",
        "execution": "next open (t+1)",
        "holding_days": 3,
        "groups": 5,
        "rebalance_anchor": "2024-01-01",
        "tie_policy": "symmetric_fractional",
        "fee_per_side": 0.0005,
        "slippage_per_side": 0.001,
        "funding": "true events, strict mark price",
        "accounts": "one independent account per stage, entry and final liquidation costs included",
        "note": "This is the historical t+1 convention, not the 2027 forward paper t+2 convention.",
    },
    "inference": {
        "primary": "dfq-initial",
        "key_control": "dfq-random",
        "metric": "daily paired difference of all-costs long-short net returns",
        "hac_lag_days": 3,
        "bootstrap": {"type": "moving block", "block_days": 5, "draws": 10000, "seed": 20261201,
                      "sensitivity_blocks": [3, 9], "circular": False},
        "interval": "percentile 95% of the block bootstrap, plus Newey-West 95% interval",
        "policy": "five seeds are integrated into one strategy; they are not five market samples",
    },
    "decision_rules_ordered": [
        {"id": "expand", "when": ("both test stages: dfq-initial mean >= 1.0 bp/day with CI low > 0 and "
                                  "dfq-random mean >= 0.5 bp/day with CI low > 0"),
         "verdict": "有依据扩大训练"},
        {"id": "consistent", "when": ("both test stages: dfq-initial mean > 0 and CI low > 0 and "
                                      "dfq-random mean > 0"),
         "verdict": "两段一致的精确正增量，保留 DFQ 作为研究工具"},
        {"id": "imprecise", "when": "both test stages: dfq-initial mean > 0 and dfq-random mean > 0",
         "verdict": "观察到正增量，证据仍不精确"},
        {"id": "divergent", "when": "one test stage positive and the other negative on dfq-initial",
         "verdict": "两段分化，不扩大训练"},
        {"id": "negative", "when": "otherwise",
         "verdict": "未观察到可复现增量，不扩大训练"},
    ],
    "data_rules": {
        "source": "local crypto_quant H5, Binance USDT perpetual daily bars, PIT Top50, real funding events",
        "train_reads": "as_of 2024-12-31",
        "validation_reads": "as_of 2025-12-31",
        "test_reads": "only after frozen.json exists; cutoff 2026-12-01",
        "label_maturity": "exit open must exist inside the stage",
        "no_zero_fill": True,
    },
    "prohibitions": [
        "no live trading",
        "no reuse of v1 PPO weights, pool weights, mined formulas, pools, cached fitness or selections",
        "no change to model, direction, universe, costs, formulas or metrics after test_1 is opened",
        "no overwrite of prior run directories",
    ],
}


def design_payload(config: dict) -> dict:
    return {**DESIGN, "config_sha256_inputs": {"stages": config["stages"],
                                               "seeds": config["seeds"],
                                               "steps": config["steps"]},
            "authorization": config["authorization"], "created_utc": protocol.utc_now()}


def plan(config: dict, run: Path) -> dict:
    protocol.verify_config(config)
    run.mkdir(parents=True, exist_ok=True)
    design = run / "design.json"
    if design.exists():
        raise ValueError("design already frozen in this run directory")
    protocol.dump(design, design_payload(config))
    plan_md = run / "PLAN.md"
    protocol.dump(run / "receipts" / "plan_freeze.json", {
        "time_utc": protocol.utc_now(), "design_sha256": protocol.digest(design),
        "config_sha256": protocol.digest(Path(config["_source"])),
        "plan_md_sha256": protocol.digest(plan_md) if plan_md.is_file() else None,
        "statement": "Design, calendar, inference parameters and decision rules frozen before any training or test read.",
    })
    return design_payload(config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, *, data=True):
        node = sub.add_parser(name)
        node.add_argument("--run", type=Path, required=True)
        if data:
            node.add_argument("--data", type=Path)
            node.add_argument("--out", type=Path)
        return node

    planner = add("plan", data=False)
    planner.add_argument("--config", type=Path, required=True)
    checker = add("precheck")
    checker.add_argument("--config", type=Path, required=True)
    trainer = add("train")
    trainer.add_argument("--config", type=Path, required=True)
    for name in ("snapshot", "evaluate", "audit", "replay", "report", "checkpoints"):
        add(name)
    args = parser.parse_args()
    run = args.run.resolve()

    if args.command == "plan":
        config = protocol.load_config(args.config)
        config["_source"] = str(args.config.resolve())
        plan(config, run)
    elif args.command == "precheck":
        config = protocol.load_config(args.config)
        precheck.run_precheck(run, (args.data or DEFAULT_DATA).resolve(), config)
    elif args.command == "train":
        config = protocol.load_config(args.config)
        pipeline.train(config, (args.data or DEFAULT_DATA).resolve(), run)
    else:
        data = args.data
        if data is None:
            frozen_market = run / "market_snapshot.h5"
            data = frozen_market if frozen_market.exists() else DEFAULT_DATA
        if args.command == "snapshot":
            pipeline.snapshot(run, (args.data or DEFAULT_DATA).resolve(), args.out or run / "market_snapshot.h5")
        elif args.command == "evaluate":
            pipeline.evaluate(run, data.resolve(), args.out or run / "evaluation")
        elif args.command == "replay":
            pipeline.evaluate(run, data.resolve(), args.out or run / "replay", replay=True)
        elif args.command == "audit":
            pipeline.audit(run, data.resolve(), args.out or run / "audit")
        elif args.command == "checkpoints":
            pipeline.checkpoint_table(run).to_csv(run / "checkpoints.csv", index=False)
        elif args.command == "report":
            print(report.write(run, evaluation=args.out))


if __name__ == "__main__":
    main()
