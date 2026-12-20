"""Regenerate and freeze equal-budget PPO and uniform-random banks by cutoff."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from Reinforcement_Learning import runner
from .common import ARMS, FOLDS, START, config, stage, verify_inputs


def generate(out, fold):
    name, inner, _, _ = fold
    path = out / name
    path.mkdir(exist_ok=True)
    if (path / "generation_receipt.json").exists():
        runner.verify_artifact(path, "generated.json", runner.load(path / "generation_receipt.json")["sha256"])
        return name
    cutoff = inner - pd.Timedelta(days=1)
    with (path / "generation.log").open("w") as log, redirect_stdout(log):
        market = stage(START, cutoff, training=True)
        cfg = market.config
        grammar = runner.make_grammar(cfg)
        initial = runner.make_pool(market, cfg)
        runner.init_pool(initial, grammar)
        runner.dump(path / "initial.json", initial.freeze())
        base = initial.freeze()
        serialized_base = runner.load(path / "initial.json")
        banks = []
        for arm in ARMS:
            for seed in cfg["seeds"]:
                arm_path = path / f"{arm}_{seed}"
                summary = arm_path / "summary.json"
                if arm_path.is_dir() and not summary.exists():
                    archived = Path(mkdtemp(prefix="interrupted_", dir=path))
                    arm_path.rename(archived / arm_path.name)
                result = runner.load(summary) if summary.exists() else runner.run_arm(
                    path, market, cfg, grammar, seed, arm, base)
                cp = result["checkpoints"][-1]
                runner.verify_artifact(path, cp["pool"], cp["pool_sha256"])
                assert result["token_steps"] == config()["steps"]
                assert result["terminal_events"] == result["completed_formulas"]
                members = runner.load(path / cp["pool"])["members"]
                assert members[:len(base)] == serialized_base
                banks.append({"arm": arm, "seed": seed, "members": members[len(base):],
                              "checkpoint": cp, "summary": result})
        runner.dump(path / "generated.json", {"cutoff": cutoff, "base": base, "banks": banks,
                                              "market": market.fingerprints()})
    return name


def main(out, workers):
    inputs = verify_inputs()
    out.mkdir(parents=True, exist_ok=True)
    paths = list(Path(__file__).parent.glob("*.py"))
    design = out / "generation_design.json"
    if design.exists():
        recorded = runner.load(design)
        if recorded["inputs"] != inputs or recorded["config"] != config():
            raise ValueError("training inputs changed since the existing generation")
    else:
        runner.dump(design, {"inputs": inputs, "config": config(), "folds": FOLDS,
                    "code": {path.name: runner.digest(path) for path in paths if path.name in {"common.py", "generate.py"}},
                    "dependencies": {**runner.code_fingerprints(), **runner.mining_code_fingerprints()}})
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {name: pool.submit(generate, out, fold) for fold in FOLDS for name in (fold[0],)}
        for name, job in jobs.items():
            print("Frozen", job.result(), flush=True)
            runner.dump(out / name / "generation_receipt.json",
                        {"sha256": runner.digest(out / name / "generated.json")})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    main(args.out.resolve(), args.workers)
