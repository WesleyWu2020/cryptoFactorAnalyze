"""Run the P6 fixed enumeration, scale control, GA seeds and small-budget null bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot, verify_runtime_snapshot
from Genetic_Algorithm.research_protocol import empirical_gate
from scripts.run_ga_p5_comparison import ROOT, execute

CONFIG = ROOT / "Genetic_Algorithm/configs/external_daily_cmc100_p6.json"
ARMS = ("simple", "scale", "ga45", "ga46", "ga47", "ga48", "ga49")
SEED_BASE = 6122001


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    inputs = folder / "inputs"
    inputs.mkdir()
    (inputs / "crypto_quant.h5").symlink_to(ROOT / "data/crypto_quant_cmc100_research.h5")
    (inputs / "external_daily_cmc100").symlink_to(ROOT / "data/external_daily_cmc100_repaired")
    base = json.loads(CONFIG.read_text())
    manifest = {}
    for name in ARMS:
        settings = dict(base)
        if name == "simple":
            settings.update(enumerate_simple=True, economic_templates=False, population=230,
                            generations=1, training_parameter_stability_top_k=120)
        elif name == "scale":
            settings["economic_templates"] = False
        else:
            settings["seed"] = int(name[2:])
        path = folder / name / "config.json"
        path.parent.mkdir()
        path.write_text(json.dumps(settings, indent=2, sort_keys=True))
        cfg = load_config(path)
        if cfg.cross_regime_elites or cfg.chronological_search:
            raise ValueError("P6 requires the annual training-only search")
        create_runtime_snapshot(ROOT, path.parent / "runtime", path)
        manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "arms.json").write_text(json.dumps(manifest, indent=2))
    (folder / "null").mkdir()
    (folder / "null/runner.py").write_bytes((ROOT / "scripts/placebo_gate_bank.py").read_bytes())


def subrun(folder, number):
    arm = folder / "ga45"
    runtime = arm / "runtime"
    root = folder / "null"
    out = root / str(number)
    out.mkdir(exist_ok=True)
    mode = "real" if number == 0 else "placebo"
    args = [sys.executable, "-B", "-u", str(root / "runner.py"), "--mode", mode,
            "--input-dir", str(folder / "inputs"), "--config", str(runtime / "launch_config.json"),
            "--output-dir", str(out), "--population", "8", "--generations", "2",
            "--stability-top-k", "1", "--seed", "45"]
    if number:
        args.extend(["--repeats", "11", "--seed-base", str(SEED_BASE + (number - 1) * 11)])
    with (out / "run.log").open("a") as log:
        subprocess.run(args, env=dict(os.environ, PYTHONPATH=str(runtime), OPENBLAS_NUM_THREADS="1",
                                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1"),
                       cwd=runtime, stdout=log, stderr=subprocess.STDOUT, check=True)


def summarize_null(root):
    real = json.loads((root / "0/real.json").read_text())
    worlds = [json.loads(p.read_text()) for p in sorted(root.glob("*/worlds/null_*.json"))]
    if sorted(x["lag_seed"] for x in worlds) != list(range(SEED_BASE, SEED_BASE + 99)):
        raise ValueError("incomplete or duplicate lag seeds")
    scores = [max(0., x["best_score"] or 0.) or None for x in worlds]
    observed = real["best_score"]
    gate = (empirical_gate(observed, scores, expected_repeats=99) if observed and observed > 0
            else dict(passed=False, exceedance_rate=1., exceedances=99, repeats=99))
    gate["scope"] = "P6 seed 45, population 8, generations 2, top 1"
    (root / "summary.json").write_text(json.dumps(dict(real=real, worlds=worlds, gate=gate),
                                                 indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    folder = args.folder.absolute()
    if not args.resume:
        prepare(folder)
    manifest = json.loads((folder / "arms.json").read_text())
    for name in ARMS:
        snapshot = verify_runtime_snapshot(folder / name / "runtime")
        if not snapshot or snapshot["config_sha256"] != manifest[name]:
            raise ValueError("runtime identity changed")
    h5 = folder / "inputs/crypto_quant.h5"
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for stage in ("search", "validate", "freeze"):
            jobs = []
            for name in ARMS:
                arm = folder / name
                if not (arm / (stage + ".done")).exists():
                    jobs.append(workers.submit(execute, arm, stage, h5))
            for job in jobs:
                job.result()
        jobs = [workers.submit(subrun, folder, i) for i in range(10)]
        for job in jobs:
            job.result()
    summarize_null(folder / "null")


if __name__ == "__main__":
    main()
