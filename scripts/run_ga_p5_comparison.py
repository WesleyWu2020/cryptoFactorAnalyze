"""Seed-45 paired P5 search with immutable runtimes and a training barrier."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot

ARMS = {"A": (0, False), "H": (0, True), "B": (1, False),
        "C": (.6, False), "CH": (.6, True)}
ROOT = Path(__file__).resolve().parents[1]
P4 = ROOT / "Genetic_Algorithm/runs/ga_external_daily_repaired_p4_rankic_templates_20261219T101544Z"
INPUT = P4.with_suffix(".inputs") / "crypto_quant.h5"

# Limit actual training backtest invocations, including preparation and neighbors.
# The existing chronological budget changes scheduling and is specific to other calendars.
SEARCH = """
import json, sys
from pathlib import Path
from Genetic_Algorithm.cli import main
from Genetic_Algorithm.search_budget import run_accounted_backtest

counter = Path(sys.argv.pop(1))
count = 0
def charge(code, offset):
    global count
    count += 1
    if count > 3000:
        raise SystemExit("P5 training physical-call cap exceeded")

monitor = sys.monitoring
monitor.use_tool_id(4, "p5-account-count")
monitor.register_callback(4, monitor.events.PY_START, charge)
monitor.set_local_events(4, run_accounted_backtest.__code__, monitor.events.PY_START)
try:
    sys.exit(main())
finally:
    counter.write_text(json.dumps({"calls_started": min(count, 3000), "cap": 3000}))
"""


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    config = json.loads(next((ROOT / "Genetic_Algorithm/configs").glob("*p4_rankic_templates*")).read_text())
    manifest = {}
    for name, (weight, archive) in ARMS.items():
        arm = folder / name
        arm.mkdir()
        path = arm / "config.json"
        settings = dict(config, validation_limit=9, residual_ic_weight=weight,
                        nominate_checked_archive=archive)
        path.write_text(json.dumps(settings, indent=2, sort_keys=True))
        cfg = load_config(path)
        assert (cfg.population, cfg.generations, cfg.seed, cfg.cross_regime_elites) == (48, 12, 45, False)
        create_runtime_snapshot(ROOT, arm / "runtime", path)
        manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "arms.json").write_text(json.dumps(manifest, indent=2))


def execute(arm, stage, h5):
    runtime = arm / "runtime"
    artifacts = arm / "artifacts"
    if stage == "search":
        args = ["-c", SEARCH, str(arm / "budget.json"), stage,
                "--config", str(runtime / "launch_config.json"), "--progress", str(arm / "progress.json")]
    else:
        args = ["-m", "Genetic_Algorithm", stage]
    args += ["--run-dir", str(artifacts)]
    if stage != "freeze":
        args += ["--h5", str(h5)]
    env = dict(os.environ, PYTHONPATH=str(runtime), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    print(arm.name, stage, flush=True)
    with (arm / (stage + ".log")).open("a") as log:
        subprocess.run([sys.executable, "-B", "-u", *args], cwd=runtime, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    (arm / (stage + ".done")).touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--h5", type=Path, default=INPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    h5 = args.h5.absolute()
    if not h5.is_file() or not (h5.parent / "external_daily_cmc100").is_dir():
        parser.error("require H5 with adjacent repaired external_daily_cmc100 panels")
    if not args.resume:
        prepare(folder)
    manifest = json.loads((folder / "arms.json").read_text())
    if set(manifest) != set(ARMS):
        raise ValueError("missing comparison arm")
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for stage in ("search", "validate", "freeze"):
            futures = []
            for name in ("CH", "B", "A", "C", "H"):
                arm = folder / name
                if hashlib.sha256((arm / "runtime/launch_config.json").read_bytes()).hexdigest() != manifest[name]:
                    raise ValueError("changed launch config")
                if not (arm / (stage + ".done")).exists():
                    futures.append(workers.submit(execute, arm, stage, h5))
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
