"""Read-only recompute of 2025 validation pool IC from the delivered run's frozen pools.

Reads only the frozen market_snapshot.h5 (as_of 2025-12-31). No 2026 stage is built.
"""
import json, sys
from pathlib import Path

ROOT = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze")
sys.path.insert(0, str(ROOT))

import numpy as np

from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import Stage, validation_pearson

RUN = ROOT / "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout"
H5 = RUN / "market_snapshot.h5"
config = json.loads((RUN / "config.json").read_text())

grammar = Grammar(config["max_tokens"], config["window_copies"])
print("building validation stage (as_of 2025-12-31)...", flush=True)
val = Stage(H5, config, "validation")
print("validation ready:", val.data_summary(), flush=True)

SEEDS = config["seeds"]
STEPS = [0, 1024, 2048, 3072, 4096]
INITIAL_NAMES = set(json.loads((RUN / "initial_pool.json").read_text())["declared_formulas"]) | {
    m["name"] for m in json.loads((RUN / "initial_pool.json").read_text())["members"]}

def pool_members(path):
    return json.loads(path.read_text())["members"]

results = {}
for strat in ("dfq", "random"):
    for seed in SEEDS:
        for step in STEPS:
            p = RUN / f"{strat}_{seed}" / f"pool_{step:06d}.json"
            members = pool_members(p)
            full = validation_pearson(val.values([members], grammar), val)
            # B: keep only the initial-five members but with the pool's *current* weights
            init = [m for m in members if m["name"] in INITIAL_NAMES]
            b = validation_pearson(val.values([init], grammar), val) if len(init) == 5 else None
            results[(strat, seed, step)] = {"n": len(members), "full": full, "init_only": b}
            print(f"{strat}_{seed} step {step:>4}: members={len(members):>3} full={full:.6f} "
                  f"init-only(current w)={b:.6f}", flush=True)

out = {"validation_ready": True,
       "results": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in results.items()}}
(Path("/sessions/modest-nice-bell100733/mnt/outputs/dfq_oos") / "validation_recompute.json").write_text(
    json.dumps(out, indent=2))

print()
print("=" * 70)
print("per-arm best checkpoint by validation pool IC")
print("=" * 70)
for strat in ("dfq", "random"):
    for seed in SEEDS:
        rows = [(s, results[(strat, seed, s)]["full"]) for s in STEPS]
        best = max(rows, key=lambda r: (r[1], -r[0]))
        print(f"{strat}_{seed}: best step={best[0]} ic={best[1]:.6f}   "
              f"step0={results[(strat,seed,0)]['full']:.6f}   delta={best[1]-results[(strat,seed,0)]['full']:+.6f}")
print()
print("=" * 70)
print("seed-mean and equal-weight ensemble of the 5 seeds, per step")
print("=" * 70)
for step in STEPS:
    for strat in ("dfq", "random"):
        vals = [results[(strat, s, step)]["full"] for s in SEEDS]
        print(f"step {step:>4} {strat:>6}: seed-mean={np.nanmean(vals):.6f}  spread={np.nanmax(vals)-np.nanmin(vals):.6f}")
