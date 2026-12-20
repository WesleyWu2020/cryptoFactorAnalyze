"""Retrospective diagnostic: does the *admission rule* explain the 2025 degradation?

Filter, with a zero-free-parameter rule (keep the initial five, plus only members whose
logged admission delta_combination_train_pearson_ic was > 0), re-evaluate on 2025.
Post-hoc on already-frozen artefacts: this is a diagnostic, not a validation result.
"""
import json, sys
from pathlib import Path

ROOT = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze")
sys.path.insert(0, str(ROOT))
import numpy as np
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import Stage, validation_pearson

RUN = ROOT / "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout"
config = json.loads((RUN / "config.json").read_text())
grammar = Grammar(config["max_tokens"], config["window_copies"])
init_meta = json.loads((RUN / "initial_pool.json").read_text())
INIT_NAMES = {m["name"] for m in init_meta["members"]}

val = Stage(RUN / "market_snapshot.h5", config, "validation")
print("validation ready", val.data_summary(), flush=True)

SEEDS, STEPS = config["seeds"], [0, 1024, 2048, 3072, 4096]

# admission delta per accepted formula, from the log
adm = {}
for strat in ("dfq", "random"):
    for seed in SEEDS:
        with (RUN / f"{strat}_{seed}" / "candidates.jsonl").open() as f:
            for line in f:
                e = json.loads(line)
                if e.get("delta_combination_train_pearson_ic") is not None:
                    adm[(strat, seed, e["formula"])] = e["delta_combination_train_pearson_ic"]

def ic(members):
    return validation_pearson(val.values([members], grammar), val) if members else None

rows = []
for strat in ("dfq", "random"):
    for seed in SEEDS:
        for step in STEPS:
            members = json.loads((RUN / f"{strat}_{seed}" / f"pool_{step:06d}.json").read_text())["members"]
            keep, drop = [], []
            for m in members:
                if m["name"] in INIT_NAMES or m["formula"] in INIT_NAMES:
                    keep.append(m); continue
                d = adm.get((strat, seed, m["formula"]))
                (keep if (d is not None and d > 0) else drop).append(m)
            row = {"arm": f"{strat}_{seed}", "step": step, "n": len(members),
                   "ic_full": ic(members), "ic_keep": ic(keep), "n_keep": len(keep),
                   "ic_drop": ic(keep[:-1] + drop) if drop else None, "n_drop": len(drop)}
            rows.append(row)
            print(f"{row['arm']} {step:>4}: n={row['n']:>3} full={row['ic_full']:.6f} "
                  f"keep(delta>0)={row['ic_keep']:.6f} [{row['n_keep']:>3}]", flush=True)

A = next(r["ic_full"] for r in rows if r["arm"] == "dfq_41" and r["step"] == 0)
print("\nbaseline A (initial five at step-0 weights, 2025 full year) =", round(A, 6))
print(f"\n{'arm':>10} {'step':>5} {'n':>4} {'C-A(full)':>10} {'K-A(keep)':>10} {'n_keep':>7}")
for r in rows:
    print(f"{r['arm']:>10} {r['step']:>5} {r['n']:>4} {r['ic_full']-A:>+10.6f} {r['ic_keep']-A:>+10.6f} {r['n_keep']:>7}")
Path("/sessions/modest-nice-bell100733/mnt/outputs/dfq_oos/admission_filter.json").write_text(json.dumps({"A": A, "rows": rows}, indent=2))
