"""Decompose WHY the pool degrades on 2025: refit scale vs member quality vs dilution.

Same frozen pools, four weighting schemes, 2025 full-year validation IC.
  A  : initial five at step-0 weights (baseline)
  C  : logged Adam weights (what was shipped)
  Se : sign(w)*1 for every member (learned direction, equal magnitude) -- isolates the fit
  As : A's five at their step-0 weights + each added member at 10% of a base weight (overlay protocol)
"""
import json, sys
from pathlib import Path

ROOT = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze")
sys.path.insert(0, str(ROOT))
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import Stage, validation_pearson

RUN = ROOT / "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout"
config = json.loads((RUN / "config.json").read_text())
grammar = Grammar(config["max_tokens"], config["window_copies"])
INIT_NAMES = {m["name"] for m in json.loads((RUN / "initial_pool.json").read_text())["members"]}

val = Stage(RUN / "market_snapshot.h5", config, "validation")
print("valid", val.data_summary(), flush=True)

def ic(members):
    return validation_pearson(val.values([members], grammar), val)

def reweight(members, fn):
    return [{**m, "weight": float(fn(m))} for m in members]

base0 = json.loads((RUN / "dfq_41" / "pool_000000.json").read_text())["members"]
A = ic(base0)
print(f"A (initial five, step-0 weights) = {A:.6f}\n")

print(f"{'arm':>10} {'step':>5} {'C':>9} {'Se':>9} {'As':>9} {'C-A':>9} {'Se-A':>9} {'As-A':>9}")
out = []
for strat in ("dfq", "random"):
    for seed in config["seeds"]:
        for step in (1024, 4096):
            members = json.loads((RUN / f"{strat}_{seed}" / f"pool_{step:06d}.json").read_text())["members"]
            c = ic(members)
            se = ic(reweight(members, lambda m: 1.0 if m["weight"] >= 0 else -1.0))
            added = [m for m in members if m["name"] not in INIT_NAMES]
            base_w = {m["name"]: m["weight"] for m in base0}
            asm = [{"name": m["name"], "formula": m["formula"], "ast": m["ast"], "rpn": m["rpn"],
                    "weight": base_w.get(m["name"], 0.0)} for m in members if m["name"] in INIT_NAMES]
            # base five keep step-0 weights; each added member gets 10% of the mean base magnitude
            scale = 0.10 * sum(abs(v) for v in base_w.values()) / len(base_w)
            asm += [{**m, "weight": scale * (1.0 if m["weight"] >= 0 else -1.0)} for m in added]
            a_s = ic(asm)
            out.append({"arm": f"{strat}_{seed}", "step": step, "C": c, "Se": se, "As": a_s})
            print(f"{strat}_{seed:>2} {step:>5} {c:>9.6f} {se:>9.6f} {a_s:>9.6f} "
                  f"{c-A:>+9.6f} {se-A:>+9.6f} {a_s-A:>+9.6f}", flush=True)

Path("/sessions/modest-nice-bell100733/mnt/outputs/dfq_oos/weighting_decomp.json").write_text(
    json.dumps({"A": A, "rows": out}, indent=2))
