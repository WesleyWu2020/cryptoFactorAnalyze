"""Resolution floor of the checkpoint-selection criterion.

How big is the sampling noise of a 2025 full-year mean daily Pearson IC, and how
much noise does 'argmax over 5 checkpoints x 5 seeds' add?
"""
import json, sys
from pathlib import Path
ROOT = Path("/sessions/modest-nice-bell100733/mnt/cryptoFactorAnalyze")
sys.path.insert(0, str(ROOT))
import numpy as np
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import Stage
from Reinforcement_Learning.pool import daily_ic, finite_mean

RUN = ROOT / "Reinforcement_Learning/runs/dfq_2024_train_2026_heldout"
config = json.loads((RUN / "config.json").read_text())
grammar = Grammar(config["max_tokens"], config["window_copies"])
val = Stage(RUN / "market_snapshot.h5", config, "validation")
labels = val.labels.to_numpy()

def series(members):
    v = val.values([members], grammar).to_numpy()[val.sample]
    return daily_ic(v, labels[val.sample])[0]

def stats(x, name):
    x = x[np.isfinite(x)]
    n = len(x)
    mu = x.mean()
    sd = x.std(ddof=1)
    rho = np.corrcoef(x[:-1], x[1:])[0, 1]
    # HAC (Newey-West, 3 lags) long-run variance of the mean
    g = [np.cov(x[:-k], x[k:])[0, 1] for k in range(1, 4)]
    lrv = sd**2 + 2 * sum((1 - k / 4) * gk for k, gk in enumerate(g, start=1))
    se = np.sqrt(lrv / n)
    print(f"{name:<22} n={n:>3} mean={mu:+.6f} sd={sd:.4f} rho1={rho:+.3f} SE={se:.6f} "
          f"t(2*SE)={2*se:.6f}")

base0 = json.loads((RUN / "dfq_41" / "pool_000000.json").read_text())["members"]
stats(series(base0), "A initial five")
for seed in config["seeds"]:
    m = json.loads((RUN / f"dfq_{seed}" / "pool_004096.json").read_text())["members"]
    stats(series(m), f"dfq_{seed} 4096")
for seed in config["seeds"]:
    m = json.loads((RUN / f"random_{seed}" / "pool_004096.json").read_text())["members"]
    stats(series(m), f"random_{seed} 4096")
