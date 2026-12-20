"""Measure the fixed local CPU using synthetic inputs only."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .grammar import Evaluator, Grammar, RAW_FIELDS
from .pool import Pool, adam_weights
from .ppo import FormulaEnv, build_model, learn_rollout, parameter_hash
from .runner import INITIAL_FORMULAS, dump, max_rss_mib, read_config


class TimingEnv(FormulaEnv):
    """Time model batches separately from the increasingly large pool."""

    def __init__(self, grammar):
        super().__init__(grammar, self)

    def propose(self, node):
        return {"formula": node.formula(), "reward": 0.1 if node.args else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = Path(__file__).parent / "configs"
    paper = read_config(src / "paper_reference.json")
    local = read_config(src / "local_probe.json")
    results = {}
    for key, cfg, size in (("paper_network", paper, 512), ("local_network", local, 96)):
        modified = {**cfg, "steps": size}
        e = TimingEnv(Grammar())
        m = build_model(e, modified, 41)
        before = parameter_hash(m)
        start = perf_counter()
        learn_rollout(m, size, cfg["ppo"]["batch_size"])
        duration = perf_counter() - start
        result = {"steps": size, "seconds": duration, "tokens_per_second": size / duration,
                  "parameters_changed": before != parameter_hash(m), "rss_mib": max_rss_mib(),
                  "rollout_epochs": cfg["ppo"]["n_epochs"], "batch_size": m.batch_size}
        results[key] = result
        print(key, result, flush=True)

    rng = np.random.default_rng(41)
    dates = pd.date_range("2023-07-05", periods=727)
    symbols = [f"TEST_{i:03d}" for i in range(152)]
    def frame(array):
        return pd.DataFrame(array, index=dates, columns=symbols)
    shape = (len(dates), len(symbols))
    fields = {key: frame(rng.lognormal(size=shape)) for key in RAW_FIELDS}
    eligible = frame(np.broadcast_to(np.arange(len(symbols)) < 50, shape))
    labels = frame(rng.normal(size=shape)).where(eligible)
    evaluator = Evaluator(fields, eligible)
    grammar = Grammar()
    pool = Pool(evaluator, eligible, labels, np.arange(184, len(dates)), local["pool"], 5)
    start = perf_counter()
    results["pool_loop"] = {"seed_events": [pool.propose(grammar.parse_formula(form), seed_name=name)
                                             for name, form in INITIAL_FORMULAS.items()],
                            "seconds": perf_counter() - start, "rss_mib": max_rss_mib()}
    adams = {}
    for count in (50, 200):
        initial = rng.normal(0, 0.05, count)
        corr = np.eye(count) + 0.01
        steps = 10000
        start = perf_counter()
        adam_weights(initial, initial, corr, 28, steps=steps, learning_rate=.01, l1_scaled=.001)
        adams[str(count)] = {"steps": steps, "seconds": perf_counter() - start, "rss_mib": max_rss_mib()}
    results["paper_pool_adam"] = adams
    dump(args.out, results)
    print("paper_pool_adam", adams, flush=True)


if __name__ == "__main__":
    main()
