"""DFQ review 2026-12-13 · three registered direction experiments (read-only on tracked source).

Directions executed here
------------------------
D1  target layer   : pool reward = delta(combination train Pearson IC) instead of the level.
D2  space layer    : grammar ``max_tokens`` 20 -> 22 (config only, see configs/dfq_review_maxtok22.json).
D3  selection layer: replace ``argmax(validation IC)`` with a paired t gate against step 0.

Why a harness instead of editing ``pool.py``
--------------------------------------------
``runner.code_fingerprints`` hashes every ``Reinforcement_Learning/*.py``.  A byte
change to ``pool.py`` would make every archived run fail ``run_files`` (the escape
hatch only allows ``runner.py`` / ``market.py``).  D1 is therefore injected by
subclassing ``Pool`` and patching ``runner.make_pool`` for the lifetime of this
process only.

Subcommands
-----------
``gate``        read-only: recompute validation daily IC per checkpoint for one or
                more runs, apply the paired gate, write ``selection_gate.json``.
``reward-delta``train a run with the delta reward.
``maxtok22``    train a run with ``max_tokens = 22``.
``compare``     read-only: build the cross-run comparison table.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Reinforcement_Learning import runner as runner_mod
from Reinforcement_Learning.grammar import Grammar
from Reinforcement_Learning.market import Stage
from Reinforcement_Learning.pool import Pool, combined, daily_ic, finite_mean
from Reinforcement_Learning.runner import load, read_config, dump

DATA = ROOT / "data" / "crypto_quant.h5"
RUNS = ROOT / "Reinforcement_Learning" / "runs"

ACCEPTED = ("accepted", "accepted_with_eviction")


# --------------------------------------------------------------------------- D1
class DeltaRewardPool(Pool):
    """``Pool`` with ``reward = delta(combination_train_pearson_ic)``.

    Only the scalar written at ``pool.py:207`` changes.  Membership, admission
    gates (``min_raw_ic_days``, ``correlation_limit``), the whole-vector Adam
    refit and the capacity rule are inherited untouched.
    """

    def propose(self, node, *, seed_name=None):
        event = super().propose(node, seed_name=seed_name)
        if event.get("reason") in ACCEPTED:
            delta = event.get("delta_combination_train_pearson_ic")
            event["reward"] = 0.0 if delta is None else float(delta)
            event["reward_mode"] = "delta"
            event["reward_level_reference"] = event.get("combination_train_pearson_ic")
        return event


def run_reward_delta(name: str, config_name: str) -> Path:
    config = read_config(ROOT / "Reinforcement_Learning" / "configs" / config_name)
    config["name"] = name
    out = RUNS / name
    original = runner_mod.make_pool

    def make_pool(stage, cfg):
        return DeltaRewardPool(stage.evaluator, stage.eligible, stage.labels,
                               stage.sample, cfg["pool"], cfg["min_raw_ic_days"])

    runner_mod.make_pool = make_pool
    try:
        runner_mod.training(config, DATA, out)
    finally:
        runner_mod.make_pool = original
    dump(out / "harness.json", {
        "direction": "D1 target layer: reward = delta",
        "patched": "Reinforcement_Learning/runner.py::make_pool -> DeltaRewardPool",
        "overridden_expression": "pool.py:207  event.update(reward=score, ...) -> reward = score - previous",
        "harness_file": str(Path(__file__).resolve().relative_to(ROOT)),
        "unchanged": ["admission gates", "whole-vector Adam refit (pool.py:176-181)",
                      "capacity rule", "length_incomplete penalty -1.0 (ppo.py:52)",
                      "grammar", "config", "seeds", "token budget"],
    })
    return out


# --------------------------------------------------------------------------- D2
def run_maxtok22(name: str, config_name: str) -> Path:
    config = read_config(ROOT / "Reinforcement_Learning" / "configs" / config_name)
    config["name"] = name
    out = RUNS / name
    runner_mod.training(config, DATA, out)
    dump(out / "harness.json", {
        "direction": "D2 space layer: max_tokens 20 -> 22",
        "changed": f"configs/{config_name} -> max_tokens = {config['max_tokens']}",
        "unchanged": ["operators", "features", "window_copies", "reward", "admission gates",
                      "pool Adam", "seeds", "steps=4096"],
    })
    return out


# --------------------------------------------------------------------------- D3
def validation_series(run_dir: Path, config: dict) -> dict:
    """Per-checkpoint validation daily IC series, recomputed from frozen pools."""
    grammar = Grammar(config["max_tokens"], config["window_copies"])
    stage = Stage(DATA, config, "validation")
    labels = stage.labels.to_numpy()[stage.sample]
    frozen = load(run_dir / "frozen.json")
    out = {}
    for arm in frozen["arms"]:
        series = {}
        for cp in arm["checkpoints"]:
            pool = load(run_dir / cp["pool"])
            values = stage.values([pool["members"]], grammar).to_numpy()[stage.sample]
            ic, _ = daily_ic(values, labels)
            series[int(cp["step"])] = ic
        out[f"{arm['strategy']}_{arm['seed']}"] = series
    return out


def paired_gate(series: dict, threshold: float) -> tuple[dict, int]:
    base = series[0]
    detail = {}
    for step, ic in series.items():
        if step == 0:
            continue
        m = min(len(base), len(ic))
        diff = ic[:m] - base[:m]
        diff = diff[np.isfinite(diff)]
        if len(diff) < 2:
            continue
        se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        detail[step] = {"delta_ic": float(diff.mean()), "paired_se": se,
                        "t": float(diff.mean() / se) if se > 0 else 0.0, "n": int(len(diff))}
    passing = {s: r for s, r in detail.items() if r["t"] >= threshold}
    selected = max(passing, key=lambda s: passing[s]["delta_ic"]) if passing else 0
    return detail, selected


def cmd_gate(args):
    for run_name in args.runs:
        run_dir = RUNS / run_name
        config = load(run_dir / "config.json")
        series = validation_series(run_dir, config)
        frozen = load(run_dir / "frozen.json")
        old = {f"{a['strategy']}_{a['seed']}": int(a["selected_checkpoint"]["step"]) for a in frozen["arms"]}
        rows, summary = {}, {}
        for key, ser in series.items():
            detail, sel = paired_gate(ser, args.threshold)
            detail_b, sel_b = paired_gate(ser, args.bonferroni)
            rows[key] = {"checkpoints": detail,
                         "selected_old_argmax": old[key],
                         "selected_gate": sel,
                         "selected_gate_bonferroni": sel_b}
            summary[key] = {"old": old[key], "gate": sel, "gate_bonf": sel_b,
                            "max_t": round(max(r["t"] for r in detail.values()), 3) if detail else None}
        payload = {"run": run_name, "threshold": args.threshold,
                   "bonferroni_threshold": args.bonferroni,
                   "validation_window": config["stages"]["validation"],
                   "label_days": config["label_days"], "train_stride": config["train_stride"],
                   "daily_ic_se_iid_reference": 0.0336,
                   "gate": "adopt a checkpoint only if paired t(dIC vs step 0) >= threshold, else fall back to step 0",
                   "summary": summary, "detail": rows}
        dump(run_dir / "selection_gate.json", payload)
        print(f"\n=== {run_name} ===")
        print(f"{'arm':14s} {'old':>6s} {'gate':>6s} {'bonf':>6s} {'max|t|':>7s}")
        for k, v in summary.items():
            print(f"{k:14s} {v['old']:6d} {v['gate']:6d} {v['gate_bonf']:6d} {str(v['max_t']):>7s}")
        changed = sum(1 for k, v in summary.items() if v["old"] != v["gate"])
        print(f"changed by gate: {changed}/{len(summary)}")



# --------------------------------------------------------------------------- D2b construction
INITIAL_N = 5  # len(market.INITIAL_FORMULAS)


def _adam_frozen_prefix(initial, ic, corr, n, *, steps, learning_rate, l1_scaled):
    """``pool.adam_weights`` with the gradient zeroed on every weight but the last."""
    weights = np.array(initial, dtype=np.float64, copy=True)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    absolute_corr = np.abs(corr)
    for step in range(1, steps + 1):
        sign = np.sign(weights)
        grad = (-2 * ic + 2 * sign * (absolute_corr @ np.abs(weights))
                + corr @ weights + l1_scaled * sign) / n
        grad[:-1] = 0.0
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        weights -= learning_rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if not np.isfinite(weights).all():
        raise FloatingPointError("anchored pool Adam returned non-finite weights")
    return weights


def run_anchor_fit(name: str, config_name: str) -> Path:
    """A1: the five initial weights are frozen once the initial pool is built.

    ``pool.propose`` still fits the weight of the member being proposed; that
    weight is then frozen for every later proposal.  Step 0 is bit-identical to
    the baseline because the initial five are still solved jointly.
    """
    from Reinforcement_Learning import pool as pool_mod

    config = read_config(ROOT / "Reinforcement_Learning" / "configs" / config_name)
    config["name"] = name
    out = RUNS / name
    original = pool_mod.adam_weights

    def anchored(initial, ic, corr, n, *, steps, learning_rate, l1_scaled):
        if len(initial) <= INITIAL_N:
            return original(initial, ic, corr, n, steps=steps,
                            learning_rate=learning_rate, l1_scaled=l1_scaled)
        return _adam_frozen_prefix(initial, ic, corr, n, steps=steps,
                                   learning_rate=learning_rate, l1_scaled=l1_scaled)

    pool_mod.adam_weights = anchored
    try:
        runner_mod.training(config, DATA, out)
    finally:
        pool_mod.adam_weights = original
    dump(out / "harness.json", {
        "direction": "construction layer A1: freeze the initial five, fit only the new member",
        "patched": "Reinforcement_Learning/pool.py::adam_weights -> gradient zeroed on weights[:-1]",
        "step0_identity": "initial five still solved jointly (len(initial) <= 5 uses the original solver)",
        "unchanged": ["admission gates", "correlation_limit", "capacity", "reward=level",
                      "length_incomplete penalty", "grammar", "config", "seeds", "token budget"],
    })
    return out


class ZeroParamPool(Pool):
    """A2 (audit ``As``): base five at their step-0 weights, every added member at a fixed scale.

    After the initial pool is complete no weight is fitted again: each accepted
    member receives ``0.10 * mean(|base weights|) * sign(fitted weight)``.  Zero
    free parameters, so any remaining train-IC movement is information, not fit.
    """

    def propose(self, node, *, seed_name=None):
        event = super().propose(node, seed_name=seed_name)
        if event.get("reason") not in ACCEPTED:
            return event
        if self.base_w is None and len(self.members) >= INITIAL_N:
            self.base_w = self.weights.copy()
            self.scale = float(0.10 * np.abs(self.base_w).mean())
            event["anchor_zero_param"] = "base captured"
            return event
        if self.base_w is None:
            return event
        signs = np.where(self.weights[INITIAL_N:] >= 0, 1.0, -1.0)
        weights = np.concatenate([self.base_w, self.scale * signs])
        values = combined((m.values for m in self.members), weights, self.eligible)
        score = finite_mean(daily_ic(values, self.labels)[0])
        if score is None:
            event["reason"] = "combination_ic_unavailable"
            return event
        previous = event.get("previous_combination_train_pearson_ic")
        self.weights = weights
        self.combination_pearson_ic = score
        event.update(reward=score, combination_train_pearson_ic=score,
                     delta_combination_train_pearson_ic=None if previous is None else score - previous,
                     anchor_zero_param=True, anchor_scale=self.scale, pool_size=len(self.members))
        return event

    base_w = None
    scale = 0.0


def run_anchor_zero(name: str, config_name: str) -> Path:
    """A2: same run with the pool constructor replaced by the zero-parameter ``As`` rule."""
    config = read_config(ROOT / "Reinforcement_Learning" / "configs" / config_name)
    config["name"] = name
    out = RUNS / name
    original = runner_mod.make_pool

    def make_pool(stage, cfg):
        return ZeroParamPool(stage.evaluator, stage.eligible, stage.labels,
                             stage.sample, cfg["pool"], cfg["min_raw_ic_days"])

    runner_mod.make_pool = make_pool
    try:
        runner_mod.training(config, DATA, out)
    finally:
        runner_mod.make_pool = original
    dump(out / "harness.json", {
        "direction": "construction layer A2 (audit As): base five pinned, added members at a fixed scale",
        "patched": "Reinforcement_Learning/runner.py::make_pool -> ZeroParamPool",
        "scale": "0.10 * mean(|initial step-0 weights|)",
        "free_parameters": 0,
        "unchanged": ["admission gates", "correlation_limit", "capacity", "reward=level",
                      "length_incomplete penalty", "grammar", "config", "seeds", "token budget"],
    })
    return out


# --------------------------------------------------------------------------- compare
def event_stats(run_dir: Path, strategy: str = "dfq") -> dict:
    frozen = load(run_dir / "frozen.json")
    events = []
    for arm in frozen["arms"]:
        if arm["strategy"] != strategy:
            continue
        path = run_dir / f"{strategy}_{arm['seed']}/candidates.jsonl"
        events.extend(json.loads(line) for line in path.open())
    acc = [e for e in events if e["reason"] in ACCEPTED]
    reason = Counter(e["reason"] for e in events)
    tokens = Counter()
    for e in events:
        tokens[e["reason"]] += len(e["action_ids"])
    total_tokens = sum(tokens.values())
    rewards = np.array([e["reward"] for e in acc], dtype=float)
    deltas = np.array([e["delta_combination_train_pearson_ic"] for e in acc], dtype=float)
    single = np.array([e["single_train_pearson_ic"] for e in acc], dtype=float)
    sizes = np.array([e["pool_size"] for e in acc], dtype=float)
    A = np.vstack([sizes, np.ones_like(sizes)]).T
    coef, *_ = np.linalg.lstsq(A, rewards, rcond=None)
    r2 = 1 - ((rewards - A @ coef) ** 2).sum() / ((rewards - rewards.mean()) ** 2).sum()
    return {"n": len(events), "accepted": len(acc),
            "length_incomplete": reason.get("length_incomplete", 0),
            "incomplete_share": reason.get("length_incomplete", 0) / len(events),
            "incomplete_token_share": tokens.get("length_incomplete", 0) / total_tokens,
            "delta_pos_share": float((deltas > 0).mean()),
            "single_ic_pos_share": float((single > 0).mean()),
            "reward_sd": float(rewards.std(ddof=1)),
            "r2_reward_pool_size": float(r2),
            "corr_reward_delta": float(np.corrcoef(rewards, deltas)[0, 1]),
            "corr_reward_single_ic": float(np.corrcoef(rewards, single)[0, 1]),
            "mean_completed_len": float(np.mean([len(e["action_ids"]) for e in acc])),
            "pool_max": int(max(sizes)),
            "completed_formulas_per_1k_tokens": 1000 * len(acc) / total_tokens}


def candidate_universe(run_dir: Path, universe: str) -> list[dict]:
    """Dedup candidate list with the frozen action ids needed to rebuild each AST."""
    frozen = load(run_dir / "frozen.json")
    found: dict[str, dict] = {}
    for arm in frozen["arms"]:
        if arm["strategy"] != "dfq":
            continue
        if universe == "retained":
            pool = load(run_dir / f"dfq_{arm['seed']}" / f"pool_{arm['checkpoints'][-1]['step']:06d}.json")
            for member in pool["members"]:
                found.setdefault(member["formula"], {
                    "formula": member["formula"], "rpn": member["rpn"], "seed": arm["seed"],
                    "origin": "retained", "single_ic": member["single_train_pearson_ic"]})
            continue
        for line in (run_dir / f"dfq_{arm['seed']}" / "candidates.jsonl").open():
            event = json.loads(line)
            if event["reason"] not in ACCEPTED:
                continue
            found.setdefault(event["formula"], {
                "formula": event["formula"], "rpn": None, "action_ids": event["action_ids"],
                "seed": arm["seed"], "origin": event["reason"],
                "single_ic": event["single_train_pearson_ic"]})
    return list(found.values())


def _marginal_matrix(stage, grammar, run_dir: Path, universe: list[dict]):
    """T x N matrix of daily marginal IC on one stage's sampled dates."""
    from Reinforcement_Learning.mining.marginal import marginal_series

    base = stage.values([load(run_dir / "initial_pool.json")["members"]], grammar)
    labels = stage.labels
    columns = {}
    for item in universe:
        if item["rpn"]:
            node = grammar.parse_rpn(("BEG", *item["rpn"], "SEP"))
        else:
            stack = []
            for action in item["action_ids"]:
                grammar.push(stack, action)
            if not grammar.is_complete(stack):
                raise ValueError(f"recorded action ids do not close: {item['formula']}")
            node = stack[0]
        daily = marginal_series(stage.evaluator(node), base, labels, w=0.10, eligible=stage.eligible)
        columns[item["formula"]] = daily.iloc[stage.sample]
    return pd.DataFrame(columns)


def cmd_reality_check(args):
    """Does any DFQ candidate carry marginal information that survives multiplicity?"""
    from Reinforcement_Learning.mining.inference import interval, white_reality_check

    for run_name in args.runs:
        run_dir = RUNS / run_name
        config = load(run_dir / "config.json")
        grammar = Grammar(config["max_tokens"], config["window_copies"])
        universe = candidate_universe(run_dir, args.universe)
        print(f"\n=== {run_name} · universe={args.universe} · N={len(universe)} ===")

        result = {"run": run_name, "universe": args.universe, "n_candidates": len(universe),
                  "mix_weight": 0.10, "base": "initial_pool.json five members",
                  "train_window": config["stages"]["train"],
                  "validation_window": config["stages"]["validation"], "draws": args.draws,
                  "estimator": "mining.marginal.marginal_series + mining.inference.white_reality_check"}
        rows = None
        for name, block in (("train", 10), ("validation", 5)):
            stage = Stage(DATA, config, name)
            matrix = _marginal_matrix(stage, grammar, run_dir, universe)
            means = matrix.mean(axis=0, skipna=True)
            bounds = [interval(matrix[c].dropna(), block=block, draws=args.draws) for c in matrix.columns]
            lo = np.array([b[0] for b in bounds])
            hi = np.array([b[1] for b in bounds])
            wrc = white_reality_check(matrix, block=block, draws=args.draws, chunk=25)
            best = str(means.idxmax())
            pos = means.index.get_loc(best)
            result[name] = {
                "days": int(matrix.shape[0]), "block": block,
                "mean_marginal_ic": float(means.mean()),
                "positive_share": float((means > 0).mean()),
                "ci_excludes_zero_share": float(((lo > 0) | (hi < 0)).mean()),
                "ci_excludes_zero_positive_share": float((lo > 0).mean()),
                "best_formula": best, "best_mean": float(means[best]),
                "best_ci": [float(lo[pos]), float(hi[pos])],
                "wrc_statistic": wrc["statistic"], "wrc_p_value": wrc["p_value"],
                "wrc_null_q95": wrc["null_quantiles"]["q95"], "wrc_null_mean": wrc["null_mean"],
            }
            if name == "train":
                rows = pd.DataFrame({"formula": means.index, "marginal_train": means.to_numpy(),
                                     "ci_low": lo, "ci_high": hi})
            print(f"  {name:11s} days={matrix.shape[0]:4d} block={block:2d} "
                  f"mean={result[name]['mean_marginal_ic']:+.5f} "
                  f"pos={result[name]['positive_share']:6.1%} "
                  f"CI!=0={result[name]['ci_excludes_zero_share']:6.1%} "
                  f"best={result[name]['best_mean']:+.5f} WRC p={wrc['p_value']:.4f}")

        tr = result["train"]
        result["verdict"] = ("NO_DETECTABLE_CANDIDATE" if tr["wrc_p_value"] > args.alpha
                             else "AT_LEAST_ONE_SURVIVES")
        result["alpha"] = args.alpha
        print(f"  verdict: {result['verdict']}  (WRC train p={tr['wrc_p_value']:.4f}, alpha={args.alpha})")
        dump(run_dir / f"reality_check_{args.universe}.json", result)
        if rows is not None:
            rows.sort_values("marginal_train", ascending=False).to_csv(
                run_dir / f"reality_check_{args.universe}.csv", index=False)


def cmd_compare(args):
    rows = []
    for run_name in args.runs:
        run_dir = RUNS / run_name
        config = load(run_dir / "config.json")
        gate = load(run_dir / "selection_gate.json")
        parts = {}
        for strategy in ("dfq", "random"):
            s = event_stats(run_dir, strategy)
            detail = [r for k, v in gate["detail"].items() if k.startswith(strategy + "_")
                      for r in v["checkpoints"].values()]
            s["val_paired_dIC_mean"] = float(np.mean([r["delta_ic"] for r in detail]))
            s["val_paired_dIC_negative"] = f"{sum(1 for r in detail if r['delta_ic'] < 0)}/{len(detail)}"
            s["val_paired_t_ge_2"] = f"{sum(1 for r in detail if r['t'] >= 2)}/{len(detail)}"
            sel = {k: v for k, v in gate["summary"].items() if k.startswith(strategy + "_")}
            s["adopted_old_argmax"] = f"{sum(1 for v in sel.values() if v['old'] > 0)}/{len(sel)}"
            s["adopted_gate"] = f"{sum(1 for v in sel.values() if v['gate'] > 0)}/{len(sel)}"
            s["adopted_gate_bonf"] = f"{sum(1 for v in sel.values() if v['gate_bonf'] > 0)}/{len(sel)}"
            parts[strategy] = s
        rows.append({"run": run_name, "max_tokens": config["max_tokens"], "steps": config["steps"],
                     "feature_set": "legacy", **{f"{k}_{n}": v for k, d in parts.items() for n, v in d.items()}})
    dump(RUNS / "dfq_review_comparison.json", rows)
    keys = list(rows[0].keys())
    print(f"{'metric':34s}" + "".join(f"{r['run'][:30]:>32s}" for r in rows))
    for k in keys:
        if k in ("run", "max_tokens", "steps", "feature_set"):
            continue
        line = f"{k:34s}"
        for r in rows:
            v = r[k]
            line += f"{(f'{v:.4f}' if isinstance(v, float) else str(v)):>32s}"
        print(line)
    print()
    for r in rows:
        print({k: r[k] for k in ("run", "max_tokens", "steps")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gate")
    g.add_argument("--runs", nargs="+", required=True)
    g.add_argument("--threshold", type=float, default=2.0)
    g.add_argument("--bonferroni", type=float, default=2.58)

    rd = sub.add_parser("reward-delta")
    rd.add_argument("--name", default="dfq_review_reward_delta_2026_12_13")
    rd.add_argument("--config", default="crypto_cpu_5x4096.json")

    mt = sub.add_parser("maxtok22")
    mt.add_argument("--name", default="dfq_review_maxtok22_2026_12_13")
    mt.add_argument("--config", default="dfq_review_maxtok22.json")

    rc = sub.add_parser("reality-check")
    rc.add_argument("--runs", nargs="+", required=True)
    rc.add_argument("--universe", choices=["accepted", "retained"], default="accepted")
    rc.add_argument("--draws", type=int, default=10000)
    rc.add_argument("--alpha", type=float, default=0.10)

    af = sub.add_parser("anchor-fit")
    af.add_argument("--name", default="dfq_review_anchor_fit_2026_12_13")
    af.add_argument("--config", default="crypto_cpu_5x4096.json")

    az = sub.add_parser("anchor-zero")
    az.add_argument("--name", default="dfq_review_anchor_zero_2026_12_13")
    az.add_argument("--config", default="crypto_cpu_5x4096.json")

    cp = sub.add_parser("compare")
    cp.add_argument("--runs", nargs="+", default=["crypto_cpu_5x4096"])

    args = ap.parse_args()
    if args.cmd == "gate":
        cmd_gate(args)
    elif args.cmd == "reward-delta":
        print(run_reward_delta(args.name, args.config))
    elif args.cmd == "anchor-fit":
        print(run_anchor_fit(args.name, args.config))
    elif args.cmd == "anchor-zero":
        print(run_anchor_zero(args.name, args.config))
    elif args.cmd == "reality-check":
        cmd_reality_check(args)
    elif args.cmd == "maxtok22":
        print(run_maxtok22(args.name, args.config))
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
