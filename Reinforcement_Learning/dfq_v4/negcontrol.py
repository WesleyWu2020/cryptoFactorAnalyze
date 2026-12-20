"""Label negative control: the whole search/select/accept loop on noise labels.

The registered design
---------------------
The label panel of a fold's **fit** window is permuted by moving whole UTC-day
cross-sections in 5-day blocks. Every date keeps its own coin-by-coin structure
(the rows move together, so same-day co-movement survives) and every block keeps
five consecutive days (so short-horizon serial dependence survives). What is
destroyed is only the correspondence between a date's *features* and its
*labels* — which is exactly the information the search claims to find.

The permutation is drawn inside one fold, from that fold's own days, with its own
seed; blocks never cross a fold boundary, and the score window is permuted
separately from the fit window. Nothing reads 2025 or 2026.

The pipeline is then run end to end at a small budget: PPO search on the permuted
fit labels, checkpoint selection on the permuted score window by the frozen rule,
then **acceptance on the real, time-ordered prices and funding** of the same 2024
score window. If a noise-trained ensemble clears the gates that the real search
failed, the pipeline manufactures false positives; if it lands where an untrained
pool lands, the gates are doing their job.

One run is a process diagnostic. The false-positive rate is *not* estimated here —
that needs the registered number of repeats, which this round does not buy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, selection, windows
from ..dfq_v2.acceptance import _accounts, _series_from_ledger
from ..market import validation_pearson
from ..runner import dump
from . import common, power
from ..dfq_v3 import run3

BLOCK_DAYS = 5
STEPS = 512
VALIDATE_EVERY = 256


def permute_labels(labels: pd.DataFrame, sample: np.ndarray, *, block: int = BLOCK_DAYS,
                   seed: int) -> tuple[pd.DataFrame, dict]:
    """Permute whole ``block``-day groups of the sampled days; return the new panel.

    ``sample`` is what ``market.Stage`` stores: an **integer array of row
    positions**, not a boolean mask. Treating it as a mask (``flatnonzero``) silently
    yields ``arange(len(sample))``, which permutes the first *n* rows of the panel —
    on this data mostly warm-up rows whose labels are already ``nan`` — so the panel
    comes back unchanged and the control measures nothing. The dtype decides, and
    the guard below refuses to return an unchanged panel.
    """
    sample = np.asarray(sample)
    positions = np.flatnonzero(sample) if sample.dtype == bool else sample.astype(int)
    n = len(positions)
    blocks = n // block
    if blocks < 3:
        raise ValueError(f"need at least three {block}-day blocks, have {blocks}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(blocks)
    fixed = np.flatnonzero(order == np.arange(blocks))
    for index in fixed:                      # no block may keep its own labels
        swap = int((index + 1) % blocks)
        order[index], order[swap] = order[swap], order[index]
    source = labels.to_numpy(copy=True)
    out = source.copy()
    out[positions[: blocks * block]] = np.nan
    for destination in range(blocks):
        dest = positions[destination * block:(destination + 1) * block]
        src = positions[order[destination] * block:(order[destination] + 1) * block]
        out[dest] = source[src]
    permuted = pd.DataFrame(out, index=labels.index, columns=labels.columns)
    a, b = permuted.to_numpy(), source
    differing = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    changed = int(differing.sum())
    if changed == 0:
        raise RuntimeError("permutation left the label panel unchanged; refusing a vacuous control")
    return permuted, {"blocks": int(blocks), "block_days": block, "seed": int(seed),
                      "days_permuted": int(blocks * block),
                      "tail_days_dropped": int(n - blocks * block),
                      "identity_blocks": 0, "cells_changed": changed}


def _checkpoint_steps(steps: int) -> tuple[int, ...]:
    return tuple(range(0, steps + 1, VALIDATE_EVERY))


def _stage(variant: dict, data: Path, name: str, window, *, seed: int | None, cache: int = 32):
    stage = windows.stage_for(variant, data, name, window, cache=cache)
    if seed is None:
        return stage, None
    permuted, meta = permute_labels(stage.labels, stage.sample, seed=seed)
    stage.labels = permuted
    return stage, meta


def _small_variant(variant: dict, steps: int = STEPS) -> dict:
    out = json.loads(json.dumps(variant))
    out["steps"] = steps
    out["validate_every"] = VALIDATE_EVERY
    # ``run_arm`` only writes the initial and the final checkpoint unless a rollout
    # boundary lands on ``validate_every``; with ``n_steps`` == ``validate_every``
    # the 256-token checkpoint exists, so selection is a real choice between three
    # pools rather than between "untouched" and "final".
    out["ppo"]["n_steps"] = VALIDATE_EVERY
    out["seeds"] = [41, 42]
    out["include_initial_checkpoint"] = True
    out["name"] = f"{variant['name']}_negcontrol"
    return out


def _score(stage, grammar, path: Path, step: int) -> float | None:
    pool_path = path / f"pool_{step:06d}.json"
    if not pool_path.is_file():
        return None
    members = json.loads(pool_path.read_text())["members"]
    return validation_pearson(stage.values([members], grammar), stage)


def execute(run: Path = common.V3 / "residual_anchor", data: Path = common.DATA,
            out: Path = common.RUNS / "negcontrol_2024", *, folds=(0, 1, 2, 3),
            steps: int = STEPS) -> dict:
    base = json.loads((run / "variant.json").read_text())
    variant = _small_variant(base, steps)
    grammar = grammar2.make_grammar(variant)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "variant.json", variant)

    records = []
    for fold in folds:
        fit_window, score_window = windows.fold_windows(base)[fold]
        fold_dir = out / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fit_stage, meta = _stage(variant, data, "fit", fit_window, seed=1000 + fold)
        dump(fold_dir / "permutation.json", {"fit": meta, "fit_window": list(fit_window)})
        score_stage, score_meta = _stage(variant, data, "score", score_window, seed=2000 + fold)
        dump(fold_dir / "permutation_score.json", {"score": score_meta,
                                                   "score_window": list(score_window)})

        pool = run3.build_pool(fit_stage, variant)
        run3.init_pool(pool, grammar)
        expected = pool.freeze()
        # Step 0 is scored on the same permuted window for every arm.
        arms = {}
        for strategy in ("dfq", "random"):
            for seed in variant["seeds"]:
                path = fold_dir / f"{strategy}_{seed}"
                if not (path / "summary.json").is_file():
                    run3.run_arm(path, variant, grammar, seed, strategy,
                                 run3.fork_pool(pool), expected)
                arms[f"{strategy}_{seed}"] = {
                    "path": path,
                    "curve": {step: _score(score_stage, grammar, path, step)
                              for step in _checkpoint_steps(steps)},
                }
                print(f"fold{fold} {strategy}_{seed} done", flush=True)

        dfq_curves = [arms[f"dfq_{s}"]["curve"] for s in variant["seeds"]]
        dfq_curve = {step: float(np.nanmean([c[step] for c in dfq_curves
                                             if c.get(step) is not None]))
                     for step in _checkpoint_steps(steps)
                     if any(c.get(step) is not None for c in dfq_curves)}
        ranked = sorted(dfq_curve, key=lambda s: (dfq_curve[s] if np.isfinite(dfq_curve[s]) else -9, -s))
        chosen = int(ranked[0])

        real_stage = windows.stage_for(variant, data, "score", score_window, cache=32)
        ledger_dir = fold_dir / "ledgers"
        ledger_dir.mkdir(parents=True, exist_ok=True)
        # The honest baseline is the five formulas with weights fitted on the *real*
        # fit labels — the same pool v3's gate calls "initial". The noise run's own
        # step-0 pool is reported as ``noise_initial``: it is the same five formulas
        # with weights fitted on the permuted labels, so the gap between the two
        # isolates how much a noise-fitted baseline alone moves the book.
        real_initial = json.loads(
            (run / "folds" / f"fold{fold}" / "search" / "initial_pool.json").read_text())["members"]
        arms_real = {}
        plans = (("initial", [real_initial]),
                 ("noise_initial", [json.loads((arms[f"dfq_{s}"]["path"] / "pool_000000.json").read_text())["members"]
                                    for s in variant["seeds"]]),
                 ("noise_dfq", [json.loads((arms[f"dfq_{s}"]["path"] / f"pool_{chosen:06d}.json").read_text())["members"]
                                for s in variant["seeds"]]),
                 ("noise_random", [json.loads((arms[f"random_{s}"]["path"] / f"pool_{chosen:06d}.json").read_text())["members"]
                                   for s in variant["seeds"]]))
        for label, members in plans:
            values = real_stage.values(members, grammar)
            reports = _accounts(values, real_stage, ledger_dir, label)
            daily = _series_from_ledger(ledger_dir / f"score_{label}_long_short_all_costs.csv")
            arms_real[label] = {
                "step": chosen if label.startswith("noise_") else 0,
                "real_ic": validation_pearson(values, real_stage),
                "days": int(len(daily)),
                "total_return": float((1 + daily).prod() - 1),
                "mean_bp": float(daily.mean()) * power.BP,
                "member_counts": [len(m) for m in members],
                "completeness": {book: {sc: (payload.get("status"),
                                             (payload.get("execution") or {}).get("halt_reason"))
                                        for sc, payload in (reports.get(book) or {}).items()
                                        if isinstance(payload, dict)}
                                 for book in ("long_short", "long_only")},
                "series": daily,
            }
        frame = pd.DataFrame({k: v["series"] for k, v in arms_real.items()})
        frame.to_csv(fold_dir / "paired_daily.csv")

        segments = [tuple(score_window)]
        paired = {}
        for left, right in (("noise_dfq", "initial"), ("noise_dfq", "noise_random"),
                            ("noise_dfq", "noise_initial"), ("noise_initial", "initial")):
            paired[f"{left}-{right}"] = power.paired(frame[left], frame[right], segments, block=5)

        admitted = 0
        for seed in variant["seeds"]:
            path = arms[f"dfq_{seed}"]["path"] / "candidates.jsonl"
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    event = json.loads(line)
                    if event.get("reason") in {"accepted", "accepted_with_eviction"}:
                        admitted += 1
        records.append({"fold": fold, "fit_window": list(fit_window), "score_window": list(score_window),
                        "permutation": meta, "score_permutation": score_meta,
                        "dfq_curve_permuted": dfq_curve, "selected_step": chosen,
                        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "series"}
                                 for k, v in arms_real.items()},
                        "paired": paired, "noise_admitted_events": admitted})
        print(f"fold{fold} selected step {chosen}; "
              f"noise-dfq real total {arms_real['noise_dfq']['total_return']:+.4f}", flush=True)

    pooled = {key: [r["paired"][key] for r in records if key in r["paired"]]
              for key in ("noise_dfq-initial", "noise_dfq-noise_random")}
    summary = {"variant": variant, "block_days": BLOCK_DAYS, "steps": STEPS,
               "repeats": len(variant["seeds"]), "folds": records,
               "pooled": pooled,
               "interpretation": "single run per fold; a process diagnostic, not a false-positive rate"}
    common.dump(out / "summary.json", common.seal({"negcontrol": summary}))
    return summary
