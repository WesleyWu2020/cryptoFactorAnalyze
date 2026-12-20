"""Run one registered variant on a fit window and score its checkpoints.

The arm loop is the v1 loop: same rollout schedule, same checkpoint steps, same
rejection and reward bookkeeping, same frozen insertion of the five declared
formulas. The only differences are the selectable knobs in ``dfq_v2.pool2``
and, optionally, ``dfq_v2.env2.BudgetEnv``.
"""
from __future__ import annotations

import json
import time
from copy import copy
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..market import INITIAL_FORMULAS, validation_pearson
from ..ppo import build_model, learn_rollout, parameter_hash, random_rollout
from ..runner import dump, log_event, max_rss_mib, save_checkpoint
from . import grammar2, variants, windows
from .env2 import make_env
from .pool2 import IncrementalPool


def build_pool(stage, variant: dict) -> IncrementalPool:
    pool_config = {**variant["pool"],
                   "weight_mode": variant["weight_mode"],
                   "anchor_scale": variant["anchor_scale"],
                   "reward_mode": variant["reward_mode"]}
    return IncrementalPool(stage.evaluator, stage.eligible, stage.labels, stage.sample,
                           pool_config, variant["min_raw_ic_days"])


def init_pool(pool, grammar):
    """Install the five declared formulas with the v1 refit, for every variant."""
    pool.initializing = True
    try:
        events = [pool.propose(grammar.parse_formula(formula), seed_name=name)
                  for name, formula in INITIAL_FORMULAS.items()]
    finally:
        pool.initializing = False
    return events


def fork_pool(baseline: IncrementalPool) -> IncrementalPool:
    pool = copy(baseline)
    pool.members = baseline.members.copy()
    pool.weights = baseline.weights.copy()
    pool.corr = baseline.corr.copy()
    pool.single_ic_cache = baseline.single_ic_cache.copy()
    pool.combination_daily_ic = (None if baseline.combination_daily_ic is None
                                 else baseline.combination_daily_ic.copy())
    return pool


def run_arm(path: Path, variant: dict, grammar, seed: int, strategy: str, baseline, expected_initial):
    path.mkdir(parents=True, exist_ok=False)
    events: list[dict] = []
    checkpoints: list[dict] = []
    updates = 0
    with (path / "candidates.jsonl").open("w", encoding="utf-8") as stream:
        pool = fork_pool(baseline)
        if pool.freeze() != expected_initial:
            raise RuntimeError("initial pools differ")
        env = make_env(variant, grammar, pool, lambda event: log_event(stream, events, event))
        start = time.perf_counter()
        model = build_model(env, variant, seed) if strategy == "dfq" else None
        rng = np.random.default_rng(seed)
        initial_hash = parameter_hash(model) if model else None
        obs = None
        for step in range(0, variant["steps"], variant["ppo"]["n_steps"]):
            if step and step % variant["validate_every"] == 0:
                checkpoints.append(save_checkpoint(path, step, pool, model))
            if step == 0 and variant["include_initial_checkpoint"]:
                checkpoints.append(save_checkpoint(path, step, pool, model))
            size = min(variant["steps"] - step, variant["ppo"]["n_steps"])
            if model is not None:
                learn_rollout(model, size, variant["ppo"]["batch_size"])
                updates += 1
            else:
                obs = random_rollout(env, rng, size, obs)
            if (step + size) % variant["validate_every"] == 0 or step + size == variant["steps"]:
                print(f"  {strategy} seed={seed} tokens={env.token_steps} pool={len(pool.members)} "
                      f"secs={time.perf_counter() - start:.1f}", flush=True)
        checkpoints.append(save_checkpoint(path, variant["steps"], pool, model))

    completed = [entry["formula"] for entry in events if entry["formula"] is not None]
    accepted = [e for e in events if e.get("reason") in {"accepted", "accepted_with_eviction"}]
    summary = {
        "seed": seed, "strategy": strategy, "token_steps": env.token_steps,
        "completed_formulas": len(completed), "unique_formulas": len(set(completed)),
        "terminal_events": len(events),
        "reasons": {reason: sum(1 for e in events if e["reason"] == reason)
                    for reason in sorted({e["reason"] for e in events})},
        "accepted": len(accepted),
        "unique_accepted": len({e["formula"] for e in accepted}),
        "action_count": len(grammar.actions),
        "tokens_per_unique_valid_formula": (env.token_steps / len(set(completed))) if completed else None,
        "completion_rate": (len(completed) / len(events)) if events else None,
        "rewards": _reward_profile(events),
        "candidates_with_single_ic": sum(e.get("single_train_pearson_ic") is not None for e in events),
        "pool_adam_optimizations": sum("adam_steps" in e for e in events),
        "pool_adam_steps": sum(e.get("adam_steps", 0) for e in events),
        "ppo_rollout_updates": updates,
        "ppo_gradient_epochs": int(model._n_updates) if model else 0,
        "initial_parameter_sha256": initial_hash,
        "final_parameter_sha256": parameter_hash(model) if model else None,
        "checkpoints": checkpoints,
        "elapsed_seconds": time.perf_counter() - start, "process_peak_rss_mib": max_rss_mib(),
        "weight_mode": variant["weight_mode"], "reward_mode": variant["reward_mode"],
        "window_copies": variant["window_copies"], "completion_mask": variant["completion_mask"],
        "steps": variant["steps"],
    }
    if model and initial_hash == summary["final_parameter_sha256"]:
        raise RuntimeError("PPO failed to change model parameters")
    if env.token_steps != variant["steps"]:
        raise RuntimeError("arm token budget mismatch")
    dump(path / "summary.json", summary)
    return summary


def _reward_profile(events) -> dict:
    accepted = [e for e in events if e.get("reward_basis") in {"level", "delta", "delta_relu", "level_no_paired_support"}]
    values = np.array([e["reward"] for e in accepted], dtype=float)
    penalties = [e for e in events if e.get("reason") == "length_incomplete"]
    out = {"accepted": len(accepted), "terminal": len(events)}
    if len(values):
        out.update(mean=float(values.mean()), sd=float(values.std()), min=float(values.min()),
                   max=float(values.max()), positive=int((values > 0).sum()),
                   negative=int((values < 0).sum()), zero=int((values == 0).sum()),
                   median_abs=float(np.median(np.abs(values))))
    if penalties:
        out["incomplete_penalty"] = -1.0
        if len(values):
            scale = float(np.median(np.abs(values)))
            out["penalty_over_median_signal"] = (1.0 / scale) if scale else None
    deltas = [e["paired_delta_train_pearson_ic"] for e in accepted
              if e.get("paired_delta_train_pearson_ic") is not None]
    if deltas:
        d = np.array(deltas, dtype=float)
        out.update(delta_mean=float(d.mean()), delta_positive=int((d > 0).sum()),
                   delta_negative=int((d <= 0).sum()), delta_max=float(d.max()), delta_min=float(d.min()))
    return out


# --- worker plumbing ------------------------------------------------------

_WORKER: dict = {}


def _worker_prepare(variant: dict, data: str, window, expected_initial):
    stage = windows.stage_for(variant, data, "fit", window)
    grammar = grammar2.make_grammar(variant)
    pool = build_pool(stage, variant)
    init_pool(pool, grammar)
    if pool.freeze() != expected_initial:
        raise RuntimeError("worker initial pool differs from the parent")
    _WORKER.update(variant=variant, stage=stage, grammar=grammar, pool=pool,
                   expected=expected_initial)


def _worker_entry(task):
    strategy, seed, path = task
    return run_arm(Path(path), _WORKER["variant"], _WORKER["grammar"], seed, strategy,
                   _WORKER["pool"], _WORKER["expected"])


def run_window(variant: dict, data, fit_window, score_window, out, *, workers: int = 2) -> dict:
    out = Path(out)
    if out.exists() and not (out / "window_result.json").exists():
        # A previous attempt was interrupted: the directory only holds a partial
        # trajectory, so set it aside instead of mixing two runs. (The workspace
        # mount forbids deleting files, so abandon it in place.)
        import time as _time
        out.rename(out.with_name(f"{out.name}.aborted-{int(_time.time())}"))
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "variant.json", variant)
    dump(out / "windows.json", {"fit": list(fit_window),
                                "score": None if score_window is None else list(score_window)})

    stage = windows.stage_for(variant, data, "fit", fit_window)
    grammar = grammar2.make_grammar(variant)
    pool = build_pool(stage, variant)
    seed_events = init_pool(pool, grammar)
    expected_initial = pool.freeze()
    if not expected_initial:
        raise RuntimeError("initial factor pool is empty")
    initial_ic = pool.combination_pearson_ic
    initial_daily = pool.combination_daily_ic
    dump(out / "initial_pool.json", {
        "declared_formulas": INITIAL_FORMULAS, "members": expected_initial,
        "seed_attempts": seed_events, "fit_window": list(fit_window),
        "training_pearson_ic": initial_ic,
        "pair_pearson": pool.corr.tolist(), "initialization_passes": 1,
        "note": "One fit of the five declared formulas; every arm starts from this exact pool.",
    })
    print(f"initial pool {len(expected_initial)} members IC={initial_ic:.6f}", flush=True)

    tasks = [(strategy, seed, str(out / f"{strategy}_{seed}"))
             for seed in variant["seeds"] for strategy in ("dfq", "random")]
    started = time.perf_counter()
    if workers > 1:
        with get_context("spawn").Pool(workers, initializer=_worker_prepare,
                                       initargs=(variant, str(data), fit_window, expected_initial)) as procs:
            summaries = procs.map(_worker_entry, tasks, chunksize=1)
    else:
        summaries = [run_arm(Path(task[2]), variant, grammar, task[1], task[0],
                             fork_pool(pool), expected_initial) for task in tasks]
    elapsed = time.perf_counter() - started

    # Scoring data is only built after every arm has finished. A full-2024 fit
    # passes ``score_window=None``: its checkpoint is chosen by the 2024 fold
    # rule, so it must never build a 2025 panel.
    if score_window is None:
        payload = {"variant": variants.knob_summary(variant), "fit_window": list(fit_window),
                   "score_window": None, "arms": summaries,
                   "baseline_score_ic": None, "initial_training_ic": initial_ic,
                   "elapsed_seconds": elapsed, "score_summary": None,
                   "initial_combination_daily_ic_finite": int(np.isfinite(initial_daily).sum())}
        dump(out / "window_result.json", payload)
        dump(out / "access.json", {"fit_window": list(fit_window), "scored_window": None,
                                   "validation_read": False, "test_read": False})
        print(f"fit window {fit_window} done in {elapsed:.0f}s (no scoring window read)", flush=True)
        return payload

    score_stage = windows.stage_for(variant, data, "score", score_window, cache=512)
    for summary in summaries:
        rows = []
        for checkpoint in summary["checkpoints"]:
            members = json.loads((out / checkpoint["pool"]).read_text())["members"]
            ic = validation_pearson(score_stage.values([members], grammar), score_stage)
            rows.append({**checkpoint, "score_combination_pearson_ic": ic})
        summary["score_checkpoints"] = rows
    baseline_ic = validation_pearson(score_stage.values([expected_initial], grammar), score_stage)
    payload = {"variant": variants.knob_summary(variant), "fit_window": list(fit_window),
               "score_window": list(score_window), "arms": summaries,
               "baseline_score_ic": baseline_ic, "initial_training_ic": initial_ic,
               "elapsed_seconds": elapsed, "score_summary": score_stage.data_summary(),
               "initial_combination_daily_ic_finite": int(np.isfinite(initial_daily).sum())}
    dump(out / "window_result.json", payload)
    print(f"window {fit_window}->{score_window} done in {elapsed:.0f}s, "
          f"baseline score IC={baseline_ic:.6f}", flush=True)
    return payload
