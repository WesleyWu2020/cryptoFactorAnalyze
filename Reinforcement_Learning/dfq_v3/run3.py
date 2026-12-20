"""Run one v3 variant on a fit window with the v1 arm loop and checkpoint grid.

Identical to ``dfq_v2.run`` except for two seams: the pool class (so the residual
reward can be selected explicitly) and the environment (so the incomplete-episode
penalty can be put on the reward's own scale). The rollout schedule, checkpoint
steps, rejection handling, token accounting and the frozen insertion of the five
declared formulas are unchanged, which is what makes a v2-vs-v3 arm comparable at
the same token budget.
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
from ..dfq_v2 import grammar2, variants, windows
from ..dfq_v2.pool2 import IncrementalPool
from ..dfq_v2.run import _reward_profile
from .env3 import make_env
from .pool3 import ResidualPool

RESIDUAL_MODES = {"residual"}


def pool_class(variant: dict):
    return ResidualPool if variant.get("reward_mode") in RESIDUAL_MODES else IncrementalPool


def build_pool(stage, variant: dict):
    config = {**variant["pool"],
              "weight_mode": variant["weight_mode"],
              "anchor_scale": variant["anchor_scale"],
              "reward_mode": variant["reward_mode"],
              "residual": variant.get("residual")}
    return pool_class(variant)(stage.evaluator, stage.eligible, stage.labels, stage.sample,
                               config, variant["min_raw_ic_days"])


def init_pool(pool, grammar):
    """Install the five declared formulas with the v1 refit, then freeze the basis."""
    pool.initializing = True
    try:
        events = [pool.propose(grammar.parse_formula(formula), seed_name=name)
                  for name, formula in INITIAL_FORMULAS.items()]
    finally:
        pool.initializing = False
    if isinstance(pool, ResidualPool):
        names = pool.capture_anchors()
        if len(names) != len(INITIAL_FORMULAS):
            raise RuntimeError(f"residual basis must be the five anchors, got {names}")
    return events


def fork_pool(baseline):
    pool = copy(baseline)
    pool.members = baseline.members.copy()
    pool.weights = baseline.weights.copy()
    pool.corr = baseline.corr.copy()
    pool.single_ic_cache = baseline.single_ic_cache.copy()
    pool.combination_daily_ic = (None if baseline.combination_daily_ic is None
                                 else baseline.combination_daily_ic.copy())
    if isinstance(baseline, ResidualPool):
        pool.anchor_panels = [np.array(a, copy=True) for a in baseline.anchor_panels]
    return pool


def _reward_profile3(events) -> dict:
    """``_reward_profile`` extended to the residual bases, plus component quantiles."""
    known = {"level", "delta", "delta_relu", "level_no_paired_support"}
    residual = [e for e in events if str(e.get("reward_basis", "")).startswith("residual_z")]
    fallback = [e for e in events if str(e.get("reward_basis", "")).startswith("fallback_level")]
    profile = _reward_profile(events)
    # ``_reward_profile`` only knows the v2 reward bases; recompute the accepted
    # block so a residual arm never reports zero accepted events.
    taken = [e for e in events if e.get("reason") in {"accepted", "accepted_with_eviction"}]
    if taken:
        values = np.array([e["reward"] for e in taken], dtype=float)
        profile.update(accepted=len(taken), mean=float(values.mean()), sd=float(values.std()),
                       min=float(values.min()), max=float(values.max()),
                       positive=int((values > 0).sum()), negative=int((values < 0).sum()),
                       zero=int((values == 0).sum()),
                       median_abs=float(np.median(np.abs(values))))
    profile.update(residual_accepted=len(residual), fallback_accepted=len(fallback))
    if residual:
        z = np.array([e["reward"] for e in residual], dtype=float)
        profile["residual_z"] = {"n": int(len(z)), "mean": float(z.mean()), "sd": float(z.std()),
                                 "min": float(z.min()), "max": float(z.max()),
                                 "median_abs": float(np.median(np.abs(z)))}
        for key in ("mean_ic", "se_used", "valid_days"):
            values = np.array([e["residual"].get(key) for e in residual
                               if isinstance(e.get("residual"), dict) and e["residual"].get(key) is not None],
                              dtype=float)
            if len(values):
                profile[f"residual_{key}"] = {"mean": float(values.mean()),
                                              "p10": float(np.percentile(values, 10)),
                                              "p90": float(np.percentile(values, 90))}
        profile["residual_bases"] = sorted({e["reward_basis"] for e in residual})
    incomplete = [e for e in events if e.get("reason") == "length_incomplete"]
    if incomplete and residual:
        scale = float(np.median(np.abs([e["reward"] for e in residual])))
        profile["penalty_over_median_signal"] = (abs(incomplete[0]["reward"]) / scale) if scale else None
    return profile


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
        "accepted": len(accepted), "unique_accepted": len({e["formula"] for e in accepted}),
        "action_count": len(grammar.actions),
        "tokens_per_unique_valid_formula": (env.token_steps / len(set(completed))) if completed else None,
        "completion_rate": (len(completed) / len(events)) if events else None,
        "rewards": _reward_profile3(events),
        "candidates_with_single_ic": sum(e.get("single_train_pearson_ic") is not None for e in events),
        "pool_adam_optimizations": sum("adam_steps" in e for e in events),
        "ppo_rollout_updates": updates,
        "ppo_gradient_epochs": int(model._n_updates) if model else 0,
        "initial_parameter_sha256": initial_hash,
        "final_parameter_sha256": parameter_hash(model) if model else None,
        "checkpoints": checkpoints,
        "elapsed_seconds": time.perf_counter() - start, "process_peak_rss_mib": max_rss_mib(),
        "weight_mode": variant["weight_mode"], "reward_mode": variant["reward_mode"],
        "window_copies": variant["window_copies"], "completion_mask": variant["completion_mask"],
        "distance_share": _distance_share(events),
        "steps": variant["steps"],
    }
    if model and initial_hash == summary["final_parameter_sha256"]:
        raise RuntimeError("PPO failed to change model parameters")
    if env.token_steps != variant["steps"]:
        raise RuntimeError("arm token budget mismatch")
    dump(path / "summary.json", summary)
    return summary


def _distance_share(events) -> dict:
    """Share of terminal events that were rejected for redundancy vs. invalid."""
    reasons = [e.get("reason") for e in events]
    total = len(reasons) or 1
    return {
        "correlation_rejection": sum(r == "correlation_rejection" for r in reasons) / total,
        "single_feature": sum(r == "single_feature" for r in reasons) / total,
        "length_incomplete": sum(r == "length_incomplete" for r in reasons) / total,
        "accepted": sum(r in {"accepted", "accepted_with_eviction"} for r in reasons) / total,
    }


# --- worker plumbing ------------------------------------------------------

_WORKER: dict = {}


def _worker_prepare(variant: dict, data: str, window, expected_initial):
    stage = windows.stage_for(variant, data, "fit", window)
    grammar = grammar2.make_grammar(variant)
    pool = build_pool(stage, variant)
    init_pool(pool, grammar)
    if pool.freeze() != expected_initial:
        raise RuntimeError("worker initial pool differs from the parent")
    _WORKER.update(variant=variant, stage=stage, grammar=grammar, pool=pool, expected=expected_initial)


def _worker_entry(task):
    strategy, seed, path = task
    return run_arm(Path(path), _WORKER["variant"], _WORKER["grammar"], seed, strategy,
                   _WORKER["pool"], _WORKER["expected"])


def _completed_arms(out: Path) -> list[dict]:
    summaries = []
    for path in sorted(out.glob("*/summary.json")):
        summaries.append(json.loads(path.read_text()))
    return summaries


def run_window(variant: dict, data, fit_window, score_window, out, *, workers: int = 2) -> dict:
    out = Path(out)
    if out.exists() and not (out / "window_result.json").exists():
        import time as _time
        finished = _completed_arms(out)
        if finished:
            # A previous attempt stopped mid-window: keep certified arms, park the
            # partial ones, and continue instead of rebuilding every rollout.
            for path in sorted(out.iterdir()):
                if path.is_dir() and not (path / "summary.json").exists():
                    path.rename(path.with_name(f"{path.name}.aborted-{int(_time.time())}"))
            print(f"resuming {out.name}: {len(finished)} arms already certified", flush=True)
        else:
            out.rename(out.with_name(f"{out.name}.aborted-{int(_time.time())}"))
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "variant.json").exists():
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
        "training_pearson_ic": initial_ic, "pair_pearson": pool.corr.tolist(),
        "initialization_passes": 1,
        "note": "One fit of the five declared formulas; every arm starts from this exact pool.",
    })
    print(f"initial pool {len(expected_initial)} members IC={initial_ic:.6f}", flush=True)

    tasks = [(strategy, seed, str(out / f"{strategy}_{seed}"))
             for seed in variant["seeds"] for strategy in ("dfq", "random")
             if not (out / f"{strategy}_{seed}" / "summary.json").exists()]
    print(f"{len(tasks)} arms to run", flush=True)
    started = time.perf_counter()
    if workers > 1 and tasks:
        with get_context("spawn").Pool(workers, initializer=_worker_prepare,
                                       initargs=(variant, str(data), fit_window, expected_initial)) as procs:
            summaries = procs.map(_worker_entry, tasks, chunksize=1)
    elif tasks:
        summaries = [run_arm(Path(task[2]), variant, grammar, task[1], task[0],
                             fork_pool(pool), expected_initial) for task in tasks]
    elapsed = time.perf_counter() - started
    summaries = sorted(_completed_arms(out), key=lambda s: (s["strategy"], s["seed"]))

    if score_window is None:
        payload = {"variant": variants.knob_summary(variant), "fit_window": list(fit_window),
                   "score_window": None, "arms": summaries, "baseline_score_ic": None,
                   "initial_training_ic": initial_ic, "elapsed_seconds": elapsed,
                   "score_summary": None,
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
