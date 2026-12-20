"""Run the fixed v1 search loop from independent copies of one fitted baseline."""

from collections import Counter
from copy import copy
from importlib.metadata import version
from pathlib import Path
import platform
import time

import numpy as np

from factor_common.metrics import _daily_ic

from Reinforcement_Learning import runner
from Reinforcement_Learning.grammar import FEATURES, OPERATORS, RAW_FIELDS, VERSION
from Reinforcement_Learning.market import INITIAL_FORMULAS, Stage, audit_ic, validation_pearson
from Reinforcement_Learning.ppo import FormulaEnv, build_model, learn_rollout, parameter_hash, random_rollout
from Reinforcement_Learning.runner import log_event, max_rss_mib, save_checkpoint
from .. import protocol
from ..pipeline import _dump, _load, _max_rss_mib

dump = protocol.dump


def code_fingerprints():
    """Describe the actual computation, independent of mutable presentation scripts."""
    return {key: digest for key, digest in protocol.code_fingerprints().items()
            if not key.startswith("Reinforcement_Learning/dfq_2026/")
            or Path(key).name in {"pipeline.py", "protocol.py", "stats.py"}}


def fork_pool(baseline):
    """Share the immutable training panel and seed members; isolate mutable search state."""
    pool = copy(baseline)
    pool.members = baseline.members.copy()
    pool.weights = baseline.weights.copy()
    pool.corr = baseline.corr.copy()
    pool.single_ic_cache = baseline.single_ic_cache.copy()
    return pool


def run_arm(out, config, grammar, seed, strategy, baseline):
    path = out / f"{strategy}_{seed}"
    path.mkdir()
    events = []
    checkpoints = []
    updates = 0
    with (path / "candidates.jsonl").open("w", encoding="utf-8") as stream:
        pool = fork_pool(baseline)
        if pool.freeze() != baseline.freeze():
            raise RuntimeError("initial pools differ")
        env = FormulaEnv(grammar, pool, lambda event: log_event(stream, events, event))
        start = time.perf_counter()
        model = build_model(env, config, seed) if strategy == "dfq" else None
        rng = np.random.default_rng(seed)
        initial_hash = parameter_hash(model) if model else None
        obs = None

        for step in range(0, config["steps"], config["ppo"]["n_steps"]):
            if step and (step % config["validate_every"] == 0):
                checkpoints.append(save_checkpoint(path, step, pool, model))
            if step == 0 and config["include_initial_checkpoint"]:
                checkpoints.append(save_checkpoint(path, step, pool, model))
            size = min(config["steps"] - step, config["ppo"]["n_steps"])
            if model is not None:
                learn_rollout(model, size, config["ppo"]["batch_size"])
                updates += 1
            else:
                obs = random_rollout(env, rng, size, obs)
            if (step + size) % config["validate_every"] == 0 or step + size == config["steps"]:
                print(f"{strategy} seed={seed} tokens={env.token_steps} pool={len(pool.members)} "
                      f"secs={time.perf_counter() - start:.1f}", flush=True)
        checkpoints.append(save_checkpoint(path, config["steps"], pool, model))

    completed = [entry["formula"] for entry in events if entry["formula"] is not None]
    summary = {
        "seed": seed, "strategy": strategy, "token_steps": env.token_steps,
        "completed_formulas": len(completed), "unique_formulas": len(set(completed)),
        "terminal_events": len(events), "reasons": dict(Counter(event["reason"] for event in events)),
        "candidates_with_single_ic": sum(event.get("single_train_pearson_ic") is not None for event in events),
        "unique_candidates_with_single_ic": len({event["formula"] for event in events
                                                 if event.get("single_train_pearson_ic") is not None}),
        "pool_adam_optimizations": sum("adam_steps" in event for event in events),
        "pool_adam_steps": sum(event.get("adam_steps", 0) for event in events),
        "ppo_rollout_updates": updates,
        "ppo_gradient_epochs": int(model._n_updates) if model else 0,
        "ppo_minibatch_optimizer_steps": int(next(iter(model.policy.optimizer.state.values()))["step"].item())
        if model else 0,
        "initial_parameter_sha256": initial_hash,
        "final_parameter_sha256": parameter_hash(model) if model else None,
        "checkpoints": checkpoints,
        "elapsed_seconds": time.perf_counter() - start, "process_peak_rss_mib": max_rss_mib(),
    }
    if model and initial_hash == summary["final_parameter_sha256"]:
        raise RuntimeError("PPO failed to change model parameters")
    if env.token_steps != config["steps"]:
        raise RuntimeError("arm token budget mismatch")
    dump(path / "summary.json", summary)
    return summary


def train(config: dict, data: Path, run: Path) -> dict:
    protocol.verify_config(config)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "frozen.json").exists() or (run / "config.json").exists():
        raise ValueError("run directory already holds a frozen run")
    receipt = _load(run / "receipts" / "plan_freeze.json")
    runner.verify_artifact(run, "design.json", receipt["design_sha256"])
    started = time.perf_counter()
    grammar = runner.make_grammar(config)
    _dump(run / "config.json", config)
    _dump(run / "vocabulary.json", {
        "operator_version": VERSION, "features": FEATURES, "raw_fields": RAW_FIELDS,
        "operators": {name: [kind.value for kind in op.signature] for name, op in OPERATORS.items()},
        "BEG": grammar.beg_id, "PAD": grammar.pad_id,
        "actions": [{"id": i, "text": token.text, "kind": token.kind.value, "value": token.value}
                    for i, token in enumerate(grammar.actions)],
    })
    data_stat = data.stat()
    reference = protocol.ROOT / "Reinforcement_Learning" / "runs" / "crypto_cpu_5x4096" / "config.json"
    manifest = {
        "run": str(run.relative_to(protocol.ROOT)),
        "created_utc": protocol.utc_now(),
        "data_source": str(data),
        "data_file_stat": {"bytes": data_stat.st_size, "mtime_ns": data_stat.st_mtime_ns},
        "snapshot_scope": "hash of every bounded DataProvider panel, not a byte hash of the unbounded H5",
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    **{pkg: version(pkg) for pkg in ("torch", "stable-baselines3", "sb3-contrib", "gymnasium",
                                                     "numpy", "pandas", "scipy", "tables")}},
        "authorization": config["authorization"],
        "config_sha256": protocol.digest(run / "config.json"),
        "vocabulary_sha256": protocol.digest(run / "vocabulary.json"),
        "code_sha256": code_fingerprints(),
        "strict_training_sha256": protocol.digest(Path(__file__)),
        "config_diff_vs_v1": protocol.config_diff(config, reference),
        "stages": {},
    }
    _dump(run / "provenance.json", manifest)

    train_stage = Stage(data, config, "train")
    manifest["stages"]["train"] = {"receipt": protocol.stage_receipt(train_stage, config)}
    _dump(run / "receipts" / "access_train.json", {
        "authorization": "train window only", "read_utc": protocol.utc_now(),
        "sealed_data_read": False, **manifest["stages"]["train"]["receipt"]})

    pool = runner.make_pool(train_stage, config)
    seed_events = runner.init_pool(pool, grammar)
    initial = pool.freeze()
    if not initial:
        raise RuntimeError("initial factor pool is empty")
    initial_values = train_stage.values([initial], grammar).iloc[train_stage.sample]
    initial_labels = train_stage.labels.iloc[train_stage.sample]
    initial_audit = audit_ic(initial_values, initial_labels)
    initial_daily = _daily_ic(initial_values, initial_labels)
    _dump(run / "initial_pool.json", {
        "declared_formulas": INITIAL_FORMULAS, "members": initial, "seed_attempts": seed_events,
        "initialization_passes": 1,
        "initial_formula_insertions": len(seed_events),
        "training_pearson_ic": float(initial_daily.ic.mean()),
        "training_rank_ic": float(initial_daily.rank_ic.mean()),
        "reconciliation": initial_audit, "pair_pearson": pool.corr.tolist(),
        "weight_fit_window": config["stages"]["train"],
        "note": "Initial weights are refit once on 2024 training data and become the shared start of arms B and C.",
    })
    _dump(run / "formula_coverage_train.json", {
        "stage": "train", "window": config["stages"]["train"],
        "formulas": protocol.warmup_profile(train_stage, grammar, INITIAL_FORMULAS)})
    print(f"Initial pool: {len(initial)} members, train Pearson {float(initial_daily.ic.mean()):.6f}", flush=True)
    arms = [run_arm(run, config, grammar, seed, algorithm, pool)
            for seed in config["seeds"] for algorithm in ("dfq", "random")]
    assert pool.freeze() == initial, "a search changed the shared fitted pool"
    del pool, train_stage

    # Validation is only loaded once both generation arms are finished.
    val_stage = Stage(data, config, "validation")
    manifest["stages"]["validation"] = {"receipt": protocol.stage_receipt(val_stage, config)}
    _dump(run / "receipts" / "access_validation.json", {
        "authorization": "validation window only; used for checkpoint selection",
        "read_utc": protocol.utc_now(), "sealed_data_read": False,
        **manifest["stages"]["validation"]["receipt"]})

    ensembles = {"initial": [initial], "dfq": [], "random": []}
    for arm in arms:
        candidates = []
        for checkpoint in arm["checkpoints"]:
            runner.verify_artifact(run, checkpoint["pool"], checkpoint["pool_sha256"])
            members = _load(run / checkpoint["pool"])["members"]
            score = validation_pearson(val_stage.values([members], grammar), val_stage)
            candidates.append({**checkpoint, "validation_combination_pearson_ic": score})
        finite = [row for row in candidates if row["validation_combination_pearson_ic"] is not None]
        if not finite:
            raise RuntimeError(f"no scorable {arm['strategy']} validation checkpoint")
        selected = max(finite, key=lambda row: (row["validation_combination_pearson_ic"], -row["step"]))
        arm.update(validation_checkpoints=candidates, selected_checkpoint=selected)
        ensembles[arm["strategy"]].append(_load(run / selected["pool"])["members"])
    if data.stat().st_mtime_ns != data_stat.st_mtime_ns or data.stat().st_size != data_stat.st_size:
        raise RuntimeError("data store changed during training")

    frozen = {
        "run_kind": "dfq_four_stage_history",
        "operator_version": VERSION,
        "calendar": {"history_start": config["history_start"], "stages": config["stages"],
                     "sealed_window": config["authorization"]["sealed_start"] + ".." + config["authorization"]["sealed_end"]},
        "test_protocol_sha256": protocol.digest(run / "design.json"),
        "initial_pool_sha256": protocol.digest(run / "initial_pool.json"),
        "config_sha256": manifest["config_sha256"],
        "arms": arms,
        "ensembles": ensembles,
        "elapsed_seconds": time.perf_counter() - started,
        "process_peak_rss_mib": _max_rss_mib(),
        "frozen_utc": protocol.utc_now(),
        "declaration": ("Both test stages are registered here. No 2026 price, label or performance series "
                        "was read before this file was written."),
    }
    _dump(run / "frozen.json", frozen)
    manifest["frozen_sha256"] = protocol.digest(run / "frozen.json")
    _dump(run / "provenance.json", manifest)
    print(f"Frozen after {frozen['elapsed_seconds']:.1f}s -> {run}", flush=True)
    return frozen


