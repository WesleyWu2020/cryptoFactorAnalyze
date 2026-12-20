"""DFQ training, checkpoint selection, immutable scoring and export."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from pprint import pformat
import resource
import shutil
import time

import numpy as np
import pandas as pd
from data.crypto_quant.store import CryptoQuantStore
from factor_common.data_provider import _daily_where, _event_where
from factor_common.manager import FactorManager
from factor_common.metrics import _daily_ic
from factor_common.validation import check_cutoff, scan_future_leaks
from sb3_contrib import MaskablePPO

from .grammar import Evaluator, Grammar, OPERATORS, RAW_FIELDS, VERSION, feature_set_version
from .dfq_v3.pool3 import ResidualPool
from .evaluation_revision import before_execution_revision
from .execution_report import write_execution_report
from .market import (EXECUTION_PRICE_POLICY, INITIAL_FORMULAS, MISSING_OPEN_POLICIES, Stage, audit_ic,
                     evaluate_benchmark, evaluate_stage, execution_price_policy, frame_hash,
                     resolve_missing_open_policy, validation_pearson)
from .mining.selection import FINAL, WRC, select_checkpoint, selection_mode
from .pool import Pool, adam_weights, daily_ic, normalize
from .ppo import FormulaEnv, build_model, learn_rollout, parameter_hash, random_rollout


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "Reinforcement_Learning"
DEFAULT_DATA = ROOT / "data" / "crypto_quant.h5"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_value(obj):
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"unsupported JSON value: {type(obj).__name__}")


def dump(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=json_value) + "\n", encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_config(path):
    path = Path(path)
    data = load(path)
    if "extends" not in data:
        return data
    base = read_config(path.parent / data.pop("extends"))
    for key, value in data.items():
        base[key] = {**base[key], **value} if isinstance(base.get(key), dict) else value
    return base


def verify_config(config):
    selection_mode(config)
    make_grammar(config)
    resolve_missing_open_policy(config)
    reward_mode = config.get("reward_mode", "level")
    if reward_mode not in {"level", "residual_fixed"}:
        raise ValueError(f"unsupported production reward_mode {reward_mode!r}")
    positive_admission = config.get("residual_positive_admission", False)
    if not isinstance(positive_admission, bool):
        raise ValueError("residual_positive_admission must be boolean")
    if positive_admission and reward_mode != "residual_fixed":
        raise ValueError("residual_positive_admission requires residual_fixed")
    if reward_mode == "residual_fixed":
        residual = config.get("residual") or {}
        if residual.get("block_days", 5) != config["rebalance_days"]:
            raise ValueError("residual block_days must equal rebalance_days")
    previous = pd.Timestamp(config["history_start"])
    # Default historical runs keep the 2026 confirmation window closed. A config
    # that explicitly opens a later window must name its last allowed stage day.
    cutoff = pd.Timestamp(config.get("confirmation_cutoff", "2025-12-31"))
    for name in ("train", "validation", "test"):
        start, end = map(pd.Timestamp, config["stages"][name])
        if not previous < start <= end <= cutoff:
            raise ValueError(
                "DFQ historical run stages must be disjoint and end on or before "
                f"{cutoff.date().isoformat()}")
        if (end - start).days < max(config["label_days"], config["rebalance_days"]) + 1:
            raise ValueError(f"{name} has insufficient mature history")
        previous = end
    if config["label_transform"] not in {"cross_section_zscore", "raw"}:
        raise ValueError("unsupported label transform")
    if config["validate_every"] < config["ppo"]["n_steps"] or config["validate_every"] % config["ppo"]["n_steps"]:
        raise ValueError("validate_every must be an integer multiple of the PPO rollout")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("seeds must be distinct and nonempty")
    if config["steps"] < 2 or config["steps"] % config["ppo"]["n_steps"] == 1:
        raise ValueError("the final rollout cannot have one token")
    if not 1 <= config["pool"]["capacity"] <= 200 or config["pool"]["adam_steps"] < 1:
        raise ValueError("pool must have positive capacity up to 200 and positive Adam steps")
    protect_initial = config["pool"].get("protect_initial", False)
    if not isinstance(protect_initial, bool):
        raise ValueError("pool.protect_initial must be boolean")
    if protect_initial and config["pool"]["capacity"] < len(INITIAL_FORMULAS):
        raise ValueError("protected initial anchors must fit inside pool capacity")
    if "anchor_scale" in config["pool"]:
        anchor_scale = config["pool"]["anchor_scale"]
        if isinstance(anchor_scale, bool) or not isinstance(anchor_scale, (int, float)):
            raise ValueError("pool.anchor_scale must be a finite number")
        if not np.isfinite(float(anchor_scale)) or not 0.0 < float(anchor_scale) <= 1.0:
            raise ValueError("pool.anchor_scale must be finite and within (0, 1]")
    max_candidate_tokens = config["pool"].get("max_candidate_tokens")
    if max_candidate_tokens is not None and (type(max_candidate_tokens) is not int or max_candidate_tokens < 1):
        raise ValueError("pool.max_candidate_tokens must be a positive integer")
    max_depth = config["pool"].get("max_operator_depth")
    if max_depth is not None and (type(max_depth) is not int or max_depth < 1):
        raise ValueError("pool.max_operator_depth must be a positive integer")
    if not isinstance(config["pool"].get("allow_repeated_windows", True), bool):
        raise ValueError("pool.allow_repeated_windows must be boolean")


def make_grammar(config):
    return Grammar(config["max_tokens"], config["window_copies"], config.get("feature_set", "legacy"),
                   completion_mask=config.get("completion_mask", False))


def _run_stage(path, config, name, run, **kwargs):
    feature_set = config.get("feature_set", "legacy")
    return Stage(path, config, name, feature_set=feature_set,
                 ext_path=run / "ext_features.h5", **kwargs)


def _validation_daily_ic(stage, members, grammar):
    """Per-day validation Pearson IC for a frozen pool, index-aligned on the sample.

    Mirrors ``validation_pearson`` but returns the daily series (not its mean) so
    the White reality check can resample the candidate's day-to-day dependence.
    The result is JSON-safe (``frozen.json`` is written with ``allow_nan=False``):
    a dict of ISO date strings to finite floats (missing days omitted).
    """
    values = stage.values([members], grammar)
    ic, _ = daily_ic(values.to_numpy()[stage.sample], stage.labels.to_numpy()[stage.sample])
    series = pd.Series(ic, index=stage.labels.index[stage.sample]).dropna()
    return {str(day.date()): (float(series[day]) if np.isfinite(series[day]) else None)
            for day in series.index}


def make_pool(stage, config):
    if config.get("reward_mode") == "residual_fixed":
        pool_config = {**config["pool"], "reward_mode": "residual_fixed",
                       "construction": config["pool"].get("construction", "refit"),
                       "protect_initial": config["pool"].get("protect_initial", False),
                       "residual_positive_admission": config.get("residual_positive_admission", False),
                       "residual": config.get("residual") or {}}
        return ResidualPool(stage.evaluator, stage.eligible, stage.labels, stage.sample, pool_config,
                            config["min_raw_ic_days"])
    return Pool(stage.evaluator, stage.eligible, stage.labels, stage.sample, config["pool"],
                config["min_raw_ic_days"])


def init_pool(pool, grammar):
    if not isinstance(pool, ResidualPool):
        return [pool.propose(grammar.parse_formula(formula), seed_name=name)
                for name, formula in INITIAL_FORMULAS.items()]
    pool.initializing = True
    try:
        events = [pool.propose(grammar.parse_formula(formula), seed_name=name)
                  for name, formula in INITIAL_FORMULAS.items()]
    finally:
        pool.initializing = False
    names = pool.capture_anchors()
    if len(names) != len(INITIAL_FORMULAS):
        raise RuntimeError(f"residual basis must contain the initial anchors, got {names}")
    return events


def max_rss_mib():
    resident = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return resident / (1024**2 if platform.system() == "Darwin" else 1024)


def log_event(stream, events, info):
    events.append(info)
    stream.write(json.dumps(info, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def run_arm(out, stage, config, grammar, seed, strategy, expected_initial, *,
            env_factory=FormulaEnv, proposal_adapter=None):
    path = out / f"{strategy}_{seed}"
    path.mkdir()
    events = []
    checkpoints = []
    updates = 0
    with (path / "candidates.jsonl").open("w", encoding="utf-8") as stream:
        pool = make_pool(stage, config)
        init_pool(pool, grammar)
        if pool.freeze() != expected_initial:
            raise RuntimeError("initial pools differ")
        proposals = pool if proposal_adapter is None else proposal_adapter(pool)
        env = env_factory(grammar, proposals, lambda event: log_event(stream, events, event))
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
        "reward_mode": config.get("reward_mode", "level"),
        "residual_positive_admission": config.get("residual_positive_admission", False),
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


def save_checkpoint(path, step, pool, model):
    pool_path = path / f"pool_{step:06}.json"
    dump(pool_path, {"token_steps": step, "combination_train_pearson_ic": pool.combination_pearson_ic,
                     "members": pool.freeze(), "pair_pearson": pool.corr.tolist()})
    result = {"step": step, "pool": str(pool_path.relative_to(path.parent)), "pool_sha256": digest(pool_path)}
    if model is not None:
        model_path = path / f"policy_{step:06}.zip"
        model.save(model_path)
        result.update(model=str(model_path.relative_to(path.parent)), model_sha256=digest(model_path),
                      policy_parameter_sha256=parameter_hash(model))
    return result


def code_fingerprints():
    files = sorted(SOURCE.glob("*.py")) + [
        ROOT / "Genetic_Algorithm" / "operators.py",
        *(ROOT / "factor_common" / f"{name}.py" for name in
          ("manager", "backtest", "grouping", "data_provider", "labels", "metrics", "profiles",
           "value_engine", "loader", "funding", "validation")),
        *(ROOT / "data" / "crypto_quant" / f"{name}.py" for name in
          ("reader", "panel", "store", "schemas", "universe")),
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files if p.is_file()}


def mining_code_fingerprints():
    """Hash stable mining dependencies without changing old archive comparisons."""
    files = [
        *(SOURCE / "mining" / name for name in ("acceptance.py", "selection.py")),
        SOURCE / "dfq_v2" / "pool2.py",
        SOURCE / "dfq_v3" / "pool3.py",
        SOURCE / "dfq_v3" / "reward.py",
        SOURCE / "dfq_v4" / "rewardx.py",
    ]
    return {str(path.relative_to(ROOT)): digest(path) for path in files}


def verify_artifact(run, name, sha256):
    if digest(run / name) != sha256:
        raise ValueError(f"frozen artifact changed: {name}")


def training(config, path, out, *, ext_features=None):
    verify_config(config)
    grammar = make_grammar(config)
    extended = grammar.feature_set != "legacy"
    if ext_features is not None and not extended:
        raise ValueError("--ext-features requires an extended feature_set")
    if extended:
        source = ext_features if ext_features is not None else path.with_name("market_snapshot_ext.h5")
        if not source.is_file():
            raise FileNotFoundError(f"extended feature snapshot not found: {source}")
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    feature_record = {}
    if extended:
        target = out / "ext_features.h5"
        shutil.copyfile(source, target)
        feature_record = {"feature_set": grammar.feature_set,
                          "feature_set_version": feature_set_version(grammar.feature_set),
                          "ext_features_sha256": digest(target)}
    dump(out / "config.json", config)
    dump(out / "vocabulary.json", {
        "operator_version": VERSION, "features": grammar.feature_names, "raw_fields": RAW_FIELDS,
        **({"feature_set": grammar.feature_set,
            "feature_set_version": feature_set_version(grammar.feature_set)} if extended else {}),
        "operators": {name: [kind.value for kind in op.signature] for name, op in OPERATORS.items()},
        "BEG": grammar.beg_id, "PAD": grammar.pad_id,
        "actions": [{"id": i, "text": token.text, "kind": token.kind.value, "value": token.value}
                    for i, token in enumerate(grammar.actions)],
    })
    stat = path.stat()
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "data_source": str(path),
                "data_file_stat": {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
                "snapshot_scope": "hash of every bounded DataProvider panel, not byte hash of unbounded H5",
                "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                            **{p: version(p) for p in ("torch", "stable-baselines3", "sb3-contrib",
                                                       "gymnasium", "numpy", "pandas", "scipy", "tables")}},
                "config_sha256": digest(out / "config.json"),
                "vocabulary_sha256": digest(out / "vocabulary.json"),
                "code_sha256": code_fingerprints(),
                "mining_code_sha256": mining_code_fingerprints(), "stages": {}, **feature_record}
    dump(out / "provenance.json", manifest)
    train = _run_stage(path, config, "train", out)
    manifest["stages"]["train"] = {"data": train.data_summary(), "hashes": train.fingerprints()}
    pool = make_pool(train, config)
    seed_events = init_pool(pool, grammar)
    initial = pool.freeze()
    if not initial:
        raise RuntimeError("initial factor pool is empty")
    initial_values = train.values([initial], grammar).iloc[train.sample]
    initial_labels = train.labels.iloc[train.sample]
    initial_audit = audit_ic(initial_values, initial_labels)
    initial_daily = _daily_ic(initial_values, initial_labels)
    initial_document = {"declared_formulas": INITIAL_FORMULAS, "members": initial,
                        "seed_attempts": seed_events, "training_pearson_ic": float(initial_daily.ic.mean()),
                        "training_rank_ic": float(initial_daily.rank_ic.mean()), "reconciliation": initial_audit,
                        "pair_pearson": pool.corr.tolist()}
    dump(out / "initial_pool.json", initial_document)
    dump(out / "provenance.json", manifest)
    del pool
    print(f"Frozen initial pool: {len(initial)} members, train Pearson {initial_document['training_pearson_ic']:.6f}",
          flush=True)

    arms = [run_arm(out, train, config, grammar, seed, algorithm, initial)
            for seed in config["seeds"] for algorithm in ("dfq", "random")]
    selection = selection_mode(config)
    if selection == FINAL:
        # Select every pool before constructing the validation Stage. Validation labels
        # therefore cannot change a formula, member, weight, checkpoint or policy.
        for arm in arms:
            candidates = []
            for checkpoint in arm["checkpoints"]:
                verify_artifact(out, checkpoint["pool"], checkpoint["pool_sha256"])
                candidates.append({**checkpoint})
            selected = select_checkpoint(candidates, selection)
            arm.update(validation_checkpoints=candidates, selected_checkpoint=selected,
                       checkpoint_selection=selection, validation_evaluations=0)
    del train

    # No validation data are loaded until both generation methods have finished. In
    # FINAL mode they are not loaded until every checkpoint choice is also frozen.
    if extended:
        val = _run_stage(path, config, "validation", out)
    else:
        val = Stage(path, config, "validation")
    manifest["stages"]["validation"] = {"data": val.data_summary(), "hashes": val.fingerprints()}
    results = {"initial": [initial], "dfq": [], "random": []}
    for arm in arms:
        if selection == FINAL:
            selected = arm["selected_checkpoint"]
            members = load(out / selected["pool"])["members"]
            score = validation_pearson(val.values([members], grammar), val)
            if score is None:
                raise RuntimeError(f"no scorable {arm['strategy']} validation checkpoint")
            selected["validation_combination_pearson_ic"] = score
            arm["validation_evaluations"] = 1
        else:
            candidates = []
            for checkpoint in arm["checkpoints"]:
                verify_artifact(out, checkpoint["pool"], checkpoint["pool_sha256"])
                members = load(out / checkpoint["pool"])["members"]
                score = validation_pearson(val.values([members], grammar), val)
                candidate = {**checkpoint, "validation_combination_pearson_ic": score}
                if selection == WRC:
                    candidate["validation_daily_ic"] = _validation_daily_ic(val, members, grammar)
                candidates.append(candidate)
            try:
                selected = select_checkpoint(candidates, selection)
            except ValueError as exc:
                raise RuntimeError(f"no scorable {arm['strategy']} validation checkpoint") from exc
            arm.update(validation_checkpoints=candidates, selected_checkpoint=selected)
        results[arm["strategy"]].append(load(out / selected["pool"])["members"])
    if path.stat().st_mtime_ns != stat.st_mtime_ns or path.stat().st_size != stat.st_size:
        raise RuntimeError("data store changed during training")
    frozen = {"operator_version": VERSION, "initial_pool_sha256": digest(out / "initial_pool.json"),
              "config_sha256": manifest["config_sha256"], "checkpoint_selection": selection,
              "arms": arms, "ensembles": results,
              "elapsed_seconds": time.perf_counter() - started, "process_peak_rss_mib": max_rss_mib()}
    dump(out / "frozen.json", frozen)
    manifest["frozen_sha256"] = digest(out / "frozen.json")
    dump(out / "provenance.json", manifest)
    export(out)
    print(f"Frozen after {frozen['elapsed_seconds']:.1f}s: {out}", flush=True)


def run_files(run):
    manifest, frozen, config = (load(run / name) for name in ("provenance.json", "frozen.json", "config.json"))
    if "mining_code_sha256" in manifest and manifest["mining_code_sha256"] != mining_code_fingerprints():
        raise ValueError("stable mining runtime differs from frozen code")
    verify_artifact(run, "frozen.json", manifest["frozen_sha256"])
    verify_artifact(run, "config.json", manifest["config_sha256"])
    verify_artifact(run, "initial_pool.json", frozen["initial_pool_sha256"])
    verify_artifact(run, "vocabulary.json", manifest["vocabulary_sha256"])
    feature_set = config.get("feature_set", "legacy")
    if feature_set != "legacy":
        if (manifest["feature_set"] != feature_set
                or manifest["feature_set_version"] != feature_set_version(feature_set)):
            raise ValueError("extended feature runtime differs from frozen code")
        verify_artifact(run, "ext_features.h5", manifest["ext_features_sha256"])
    if frozen["operator_version"] != VERSION:
        raise ValueError("operator runtime differs from frozen code")
    current = code_fingerprints()
    original = manifest["code_sha256"]
    if original != current:
        current = before_execution_revision(current)
    if original != current:
        revision = run / "evaluation_adapter_revision"
        changes = {key for key in original.keys() | current.keys() if original.get(key) != current.get(key)}
        allowed = {"Reinforcement_Learning/runner.py", "Reinforcement_Learning/market.py"}
        receipt = revision / "receipt.json"
        if changes != allowed or not receipt.is_file() or load(receipt)["revised"] != {k: current[k] for k in allowed}:
            raise ValueError("runtime differs from frozen code")
        for key in allowed:
            verify_artifact(revision / "original", Path(key).name, original[key])
    verify_config(config)
    return manifest, frozen, config


def export(run):
    manifest, frozen, config = run_files(run)
    artifacts = run / "export"
    artifacts.mkdir(exist_ok=True)
    output = artifacts / "crypto_dfq_frozen.py"
    payload = frozen["ensembles"]["dfq"]
    contents = _export_source(config, payload, manifest.get("ext_features_sha256"))
    if output.exists() and output.read_text(encoding="utf-8") != contents:
        raise ValueError("existing factor export differs from the frozen ensemble")
    output.write_text(contents, encoding="utf-8")
    dump(artifacts / "formulas.json", frozen["ensembles"])
    return output


def _export_source(config, payload, ext_digest):
    feature_set = config.get("feature_set", "legacy")
    extra_grammar_arg = "" if feature_set == "legacy" else f", feature_set={feature_set!r}"
    lines = [
        '"""Frozen DFQ factor. Each member remains inspectable as AST, RPN and formula."""',
        "from Reinforcement_Learning.grammar import Grammar, RAW_FIELDS",
        "from Reinforcement_Learning.market import wrapper_values",
        'TYPE = "regular"',
        'META = {"factor_name": "crypto_dfq_frozen", "author": "DFQ reproduction", "level": "daily",',
        '        "category": "dfq", "description": "Frozen Crypto DFQ ensemble"}',
        'SETTING = {"data_needed": RAW_FIELDS, "universe": "historical_top50", "warmup_bars": 1500,',
        '           "preprocessing": "none", "context_eligible": True, "params": {}, "factor_direction": 1,',
        '           "group_tie_policy": "symmetric_fractional"}',
        f'HISTORY_START = {config["history_start"]!r}',
        f'GRAMMAR = Grammar({config["max_tokens"]}, {config["window_copies"]}{extra_grammar_arg})',
        f'ENSEMBLES = {pformat(payload, width=100, sort_dicts=False)}',
        "",
        "def calc_factor(data_ctx):",
        "    return wrapper_values(data_ctx, ENSEMBLES, GRAMMAR, HISTORY_START)",
        "",
    ]
    if feature_set != "legacy":
        lines[1:1] = ["from pathlib import Path",
                      "from Reinforcement_Learning.mining.snapshot_ext import frozen_feature_context"]
        lines[-2:-2] = [
            '    source = Path(__file__).resolve().parents[1] / "ext_features.h5"',
            f"    data_ctx = frozen_feature_context(data_ctx, GRAMMAR, source, {ext_digest!r})",
        ]
    return "\n".join(lines)


def snapshot(run, path, out):
    """Archive the exact research data without fetching confirmation-window rows."""
    manifest, _, config = run_files(run)
    if out.exists() or out.resolve() == path:
        raise ValueError("snapshot destination must be a new file")
    before = path.stat()
    if before.st_mtime_ns != manifest["data_file_stat"]["mtime_ns"] or before.st_size != manifest["data_file_stat"]["bytes"]:
        raise RuntimeError("live store changed since training")
    maturity = pd.Timestamp(config["stages"]["test"][1])
    history = pd.Timestamp(config["history_start"])
    source = CryptoQuantStore(path)
    partial = out.with_suffix(".staging.h5")
    if partial.exists():
        raise ValueError(f"snapshot staging file already exists: {partial}")
    dump(out.with_suffix(".access.json"), {"time_utc": datetime.now(timezone.utc).isoformat(),
                                           "test_dates": config["stages"]["test"],
                                           "frozen_sha256": manifest["frozen_sha256"]})
    target = CryptoQuantStore(partial)
    predicates = {
        "klines_daily": _daily_where("date", end=maturity),
        "research_panel_daily": _daily_where("date", end=maturity),
        "funding_events": _event_where(history, maturity),
        "universe_monthly": _daily_where("decision_date", end=maturity),
    }
    counts = {}
    for table, where in predicates.items():
        frame = source.read(table, where=where)
        target.replace(table, frame)
        counts[table] = len(frame)
    after = path.stat()
    if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
        raise RuntimeError("live store changed during snapshot")
    partial.replace(out)
    partial.with_suffix(partial.suffix + ".lock").unlink(missing_ok=True)
    out.chmod(0o444)
    dump(out.with_suffix(".json"), {"rows": counts, "bytes": out.stat().st_size, "sha256": digest(out),
                                    "maturity": maturity.date().isoformat(), "source": str(path)})
    print(f"Snapshot saved: {out}", flush=True)


def evaluate(run, path, out, *, replay=False, missing_open_policy=None):
    manifest, frozen, config = run_files(run)
    grammar = make_grammar(config)
    effective_policy = resolve_missing_open_policy(config, missing_open_policy)
    policy_string = execution_price_policy(config, missing_open_policy)
    out.mkdir(parents=True, exist_ok=False)
    ledger = out / "ledgers"
    ledger.mkdir()
    results = {"stages": {}, "data_source": str(path), "frozen_sha256": manifest["frozen_sha256"],
               "replay": replay, "evaluation_code_sha256": code_fingerprints(),
               "execution_price_policy": policy_string, "missing_open_policy": effective_policy}
    if missing_open_policy is not None:
        results["missing_open_policy_override"] = missing_open_policy
    for name in ("train", "validation", "test"):
        if name == "test":
            dump(out / "test_access.json", {"before_read_utc": datetime.now(timezone.utc).isoformat(),
                                            "frozen_sha256": results["frozen_sha256"], "replay": replay,
                                            "dates": config["stages"]["test"]})
        stage = _run_stage(path, config, name, run)
        data = stage.fingerprints(accounts=True)
        reference = manifest["stages"].get(name, {}).get("hashes", {})
        if any(data[key] != ref for key, ref in reference.items()):
            raise RuntimeError(f"point-in-time input fingerprint mismatch: {name}")
        arms = {}
        benchmark = evaluate_benchmark(stage, ledger, missing_open_policy=missing_open_policy)
        for arm, ensemble in frozen["ensembles"].items():
            values = stage.values(ensemble, grammar)
            values.loc[stage.start:stage.maturity].to_parquet(out / f"{name}_{arm}_values.parquet")
            arms[arm] = evaluate_stage(values, stage, ledger, arm, benchmark=benchmark,
                                       missing_open_policy=missing_open_policy)
        results["stages"][name] = {"data": stage.data_summary(), "fingerprints": data,
                                   "benchmark": benchmark["metrics"], "arms": arms}
        dump(out / "metrics.json", results)
        print(f"Evaluated frozen {name}", flush=True)
    if replay:
        reference = load(run / "evaluation" / "metrics.json")
        same_policy = reference.get("execution_price_policy") == policy_string
        if same_policy and results["stages"] != reference["stages"]:
            raise RuntimeError("recomputed stage metrics or input fingerprints differ")
        for name in ("train", "validation", "test"):
            for arm in frozen["ensembles"]:
                file = f"{name}_{arm}_values.parquet"
                pd.testing.assert_frame_equal(pd.read_parquet(out / file),
                                              pd.read_parquet(run / "evaluation" / file), check_exact=True)
        results["frozen_values_match_exactly"] = True
        if same_policy:
            results["formal_metrics_and_values_match_exactly"] = True
        else:
            results["archive_account_comparison"] = "archive uses a different execution price policy"
        dump(out / "metrics.json", results)
    write_execution_report(out, results)
    return results


def verify_cutoff(run, path, out):
    _, frozen, config = run_files(run)
    grammar = make_grammar(config)
    representative = {name: grammar.parse_formula(formula) for name, formula in {
        "window": "TsMean(ret1, 20)", "cross_section": "Rank(TsPct(close, 20))",
        "two_panel": "TsCorr(ret1, taker_share, 20)"}.items()}
    def compute(cutoff):
        stage = _run_stage(path, config, "test", run, cutoff=cutoff, with_labels=False)
        items = {name: stage.evaluator(node) for name, node in representative.items()}
        items["frozen_dfq"] = stage.values(frozen["ensembles"]["dfq"], grammar)
        return items
    full = compute(None)
    truncated = {pd.Timestamp(d): compute(d) for d in
                 ("2024-09-30", "2025-06-30", "2025-09-30", "2025-11-15")}
    reports = {name: check_cutoff(lambda day: full[name] if day is None else truncated[day][name],
                                  truncated.keys(), atol=1e-10)
               for name in full}
    findings = scan_future_leaks([SOURCE / "grammar.py", SOURCE / "pool.py", SOURCE / "market.py",
                                  ROOT / "Genetic_Algorithm" / "operators.py",
                                  run / "export" / "crypto_dfq_frozen.py"])
    dump(out, {"static_findings": findings, "dynamic": reports})
    if findings or any(x["status"] != "verified" for x in reports.values()):
        raise RuntimeError(f"causality verification failed: {out}")


def loader_replay(run, path, out, reference=None):
    _, frozen, config = run_files(run)
    result_path = reference or run / "evaluation"
    wrapper = run / "export" / "crypto_dfq_frozen.py"
    out.mkdir(parents=True, exist_ok=False)
    start, maturity = config["stages"]["test"]
    end = (pd.Timestamp(maturity) - pd.Timedelta(days=1 + config["rebalance_days"])).date().isoformat()
    manager = FactorManager(path, base_dir=out / "values", reports_dir=out / "reports",
                            as_of=maturity)
    # FactorManager's public overrides omit the fixed next-open execution fields.
    execution = {key: value for key, value in config["execution"].items()
                 if key not in {"price_field", "signal_delay_days"}}
    run_result = manager.evaluate(wrapper, params={"start": start, "end": end,
                                                   "rebalance_days": config["rebalance_days"],
                                                   **execution, "strict_execution_prices": True}, plot=False)
    expected = pd.read_parquet(result_path / "test_dfq_values.parquet").loc[start:end]
    pd.testing.assert_frame_equal(run_result["factor_value"], expected, check_exact=True, check_freq=False)
    expected_evaluation = load(result_path / "metrics.json")
    expected_metrics = expected_evaluation["stages"]["test"]["arms"]["dfq"]
    expected_policy = expected_evaluation.get("execution_price_policy", EXECUTION_PRICE_POLICY)
    # FactorManager only implements the strict halt policy; the account
    # comparison is valid only when both sides use that same convention.
    same_policy = expected_policy == EXECUTION_PRICE_POLICY and execution_price_policy(config) == EXECUTION_PRICE_POLICY
    actual = run_result["factor_performance"]
    for scenario in ("gross", "trading_net", "all_costs"):
        if same_policy and actual["scenarios"][scenario]["full"] != expected_metrics["long_short"][scenario]["full"]:
            raise RuntimeError(f"factor_common loader account disagrees: {scenario}")
    if config["label_days"] == config["rebalance_days"]:
        for key in ("ic_mean", "rank_ic_mean"):
            if not np.isclose(actual["samples"]["full"]["ic"][key], expected_metrics["ic"][key], atol=1e-12, rtol=0):
                raise RuntimeError(f"factor_common loader IC disagrees: {key}")
    models = []
    for arm in frozen["arms"]:
        selected = arm["selected_checkpoint"]
        if "model" not in selected:
            continue
        verify_artifact(run, selected["model"], selected["model_sha256"])
        model = MaskablePPO.load(run / selected["model"], device="cpu")
        if parameter_hash(model) != selected["policy_parameter_sha256"]:
            raise RuntimeError("checkpoint parameter fingerprint disagrees")
        models.append(selected["model"])
    dump(out / "receipt.json", {"status": run_result["status"], "frozen_values_sha256": frame_hash(expected),
                                 "values_match_exactly": True,
                                 "long_short_metrics_match_exactly": True if same_policy else None,
                                 "execution_price_policy": expected_policy,
                                 "ic_and_rank_ic_match_within_1e_12": config["label_days"] == config["rebalance_days"],
                                 "model_checkpoints_loaded": models,
                                 "diagnostics": run_result["diagnostics"]["validation"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument("--ext-features", type=Path)
    for name in ("evaluate", "export", "replay", "cutoff", "loader-replay", "snapshot"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        cmd.add_argument("--data", type=Path, default=DEFAULT_DATA)
        cmd.add_argument("--out", type=Path)
        if name == "loader-replay":
            cmd.add_argument("--reference", type=Path)
        if name in ("evaluate", "replay"):
            cmd.add_argument("--missing-open-policy", choices=sorted(MISSING_OPEN_POLICIES), default=None)
    args = parser.parse_args()
    run, path = args.run.resolve(), args.data.resolve()
    if args.command == "train":
        training(read_config(args.config), path, run, ext_features=args.ext_features)
    elif args.command == "export":
        print(export(run))
    elif args.command == "snapshot":
        snapshot(run, path, args.out or run / "market_snapshot.h5")
    elif args.command in ("evaluate", "replay"):
        evaluate(run, path, args.out or run / ("evaluation" if args.command == "evaluate" else "replay"),
                 replay=args.command == "replay",
                 missing_open_policy=args.missing_open_policy)
    elif args.command == "cutoff":
        verify_cutoff(run, path, args.out or run / "cutoff.json")
    else:
        loader_replay(run, path, args.out or run / "loader_replay", args.reference)


if __name__ == "__main__":
    main()
