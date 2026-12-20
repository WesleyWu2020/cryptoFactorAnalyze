"""Freeze, snapshot, evaluate, audit and replay the four-stage DFQ run."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
import platform
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd

from data.crypto_quant.store import CryptoQuantStore
from factor_common.data_provider import _daily_where, _event_where
from factor_common.metrics import _daily_ic

from .. import runner
from ..grammar import FEATURES, OPERATORS, RAW_FIELDS, VERSION
from ..evaluation_revision import before_execution_revision
from ..execution_report import write_execution_report
from ..market import (EXECUTION_PRICE_POLICY, INITIAL_FORMULAS, Stage, audit_ic,
                      evaluate_benchmark, evaluate_stage, frame_hash, validation_pearson)
from ..ppo import parameter_hash
from . import protocol, stats

SEALED_DEFAULT = "2026-12-01"


def _max_rss_mib() -> float:
    resident = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return resident / (1024 ** 2 if platform.system() == "Darwin" else 1024)


def _dump(path, obj):
    protocol.dump(Path(path), obj)


def _load(path):
    return protocol.load(Path(path))


# ---------------------------------------------------------------- evaluation


def evaluate_stage_detail(values, stage, ledger_dir: Path, portfolio: str, *, benchmark: dict):
    """Keep the same accounting as the ordinary evaluator, plus in-memory books."""
    return evaluate_stage(values, stage, ledger_dir, portfolio, benchmark=benchmark, include_accounts=True)


# ------------------------------------------------------------------- training


def train(config: dict, data: Path, run: Path) -> dict:
    protocol.verify_config(config)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "frozen.json").exists() or (run / "config.json").exists():
        raise ValueError("run directory already holds a frozen run")
    if not (run / "design.json").exists():
        raise ValueError("design.json must be frozen before training")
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
    reference = Path(__file__).resolve().parents[1] / "runs" / "crypto_cpu_5x4096" / "config.json"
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
        "code_sha256": protocol.code_fingerprints(),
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
    del pool

    arms = [runner.run_arm(run, train_stage, config, grammar, seed, algorithm, initial)
            for seed in config["seeds"] for algorithm in ("dfq", "random")]
    del train_stage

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
    export(run)
    print(f"Frozen after {frozen['elapsed_seconds']:.1f}s -> {run}", flush=True)
    return frozen


def run_files(run: Path):
    manifest, frozen, config = (_load(run / name) for name in ("provenance.json", "frozen.json", "config.json"))
    runner.verify_artifact(run, "frozen.json", manifest["frozen_sha256"])
    runner.verify_artifact(run, "config.json", manifest["config_sha256"])
    runner.verify_artifact(run, "initial_pool.json", frozen["initial_pool_sha256"])
    runner.verify_artifact(run, "vocabulary.json", manifest["vocabulary_sha256"])
    if frozen["operator_version"] != VERSION:
        raise ValueError("operator runtime differs from frozen code")
    runner.verify_artifact(run, "design.json", frozen["test_protocol_sha256"])
    current = protocol.code_fingerprints()
    original = manifest["code_sha256"]
    if current != original:
        current = before_execution_revision(current)
    if current != original:
        changed = {key for key in current.keys() | original.keys() if current.get(key) != original.get(key)}
        revision = run / "code_revision"
        receipt_path = revision / "receipt.json"
        allowed = receipt_path.is_file() and set(_load(receipt_path).get("revised", {})) == changed
        if allowed:
            for key in changed:
                archived = revision / "original" / Path(key).name
                if not archived.is_file() or protocol.digest(archived) != original.get(key):
                    allowed = False
                    break
        if not allowed:
            raise ValueError(f"runtime differs from frozen code: {sorted(changed)}")
    protocol.verify_config(config)
    return manifest, frozen, config


def export(run: Path) -> Path:
    from pprint import pformat

    _, frozen, config = run_files(run)
    artifacts = run / "export"
    artifacts.mkdir(exist_ok=True)
    output = artifacts / "crypto_dfq_frozen.py"
    payload = frozen["ensembles"]["dfq"]
    lines = [
        '"""Frozen DFQ factor for the 2026 four-stage run. Members remain inspectable as AST, RPN and formula."""',
        "from Reinforcement_Learning.grammar import Grammar, RAW_FIELDS",
        "from Reinforcement_Learning.market import wrapper_values",
        'TYPE = "regular"',
        'META = {"factor_name": "crypto_dfq_frozen_2026", "author": "DFQ four-stage run", "level": "daily",',
        '        "category": "dfq", "description": "Frozen Crypto DFQ ensemble (2024 train / 2025 validation)"}',
        'SETTING = {"data_needed": RAW_FIELDS, "universe": "historical_top50", "warmup_bars": 1500,',
        '           "preprocessing": "none", "context_eligible": True, "params": {}, "factor_direction": 1,',
        '           "group_tie_policy": "symmetric_fractional"}',
        f'HISTORY_START = {config["history_start"]!r}',
        f'GRAMMAR = Grammar({config["max_tokens"]}, {config["window_copies"]})',
        f'ENSEMBLES = {pformat(payload, width=100, sort_dicts=False)}',
        "",
        "def calc_factor(data_ctx):",
        "    return wrapper_values(data_ctx, ENSEMBLES, GRAMMAR, HISTORY_START)",
        "",
    ]
    contents = "\n".join(lines)
    if output.exists() and output.read_text(encoding="utf-8") != contents:
        raise ValueError("existing factor export differs from the frozen ensemble")
    output.write_text(contents, encoding="utf-8")
    _dump(artifacts / "formulas.json", {"initial": frozen["ensembles"]["initial"],
                                        "dfq": frozen["ensembles"]["dfq"],
                                        "random": frozen["ensembles"]["random"]})
    return output


# ------------------------------------------------------------------- snapshot


def snapshot(run: Path, data: Path, out: Path) -> dict:
    """Archive the exact research data through the authorized 2026-12-01 cutoff."""
    manifest, _, config = run_files(run)
    if out.exists() or out.resolve() == data.resolve():
        raise ValueError("snapshot destination must be a new file")
    before = data.stat()
    if (before.st_mtime_ns != manifest["data_file_stat"]["mtime_ns"]
            or before.st_size != manifest["data_file_stat"]["bytes"]):
        raise RuntimeError("live store changed since training")
    maturity = pd.Timestamp(config["authorization"]["sealed_end"])
    history = pd.Timestamp(config["history_start"])
    receipt = {"time_utc": protocol.utc_now(), "frozen_sha256": manifest["frozen_sha256"],
               "authorization": config["authorization"]["statement_zh"],
               "allowed_window": [config["authorization"]["sealed_start"], config["authorization"]["sealed_end"]],
               "tables": {}}
    source = CryptoQuantStore(data)
    partial = out.with_suffix(".staging.h5")
    if partial.exists():
        raise ValueError(f"snapshot staging file already exists: {partial}")
    target = CryptoQuantStore(partial)
    predicates = {
        "klines_daily": _daily_where("date", end=maturity),
        "research_panel_daily": _daily_where("date", end=maturity),
        "funding_events": _event_where(history, maturity),
        "universe_monthly": _daily_where("decision_date", end=maturity),
    }
    for table, where in predicates.items():
        frame = source.read(table, where=where)
        target.replace(table, frame)
        receipt["tables"][table] = {"rows": int(len(frame))}
        if "date" in frame.columns:
            receipt["tables"][table]["max_date"] = str(pd.to_datetime(frame["date"]).max().date())
        elif "funding_time" in frame.columns:
            tracking = pd.to_datetime(frame["funding_time"], utc=True).max()
            receipt["tables"][table]["max_time_utc"] = tracking.isoformat()
        elif "decision_date" in frame.columns:
            receipt["tables"][table]["max_decision_date"] = str(
                pd.to_datetime(frame["decision_date"]).max().date())
    after = data.stat()
    if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
        raise RuntimeError("live store changed during snapshot")
    partial.replace(out)
    partial.with_suffix(partial.suffix + ".lock").unlink(missing_ok=True)
    out.chmod(0o444)
    payload = {**receipt, "rows": {key: value["rows"] for key, value in receipt["tables"].items()},
               "bytes": out.stat().st_size, "sha256": protocol.digest(out), "source": str(data)}
    _dump(out.with_suffix(".json"), payload)
    _dump(run / "receipts" / "access_test_snapshot.json", payload)
    print(f"Snapshot saved: {out}", flush=True)
    return payload


# ----------------------------------------------------------------- evaluation


def evaluate(run: Path, data: Path, out: Path, *, replay: bool = False) -> dict:
    manifest, frozen, config = run_files(run)
    grammar = runner.make_grammar(config)
    out.mkdir(parents=True, exist_ok=False)
    ledger = out / "ledgers"
    ledger.mkdir()
    results = {"run": str(run), "data_source": str(data), "frozen_sha256": manifest["frozen_sha256"],
               "config_sha256": manifest["config_sha256"],
               "evaluation_code_sha256": protocol.code_fingerprints(),
               "execution_price_policy": EXECUTION_PRICE_POLICY,
               "replay": replay, "stages": {}, "receipts": {},
               "stages_registered_at_freeze": frozen["calendar"]["stages"]}
    paired_daily = []
    for name in protocol.STAGE_ORDER:
        stage = Stage(data, config, name)
        receipt = protocol.stage_receipt(stage, config)
        reference = manifest["stages"].get(name, {}).get("receipt", {}).get("hashes")
        if name in ("train", "validation"):
            if reference is None:
                raise RuntimeError(f"missing frozen input fingerprint for {name}")
            missing = {key: value for key, value in reference.items() if receipt["hashes"].get(key) != value}
            if missing:
                raise RuntimeError(f"point-in-time input fingerprint mismatch: {name} {sorted(missing)}")
        else:
            _dump(out / "receipts" / f"access_{name}.json", {
                "authorization": config["authorization"]["statement_zh"],
                "state": "opened after freeze", "frozen_utc": frozen["frozen_utc"],
                "read_utc": protocol.utc_now(), "replay": replay,
                "allowed_window": list(config["stages"][name]), **receipt})
        benchmark = evaluate_benchmark(stage, ledger)
        arms, accounts, details = {}, {}, {}
        for arm, ensemble in frozen["ensembles"].items():
            values = stage.values(ensemble, grammar)
            values.loc[stage.start:stage.maturity].to_parquet(out / f"{name}_{arm}_values.parquet")
            reports, account = evaluate_stage_detail(values, stage, ledger, arm, benchmark=benchmark)
            arms[arm], accounts[arm] = reports, account
            details[arm] = stats.decompose(account["long_short"])
        stage_paired = {}
        for scenario in ("all_costs", "trading_net"):
            for left, right in (("dfq", "initial"), ("dfq", "random"), ("random", "initial")):
                x, y = (accounts[arm]["long_short"]["scenarios"][scenario] for arm in (left, right))
                item, _ = stats.compare_accounts(x, y, label=f"{name}:{scenario}:{left}-{right}",
                                                 periods_per_year=stage.profile.periods_per_year)
                item.update(stage=name, scenario=scenario, left=left, right=right)
                stage_paired[f"{scenario}:{left}-{right}"] = item
                paired_daily.append(item)
        attribution = {}
        for right in ("initial", "random"):
            attribution[f"dfq-{right}"] = stats.compare_attribution(details["dfq"], details[right])
        results["receipts"][name] = receipt
        results["stages"][name] = {
            "fingerprints": {"values": {arm: frame_hash(pd.read_parquet(out / f"{name}_{arm}_values.parquet"))
                                        for arm in frozen["ensembles"]}},
            "benchmark": benchmark["metrics"], "arms": arms, "paired": stage_paired,
            "attribution": attribution,
            "decomposition": {arm: {"status": details[arm].get("status"),
                                    "reconciled": details[arm].get("reconciled"),
                                    "totals": details[arm].get("totals")} for arm in details},
        }
        _dump(out / "metrics.json", results)
        print(f"Evaluated frozen {name} ({len(arms)} arms)", flush=True)
    pd.DataFrame(paired_daily).to_csv(out / "paired_daily_summary.csv", index=False)
    if replay:
        reference = _load(run / "evaluation" / "metrics.json")
        same_policy = reference.get("execution_price_policy") == EXECUTION_PRICE_POLICY
        if same_policy and results["stages"] != reference["stages"]:
            raise RuntimeError("recomputed stage metrics or input fingerprints differ")
        for name in protocol.STAGE_ORDER:
            for arm in frozen["ensembles"]:
                file = f"{name}_{arm}_values.parquet"
                pd.testing.assert_frame_equal(pd.read_parquet(out / file),
                                              pd.read_parquet(run / "evaluation" / file), check_exact=True)
        results["frozen_values_match_exactly"] = True
        if same_policy:
            results["formal_metrics_and_values_match_exactly"] = True
        else:
            results["archive_account_comparison"] = "archive uses a different execution price policy"
        _dump(out / "metrics.json", results)
    write_execution_report(out, results)
    return results


# ---------------------------------------------------------------------- audit


def audit(run: Path, data: Path, out: Path) -> dict:
    """Causality, label maturity and initial-pool consistency, written under ``out``."""
    from factor_common.validation import check_cutoff, scan_future_leaks

    _, frozen, config = run_files(run)
    grammar = runner.make_grammar(config)
    out.mkdir(parents=True, exist_ok=False)

    initial = _load(run / "initial_pool.json")["members"]
    three_way = {"initial_pool.json_members": initial,
                 "frozen_ensembles_initial": frozen["ensembles"]["initial"][0]}
    for seed in config["seeds"]:
        three_way[f"dfq_{seed}_step0"] = _load(run / f"dfq_{seed}" / "pool_000000.json")["members"]
        three_way[f"random_{seed}_step0"] = _load(run / f"random_{seed}" / "pool_000000.json")["members"]
    baseline = three_way["initial_pool.json_members"]
    consistency = {key: value == baseline for key, value in three_way.items()}
    if not all(consistency.values()):
        raise RuntimeError(f"initial pool differs across arms: {consistency}")

    maturity = {name: protocol.label_maturity(Stage(data, config, name), config)
                for name in protocol.STAGE_ORDER}

    representative = {name: grammar.parse_formula(formula) for name, formula in {
        "window": "TsMean(ret1, 20)",
        "cross_section": "Rank(TsPct(close, 20))",
        "two_panel": "TsCorr(ret1, taker_share, 20)",
    }.items()}

    def compute(cutoff):
        stage = Stage(data, config, "test_2", cutoff=cutoff, with_labels=False)
        items = {key: stage.evaluator(node) for key, node in representative.items()}
        items["frozen_dfq"] = stage.values(frozen["ensembles"]["dfq"], grammar)
        return items

    full = compute(None)
    cutoffs = ("2024-12-31", "2025-12-31", "2026-03-31", "2026-09-30")
    truncated = {pd.Timestamp(day): compute(day) for day in cutoffs}
    dynamic = {key: check_cutoff(lambda day, k=key: full[k] if day is None else truncated[day][k],
                                 truncated.keys(), atol=1e-10) for key in full}
    findings = scan_future_leaks([protocol.PACKAGE / "protocol.py", protocol.PACKAGE / "pipeline.py",
                                  protocol.PACKAGE / "stats.py",
                                  protocol.ROOT / "Reinforcement_Learning" / "grammar.py",
                                  protocol.ROOT / "Reinforcement_Learning" / "pool.py",
                                  protocol.ROOT / "Reinforcement_Learning" / "market.py",
                                  protocol.ROOT / "Genetic_Algorithm" / "operators.py",
                                  run / "export" / "crypto_dfq_frozen.py"])
    payload = {"initial_pool_three_way": consistency, "label_maturity": maturity,
               "cutoffs": list(cutoffs), "static_findings": findings, "dynamic": dynamic}
    if findings or any(item["status"] != "verified" for item in dynamic.values()):
        raise RuntimeError("causality verification failed")
    _dump(out / "cutoff.json", payload)
    return payload


def checkpoint_table(run: Path) -> pd.DataFrame:
    _, frozen, _ = run_files(run)
    rows = []
    for arm in frozen["arms"]:
        selected = arm["selected_checkpoint"]["step"]
        for item in arm["validation_checkpoints"]:
            rows.append({"seed": arm["seed"], "strategy": arm["strategy"], "step": item["step"],
                         "validation_pearson_ic": item["validation_combination_pearson_ic"],
                         "selected": item["step"] == selected})
    return pd.DataFrame(rows).sort_values(["strategy", "seed", "step"])
