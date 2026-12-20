"""Narrow, version-checked independent snapshot and deployment-free factor export."""
from __future__ import annotations

import argparse
from pathlib import Path
from pprint import pformat

import pandas as pd

from data.crypto_quant.store import CryptoQuantStore
from factor_common.data_provider import _daily_where, _event_where
from Reinforcement_Learning import runner
from Reinforcement_Learning.evaluation_revision import before_execution_revision
from Reinforcement_Learning.grammar import VERSION

from .. import protocol
from . import training

DEFAULT_DATA = protocol.ROOT / "data" / "crypto_quant.h5"


def run_files(run: Path):
    manifest, frozen, config = (protocol.load(run / name)
          for name in ("provenance.json", "frozen.json", "config.json"))
    checks = {"frozen.json": manifest["frozen_sha256"], "config.json": manifest["config_sha256"],
              "initial_pool.json": frozen["initial_pool_sha256"], "design.json": frozen["test_protocol_sha256"],
              "vocabulary.json": manifest["vocabulary_sha256"]}
    for name, digest in checks.items():
        runner.verify_artifact(run, name, digest)
    current = training.code_fingerprints()
    if (frozen["operator_version"] != VERSION
            or manifest["code_sha256"] not in (current, before_execution_revision(current))):
        raise ValueError("frozen computation code differs")
    if protocol.digest(Path(training.__file__)) != manifest["strict_training_sha256"]:
        raise ValueError("one-fit training code differs")
    protocol.verify_config(config)
    return manifest, frozen, config


def snapshot(run: Path, data: Path):
    manifest, _, config = run_files(run)
    seal = protocol.load(run / "receipts" / "strict_test_seal.json")
    if (seal["model_sha256"] != manifest["frozen_sha256"] or Path(seal["data_source"]) != data
            or seal["snapshot_code_sha256"] != protocol.digest(Path(__file__))):
        raise ValueError("model and data source must match the test seal")
    out = run / "market_snapshot.h5"
    partial = out.with_suffix(".staging.h5")
    if out.exists() or partial.exists() or out.resolve() == data.resolve():
        raise FileExistsError(out)
    before = data.stat()
    if (before.st_mtime_ns, before.st_size) != (
        manifest["data_file_stat"]["mtime_ns"], manifest["data_file_stat"]["bytes"],
    ):
        raise RuntimeError("live store revision changed between training and testing")
    maturity = pd.Timestamp(config["authorization"]["sealed_end"])
    history = pd.Timestamp(config["history_start"])
    opened = protocol.utc_now()
    source, target = CryptoQuantStore(data), CryptoQuantStore(partial)
    bounds = {
        "klines_daily": _daily_where("date", start=history, end=maturity),
        "research_panel_daily": _daily_where("date", start=history, end=maturity),
        "funding_events": _event_where(history, maturity),
        "universe_monthly": _daily_where("decision_date", end=maturity),
    }
    tables = {}
    for table, where in bounds.items():
        frame = source.read(table, where=where)
        target.replace(table, frame)
        date_column = next(name for name in ("date", "funding_time", "decision_date") if name in frame)
        tables[table] = {"rows": len(frame), "timestamp_column": date_column,
                         "max_time_utc": pd.to_datetime(frame[date_column], utc=True).max().isoformat(),
                         "query": str(where)}
    after = data.stat()
    if (after.st_mtime_ns, after.st_size) != (before.st_mtime_ns, before.st_size):
        raise RuntimeError("live source changed during the snapshot")
    partial.replace(out)
    partial.with_suffix(partial.suffix + ".lock").unlink(missing_ok=True)
    out.chmod(0o444)
    payload = {"time_utc": opened, "completed_utc": protocol.utc_now(), "sha256": protocol.digest(out),
               "source": str(data), "bytes": out.stat().st_size, "source_stat": manifest["data_file_stat"],
               "frozen_sha256": manifest["frozen_sha256"], "authorization": config["authorization"],
               "allowed_window": [config["authorization"]["sealed_start"], config["authorization"]["sealed_end"]],
               "tables": tables}
    protocol.dump(run / "market_snapshot.json", payload)
    protocol.dump(run / "receipts" / "access_test_snapshot.json", payload)
    return payload


def export(run: Path):
    _, frozen, config = run_files(run)
    directory = run / "export"
    directory.mkdir(exist_ok=True)
    protocol.dump(directory / "formulas.json", {"direction": 1, "ensembles": frozen["ensembles"]})
    factor = directory / "crypto_dfq_frozen_2026.py"
    body = [
        '"""Loadable frozen DFQ for the independently refit 2024–2026 historical test."""',
        "from Reinforcement_Learning.grammar import Grammar, RAW_FIELDS",
        "from Reinforcement_Learning.market import wrapper_values",
        'TYPE = "regular"',
        'META = {"factor_name": "crypto_dfq_frozen_2026", "author": "DFQ four-stage run",',
        '        "level": "daily", "category": "dfq", "description": "2024-train frozen five-seed ensemble"}',
        'SETTING = {"data_needed": RAW_FIELDS, "universe": "historical_top50", "warmup_bars": 1500,',
        '           "preprocessing": "none", "context_eligible": True, "params": {}, "factor_direction": 1,',
        '           "group_tie_policy": "symmetric_fractional"}',
        f'HISTORY_START = {config["history_start"]!r}',
        f'GRAMMAR = Grammar({config["max_tokens"]}, {config["window_copies"]})',
        f'ENSEMBLES = {pformat(frozen["ensembles"]["dfq"], width=100, sort_dicts=False)}',
        "",
        "def calc_factor(data_ctx):",
        "    return wrapper_values(data_ctx, ENSEMBLES, GRAMMAR, HISTORY_START)",
        "",
    ]
    out = "\n".join(body)
    if factor.exists() and factor.read_text() != out:
        raise ValueError("export differs from frozen AST and weights")
    factor.write_text(out, encoding="utf-8")
    return factor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "export"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.command == "snapshot":
        print(snapshot(run, args.data.resolve())["sha256"])
    else:
        print(export(run))


if __name__ == "__main__":
    main()
