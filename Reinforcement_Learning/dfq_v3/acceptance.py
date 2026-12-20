"""Acceptance with a verifiable execution lock.

The v2 acceptance wrote ``gate_sha256 = gate.json.stat().st_size`` — the file's
size, not its digest — so the recorded value could not detect a tampered gate.
This module writes the real digests, pins the exact code and data the numbers
came from, and records the account-completeness verdict per arm and scenario.
The ensembles and ledgers themselves are produced by the v2 acceptance code,
unchanged, so a v3 number is comparable to a v2 number cell for cell.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import acceptance as v2accept
from ..runner import dump

CODE_FILES = (
    "factor_common/backtest.py",
    "factor_common/metrics.py",
    "factor_common/funding.py",
    "factor_common/grouping.py",
    "factor_common/profiles.py",
    "factor_common/value_engine.py",
    "factor_common/data_provider.py",
    "Reinforcement_Learning/market.py",
    "Reinforcement_Learning/pool.py",
    "Reinforcement_Learning/grammar.py",
    "Reinforcement_Learning/ppo.py",
    "Reinforcement_Learning/runner.py",
)

EXECUTION_POLICY = {
    "signal_delay_days": 1,
    "price_field": "open",
    "holding_days": 3,
    "rebalance_days": 3,
    "n_groups": 5,
    "fee_rate_one_sided": 0.0005,
    "slippage_one_sided": 0.001,
    "funding": "real settled events, strict price mode",
    "final_liquidation": "explicit zero-target row at the next open",
    "placeholder_policy": "strict_execution_prices=False: a placeholder open cannot price a trade; "
                          "a held name is closed at its last valid open and listed",
    "delisting_settlement": "none supplied for this stage; forced exits carry reason="
                            "unpriceable_forced_exit and appear in diagnostics",
    "strict_alternative": "strict_execution_prices=True halts the account (unpriceable_held_position)",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_digests(root: Path) -> dict:
    out = {}
    for name in CODE_FILES:
        path = Path(root) / name
        if path.is_file():
            out[name] = sha256_file(path)
    package = Path(root) / "Reinforcement_Learning" / "dfq_v3"
    for path in sorted(package.glob("*.py")):
        out[str(path.relative_to(root))] = sha256_file(path)
    return out


def data_digest(path: Path) -> dict:
    path = Path(path)
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "sha256": sha256_file(path)}


def evaluate(run: Path, data: Path, stage_name: str, out: Path, *, sealed: bool = True,
             root: Path | None = None) -> dict:
    run, out, data = Path(run), Path(out), Path(data)
    if stage_name != "validation":
        raise RuntimeError("only the registered confirmation window may be opened")
    results = v2accept.evaluate(run, data, stage_name, out, sealed=sealed)

    root = Path(root) if root is not None else run.parents[2]
    gate = run / "gate.json"
    access = {
        "stage": stage_name,
        "window": results["window"],
        "sealed": sealed,
        "gate_sha256": sha256_file(gate),
        "gap_recorded_by_v2": json.loads((out / "access.json").read_text()).get("gate_sha256"),
        "gate_payload": json.loads(gate.read_text()),
        "read_utc": pd.Timestamp.utcnow().isoformat(),
    }
    dump(out / "access.json", access)

    lock = {
        "gate_sha256": access["gate_sha256"],
        "prereg": _prereg_digest(run),
        "code": code_digests(root),
        "data": data_digest(data),
        "execution_policy": EXECUTION_POLICY,
        "accounts": _account_status(results),
        "written_utc": pd.Timestamp.utcnow().isoformat(),
    }
    lock["code_combined"] = hashlib.sha256(
        json.dumps(lock["code"], sort_keys=True).encode()).hexdigest()
    dump(out / "execution_lock.json", lock)

    results["execution_lock"] = {k: lock[k] for k in ("gate_sha256", "code_combined",
                                                      "accounts", "written_utc")}
    metrics_path = out / "metrics.json"
    payload = json.loads(metrics_path.read_text())
    payload["execution_lock"] = results["execution_lock"]
    payload["execution_policy"] = EXECUTION_POLICY
    metrics_path.write_text(json.dumps(_finite(payload), indent=2, ensure_ascii=False))
    return results


def _prereg_digest(run: Path) -> dict:
    path = run / "prereg.json"
    if not path.exists():
        return {"path": None, "sha256": None}
    side = path.with_suffix(".sha256")
    return {"path": str(path), "sha256": sha256_file(path),
            "recorded": side.read_text().strip() if side.exists() else None}


def _account_status(results: dict) -> dict:
    """Per arm/scenario: complete or the halt reason, never a silent gap."""
    out = {}
    for arm, reports in results["arms"].items():
        entry = {}
        for book in ("long_short", "long_only"):
            block = reports.get(book) or {}
            entry[book] = {name: {"status": payload.get("status"),
                                  "halt_reason": payload.get("execution", {}).get("halt_reason")
                                  if isinstance(payload.get("execution"), dict) else None}
                           for name, payload in block.items() if isinstance(payload, dict)}
        out[arm] = entry
    return out


def _finite(obj):
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
