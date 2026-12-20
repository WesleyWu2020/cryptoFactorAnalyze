"""Paths, fingerprints and strict-JSON output for the 5m recheck.

The original v4 code and its ``runs``/``audits`` are read-only here. Everything
new is written under ``runs/recheck5m_2026-12-09`` and
``audits/recheck5m_2026-12-09``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v4 import common as v4

ROOT = v4.ROOT
V3 = v4.V3
V4_RUNS = v4.RUNS
V4_AUDITS = v4.AUDITS
DATA = v4.DATA
STORE = ROOT / "data" / "crypto_quant_5m"

RUNS = ROOT / "Reinforcement_Learning" / "runs" / "recheck5m_2026-12-09"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "recheck5m_2026-12-09"
PANEL_2024 = V4_RUNS / "mech5m" / "panel_2024.parquet"
RICH_PANEL = RUNS / "panel_2024_rich.parquet"

#: Registered, frozen values. Kept here so a test can assert they never move.
WEIGHT = 0.10
TERCILE = 1.0 / 3.0
WINDOW_2024 = ("2024-01-01", "2024-12-31")
SEALED_START = pd.Timestamp("2026-01-01")
BAR_2024 = {"min_coverage": 0.60, "min_fold_ic_positive": 3,
            "min_marginal_ic": 0.0, "min_net_bp_per_day": 0.0}

#: Files whose bytes decide what a number means. Resolved from the repo root.
CODE_FILES = (
    "factor_common/backtest.py",
    "factor_common/metrics.py",
    "factor_common/funding.py",
    "factor_common/grouping.py",
    "factor_common/profiles.py",
    "factor_common/value_engine.py",
    "factor_common/data_provider.py",
    "factor_common/labels.py",
    "Reinforcement_Learning/market.py",
    "Reinforcement_Learning/pool.py",
    "Reinforcement_Learning/grammar.py",
    "Reinforcement_Learning/mining/marginal.py",
    "Reinforcement_Learning/mining/inference.py",
    "Reinforcement_Learning/dfq_v2/pool2.py",
    "Reinforcement_Learning/dfq_v2/acceptance.py",
    "Reinforcement_Learning/dfq_v2/grammar2.py",
    "Reinforcement_Learning/dfq_v2/selection.py",
    "Reinforcement_Learning/dfq_v2/windows.py",
    "Reinforcement_Learning/dfq_v3/pool3.py",
    "Reinforcement_Learning/dfq_v3/reward.py",
    "Reinforcement_Learning/dfq_v3/env3.py",
    "Reinforcement_Learning/dfq_v4/mech5m.py",
    "Reinforcement_Learning/dfq_v4/folds.py",
    "Reinforcement_Learning/dfq_v4/power.py",
    "Reinforcement_Learning/dfq_v4/data5m.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digests() -> dict:
    """Digest every inherited file plus every file of this package."""
    out = {}
    for name in CODE_FILES:
        path = ROOT / name
        if path.is_file():
            out[name] = sha256_file(path)
    for path in sorted((ROOT / "Reinforcement_Learning" / "recheck5m").glob("*.py")):
        out[str(path.relative_to(ROOT))] = sha256_file(path)
    return out


def combined(values: dict) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def data_fingerprint() -> dict:
    return v4.data_fingerprint(DATA)


def store_fingerprint() -> dict:
    manifest = json.loads((STORE / "manifest.json").read_text())
    return {"manifest_sha256": sha256_file(STORE / "manifest.json"),
            "source_store_sha256": manifest.get("source_store_sha256"),
            "rows": manifest.get("rows"), "symbols": manifest.get("symbols"),
            "first_open": manifest.get("first_open"), "last_close": manifest.get("last_close")}


def code_fingerprint() -> dict:
    code = digests()
    return {"code": code, "code_combined": combined(code)}


def dump(path: Path, payload) -> Path:
    return v4.dump(path, payload)


def load(path: Path):
    return v4.load(path)


def seal(payload: dict) -> dict:
    return v4.seal(payload)


def finite(value) -> bool:
    return value is not None and isinstance(value, (int, float, np.floating)) and np.isfinite(value)
