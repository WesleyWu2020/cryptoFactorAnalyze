"""Paths, digests and strict-JSON writing for the v4 round."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v4_2026-12-09"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "dfq_v4_2026-12-09"
V3 = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v3_2026-12-09"
DATA = ROOT / "data" / "crypto_quant.h5"

#: Files whose bytes decide what a number means. Digested into every artefact so
#: a later edit is visible instead of silent. v3 recorded an *empty* digest map
#: (``code_combined == sha256("{}")`` because ``root`` resolved to the package
#: directory); this list is resolved from the repository root on purpose.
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
    "Reinforcement_Learning/ppo.py",
    "Reinforcement_Learning/runner.py",
    "Reinforcement_Learning/mining/inference.py",
    "Reinforcement_Learning/dfq_v2/pool2.py",
    "Reinforcement_Learning/dfq_v2/acceptance.py",
    "Reinforcement_Learning/dfq_v2/grammar2.py",
    "Reinforcement_Learning/dfq_v2/selection.py",
    "Reinforcement_Learning/dfq_v2/windows.py",
    "Reinforcement_Learning/dfq_v3/pool3.py",
    "Reinforcement_Learning/dfq_v3/reward.py",
    "Reinforcement_Learning/dfq_v3/env3.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digests(extra: tuple[str, ...] = ()) -> dict:
    """Digest every code file this round depends on, resolved from the repo root."""
    out = {}
    names = (*CODE_FILES, *extra)
    for name in names:
        path = ROOT / name
        if path.is_file():
            out[name] = sha256_file(path)
    for path in sorted((ROOT / "Reinforcement_Learning" / "dfq_v4").glob("*.py")):
        out[str(path.relative_to(ROOT))] = sha256_file(path)
    return out


def combined(values: dict) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def data_fingerprint(path: Path = DATA) -> dict:
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "bytes": stat.st_size,
            "sha256": sha256_file(path)}


def _finite(obj):
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    return obj


def dump(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_finite(payload), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seal(payload: dict) -> dict:
    """Attach the code/data/2026-seal block every artefact of this round carries."""
    code = digests()
    return {"code": code, "code_combined": combined(code),
            "data": data_fingerprint(),
            "test_window_constructed": False,
            "utc": pd.Timestamp.utcnow().isoformat(), **payload}


def guard_not_test(stage: str) -> None:
    """Refuse anything that would build the sealed 2026 window."""
    if str(stage) == "test":
        raise RuntimeError("the 2026 window is sealed in this round; refusing to build it")
