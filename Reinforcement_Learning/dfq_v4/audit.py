"""Audit of the v3 products this round reuses, and of the fingerprints it inherits.

Three things are checked, because everything else in the round leans on them:

1. **Data identity.** The h5 on disk must be the file v3's 2025 evaluation locked.
2. **The v3 code digest.** ``evaluation_2025/execution_lock.json`` records a combined
   code hash. It is compared with the digest of the file map it claims to cover.
3. **Fold product completeness.** For each of the four 2024 folds, which frozen pool
   files exist for each arm, seed and checkpoint — the denominators the ledger replay
   is allowed to use.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import common

SEEDS = (41, 42, 43, 44, 45)
ARMS = ("dfq", "random")
STEPS = (0, 1024, 2048, 3072, 4096)


def _digest_of_empty_map() -> str:
    return hashlib.sha256(json.dumps({}, sort_keys=True).encode()).hexdigest()


def execute(run: Path = common.V3 / "residual_anchor", out: Path = common.AUDITS / "inherited") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    lock_path = run / "evaluation_2025" / "execution_lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    current = common.data_fingerprint()

    recorded_code = lock.get("code") or {}
    empty_map = _digest_of_empty_map()
    combined = lock.get("code_combined")
    code_audit = {
        "recorded_code_entries": len(recorded_code),
        "recorded_code_combined": combined,
        "sha256_of_empty_map": empty_map,
        "is_empty_map": combined == empty_map,
        "verdict": ("the lock's code digest covers zero files: ``code_digests`` resolved "
                    "``root`` to Reinforcement_Learning/, so every factor_common/... path "
                    "missed and the package glob found nothing"
                    if not recorded_code else "code digest present"),
        "recomputed_now": common.combined(common.digests()),
        "recomputed_files": len(common.digests()),
    }
    data_audit = {
        "v3_locked": lock.get("data"),
        "current": current,
        "identical": bool(lock.get("data") and lock["data"].get("sha256") == current["sha256"]
                          and lock["data"].get("bytes") == current["bytes"]),
    }

    folds = []
    for fold in range(4):
        entry = {"fold": fold, "present": {}, "missing": []}
        base = run / "folds" / f"fold{fold}" / "search"
        for arm in ARMS:
            for seed in SEEDS:
                for step in STEPS:
                    path = base / f"{arm}_{seed}" / f"pool_{step:06d}.json"
                    if path.is_file():
                        entry["present"][f"{arm}_{seed}_{step}"] = True
                    else:
                        entry["missing"].append(f"{arm}_{seed}_{step}")
        entry["present_count"] = len(entry["present"])
        entry["expected_count"] = len(ARMS) * len(SEEDS) * len(STEPS)
        entry["window_result"] = (base / "window_result.json").is_file()
        entry["initial_pool"] = (base / "initial_pool.json").is_file()
        folds.append(entry)
        del entry["present"]

    payload = {"code": code_audit, "data": data_audit, "folds": folds,
               "gate_payload_sha256": (common.sha256_file(run / "gate.json")
                                       if (run / "gate.json").is_file() else None),
               "prereg_sha256": (common.sha256_file(run / "prereg.json")
                                 if (run / "prereg.json").is_file() else None),
               "decision": (json.loads((run / "decision.json").read_text())
                            if (run / "decision.json").is_file() else None)}
    common.dump(out / "audit.json", common.seal({"inherited": payload}))
    return payload
