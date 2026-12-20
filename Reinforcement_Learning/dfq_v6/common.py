"""DFQ v6: a new intraday input channel, and the PPO arms re-check.

Two separate questions live in this package and they share only plumbing:

* **Improve 2** — does a *new* input, the price location of aggressive flow, carry
  information that the existing close-vs-VWAP input does not? The candidate and its
  controls share one formula, window, direction and holding period; the input is the
  only thing that changes.
* **Improve 3** — with the search generator frozen, does PPO beat a uniform random
  search at the same token budget and at the same number of de-duplicated effective
  candidates, and does it beat the no-search initial pool at all?

Nothing here reads 2026. 2024 is already-exposed development data; 2025 is used only
as disclosed development data, never as a holdout.

The package is deliberately separate from ``dfq_v5``: the v5 artefacts are frozen and
the v5 measurement repair is reported where it was produced. New runs land in their
own directories.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "crypto_quant.h5"
FIVE_MIN = ROOT / "data" / "crypto_quant_5m"
V3 = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v3_2026-12-09"
RUNS = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v6_2026-12-10"
AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "dfq_v6_2026-12-10"

#: The repaired round. The v6 directory above stays untouched: its design, ledger
#: and report are the record of what was run, including the defect, and the fixed
#: run must be distinguishable from it.
FIX_RUNS = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v6_fix_2026-12-10"
FIX_AUDITS = ROOT / "Reinforcement_Learning" / "audits" / "dfq_v6_fix_2026-12-10"
GATE_RUNS = FIX_RUNS.with_name("dfq_v6_gate_v2")
GATE_AUDITS = FIX_AUDITS.with_name("dfq_v6_gate_v2")
FINGERPRINT_SCHEMA = 2
VARIANT_SOURCE = "Reinforcement_Learning/runs/dfq_v3_2026-12-09/residual_anchor/variant.json"

#: The pooled development window, identical to the third candidate-space round so
#: the two rounds cannot disagree about what "the pooled window" means. It is
#: exposed development data: 29 semantic-log rows already start inside 2024.
WINDOW = ("2024-01-22", "2025-12-31")
STAGE = "pooled_is"

#: The repo's delivered execution, unchanged. The candidate and every control are
#: settled on the same grid, so the input is the only experimental variable.
EXECUTION = {
    "signal_delay_days": 1,
    "price_field": "open",
    "n_groups": 5,
    "group_tie_policy": "symmetric_fractional",
    "fee_rate": 0.0005,
    "slippage": 0.001,
    "include_funding": True,
    "funding_price_mode": "strict",
}
REBALANCE_DAYS = 3
LABEL_DAYS = 3
N_GROUPS = 5

#: Inference: one segment per fold, no block crosses a seam; the pooled window is
#: a diagnostic and is never stacked with the folds as independent evidence.
BLOCK = 5
BLOCKS = (5, 10, 20)
DRAWS = 10000
SEED = 20261210
ALPHA = 0.05
MIN_FOLDS_SAME_SIGN = 3

#: Minimum valid matched paths, mirrors the v5 floor.
MIN_PATHS = 200


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_receipt(path: Path) -> dict:
    path = path.resolve()
    return {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
            "bytes": path.stat().st_size, "sha256": sha256_file(path)}


#: Every project module the ledger actually executes: the 5-minute feature
#: calculator, the account/ledger builder, the inference used for the interval and
#: the data plumbing. Hashing only ``dfq_v6/`` would let the feature calculator or
#: the estimator change without the gate noticing.
LEDGER_PATH_FILES = (
    "data/crypto_quant/panel.py",
    "data/crypto_quant/reader.py",
    "data/crypto_quant/schemas.py",
    "data/crypto_quant/store.py",
    "data/crypto_quant/universe.py",
    "factor_common/backtest.py",
    "factor_common/funding.py",
    "factor_common/labels.py",
    "factor_common/preprocessing.py",
    "factor_common/profiles.py",
    "factor_common/reporting.py",
    "factor_common/data_provider.py",
    "factor_common/definitions.py",
    "factor_common/grouping.py",
    "factor_common/loader.py",
    "factor_common/manager.py",
    "factor_common/metrics.py",
    "factor_common/value_engine.py",
    "Reinforcement_Learning/grammar.py",
    "Reinforcement_Learning/market.py",
    "Reinforcement_Learning/pool.py",
    "Reinforcement_Learning/runner.py",
    "Reinforcement_Learning/mining/features_5m.py",
    "Reinforcement_Learning/dfq_v2/acceptance.py",
    "Reinforcement_Learning/dfq_v2/variants.py",
    "Reinforcement_Learning/dfq_v2/windows.py",
    "Reinforcement_Learning/dfq_v4/power.py",
    "Reinforcement_Learning/dfq_v5/common.py",
    "Reinforcement_Learning/dfq_v5/fixed_set.py",
    VARIANT_SOURCE,
)


def data_fingerprint() -> dict:
    path = Path(DATA)
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "bytes": int(stat.st_size),
            "sha256": sha256_file(path)}


def five_min_fingerprint() -> dict:
    manifest = FIVE_MIN / "manifest.json"
    body = json.loads(manifest.read_text(encoding="utf-8"))
    return {"manifest": str(manifest.relative_to(ROOT)),
            "manifest_sha256": sha256_file(manifest),
            "updated_at_utc": body.get("updated_at_utc"),
            "source_store_sha256": body.get("source_store_sha256"),
            "source_store_unchanged": body.get("source_store_unchanged"),
            "ok": body.get("ok"),
            "daily_consistency_ok": body.get("daily_consistency_ok")}


def code_digest() -> dict:
    package = ROOT / "Reinforcement_Learning" / "dfq_v6"
    names = {str(path.relative_to(ROOT)) for path in package.glob("*.py")}
    return {name: sha256_file(ROOT / name) for name in sorted(names.union(LEDGER_PATH_FILES))}


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def dump(path: Path, payload) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default,
                               ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seal(payload: dict) -> dict:
    """Attach code and data fingerprints without touching the payload."""
    body = dict(payload)
    body.setdefault("fingerprint_schema", FINGERPRINT_SCHEMA)
    body.setdefault("code", code_digest())
    body.setdefault("data", data_fingerprint())
    body.setdefault("five_min", five_min_fingerprint())
    body.setdefault("test_window_constructed", False)
    return body


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
