"""One-snapshot, IS-only audit of the GP_Factor directory.

Run from the repository root with ./.venv/bin/python. This is an analysis
artifact; it does not change factor modules or production configuration.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = Path(__file__).resolve().parent
H5 = OUT / "crypto_quant_snapshot.h5"
FACTOR_DIR = ROOT / "factor_analyse" / "factor_mining" / "GP_Factor"
PARAMS = {
    "start": "2024-01-01",
    "end": "2025-12-31",
    "rebalance_days": 1,
    "n_groups": 5,
    "fee_rate": 0.0005,
    "slippage": 0.001,
    "include_funding": True,
    "funding_price_mode": "strict",
    "split_date": "2026-01-01",
}


def evaluate_one(path_text: str) -> dict:
    from factor_common import FactorManager
    from factor_common.validation import scan_future_leaks

    path = Path(path_text)
    started = time.monotonic()
    record = {
        "factor": path.stem,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "static_findings": scan_future_leaks([path]),
    }
    try:
        manager = FactorManager(
            h5_path=H5,
            base_dir=OUT / "factor_results",
            reports_dir=OUT / "reports",
        )
        result = manager.evaluate(path, params=PARAMS, plot=False)
        performance = result["factor_performance"]
        record.update({
            "status": result["status"],
            "direction": result["metadata"]["factor_direction"],
            "run_id": result["run_id"],
            "validation": result["diagnostics"]["validation"],
            "coverage": performance["samples"]["full"]["coverage"],
            "ic": performance["samples"]["full"]["ic"],
            "scenarios": {
                name: {
                    "status": block["status"],
                    "full": block["full"],
                }
                for name, block in performance["scenarios"].items()
            },
        })
        (OUT / "matrices").mkdir(exist_ok=True)
        (OUT / "ledgers").mkdir(exist_ok=True)
        result["factor_value"].to_parquet(OUT / "matrices" / f"{path.stem}.parquet")
        result["factor_result"]["scenarios"]["trading_net"]["ledger"].to_parquet(
            OUT / "ledgers" / f"{path.stem}.parquet"
        )
    except Exception as exc:
        record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    record["seconds"] = round(time.monotonic() - started, 2)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not H5.is_file():
        raise FileNotFoundError(H5)
    paths = sorted(FACTOR_DIR.glob("*.py"))
    if len(paths) != 14:
        raise RuntimeError(f"expected 14 GP factors, found {len(paths)}")
    manifest = {
        "h5_sha256": hashlib.sha256(H5.read_bytes()).hexdigest(),
        "params": PARAMS,
        "factor_paths": [str(path) for path in paths],
    }
    (OUT / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "results").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_one, str(path)): path.stem for path in paths}
        for future in as_completed(futures):
            record = future.result()
            target = OUT / "results" / f"{record['factor']}.json"
            target.write_text(json.dumps(record, indent=2, default=str) + "\n")
            print(record["factor"], record["status"], record["seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
