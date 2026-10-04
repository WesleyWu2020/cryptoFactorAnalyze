"""Reaccount verified 2024-2025 factor matrices with a two-day execution embargo."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factor_common.backtest import run_backtest
from factor_common.data_provider import DataProvider
from factor_common.labels import make_labels
from factor_common.loader import load_factor
from factor_common.metrics import evaluate_metrics
from factor_common.profiles import resolve_profile
from factor_common.validation import scan_future_leaks

OUT = Path(__file__).resolve().parent
OLD = OUT / "superseded_cross_boundary"
H5 = OUT / "crypto_quant_snapshot.h5"
START = pd.Timestamp("2024-01-01")
VALUE_END = pd.Timestamp("2025-12-31")
SIGNAL_END = pd.Timestamp("2025-12-29")
TAIL_END = pd.Timestamp("2025-12-31")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")


def main():
    old_manifest = json.loads((OLD / "input_manifest.json").read_text())
    digest = hashlib.sha256(H5.read_bytes()).hexdigest()
    if digest != old_manifest["h5_sha256"]:
        raise RuntimeError("snapshot changed after cutoff validation")
    provider = DataProvider(H5)
    calendar = pd.date_range(START, TAIL_END, freq="D", name="date")
    opens = provider.get_single_data("open", start=START, end=TAIL_END)
    events = provider.get_funding(start=START, end=TAIL_END, symbols=provider.symbols)
    quality = provider.get_quality(start=START - pd.Timedelta(days=1), end=TAIL_END, symbols=provider.symbols)
    labels = make_labels(opens, 1).loc[START:SIGNAL_END]
    for path in sorted((ROOT / "factor_analyse" / "factor_mining" / "GP_Factor").glob("*.py")):
        began = time.monotonic()
        source_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        old = json.loads((OLD / "results" / f"{path.stem}.json").read_text())
        if source_digest != old["source_sha256"] or old["cutoff"]["status"] != "verified":
            raise RuntimeError(f"source/cutoff verification changed for {path.stem}")
        if scan_future_leaks([path]):
            raise RuntimeError(f"static leak scan changed for {path.stem}")
        spec = load_factor(path)
        profile = resolve_profile("perp_1d", {
            "rebalance_days": 1, "n_groups": 5, "factor_direction": spec.setting["factor_direction"],
            "group_tie_policy": spec.setting.get("group_tie_policy", "legacy_instrument"),
            "anchor_date": "2024-01-01", "fee_rate": 0.0005, "slippage": 0.001,
            "include_funding": True, "funding_price_mode": "strict", "split_date": "2026-01-01",
        })
        matrix = pd.read_parquet(OLD / "matrices" / f"{path.stem}.parquet")
        if matrix.index.max() != VALUE_END:
            raise RuntimeError(f"unexpected factor value end for {path.stem}")
        performance_values = matrix.loc[:SIGNAL_END]
        accounting = run_backtest(
            performance_values.reindex(calendar),
            opens.reindex(index=calendar, columns=matrix.columns),
            events, quality, profile, signal_start=START, signal_end=SIGNAL_END,
        )
        performance = evaluate_metrics(
            performance_values, labels.reindex(columns=matrix.columns), accounting, profile
        )
        (OUT / "matrices").mkdir(exist_ok=True)
        (OUT / "ledgers").mkdir(exist_ok=True)
        shutil.copy2(OLD / "matrices" / f"{path.stem}.parquet", OUT / "matrices" / f"{path.stem}.parquet")
        accounting["scenarios"]["trading_net"]["ledger"].to_parquet(
            OUT / "ledgers" / f"{path.stem}.parquet"
        )
        record = dict(old)
        record.update({
            "status": accounting["status"],
            "performance_signal_end": str(SIGNAL_END.date()),
            "execution_tail_end": str(TAIL_END.date()),
            "coverage": performance["samples"]["full"]["coverage"],
            "ic": performance["samples"]["full"]["ic"],
            "scenarios": {name: {"status": block["status"], "full": block["full"]}
                          for name, block in performance["scenarios"].items()},
            "reaccount_seconds": round(time.monotonic() - began, 2),
        })
        save(OUT / "results" / f"{path.stem}.json", record)
        print(path.stem, record["status"], record["reaccount_seconds"], flush=True)
    save(OUT / "input_manifest.json", {
        **old_manifest,
        "performance_signal_end": str(SIGNAL_END.date()),
        "execution_tail_end": str(TAIL_END.date()),
        "factor_value_end": str(VALUE_END.date()),
        "reused_cutoff_validation_from": str(OLD / "results"),
    })


if __name__ == "__main__":
    main()
