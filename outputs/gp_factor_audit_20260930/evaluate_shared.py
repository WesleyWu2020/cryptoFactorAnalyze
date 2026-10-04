"""IS-only GP audit using shared market reads and the production factor/backtest functions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
from factor_common.validation import check_cutoff, scan_future_leaks
from factor_common.value_engine import compute_factor, value_pipeline_fingerprint

OUT = Path(__file__).resolve().parent
H5 = OUT / "crypto_quant_snapshot.h5"
FACTOR_DIR = ROOT / "factor_analyse" / "factor_mining" / "GP_Factor"
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-31")
PERFORMANCE_END = END - pd.Timedelta(days=2)
RB = 1
GROUPS = 5
FEE = 0.0005
SLIPPAGE = 0.001
QUALITY_START = pd.Timestamp("2023-07-01")
CUTOFFS = (pd.Timestamp("2024-12-31"), END - pd.Timedelta(days=1))


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def cached_provider(as_of=None, quality_end=None):
    """Cache quality from the same as-of provider; reindex only requested dates/symbols.

    Factor computation consumes complete/placeholder flags. Cutoff providers
    still read an independently truncated H5 view, including membership.
    """
    dp = DataProvider(H5, as_of=as_of)
    end = quality_end if quality_end is not None else END
    quality = dp.get_quality(start=QUALITY_START, end=end, symbols=dp.symbols)

    def get_quality(*, start, end, symbols):
        calendar = dp._calendar(start, end)
        idx = pd.MultiIndex.from_product(
            [calendar, list(dict.fromkeys(str(symbol) for symbol in symbols))],
            names=["date", "instrument"],
        )
        return quality.reindex(idx)

    dp.get_quality = get_quality
    return dp, quality


def main() -> int:
    paths = sorted(FACTOR_DIR.glob("*.py"))
    if len(paths) != 14:
        raise RuntimeError(f"expected 14 GP modules, found {len(paths)}")
    source_hashes = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    input_manifest = {
        "h5_sha256": hashlib.sha256(H5.read_bytes()).hexdigest(),
        "factor_source_sha256": source_hashes,
        "value_pipeline_fingerprint": value_pipeline_fingerprint(),
        "window": [str(START.date()), str(END.date())],
        "performance_signal_end": str(PERFORMANCE_END.date()),
        "execution_tail_end": str(END.date()),
        "rebalance_days": RB,
        "n_groups": GROUPS,
        "fee_rate": FEE,
        "slippage": SLIPPAGE,
        "include_funding": True,
        "funding_price_mode": "strict",
    }
    save(OUT / "input_manifest.json", input_manifest)
    (OUT / "matrices").mkdir(exist_ok=True)
    (OUT / "ledgers").mkdir(exist_ok=True)

    print("loading full quality", flush=True)
    provider, quality = cached_provider(quality_end=END)
    cutoff_providers = {}
    for cutoff_day in CUTOFFS:
        print("loading cutoff quality", cutoff_day.date(), flush=True)
        cutoff_providers[cutoff_day] = cached_provider(as_of=cutoff_day, quality_end=cutoff_day)[0]
    tail_end = PERFORMANCE_END + pd.Timedelta(days=1 + RB)
    calendar = pd.date_range(START, tail_end, freq="D", name="date")
    print("loading shared execution data", flush=True)
    opens = provider.get_single_data("open", start=START, end=tail_end)
    events = provider.get_funding(start=START, end=tail_end, symbols=provider.symbols)
    quality = provider.get_quality(start=START - pd.Timedelta(days=1), end=tail_end, symbols=provider.symbols)
    labels = make_labels(opens, RB).loc[START:PERFORMANCE_END]
    print("shared execution data ready", flush=True)

    for path in paths:
        previous = OUT / "results" / f"{path.stem}.json"
        if previous.is_file():
            old = json.loads(previous.read_text())
            if (old.get("status") == "complete"
                    and old.get("source_sha256") == source_hashes[path.stem]
                    and old.get("performance_signal_end") == str(PERFORMANCE_END.date())
                    and old.get("cutoff", {}).get("status") == "verified"):
                print(path.stem, "already complete", flush=True)
                continue
        began = time.monotonic()
        record = {
            "factor": path.stem,
            "source_sha256": source_hashes[path.stem],
            "static_findings": scan_future_leaks([path]),
        }
        try:
            spec = load_factor(path)
            profile = resolve_profile("perp_1d", {
                "rebalance_days": RB,
                "n_groups": GROUPS,
                "factor_direction": spec.setting["factor_direction"],
                "group_tie_policy": spec.setting.get("group_tie_policy", "legacy_instrument"),
                "anchor_date": "2024-01-01",
                "fee_rate": FEE,
                "slippage": SLIPPAGE,
                "include_funding": True,
                "funding_price_mode": "strict",
                "split_date": "2026-01-01",
            })
            if record["static_findings"]:
                raise ValueError("static future-leak findings")
            matrix, value_diag = compute_factor(spec, provider, start=START, end=END)
            def replay(cutoff_day):
                if cutoff_day is None:
                    return matrix
                replayed, _ = compute_factor(
                    spec, cutoff_providers[pd.Timestamp(cutoff_day)], start=START,
                    end=pd.Timestamp(cutoff_day),
                )
                if replayed.index.dtype != matrix.index.dtype:
                    replayed.index = replayed.index.astype(matrix.index.dtype)
                return replayed
            cutoff = check_cutoff(replay, CUTOFFS)
            matrix.to_parquet(OUT / "matrices" / f"{path.stem}.parquet")
            performance_values = matrix.loc[:PERFORMANCE_END]
            accounting = run_backtest(
                performance_values.reindex(calendar),
                opens.reindex(index=calendar, columns=matrix.columns),
                events,
                quality,
                profile,
                signal_start=START,
                signal_end=PERFORMANCE_END,
            )
            performance = evaluate_metrics(performance_values, labels.reindex(columns=matrix.columns), accounting, profile)
            accounting["scenarios"]["trading_net"]["ledger"].to_parquet(
                OUT / "ledgers" / f"{path.stem}.parquet"
            )
            record.update({
                "status": accounting["status"],
                "performance_signal_end": str(PERFORMANCE_END.date()),
                "direction": spec.setting["factor_direction"],
                "value_diagnostics": value_diag,
                "cutoff": cutoff,
                "coverage": performance["samples"]["full"]["coverage"],
                "ic": performance["samples"]["full"]["ic"],
                "scenarios": {
                    name: {"status": block["status"], "full": block["full"]}
                    for name, block in performance["scenarios"].items()
                },
            })
        except Exception as exc:
            record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        record["seconds"] = round(time.monotonic() - began, 2)
        save(OUT / "results" / f"{path.stem}.json", record)
        print(path.stem, record["status"], record["seconds"], flush=True)
    after_hashes = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if after_hashes != source_hashes:
        raise RuntimeError("factor source changed during audit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
