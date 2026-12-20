"""Three read-only recomputations for the v3 report.

1. ``data_audit``   — the 5m manifest claims, coverage gaps, and which derivative
   series actually exist with a usable history.
2. ``wrc_audit``    — re-run the centred White reality check over the three 2025
   confirmations the v2 round actually made, and state the comparison count.
3. ``power_2024``   — the minimum detectable daily increment implied by the 2024
   book, computed before any 2025 number is used for a power claim.

Nothing is written outside ``--out``; no training and no 2026 read.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.dfq_v2 import variants, windows          # noqa: E402
from Reinforcement_Learning.mining.inference import white_reality_check  # noqa: E402
from Reinforcement_Learning.dfq_v3.prereg import mde                 # noqa: E402

BLOCK, DRAWS = 5, 10000


def _json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# --- 1. data audit --------------------------------------------------------

def data_audit(out: Path) -> dict:
    base = ROOT / "data" / "crypto_quant_5m"
    manifest = json.loads((base / "manifest.json").read_text()) if (base / "manifest.json").exists() else {}
    validation = json.loads((base / "validation.json").read_text()) if (base / "validation.json").exists() else {}
    exclusions = json.loads((base / "quality_exclusions.json").read_text()) \
        if (base / "quality_exclusions.json").exists() else {}

    excluded = exclusions if isinstance(exclusions, list) else exclusions.get("exclusions", [])
    months = {}
    klines = base / "klines"
    if klines.exists():
        for symbol in sorted(p.name for p in klines.iterdir() if p.is_dir()):
            files = sorted(p.stem for p in (klines / symbol).glob("*.parquet"))
            if files:
                months[symbol] = {"first": files[0], "last": files[-1], "files": len(files)}

    derivative = _derivative_inventory()
    payload = {
        "manifest": {k: manifest.get(k) for k in
                     ("ok", "daily_consistency_ok", "confirmed_mismatch_days", "unresolved_days",
                      "generated_utc", "grid", "rows") if k in manifest},
        "manifest_keys": sorted(manifest),
        "validation_keys": sorted(validation),
        "quality_exclusions": len(excluded) if isinstance(excluded, list) else excluded,
        "pit_members_with_dirs": len(months),
        "coverage_example": dict(list(months.items())[:3]),
        "derivatives": derivative,
        "verdict": ("5m snapshot remains below the registered coverage bar; legacy daily stays the "
                    "primary experimental path"
                    if not manifest.get("daily_consistency_ok") else "5m snapshot passes its own checks"),
    }
    _json(out / "data_audit.json", payload)
    return payload


def _derivative_inventory() -> dict:
    path = ROOT / "data" / "crypto_quant.h5"
    with pd.HDFStore(path, "r") as store:
        keys = sorted(store.keys())
        info = {"keys": keys}
        for key in ("/funding_events", "/futures_contracts", "/cmc100_daily"):
            if key in keys:
                frame = store[key]
                info[key] = {"rows": int(len(frame)), "columns": list(frame.columns)[:12]}
                for column in ("funding_time", "date", "timestamp"):
                    if column in frame.columns:
                        values = pd.to_datetime(frame[column], errors="coerce")
                        info[key]["start"] = str(values.min())
                        info[key]["end"] = str(values.max())
                        break
    for candidate in ("basis", "open_interest", "premium"):
        info[candidate] = "absent"
    if "/funding_events" in keys:
        frame = pd.read_hdf(path, "/funding_events")
        info["funding_rows"] = int(len(frame))
        info["funding_symbols"] = int(frame["instrument"].nunique()) if "instrument" in frame else None
    return info


# --- 2. WRC re-audit ------------------------------------------------------

def wrc_audit(out: Path) -> dict:
    frozen = ROOT / "Reinforcement_Learning" / "runs" / "dfq_v2_frozen"
    rows, series = [], {}
    for arm in sorted(p.name for p in frozen.iterdir() if p.is_dir()):
        ledgers = frozen / arm / "evaluation_2025" / "ledgers"
        dfq = ledgers / "validation_dfq_long_short_all_costs.csv"
        initial = ledgers / "validation_initial_long_short_all_costs.csv"
        if not (dfq.exists() and initial.exists()):
            rows.append({"arm": arm, "status": "missing_ledger"})
            continue
        left = pd.read_csv(dfq, parse_dates=["date"]).set_index("date")["return"]
        right = pd.read_csv(initial, parse_dates=["date"]).set_index("date")["return"]
        diff = (left - right).dropna()
        series[arm] = diff
        rows.append({"arm": arm, "days": int(len(diff)),
                     "mean_bp_per_day": float(diff.mean() * 1e4),
                     "cumulative": float((1 + diff).prod() - 1)})
    if not series:
        payload = {"arms": rows, "status": "no_ledgers"}
        _json(out / "wrc_audit.json", payload)
        return payload
    matrix = pd.DataFrame(series).dropna(how="all")
    results = {}
    for seed in (20261209, 20261208):
        payload = white_reality_check(matrix, block=BLOCK, draws=DRAWS, seed=seed)
        results[f"seed_{seed}"] = {k: payload[k] for k in payload if k in
                                   ("statistic", "p_value", "draws", "block", "candidates")}
    payload = {
        "arms": rows,
        "comparisons": int(matrix.shape[1]),
        "days": int(matrix.shape[0]),
        "reality_check": results,
        "old_report": {"p_value": 0.575, "source": "dfq_v2/RESULTS.md section 4",
                       "note": "same three arms, same block scheme; reproduced here with the v3 seed"},
        "history_scope": {
            "arms_that_saw_2025": ["budget_c1", "anchor_scale", "reward_delta",
                                   "audit 40 checkpoints (read-only recompute)",
                                   "v1 delivery: 5 seeds x 5 checkpoints"],
            "unreconstructable": "audits/checkpoint_attribution/results/*.csv deleted 2026-12-08 20:48; "
                                 "its 16-formula attribution cannot be re-tested",
        },
    }
    matrix.to_csv(out / "wrc_paired_daily.csv")
    _json(out / "wrc_audit.json", payload)
    return payload


# --- 3. power on 2024 -----------------------------------------------------

def power_2024(out: Path, run: Path, data: Path) -> dict:
    from Reinforcement_Learning.market import Stage
    from Reinforcement_Learning.dfq_v2 import grammar2
    from factor_common.backtest import run_backtest

    variant = variants.load(ROOT / "Reinforcement_Learning/dfq_v2/configs/base.json")
    stage = windows.stage_for(variant, data, "fit", tuple(variant["stages"]["train"]), cache=256)
    grammar = grammar2.make_grammar(variant)
    members = json.loads((run / "fit" / "initial_pool.json").read_text())["members"]
    values = stage.values([members], grammar)
    end = stage.maturity - pd.Timedelta(days=1 + stage.profile.rebalance_days)
    opens = stage.open.loc[stage.start:stage.maturity]
    account = run_backtest(values.loc[opens.index], opens, stage.events(), stage.quality,
                           stage.profile, signal_start=stage.start, signal_end=end)
    ledger = account["scenarios"]["all_costs"]["ledger"]
    daily = ledger["return"]
    conservative = mde(daily.to_numpy(), block_days=5, alpha=0.05, power=0.8)
    # An increment uncorrelated with the book has diff-sd = sqrt(2) * book-sd.
    conservative["mde_independent_bp_per_day"] = conservative["mde"] * np.sqrt(2) * 1e4 if conservative["mde"] else None
    conservative["mde_bp_per_day"] = conservative["mde"] * 1e4 if conservative["mde"] else None
    conservative["status"] = account["status"]
    conservative["days"] = int(len(daily))
    conservative["book_total_return"] = float((1 + daily).prod() - 1)
    daily.to_csv(out / "power_2024_daily.csv")
    _json(out / "power_2024.json", conservative)
    return conservative


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else
               "Reinforcement_Learning/audits/dfq_v3_2026-12-09")
    data = Path(sys.argv[2] if len(sys.argv) > 2 else "data/crypto_quant.h5")
    run = Path(sys.argv[3] if len(sys.argv) > 3 else
               "Reinforcement_Learning/runs/dfq_v3_2026-12-09/residual_anchor")
    summary = {"data": data_audit(out), "wrc": wrc_audit(out), "power": power_2024(out, run, data)}
    _json(out / "analysis_summary.json", {k: {kk: vv for kk, vv in v.items()
                                              if kk in ("verdict", "comparisons", "reality_check",
                                                        "mde_bp_per_day", "mde_independent_bp_per_day",
                                                        "blocks", "sd_daily", "factor", "status")}
                                          for k, v in summary.items()})
    print(json.dumps(summary["wrc"]["reality_check"], indent=2))
    print(json.dumps({k: v for k, v in summary["power"].items()
                      if k in ("blocks", "mde_bp_per_day", "mde_independent_bp_per_day", "sd_daily",
                               "status", "days")}, indent=2))


if __name__ == "__main__":
    main()
