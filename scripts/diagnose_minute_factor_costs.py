"""Paired gross / fee-only / trading-net cost diagnostics; formulas stay fixed."""
from pathlib import Path
from dataclasses import replace
from copy import copy
import argparse
import json
import sys
import time
import hashlib
import inspect

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factor_common.backtest import _run_scenario  # noqa: E402
from factor_common.loader import load_factor  # noqa: E402
from factor_common.manager import FactorManager  # noqa: E402
from factor_common.metrics import summarize_returns  # noqa: E402
from factor_common.profiles import resolve_profile  # noqa: E402
from factor_common.storage import snapshot_source_stats  # noqa: E402
from factor_common.validation import scan_future_leaks  # noqa: E402
from factor_common.value_engine import compute_factor  # noqa: E402
from scripts.backtest_minute_factors_yearly import install_intraday_cache  # noqa: E402
from scripts.summarize_minute_factor_wear_costs import (  # noqa: E402
    START, END, DATA_END, YEARS, _context_for_values,
)


def cache_daily_window_helpers(spec):
    """Reuse pure full-history helpers repeatedly requested inside daily loops."""
    namespace = spec.calc_factor.__globals__
    for name in ("_daily_rv20", "_daily_path_efficiency", "_daily_relative_strength_btc_5d"):
        original = namespace.get(name)
        if original is None:
            continue
        cached = {}
        def call(close, original=original, cached=cached):
            if cached.get("input") is not close:
                cached.clear()
                cached.update(input=close, result=original(close))
            return cached["result"]
        namespace[name] = call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor", action="append", default=[])
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "outputs/minute_factor_cost_diagnosis_20261010")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    value_dir = out / "values"
    value_dir.mkdir(exist_ok=True)
    paths = sorted(p for p in (ROOT / "factor_analyse/minute_factor").glob("*.py")
                   if not p.name.startswith("_") and (not args.factor or p.stem in args.factor))
    specs = [(p, load_factor(p)) for p in paths]
    for _, spec in specs:
        cache_daily_window_helpers(spec)
    # Identical generated helpers are pure statistics over the same frozen
    # inputs. Process matching inputs together and reuse only one helper result
    # at a time; no signals, labels, parameters or factor files are changed.
    def helper_tag(spec):
        fn = spec.calc_factor.__globals__.get("_daily_stats")
        if fn is None:
            return ("custom", spec.factor_id)
        source = inspect.getsource(fn) + inspect.getsource(fn.__globals__["_clean"])
        return ("shared", hashlib.sha256(source.encode()).hexdigest(),
                tuple(sorted(spec.setting["data_needed"])), spec.setting["warmup_bars"],
                spec.setting.get("context_eligible", False))
    specs.sort(key=lambda item: helper_tag(item[1]))
    shared_stats = {}
    for _, spec in specs:
        tag = helper_tag(spec)
        if tag[0] != "shared":
            continue
        original = spec.calc_factor.__globals__["_daily_stats"]
        def cached_stats(ctx, original=original, tag=tag):
            ref = ctx["close"]
            eligibility = ctx.get("__eligible__")
            eligibility_hash = (hashlib.sha256(eligibility.to_numpy().tobytes()).hexdigest()
                                if eligibility is not None else None)
            key = (tag, ref.index[0], ref.index[-1], tuple(ref.columns),
                   tuple(sorted(ctx)), eligibility_hash)
            if shared_stats.get("key") != key:
                shared_stats.clear()
                shared_stats.update(key=key, result=original(ctx))
            return shared_stats["result"]
        spec.calc_factor.__globals__["_daily_stats"] = cached_stats
    snapshot = snapshot_source_stats([ROOT / "data/crypto_quant.h5",
                                      ROOT / "data/crypto_quant_5m/manifest.json"])
    print(f"Loading local daily store for {len(specs)} fixed factors", flush=True)
    manager = FactorManager(base_dir=value_dir, reports_dir=out, persist_evaluations=False)
    first, _ = manager.dp.get_time_range()
    requested_history = START - pd.Timedelta(days=max(s.setting["warmup_bars"] for _, s in specs))
    history = max(first, requested_history)
    install_intraday_cache(manager, history, DATA_END)
    calendar = pd.date_range(START, DATA_END, freq="D", name="date")
    quality_days = pd.date_range(START - pd.Timedelta(days=1), DATA_END, freq="D", name="date")
    opens_all = manager.dp.get_single_data("open", start=START, end=DATA_END)
    # Funding-free replay and feature quality masks need only these two raw
    # panel flags. Funding-coverage reconstruction is unrelated to this audit
    # and otherwise repeats an expensive settlement scan for every factor.
    full_calendar = pd.date_range(requested_history, DATA_END, name="date")
    full_universe = manager.dp.get_universe(start=requested_history, end=DATA_END)
    panel = manager.dp._store.read("research_panel_daily")
    panel["date"] = pd.to_datetime(panel.date, utc=True).dt.tz_localize(None).dt.normalize()
    panel["instrument"] = panel.binance_symbol.astype(str)
    flags = ["has_complete_kline", "has_placeholder_kline"]
    quality_cache = panel.set_index(["date", "instrument"])[flags].astype(object)
    if quality_cache.index.has_duplicates:
        raise RuntimeError("Duplicate quality keys")
    quality_cache = quality_cache.reindex(pd.MultiIndex.from_product(
        [full_calendar, manager.dp.symbols], names=["date", "instrument"]))
    def cached_quality(*, start, end, symbols):
        return quality_cache.reindex(pd.MultiIndex.from_product(
            [manager.dp._calendar(start, end), list(symbols)], names=["date", "instrument"]))
    def cached_universe(*, start, end):
        return full_universe.reindex(manager.dp._calendar(start, end)).fillna(False)
    manager.dp.get_quality = cached_quality
    manager.dp.get_universe = cached_universe
    quality_all = cached_quality(start=quality_days[0], end=DATA_END, symbols=manager.dp.symbols)
    report = out / "cost_comparison.csv"
    rows = pd.read_csv(report).to_dict("records") if report.exists() else []
    completed = {(r["factor"], str(r["period"])) for r in rows if r["status"] == "complete"}
    errors = []
    print(f"Cost diagnostics: {len(specs)} factors, three scenarios; signal {START.date()}..{END.date()}", flush=True)
    for n, (path, spec) in enumerate(specs, 1):
        if all((spec.factor_id, str(y)) in completed for y in (*YEARS, "full")):
            continue
        t0 = time.monotonic()
        try:
            findings = scan_future_leaks([path])
            if findings:
                raise RuntimeError(f"Static future-leak findings: {findings}")
            vf, mf = value_dir / f"{spec.factor_id}.parquet", value_dir / f"{spec.factor_id}.json"
            metadata = {"source_sha256": spec.source_sha256, "input_snapshot": snapshot,
                        "start": str(START.date()), "end": str(END.date())}
            if vf.exists() and mf.exists() and json.loads(mf.read_text()) == metadata:
                values = pd.read_parquet(vf)
                origin = "current_snapshot_cache"
            else:
                print(f"[{n}/{len(specs)}] {spec.factor_id}: computing fixed signals", flush=True)
                values, _ = compute_factor(spec, manager.dp, start=START, end=END)
                values.to_parquet(vf)
                mf.write_text(json.dumps(metadata, indent=2))
                origin = "recomputed_current_snapshot"
            values = values.reindex(calendar)
            opens = opens_all.reindex(index=calendar, columns=values.columns)
            quality = quality_all.reindex(pd.MultiIndex.from_product(
                [quality_days, values.columns], names=["date", "instrument"]))
            profile = resolve_profile("perp_1d", {
                "rebalance_days": 1, "n_groups": 5,
                "factor_direction": spec.setting["factor_direction"],
                "group_tie_policy": spec.setting.get("group_tie_policy", "legacy_instrument"),
                "fee_rate": 0.0005, "slippage": 0.001, "include_funding": False,
            })
            ctx = _context_for_values(values, opens, quality, profile, fast_rows=True)
            fee_ctx = copy(ctx)
            fee_ctx.profile = replace(profile, slippage=0.0)
            scenarios = {
                "gross": _run_scenario(ctx, fees=False, funding=False),
                "fee_only": _run_scenario(fee_ctx, fees=True, funding=False),
                "trading_net": _run_scenario(ctx, fees=True, funding=False),
            }
            if any(s["status"] != "complete" for s in scenarios.values()):
                raise RuntimeError(f"Incomplete ledger: { {k:s['diagnostics'] for k,s in scenarios.items()} }")
            if not all(s["ledger"].index.equals(scenarios["gross"]["ledger"].index)
                       for s in scenarios.values()):
                raise RuntimeError("Scenario calendars differ")
            for period in (*YEARS, "full"):
                row = {"factor": spec.factor_id, "period": str(period), "status": "complete",
                       "source_sha256": spec.source_sha256, "signal_origin": origin,
                       "cutoff_status": "not_verified", "signal_end": str(END.date()),
                       "data_end": str(DATA_END.date()), "funding_included": False}
                for name, result in scenarios.items():
                    ledger = result["ledger"]
                    if period != "full":
                        ledger = ledger.loc[ledger.index.year == period]
                    stats = summarize_returns(ledger["return"])
                    for k in ("total_return", "annual_return", "sharpe", "max_drawdown", "n_periods"):
                        row[f"{name}_{k}"] = stats[k]
                    pretrade = ledger.equity + ledger.fee + ledger.slippage
                    row[f"{name}_daily_turnover"] = (ledger.trade_notional / pretrade).mean()
                    row[f"{name}_fees_initial_equity"] = ledger.fee.sum()
                    row[f"{name}_slippage_initial_equity"] = ledger.slippage.sum()
                row["return_drag_pp"] = 100 * (row["gross_total_return"] - row["trading_net_total_return"])
                row["sharpe_drag"] = row["gross_sharpe"] - row["trading_net_sharpe"]
                row["gross_profit_to_net_loss"] = row["gross_total_return"] > 0 >= row["trading_net_total_return"]
                row["fee_alone_profit_to_loss"] = row["gross_total_return"] > 0 >= row["fee_only_total_return"]
                for threshold in (0.5, 1.0):
                    qualified = row["gross_total_return"] > 0 and row["gross_sharpe"] >= threshold
                    failed = lambda name: row[f"{name}_total_return"] <= 0 or row[f"{name}_sharpe"] < threshold
                    key = str(threshold).replace(".", "p")
                    row[f"cost_failed_{key}"] = qualified and failed("trading_net")
                    row[f"fee_alone_failed_{key}"] = qualified and failed("fee_only")
                    row[f"slippage_decisive_{key}"] = qualified and not failed("fee_only") and failed("trading_net")
                rows = [r for r in rows if (r["factor"], str(r["period"])) != (spec.factor_id, str(period))]
                rows.append(row)
            pd.DataFrame(rows).to_csv(report, index=False, encoding="utf-8-sig")
            print(f"[{n}/{len(specs)}] {spec.factor_id}: gross/net full Sharpe={rows[-1]['gross_sharpe']:.2f}/{rows[-1]['trading_net_sharpe']:.2f}, {time.monotonic()-t0:.1f}s", flush=True)
        except Exception as exc:
            errors.append({"factor": spec.factor_id, "error": str(exc)})
            (out / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2))
            print(f"[{n}/{len(specs)}] ERROR {spec.factor_id}: {exc}", flush=True)
    after = snapshot_source_stats([Path(p) for p in snapshot])
    (out / "run_metadata.json").write_text(json.dumps({
        "input_snapshot_before": snapshot, "input_snapshot_after": after,
        "inputs_unchanged": snapshot == after, "factor_count": len(specs), "errors": errors,
        "profile": "rb=1; groups=5; long_short; fee=0.0005; slippage=0.001; funding excluded",
        "note": "Fee-only is diagnostic. Trading-net rates and factor formulas unchanged.",
    }, ensure_ascii=False, indent=2))
    print(f"Saved {len(rows)} period rows: {report}; errors={len(errors)}", flush=True)
    if snapshot != after:
        raise RuntimeError("Input store changed during cost diagnostics")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
