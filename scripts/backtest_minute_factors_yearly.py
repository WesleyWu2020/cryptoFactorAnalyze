"""Yearly net portfolio and RankIC metrics for minute_factor modules.

Runs the project's standard daily evaluation contract: signal on D, execute on
D+1 open, five groups, 5 bp fee plus 10 bp slippage per side. Results are
written incrementally so an interrupted run can be resumed safely.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_common import FactorManager  # noqa: E402
from factor_common.data_provider import DataProvider  # noqa: E402
from factor_common.loader import load_factor  # noqa: E402
from factor_common.metrics import summarize_returns  # noqa: E402
import factor_common.manager as manager_module  # noqa: E402

START = pd.Timestamp("2024-01-01")
DATA_END = pd.Timestamp("2026-10-03")
# For rb=1, a signal on D needs opens through D+2 to observe and close the
# complete holding period. The last complete signal is therefore 2026-10-01.
END = DATA_END - pd.Timedelta(days=2)
YEARS = (2024, 2025, 2026)
OUT_DEFAULT = ROOT / "reports" / "minute_factor_yearly_metrics_20240101_20261003.csv"
FIELDS = [
    "factor", "year", "status", "return", "annual_return", "sharpe",
    "max_drawdown", "rankic", "rankicir", "rankic_dates", "return_days",
    "first_return_date", "last_return_date", "note",
]


def _clean(value):
    if value is None:
        return ""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return f if math.isfinite(f) else ""


def install_fast_numeric_hash():
    """Avoid serializing multi-year 5m matrices to CSV for cache fingerprints."""
    original = manager_module._hash_frame

    def fast_hash(frame: pd.DataFrame) -> str:
        values = frame.to_numpy(copy=False)
        if values.dtype.kind not in "biufc":
            return original(frame)
        digest = __import__("hashlib").sha256()
        digest.update(str(values.shape).encode())
        digest.update(values.dtype.str.encode())
        digest.update(pd.util.hash_pandas_object(frame.index, index=True).to_numpy().tobytes())
        digest.update(pd.util.hash_pandas_object(frame.columns, index=True).to_numpy().tobytes())
        if values.flags.c_contiguous:
            digest.update(memoryview(values).cast("B"))
        elif values.flags.f_contiguous:
            digest.update(memoryview(values.T).cast("B"))
        else:
            for column in range(values.shape[1]):
                digest.update(np.ascontiguousarray(values[:, column]).view(np.uint8))
        return digest.hexdigest()

    manager_module._hash_frame = fast_hash


def _year_rows(factor: str, status: str, ledger: pd.DataFrame,
               daily_ic: pd.DataFrame, note: str = "") -> list[dict]:
    rows = []
    for year in YEARS:
        year_note = note
        if year == 2026:
            tail_note = f"signal_end={END.date()}; execution/valuation data through {DATA_END.date()}"
            year_note = "; ".join(part for part in (year_note, tail_note) if part)
        year_ledger = ledger.loc[ledger.index.year == year] if not ledger.empty else ledger
        ret = year_ledger["return"].dropna() if "return" in year_ledger else pd.Series(dtype="float64")
        stats = summarize_returns(ret)
        ic = daily_ic.loc[daily_ic["date"].dt.year == year, "rank_ic"].dropna()
        rankic = float(ic.mean()) if not ic.empty else None
        rankicir = None
        if len(ic) >= 2:
            std = float(ic.std(ddof=1))
            if std > 1e-12:
                rankicir = rankic / std
        rows.append({
            "factor": factor,
            "year": year,
            "status": status,
            "return": _clean(stats["total_return"]),
            "annual_return": _clean(stats["annual_return"]),
            "sharpe": _clean(stats["sharpe"]),
            "max_drawdown": _clean(stats["max_drawdown"]),
            "rankic": _clean(rankic),
            # The framework's rank_icir is unannualized mean / sample std.
            "rankicir": _clean(rankicir),
            "rankic_dates": len(ic),
            "return_days": stats["n_periods"],
            "first_return_date": str(ret.index.min().date()) if not ret.empty else "",
            "last_return_date": str(ret.index.max().date()) if not ret.empty else "",
            "note": year_note,
        })
    return rows


def install_intraday_cache(manager: FactorManager, earliest: pd.Timestamp, latest: pd.Timestamp):
    """Share immutable raw 5m matrices across factors and cutoff replays.

    FactorManager creates fresh DataProvider objects for cutoff replays. This
    process-local cache exposes only the requested dates (and each provider's
    own as_of cap), while reading each required source field once.
    """
    original = DataProvider.get_intraday_data
    cache: dict[str, pd.DataFrame] = {}

    def get_cached(self, fields, *, start, end, window_minutes=1440):
        fields = list(fields)
        missing = [field for field in fields if field not in cache]
        if missing:
            cache.update(original(self, missing, start=earliest, end=latest,
                                  window_minutes=1440))
        days = self._calendar(start, end)
        offsets = pd.timedelta_range(start="0min", periods=window_minutes // 5, freq="5min")
        index = pd.DatetimeIndex(
            (days.to_numpy()[:, None] + offsets.to_numpy()).reshape(-1),
            name="date",
        ).as_unit("ns")
        # A cutoff provider can have fewer known symbols than the full store.
        # Match its own PIT symbol axis so replay validation sees exactly the
        # columns its corresponding membership matrix can contain.
        result = {}
        for field in fields:
            frame = cache[field]
            if window_minutes == 1440 and len(index):
                left = frame.index.searchsorted(index[0], side="left")
                right = frame.index.searchsorted(index[-1], side="right")
                subset = frame.iloc[left:right]
                if not subset.index.equals(index):
                    subset = subset.reindex(index=index)
            else:
                subset = frame.reindex(index=index)
            if not subset.columns.equals(pd.Index(self.symbols)):
                subset = subset.reindex(columns=self.symbols)
            result[field] = subset.copy(deep=False)
        return result

    DataProvider.get_intraday_data = get_cached
    return cache


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path("/tmp/minute_factor_yearly_eval_cache"))
    parser.add_argument("--skip-cutoff", action="store_true",
                        help="skip dynamic replay; static banned-pattern scan still runs")
    args = parser.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    factor_dir = ROOT / "factor_analyse" / "minute_factor"
    files = sorted(p for p in factor_dir.glob("*.py") if not p.name.startswith("_"))
    specs = {}
    invalid = {}
    field_uses = Counter()
    for path in files:
        try:
            spec = load_factor(path)
            specs[path] = spec
            if spec.setting.get("data_frequency") == "5m":
                field_uses.update(
                    field for field in spec.setting["data_needed"]
                    if field not in {"funding", "funding_rate"}
                )
        except Exception as exc:  # retain loader failures in the report
            invalid[path] = f"{type(exc).__name__}: {exc}"

    manager = FactorManager(
        base_dir=args.cache_dir,
        reports_dir=args.cache_dir,
        persist_evaluations=False,
    )
    install_fast_numeric_hash()
    if args.skip_cutoff:
        manager._cutoff_check = lambda spec, values, start, end: {
            "status": "not_verified",
            "reason": "dynamic cutoff replay skipped for this metrics-only batch",
        }
    first, last = manager.dp.get_time_range()
    earliest = max(first, START - pd.Timedelta(days=max(
        (spec.setting["warmup_bars"] for spec in specs.values()), default=0
    )))
    latest = min(last, DATA_END)
    raw_cache = install_intraday_cache(manager, earliest, latest)

    completed = {}
    if out.is_file():
        with out.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("year"):
                    completed[(row["factor"], int(row["year"]))] = row
    write_header = not out.exists() or out.stat().st_size == 0
    mode = "a"
    total = len(files)
    print(f"minute factors={total}, loader_valid={len(specs)}, output={out}", flush=True)
    print(f"market span={START.date()}..{latest.date()}, signal_end={END.date()}; 5m cache span={earliest.date()}..{latest.date()}; fields={dict(field_uses)}", flush=True)

    with out.open(mode, newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for number, path in enumerate(files, 1):
            if path in invalid:
                factor = path.stem
                print(f"[{number}/{total}] {factor}: loader error", flush=True)
                for year in YEARS:
                    if (factor, year) not in completed:
                        writer.writerow({"factor": factor, "year": year, "status": "loader_error",
                                         "note": invalid[path]})
                handle.flush()
                continue
            factor = specs[path].factor_id
            if all((factor, year) in completed for year in YEARS):
                continue
            t0 = time.time()
            try:
                result = manager.evaluate(
                    path,
                    params={
                        "start": START.strftime("%Y-%m-%d"),
                        "end": END.strftime("%Y-%m-%d"),
                        "rebalance_days": 1,
                        "n_groups": 5,
                        "fee_rate": 0.0005,
                        "slippage": 0.001,
                        "include_funding": False,
                    },
                    plot=False,
                )
                scenario = result["factor_result"]["scenarios"]["trading_net"]
                ledger = scenario["ledger"]
                daily = pd.DataFrame(result["factor_performance"]["samples"]["full"]["ic"]["daily"])
                if daily.empty:
                    daily = pd.DataFrame(columns=["date", "rank_ic"])
                else:
                    daily["date"] = pd.to_datetime(daily["date"])
                status = result["status"]
                note = ""
                cutoff_status = result["diagnostics"]["validation"]["cutoff"].get("status")
                if cutoff_status == "not_verified":
                    status = f"{status}_cutoff_not_verified"
                    note = "static banned-pattern scan passed; dynamic cutoff replay skipped"
                if scenario["status"] != "complete":
                    diag = scenario.get("diagnostics", {})
                    extra = f"trading_net={scenario['status']}; halt={diag.get('halt_reason')}; tail={diag.get('tail_evaluated_through')}"
                    note = "; ".join(part for part in (note, extra) if part)
                elif result["status"] != "complete":
                    note = "; ".join(part for part in (note, f"evaluation_status={result['status']}") if part)
                rows = _year_rows(factor, status, ledger, daily, note)
                for row in rows:
                    if (factor, int(row["year"])) not in completed:
                        writer.writerow(row)
                        completed[(factor, int(row["year"]))] = row
                handle.flush()
                print(f"[{number}/{total}] {factor}: {status}, ledger={len(ledger)}, cache_fields={len(raw_cache)}, {time.time()-t0:.1f}s", flush=True)
            except Exception as exc:  # one bad factor must not stop the batch
                note = f"{type(exc).__name__}: {exc}"
                for year in YEARS:
                    if (factor, year) not in completed:
                        writer.writerow({"factor": factor, "year": year, "status": "error", "note": note})
                        completed[(factor, year)] = {"status": "error"}
                handle.flush()
                print(f"[{number}/{total}] {factor}: ERROR {note}", flush=True)

    print(f"done rows={len(completed)} file={out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
