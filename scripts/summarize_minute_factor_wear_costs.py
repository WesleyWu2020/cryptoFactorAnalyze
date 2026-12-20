"""Rebuild annual net return, drawdown, fees and slippage from saved factor values."""
from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import factor_common.backtest as backtest_module  # noqa: E402
from factor_common.backtest import _Context, _run_scenario  # noqa: E402
from factor_common.loader import load_factor  # noqa: E402
from factor_common.manager import FactorManager  # noqa: E402
from factor_common.metrics import summarize_returns  # noqa: E402
from factor_common.profiles import resolve_profile  # noqa: E402
from factor_common.storage import FactorStorage  # noqa: E402
from factor_common.value_engine import compute_factor  # noqa: E402

START = pd.Timestamp("2024-01-01")
DATA_END = pd.Timestamp("2026-10-03")
END = DATA_END - pd.Timedelta(days=2)
YEARS = (2024, 2025, 2026)
SOURCE_REPORT = ROOT / "reports" / "minute_factor_yearly_metrics_20240101_20261003.csv"
REPORT = ROOT / "reports" / "minute_factor_yearly_performance_costs_20240101_20261003.csv"
CACHE = Path("/tmp/minute_factor_yearly_eval_cache")


def _normalize(value):
    if isinstance(value, Mapping):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalize(v) for v in value]
    return value


def load_saved_matrix(storage: FactorStorage, spec) -> pd.DataFrame | None:
    factor_path, meta_path = storage._flat_paths(spec.factor_id)
    if not factor_path.is_file() or not meta_path.is_file():
        return None
    payload = json.loads(meta_path.read_text())
    metadata = payload.get("metadata", {})
    if (metadata.get("source_sha256") != spec.source_sha256
            or metadata.get("settings") != _normalize(spec.setting)
            or metadata.get("requested_start") != START.date().isoformat()
            or metadata.get("requested_end") != END.date().isoformat()):
        return None
    table = pd.read_parquet(factor_path)
    axes = payload["axes"]
    dates = pd.DatetimeIndex(axes["dates"], name="date")
    if len(dates) and dates.equals(pd.date_range(dates[0], dates[-1], freq="D")):
        dates = pd.date_range(dates[0], dates[-1], freq="D", name="date")
    columns = pd.Index(axes["columns"])
    matrix = table.pivot(index="date", columns="instrument", values="factor")
    matrix.index = pd.DatetimeIndex(matrix.index, name="date")
    return matrix.reindex(index=dates, columns=columns).astype("float64")


def _context_for_values(values, opens, quality, profile, *, fast_rows=False):
    targets = backtest_module.target_weights(values, profile)["long_short"]
    scheduled = [
        day for day in values.index
        if (day - pd.Timestamp(profile.anchor_date)).days % profile.rebalance_days == 0
    ]

    def signal_row(day):
        signal_day = day - pd.Timedelta(days=profile.signal_delay_days)
        if signal_day not in targets.index or not (START <= signal_day <= END):
            return None
        row = targets.loc[signal_day]
        return None if row.isna().all() else row

    usable = [day for day in scheduled if signal_row(day) is not None]
    if usable:
        first, last = usable[0], usable[-1]
        liquidation = last + pd.Timedelta(days=profile.rebalance_days)
        loop_dates = values.index[(values.index >= first)
                                  & (values.index <= min(liquidation, values.index[-1]))]
    else:
        liquidation = values.index[0]
        loop_dates = values.index[:0]

    placeholder = {}
    if "has_placeholder_kline" in quality.columns:
        for (day, instrument), flag in zip(quality.index, quality["has_placeholder_kline"]):
            placeholder[(pd.Timestamp(day).normalize(), str(instrument))] = (
                bool(flag) if not pd.isna(flag) else False
            )
    ctx = _Context(
        profile=profile,
        opens=opens,
        quality=quality,
        instruments=list(values.columns),
        loop_dates=loop_dates,
        scheduled_set=set(scheduled),
        signal_row=signal_row,
        boundary_events={},
        intraday_events={},
        eligible=lambda day, instrument: not placeholder.get(
            (day - pd.Timedelta(days=1), str(instrument)), False
        ),
        eligibility_reason=lambda day, instrument: (
            "prior_bar_ineligible" if placeholder.get(
                (day - pd.Timedelta(days=1), str(instrument)), False
            ) else None
        ),
        placeholder_same_day=lambda day, instrument: placeholder.get(
            (day, str(instrument)), False
        ),
        settlement_prices=pd.DataFrame(np.nan, index=opens.index, columns=opens.columns),
        contract_ended=lambda day, instrument: False,
        liquidation=liquidation,
        missing_tail=bool(usable and liquidation > values.index[-1]),
        strict_target=False,
    )
    if fast_rows:
        # The scenario loop only reads daily rows when funding is disabled.
        # Cache identical Python scalar rows to avoid repeated Series lookups;
        # execution arithmetic and order/eligibility rules stay in _run_scenario.
        if profile.include_funding:
            raise ValueError("fast_rows is only available for funding-free diagnostics")
        columns = list(values.columns)
        signal_rows = {day: signal_row(day) for day in loop_dates}
        signal_rows = {day: None if row is None else dict(zip(columns, row.to_numpy().tolist()))
                       for day, row in signal_rows.items()}
        ctx.signal_row = lambda day: signal_rows.get(day)
        ctx.opens = SimpleNamespace(loc={day: dict(zip(columns, row)) for day, row in
                                        zip(opens.index, opens.to_numpy().tolist())})
        empty_settlement = dict.fromkeys(columns, np.nan)
        ctx.settlement_prices = SimpleNamespace(loc=dict.fromkeys(opens.index, empty_settlement))
    return ctx


def _ledger_for_values(values, opens, quality, profile):
    return _run_scenario(_context_for_values(values, opens, quality, profile),
                         fees=True, funding=False)["ledger"]


def main() -> int:
    manager = FactorManager(base_dir=CACHE, reports_dir=CACHE, persist_evaluations=False)
    dp = manager.dp
    storage = FactorStorage(CACHE, flat=True)
    files = sorted((ROOT / "factor_analyse" / "minute_factor").glob("*.py"))
    with SOURCE_REPORT.open(newline="", encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))
    source = {(r["factor"], int(r["year"])): r for r in source_rows}
    output = {}

    tail_end = END + pd.Timedelta(days=2)
    tail_index = pd.date_range(START, tail_end, freq="D", name="date")
    all_opens = dp.get_single_data("open", start=START, end=tail_end)
    all_universe = dp.get_universe(start=START, end=END)
    quality_dates = pd.date_range(START - pd.Timedelta(days=1), tail_end,
                                 freq="D", name="date")
    all_quality = dp.get_quality(start=quality_dates[0], end=tail_end, symbols=dp.symbols)

    for number, path in enumerate(files, 1):
        if path.name.startswith("_"):
            continue
        spec = load_factor(path)
        factor = spec.factor_id
        values = load_saved_matrix(storage, spec)
        origin = "cached_values"
        if values is None:
            values, _ = compute_factor(spec, dp, start=START, end=END)
            origin = "recomputed_values"
        values = values.loc[START:END].copy()
        eligible = all_universe.reindex(index=values.index, columns=values.columns).fillna(False)
        values = values.where(eligible).reindex(tail_index)
        opens = all_opens.reindex(index=tail_index, columns=values.columns)
        quality = all_quality.reindex(pd.MultiIndex.from_product(
            [quality_dates, values.columns], names=["date", "instrument"]
        ))
        profile = resolve_profile("perp_1d", {
            "rebalance_days": 1,
            "n_groups": 5,
            "factor_direction": spec.setting["factor_direction"],
            "group_tie_policy": spec.setting.get("group_tie_policy", "legacy_instrument"),
            "fee_rate": 0.0005,
            "slippage": 0.001,
            "include_funding": False,
        })
        ledger = _ledger_for_values(values, opens, quality, profile)
        for year in YEARS:
            year_ledger = ledger.loc[ledger.index.year == year]
            returns = year_ledger["return"].dropna()
            stats = summarize_returns(returns)
            fee = float(year_ledger["fee"].sum()) if not year_ledger.empty else 0.0
            slip = float(year_ledger["slippage"].sum()) if not year_ledger.empty else 0.0
            old = source.get((factor, year), {})
            output[(factor, year)] = {
                "factor": factor,
                "year": year,
                "status": old.get("status", "complete"),
                "return": stats["total_return"],
                "annual_return": stats["annual_return"],
                "sharpe": stats["sharpe"],
                "max_drawdown": stats["max_drawdown"],
                "fees": fee,
                "slippage_cost": slip,
                "wear_cost": fee + slip,
                "wear_cost_pct_initial_equity": 100.0 * (fee + slip),
                "return_days": stats["n_periods"],
                "first_return_date": str(returns.index.min().date()) if not returns.empty else "",
                "last_return_date": str(returns.index.max().date()) if not returns.empty else "",
                "note": (f"source=5m factor values ({origin}); current local open/eligibility data; "
                         "initial equity=1.0; fees+slippage only; funding excluded"),
            }
        if number % 16 == 0 or number == len(files):
            print(f"[{number}/{len(files)}] {factor}: ledger replayed ({origin})", flush=True)

    if len(output) != len(source_rows):
        print(f"aborted: expected {len(source_rows)} factor-year rows, got {len(output)}", flush=True)
        return 2
    fields = [
        "factor", "year", "status", "return", "annual_return", "sharpe",
        "max_drawdown", "fees", "slippage_cost", "wear_cost",
        "wear_cost_pct_initial_equity", "return_days", "first_return_date",
        "last_return_date", "note",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output[key] for key in sorted(output))
    print(f"rows={len(output)} factors={len({key[0] for key in output})} output={REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
