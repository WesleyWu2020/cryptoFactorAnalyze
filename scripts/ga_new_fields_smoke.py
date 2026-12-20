"""Smoke test for mining the newly added data sources with the daily GP engine.

This script is read-only diagnostics:

* It builds candidate daily terminal fields from the added data sources
  (Binance USD-M metrics/OI+LSR, premium index 5m, spot 5m, Bybit daily kline,
  Bybit funding, and Bybit 5m open interest).
* It aligns them to the existing GA axes (crypto_quant.h5 date x instrument).
* It reports coverage over the intended split 2024 train / 2025 validation /
  2026Q1-Q3 test.
* It checks cutoff causality (full data vs data truncated at a cutoff) and
  screens a simple daily cross-sectional rank IC against the 3-day forward
  open-to-open label.
* Optionally (``--mini-ga``) it runs a tiny in-process GP search over the new
  fields through the repository's own evaluator/fitness code.  The terminal
  registry is patched only inside this process; no source file is modified and
  no certified/frozen artifact is written.

Run from the repository root with ``./.venv/bin/python scripts/ga_new_fields_smoke.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
H5 = DATA / "crypto_quant.h5"

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-09-30")
LABEL_END = pd.Timestamp("2026-10-15")
HOLD_DAYS = 3

STAGE_BOUNDS = {
    "train": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")),
    "validation": (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
    "test": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-30")),
}

FIELDS: tuple[str, ...] = (
    # Binance USD-M metrics / OI + long-short ratios (5m)
    "oi_chg_1d",
    "oi_chg_intraday_1d",
    "oi_value_to_quote_volume_1d",
    "taker_lsr_mean_1d",
    "top_sum_lsr_mean_1d",
    "count_lsr_mean_1d",
    "top_minus_retail_lsr_1d",
    # Binance USD-M premium index (5m)
    "premium_mean_1d",
    "premium_std_1d",
    "premium_positive_share_1d",
    # Bybit funding (8h) and spread against Binance funding
    "bybit_funding_mean_1d",
    "bybit_funding_last_1d",
    "funding_spread_1d",
    # Bybit open interest (5m)
    "bybit_oi_chg_1d",
    "bybit_oi_share_1d",
    # Binance spot (5m) vs perp
    "spot_perp_volume_ratio_1d",
    "spot_taker_quote_ratio_1d",
    "spot_perp_basis_1d",
    # Bybit daily kline vs Binance perp
    "bybit_volume_share_1d",
    "bybit_price_gap_1d",
)


def _month_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.glob("*.parquet")
        if "2024-01" <= path.stem <= "2026-09"
    )


def _calendar() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="D", name="date")


def _assemble(series_by_symbol: dict[str, pd.Series], dates, symbols) -> pd.DataFrame:
    if not series_by_symbol:
        return pd.DataFrame(np.nan, index=dates, columns=symbols, dtype="float64")
    frame = pd.DataFrame(series_by_symbol)
    return frame.reindex(index=dates, columns=symbols).astype("float64")


def _day_filter(frame: pd.DataFrame, cutoff: pd.Timestamp | None) -> pd.DataFrame:
    frame = frame.loc[(frame["date"] >= START) & (frame["date"] <= END)]
    if cutoff is not None:
        frame = frame.loc[frame["date"] <= cutoff]
    return frame


def build_metrics(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    """Binance USD-M daily metrics (5m rows): OI and long/short ratios."""
    root = DATA / "crypto_quant_metrics_cmc50" / "panel"
    per_day: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = root / f"{symbol}.parquet"
        if not path.is_file():
            continue
        frame = pd.read_parquet(
            path, columns=["ts", "oi", "oi_value", "top_sum_lsr", "count_lsr", "taker_lsr"]
        )
        frame["date"] = pd.to_datetime(frame["ts"], unit="ms").dt.normalize()
        frame = _day_filter(frame, cutoff)
        if frame.empty:
            continue
        grouped = frame.groupby("date")
        per_day[symbol] = pd.DataFrame({
            "oi_first": grouped["oi"].first(),
            "oi_last": grouped["oi"].last(),
            "oi_value_last": grouped["oi_value"].last(),
            "top_sum_lsr_mean": grouped["top_sum_lsr"].mean(),
            "count_lsr_mean": grouped["count_lsr"].mean(),
            "taker_lsr_mean": grouped["taker_lsr"].mean(),
        })

    def collect(column: str) -> pd.Series:
        return {symbol: day[column] for symbol, day in per_day.items()}

    def change(column: str) -> pd.Series:
        return {
            symbol: day[column].sort_index().pct_change()
            for symbol, day in per_day.items()
        }

    out = {
        "oi_chg_1d": _assemble(change("oi_last"), dates, symbols),
        "oi_chg_intraday_1d": _assemble(
            {s: (d["oi_last"] / d["oi_first"] - 1.0) for s, d in per_day.items()},
            dates, symbols,
        ),
        "taker_lsr_mean_1d": _assemble(collect("taker_lsr_mean"), dates, symbols),
        "top_sum_lsr_mean_1d": _assemble(collect("top_sum_lsr_mean"), dates, symbols),
        "count_lsr_mean_1d": _assemble(collect("count_lsr_mean"), dates, symbols),
        "top_minus_retail_lsr_1d": _assemble(
            {s: d["top_sum_lsr_mean"] - d["count_lsr_mean"] for s, d in per_day.items()},
            dates, symbols,
        ),
        "_oi_last": _assemble(collect("oi_last"), dates, symbols),
        "_oi_value_last": _assemble(collect("oi_value_last"), dates, symbols),
    }
    out["oi_value_to_quote_volume_1d"] = pd.DataFrame(
        np.nan, index=dates, columns=symbols, dtype="float64"
    )
    return out


def build_premium(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    """Binance USD-M premium index 5m aggregated per UTC day."""
    root = DATA / "crypto_quant_premium_5m_cmc50" / "klines"
    values: dict[str, dict[str, pd.Series]] = {
        "premium_mean_1d": {}, "premium_std_1d": {}, "premium_positive_share_1d": {},
    }
    for symbol in symbols:
        directory = root / symbol
        if not directory.is_dir():
            continue
        chunks = [
            pd.read_parquet(path, columns=["open_time_ms", "close"])
            for path in _month_files(directory)
        ]
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = pd.to_datetime(frame["open_time_ms"], unit="ms").dt.normalize()
        frame = _day_filter(frame, cutoff)
        if frame.empty:
            continue
        grouped = frame.groupby("date")["close"]
        values["premium_mean_1d"][symbol] = grouped.mean()
        values["premium_std_1d"][symbol] = grouped.std()
        values["premium_positive_share_1d"][symbol] = (
            frame.assign(positive=frame["close"] > 0).groupby("date")["positive"].mean()
        )
    return {name: _assemble(by_symbol, dates, symbols) for name, by_symbol in values.items()}


def build_bybit_funding(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    """Bybit 8h funding rate aggregated per UTC day."""
    root = DATA / "bybit_cmc50" / "funding"
    mean_by_symbol: dict[str, pd.Series] = {}
    last_by_symbol: dict[str, pd.Series] = {}
    for symbol in symbols:
        path = root / f"{symbol}.parquet"
        if not path.is_file():
            continue
        frame = pd.read_parquet(path, columns=["ts", "funding_rate"])
        frame["date"] = pd.to_datetime(frame["ts"], unit="ms").dt.normalize()
        frame = _day_filter(frame, cutoff)
        if frame.empty:
            continue
        grouped = frame.groupby("date")["funding_rate"]
        mean_by_symbol[symbol] = grouped.mean()
        last_by_symbol[symbol] = grouped.last()
    return {
        "bybit_funding_mean_1d": _assemble(mean_by_symbol, dates, symbols),
        "bybit_funding_last_1d": _assemble(last_by_symbol, dates, symbols),
    }


def build_bybit_oi(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    """Bybit native 5m open interest aggregated per UTC day."""
    root = DATA / "bybit_cmc50_oi5m_full"
    last_by_symbol: dict[str, pd.Series] = {}
    for symbol in symbols:
        directory = root / symbol
        if not directory.is_dir():
            continue
        chunks = []
        for contract in sorted(p for p in directory.iterdir() if p.is_dir()):
            chunks.extend(
                pd.read_parquet(path, columns=["ts", "oi"])
                for path in _month_files(contract)
            )
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = pd.to_datetime(frame["ts"], unit="ms").dt.normalize()
        frame = _day_filter(frame, cutoff)
        if frame.empty:
            continue
        last_by_symbol[symbol] = frame.groupby("date")["oi"].last()
    changes = {s: series.sort_index().pct_change() for s, series in last_by_symbol.items()}
    out = {
        "bybit_oi_chg_1d": _assemble(changes, dates, symbols),
        "_bybit_oi_last": _assemble(last_by_symbol, dates, symbols),
    }
    return out


def build_spot(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    """Binance spot 5m aggregated per UTC day."""
    root = DATA / "crypto_quant_spot_5m_cmc50" / "klines"
    sums: dict[str, dict[str, pd.Series]] = {"quote_volume": {}, "taker_buy_quote": {}, "close_last": {}}
    for symbol in symbols:
        directory = root / symbol
        if not directory.is_dir():
            continue
        chunks = [
            pd.read_parquet(path, columns=["open_time_ms", "close", "quote_volume", "taker_buy_quote"])
            for path in _month_files(directory)
        ]
        if not chunks:
            continue
        frame = pd.concat(chunks, ignore_index=True)
        frame["date"] = pd.to_datetime(frame["open_time_ms"], unit="ms").dt.normalize()
        frame = _day_filter(frame, cutoff)
        if frame.empty:
            continue
        grouped = frame.groupby("date")
        sums["quote_volume"][symbol] = grouped["quote_volume"].sum()
        sums["taker_buy_quote"][symbol] = grouped["taker_buy_quote"].sum()
        sums["close_last"][symbol] = grouped["close"].last()
    return {name: _assemble(by_symbol, dates, symbols) for name, by_symbol in sums.items()}


def build_bybit_kline(symbols, dates, cutoff=None) -> dict[str, pd.DataFrame]:
    """Bybit daily kline (turnover, close) per UTC day."""
    root = DATA / "bybit_cmc50" / "kline_d"
    turnover: dict[str, pd.Series] = {}
    close: dict[str, pd.Series] = {}
    for symbol in symbols:
        path = root / f"{symbol}.parquet"
        if not path.is_file():
            continue
        frame = pd.read_parquet(path, columns=["ts", "close", "turnover"])
        frame["date"] = pd.to_datetime(frame["ts"], unit="ms").dt.normalize()
        frame = _day_filter(frame, cutoff)
        if frame.empty:
            continue
        frame = frame.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        turnover[symbol] = frame["turnover"]
        close[symbol] = frame["close"]
    return {
        "bybit_turnover": _assemble(turnover, dates, symbols),
        "bybit_close": _assemble(close, dates, symbols),
    }


def build_all_fields(
    symbols: list[str],
    dates: pd.DatetimeIndex,
    base: dict[str, pd.DataFrame],
    cutoff: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    metrics = build_metrics(symbols, dates, cutoff)
    premium = build_premium(symbols, dates, cutoff)
    bybit_funding = build_bybit_funding(symbols, dates, cutoff)
    bybit_oi = build_bybit_oi(symbols, dates, cutoff)
    spot = build_spot(symbols, dates, cutoff)
    bybit_kline = build_bybit_kline(symbols, dates, cutoff)

    fields: dict[str, pd.DataFrame] = {}
    for name in FIELDS:
        if name in metrics:
            fields[name] = metrics[name]
        elif name in premium:
            fields[name] = premium[name]
        elif name in bybit_funding:
            fields[name] = bybit_funding[name]
        elif name in bybit_oi:
            fields[name] = bybit_oi[name]
        elif name in spot:
            fields[name] = spot[name]
        elif name in bybit_kline:
            fields[name] = bybit_kline[name]

    # Derived cross-source fields
    fields["oi_value_to_quote_volume_1d"] = metrics["_oi_value_last"] / base["quote_volume"]
    fields["funding_spread_1d"] = bybit_funding["bybit_funding_mean_1d"] - base["funding"]
    fields["bybit_oi_share_1d"] = bybit_oi["_bybit_oi_last"] / (
        metrics["_oi_last"] + bybit_oi["_bybit_oi_last"]
    )
    fields["spot_perp_volume_ratio_1d"] = spot["quote_volume"] / base["quote_volume"]
    fields["spot_taker_quote_ratio_1d"] = spot["taker_buy_quote"] / spot["quote_volume"]
    fields["spot_perp_basis_1d"] = spot["close_last"] / base["close"] - 1.0
    fields["bybit_volume_share_1d"] = bybit_kline["bybit_turnover"] / (
        bybit_kline["bybit_turnover"] + base["quote_volume"]
    )
    fields["bybit_price_gap_1d"] = bybit_kline["bybit_close"] / base["close"] - 1.0
    return {name: fields[name].reindex(index=dates, columns=symbols).astype("float64") for name in FIELDS}


def rank_ic_summary(values: pd.DataFrame, labels: pd.DataFrame, universe: pd.DataFrame) -> dict:
    """Daily cross-sectional rank IC summary using the repo's _daily_ic口径."""
    from factor_common.metrics import _daily_ic

    signal = values.where(universe.fillna(False).astype(bool))
    daily = _daily_ic(signal, labels)
    n = int(len(daily))
    if n == 0:
        return {"days": 0, "mean_rank_ic": None, "rank_icir": None, "t_stat": None}
    mean = float(daily["rank_ic"].mean())
    std = float(daily["rank_ic"].std(ddof=1)) if n > 1 else float("nan")
    t_stat = float(mean / std * np.sqrt(n)) if std and np.isfinite(std) and std > 0 else None
    return {
        "days": n,
        "mean_rank_ic": mean,
        "mean_ic": float(daily["ic"].mean()),
        "rank_icir": float(mean / std) if std and np.isfinite(std) and std > 0 else None,
        "t_stat": t_stat,
    }


def _load_base(provider):
    dates = _calendar()
    symbols = list(provider.symbols)
    universe = provider.get_universe(start=START, end=END).reindex(index=dates, columns=symbols).astype(bool)
    base = {
        "quote_volume": provider.get_single_data("quote_volume", start=START, end=END).reindex(
            index=dates, columns=symbols),
        "close": provider.get_single_data("close", start=START, end=END).reindex(
            index=dates, columns=symbols),
        "funding": provider.get_single_data("funding", start=START, end=END).reindex(
            index=dates, columns=symbols),
    }
    opens_ext = provider.get_single_data("open", start=START, end=LABEL_END)
    return dates, symbols, universe, base, opens_ext


def _causality_check(symbols, dates, base, fields_full) -> dict:
    cutoff = pd.Timestamp("2024-12-31")
    truncated = build_all_fields(symbols, dates, base, cutoff=cutoff)
    report = {}
    for name in FIELDS:
        a = fields_full[name].loc[:cutoff]
        b = truncated[name].loc[:cutoff]
        same_nan = bool((a.isna() == b.isna()).all().all())
        diff = (a - b).abs()
        max_diff = float(diff.max().max()) if diff.notna().any().any() else 0.0
        report[name] = {
            "same_nan_mask": same_nan,
            "max_abs_diff": max_diff,
            "passed": same_nan and (not np.isfinite(max_diff) or max_diff <= 1e-12),
        }
    return {"cutoff": str(cutoff.date()), "fields": report}


def run_mini_ga(fields: dict[str, pd.DataFrame], output_dir: Path, seed: int = 42) -> dict:
    """Tiny in-process GP search over the new fields (diagnostic only)."""
    import Genetic_Algorithm.features as F
    import Genetic_Algorithm.expression as EX
    import Genetic_Algorithm.daily_intraday.features as DF
    import Genetic_Algorithm.daily_intraday.expression as DX
    import Genetic_Algorithm.daily_intraday.operators as DO
    import Genetic_Algorithm.evolution as EV
    from Genetic_Algorithm.config import SearchConfig, STAGES
    from Genetic_Algorithm.data import load_stage

    new = tuple(sorted(fields))
    new_set = frozenset(new)

    # In-process registry patch only (no source modification).
    orig_evaluate = F.evaluate_terminal

    def _evaluate(field, data_ctx):
        if field in new_set:
            return data_ctx[field].astype("float64")
        return orig_evaluate(field, data_ctx)

    F.evaluate_terminal = _evaluate
    F.TERMINAL_FIELDS = F.TERMINAL_FIELDS | new_set
    F.TERMINAL_HISTORY.update({name: 0 for name in new})
    F.TERMINAL_DEPENDENCIES.update({name: {name} for name in new})
    F.FEATURE_FAMILIES["external_daily"] = new_set

    DF.TERMINAL_FIELDS = DF.TERMINAL_FIELDS | new_set
    DF.FEATURE_FAMILIES["external_daily"] = new_set
    for store in (DF.TERMINAL_HISTORY, DF.TERMINAL_DEPENDENCIES):
        for name in new:
            store.setdefault(name, 0 if store is DF.TERMINAL_HISTORY else {name})

    DX.TERMINAL_FIELDS = DX.TERMINAL_FIELDS | new_set
    DX.TERMINAL_DIMENSIONS.update({name: "ratio" for name in new})
    DO.TERMINAL_DIMENSIONS.update({name: "ratio" for name in new})
    EX.TERMINAL_FIELDS = EX.TERMINAL_FIELDS | new_set
    EV.TERMINAL_FIELDS = EV.TERMINAL_FIELDS | new_set

    config = SearchConfig(
        seed=seed,
        population=8,
        generations=1,
        max_depth=4,
        max_nodes=15,
        max_history=30,
        windows=(5, 10, 20),
        lags=(1, 3),
        min_pairs=20,
        min_quarter_days=45,
        min_day_coverage=0.5,
        min_cell_coverage=0.5,
        correlation_limit=0.9,
        min_overlap_days=120,
        validation_limit=20,
        frozen_limit=5,
        n_groups=10,
        render_reports=False,
        cache_bytes=64 * 1024 * 1024,
        enable_funding_features=False,
        max_attempts=200,
        tournament_size=2,
        hold_days=HOLD_DAYS,
        search_space="daily",
        terminal_whitelist=new,
        fitness_mode="legacy_ic",
    )

    stage_data = load_stage(H5, STAGES["train"], warmup_days=0, fields=sorted(F.RAW_FIELDS))
    for name, frame in fields.items():
        stage_data.features[name] = frame.reindex(
            index=stage_data.eligible.index, columns=stage_data.eligible.columns
        ).astype("float64")

    started = time.time()
    result = EV.search(stage_data, config)
    elapsed = round(time.time() - started, 2)

    def describe(tree) -> str:
        if not tree.children:
            return tree.field or tree.op
        if tree.window is not None:
            return f"{tree.op}({', '.join(describe(c) for c in tree.children)}, {tree.window})"
        return f"{tree.op}({', '.join(describe(c) for c in tree.children)})"

    candidates = []
    for candidate in result.candidates:
        candidates.append({
            "expression": describe(candidate.tree),
            "expression_id": candidate.expression_id,
            "score": list(candidate.score) if isinstance(candidate.score, tuple) else candidate.score,
            "eligible": bool(candidate.eligible),
            "direction": getattr(candidate, "direction", None),
        })

    payload = {
        "evaluations": int(getattr(result, "evaluations", 0)),
        "elapsed_seconds": elapsed,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "generation_log": [dict(entry) for entry in getattr(result, "generation_log", ())][:5],
    }
    (output_dir / "mini_ga.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "ga_new_fields_smoke")
    parser.add_argument("--mini-ga", action="store_true", help="run a tiny in-process GP search")
    parser.add_argument("--skip-causality", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    from factor_common.data_provider import DataProvider
    from factor_common.labels import make_labels

    started = time.time()
    provider = DataProvider(str(H5))
    dates, symbols, universe, base, opens_ext = _load_base(provider)
    print(f"axes: {len(dates)} dates x {len(symbols)} symbols; universe mean "
          f"{universe.sum(axis=1).mean():.1f}/day", flush=True)

    fields = build_all_fields(symbols, dates, base)
    print(f"built {len(fields)} fields in {time.time() - started:.1f}s", flush=True)

    labels = make_labels(opens_ext, HOLD_DAYS).reindex(index=dates, columns=symbols)
    print(f"labels: finite cells {int(labels.notna().sum().sum())}", flush=True)

    coverage = {}
    for name in FIELDS:
        frame = fields[name]
        coverage[name] = {}
        for stage, (a, b) in STAGE_BOUNDS.items():
            member = universe.loc[a:b]
            valid = frame.loc[a:b].notna() & member
            coverage[name][stage] = {
                "cells": int(member.sum().sum()),
                "valid_cells": int(valid.sum().sum()),
                "cell_coverage": float(valid.sum().sum() / member.sum().sum()) if member.sum().sum() else 0.0,
                "days_ge20": int((valid.sum(axis=1) >= 20).sum()),
                "days": int(len(member)),
            }

    ic = {}
    for name in FIELDS:
        values = fields[name]
        ic[name] = {}
        for stage, (a, b) in STAGE_BOUNDS.items():
            ic[name][stage] = rank_ic_summary(
                values.loc[a:b], labels.loc[a:b], universe.loc[a:b]
            )

    causality = None
    if not args.skip_causality:
        causality = _causality_check(symbols, dates, base, fields)
        print("causality check done", flush=True)

    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "hold_days": HOLD_DAYS,
        "stages": {name: [str(a.date()), str(b.date())] for name, (a, b) in STAGE_BOUNDS.items()},
        "field_count": len(FIELDS),
        "coverage": coverage,
        "rank_ic": ic,
        "causality": causality,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# GA 新数据源字段冒烟测试",
        "",
        f"- 测试区间: train 2024 / validation 2025 / test 2026Q1-Q3 (hold_days={HOLD_DAYS})",
        f"- 宇宙: crypto_quant.h5 universe_monthly (均值 {universe.sum(axis=1).mean():.1f} 币/日)",
        f"- 生成字段数: {len(FIELDS)}",
        "",
        "## 覆盖率 (universe 内有效单元占比)",
        "",
        "| field | train | validation | test | test days>=20 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in FIELDS:
        c = coverage[name]
        lines.append(
            f"| {name} | {c['train']['cell_coverage']:.2f} | "
            f"{c['validation']['cell_coverage']:.2f} | {c['test']['cell_coverage']:.2f} | "
            f"{c['test']['days_ge20']}/{c['test']['days']} |"
        )
    lines += [
        "",
        "## 日度 RankIC 冒烟筛选 (3日开→开标签)",
        "",
        "| field | train IC (t) | validation IC (t) | test IC (t) | 同号? |",
        "|---|---:|---:|---:|:---:|",
    ]
    for name in FIELDS:
        i = ic[name]
        def fmt(st):
            v = i[st]["mean_rank_ic"]
            t = i[st]["t_stat"]
            if v is None:
                return "n/a"
            return f"{v:+.4f} ({t:+.1f})" if t is not None else f"{v:+.4f}"
        signs = [i[st]["mean_rank_ic"] for st in ("train", "validation", "test")]
        same = all(s is not None for s in signs) and (len({1 if s > 0 else -1 for s in signs}) == 1)
        lines.append(
            f"| {name} | {fmt('train')} | {fmt('validation')} | {fmt('test')} | "
            f"{'yes' if same else 'no'} |"
        )
    if causality is not None:
        passed = sum(1 for item in causality["fields"].values() if item["passed"])
        lines += [
            "",
            f"## 因果截断检查 (cutoff {causality['cutoff']})",
            "",
            f"- passed {passed}/{len(FIELDS)}；失败: "
            f"{[k for k, v in causality['fields'].items() if not v['passed']] or '无'}",
        ]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    if args.mini_ga:
        print("\n=== mini GA ===", flush=True)
        payload = run_mini_ga(fields, args.output)
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str), flush=True)

    print(f"\ndone in {time.time() - started:.1f}s; outputs -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
