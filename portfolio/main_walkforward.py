"""Offline quarterly Sharpe comparison. Never publishes trading signals."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from html import escape
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from daily_pipeline.config import PROJECT_ROOT, load_strategy_config
from factor_common.metrics import summarize_returns
from factor_common.reporting import _chart_block, _line_chart
from factor_common.storage import snapshot_source_stats
from factor_common.value_engine import value_pipeline_fingerprint
from portfolio.fixed_artifacts import TABLES, write_json
from portfolio.fixed_audit import assert_frame_equal_missing_equivalent, compare_matrix
from portfolio.fixed_provenance import assert_source_unchanged, code_snapshot, environment_metadata
from portfolio.walkforward import (
    SearchConfig, account_targets, daily_weights, fit_window, quarterly_windows, run_comparison,
)
from portfolio.walkforward_data import ResearchPanel, build_targets, load_panel


LIMITATION = (
    "固定当前因子集合的回溯配权实验：季度训练的因果性不证明因子挖掘、方向和筛选未使用测试期。"
    "有限候选搜索不保证全局最大夏普；不按测试期表现调整搜索预算或约束。"
    "日频 UTC，365 天年化、无风险利率为零；信号在下一日 open 基准执行。"
    "没有建模保证金、强平、订单精度和盘口冲击。"
    "期末在 test_end open 清仓，保留终止成本；最后一天不再开新仓。"
)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_panel(panel, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in panel.values.items():
        frame.to_parquet(directory / f"value_{name}.parquet")
    for name in ("opens", "events", "quality", "settlements"):
        getattr(panel, name).to_parquet(directory / f"{name}.parquet")
    write_json(directory / "metadata.json", {
        "names": panel.names, "profile": asdict(panel.profile), "diagnostics": panel.diagnostics,
        "value_pipeline_fingerprint": value_pipeline_fingerprint(),
        "files": {p.name: file_hash(p) for p in directory.glob("*.parquet")},
    })


def read_panel(config, directory):
    from factor_common.profiles import resolve_profile
    from portfolio.portfolio_builder.composite import zscore
    meta = json.loads((directory / "metadata.json").read_text())
    if meta["value_pipeline_fingerprint"] != value_pipeline_fingerprint():
        raise ValueError("input cache calculation semantics changed")
    for name, digest in meta["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"input cache changed: {name}")
    def read_frame(name):
        frame = pd.read_parquet(directory / name)
        # Parquet preserves dates but drops their optional pandas frequency;
        # restore the daily contract so a resumed audit compares native axes.
        if isinstance(frame.index, pd.DatetimeIndex):
            frame.index.freq = "D"
        return frame

    values = {k: read_frame(f"value_{k}.parquet") for k in meta["names"]}
    standard = {k: zscore(v) * meta["diagnostics"][k]["direction"] for k, v in values.items()}
    profile = resolve_profile("perp_1d", meta["profile"])
    return ResearchPanel(config, profile, values, standard,
                         *(read_frame(f"{name}.parquet")
                           for name in ("opens", "events", "quality", "settlements")), meta["diagnostics"])


def metric_block(account):
    ledger = account["ledger"]
    complete = account["status"] == "complete"
    metrics = summarize_returns(ledger["return"], periods_per_year=365)
    equity_before = ledger.equity + ledger.fee + ledger.slippage
    metrics["turnover"] = float(ledger.trade_notional.div(equity_before.where(equity_before > 0)).mean())
    return {"status": account["status"], "full": metrics if complete else None,
            "known_segment": None if complete else metrics,
            "fee_total": float(ledger.fee.sum()), "slippage_total": float(ledger.slippage.sum()),
            "funding_total": float(ledger.funding_cashflow.sum()),
            "diagnostics": account["diagnostics"]}


def write_results(directory, config, schedules, results):
    summary, quarters = {}, []
    net_curves = {}
    for mode, result in results.items():
        out = directory / mode
        out.mkdir(parents=True, exist_ok=True)
        for key in ("weights", "targets", "diagnostics", "risk"):
            result[key].to_parquet(out / f"{key}.parquet")
        write_json(out / "schedule.json", schedules[mode])
        summary[mode] = {}
        for scenario, account in result["accounting"]["scenarios"].items():
            scenario_dir = out / scenario
            scenario_dir.mkdir(exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(scenario_dir / f"{table}.parquet")
            summary[mode][scenario] = metric_block(account)
            write_json(scenario_dir / "metrics.json", summary[mode][scenario])
        net = result["accounting"]["scenarios"]["all_costs"]
        net_curves[mode] = net["ledger"].equity
        for quarter, ledger in net["ledger"].groupby(net["ledger"].index.to_period("Q")):
            metrics = summarize_returns(ledger["return"], periods_per_year=365)
            quarters.append({"mode": mode, "quarter": str(quarter),
                             "status": net["status"], **metrics,
                             "fee": float(ledger.fee.sum()), "slippage": float(ledger.slippage.sum()),
                             "funding": float(ledger.funding_cashflow.sum())})
    write_json(directory / "metrics.json", summary)
    pd.DataFrame(quarters).to_csv(directory / "quarter_metrics.csv", index=False)
    curves = pd.DataFrame(net_curves)
    # An initial NAV=1 boundary makes inception costs visible on the chart.
    initial = pd.DataFrame(1.0, index=[pd.Timestamp(config.test_start) - pd.Timedelta(days=1)], columns=curves.columns)
    curves = pd.concat([initial, curves])
    curves.to_csv(directory / "net_equity.csv", index_label="date")
    chart = _line_chart("扣除手续费、滑点、资金费后的净值", curves.index.strftime("%Y-%m-%d").tolist(),
                        {k: curves[k].tolist() for k in curves}, y_name="NAV")
    table = []
    for mode, scenarios in summary.items():
        block = scenarios["all_costs"]
        m = block["full"] or block["known_segment"]
        table.append({"方案": mode, "状态": block["status"], "净夏普": m["sharpe"],
                      "累计收益": m["total_return"], "年化收益": m["annual_return"],
                      "最大回撤": m["max_drawdown"], "日均换手": m["turnover"]})
    weight_table = []
    for mode, rows in schedules.items():
        for row in rows:
            weight_table.append({"方案": mode, "执行生效日": row["effective_date"],
                                 "训练开始": row["train_start"], "训练账本截止": row["train_ledger_end"],
                                 "训练净夏普": row["training_sharpe"], "回退等权": row["fallback_equal"],
                                 **row["weights"]})
    pd.DataFrame(weight_table).to_csv(directory / "quarter_weights.csv", index=False)
    body = ("<!doctype html><html lang='zh'><meta charset='utf-8'><title>季度因子配权对比</title>"
            "<script src='https://assets.pyecharts.org/assets/v5/echarts.min.js'></script>"
            "<style>body{font:15px system-ui;margin:32px;color:#182838}table{border-collapse:collapse;font-size:13px}"
            "th,td{padding:8px;border:1px solid #ddd}p{max-width:1100px;line-height:1.7}"
            ".table{overflow:auto}.chart{width:100%;height:460px;margin:24px 0}</style>"
            f"<h1>季度因子配权对比</h1><p>{config.test_start} 至 {config.test_end}，初始训练从 {config.train_start} 开始。</p>"
            f"<p>{escape(LIMITATION)}</p><p>净夏普在训练候选中最大化；训练账本比季度前信号日提前一天截止，"
            "训练末尾预留清仓边界。三组方案使用同一成本、币池、敞口限制及连续账本。</p>"
            "<h2>完整期间</h2>" + pd.DataFrame(table).to_html(index=False, float_format=lambda v: f"{v:.6f}")
            + _chart_block("quarterly_net_equity", chart)
            + "<h2>各季度</h2><div class='table'>" + pd.DataFrame(quarters).to_html(index=False, float_format=lambda v: f"{v:.6f}")
            + "</div><h2>季度权重</h2><div class='table'>" + pd.DataFrame(weight_table).to_html(index=False, float_format=lambda v: f"{v:.5f}")
            + "</div><p><a href='audit.json'>cutoff 审计</a> · <a href='manifest.json'>运行来源与状态</a></p></html>")
    (directory / "report.html").write_text(body, encoding="utf-8")
    return summary


def audit_comparison(panel, strategy, config, schedules, results, cutoff):
    """Recompute raw factors, compare every historical training input, replay OOS.

    Exact equality of *all* training inputs + identical candidate vectors
    makes deterministic selection cutoff invariant without re-scoring every
    candidate. One first-quarter fit is also independently re-scored.
    """
    cutoff = pd.Timestamp(cutoff)
    if not pd.Timestamp(config.test_start) <= cutoff < pd.Timestamp(config.test_end):
        raise ValueError("audit cutoff must lie inside the evaluation period")
    cut = load_panel(strategy, start=config.train_start, end=cutoff, as_of=cutoff,
                     fee_rate=panel.profile.fee_rate, slippage=panel.profile.slippage)
    checks = {}
    for name in panel.names:
        checks[f"factor/{name}"] = compare_matrix(panel.values[name], cut.values[name], cutoff)
    checks["opens"] = compare_matrix(panel.opens, cut.opens, cutoff)
    checks["settlements"] = compare_matrix(panel.settlements, cut.settlements, cutoff)
    times = pd.to_datetime(panel.events.funding_time, utc=True).dt.tz_localize(None)
    prefix = panel.events.loc[times < cutoff + pd.Timedelta(days=1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix, cut.events.reset_index(drop=True), check_dtype=False)
    common = cut.opens.columns
    quality_prefix = panel.quality.loc[(panel.quality.index.get_level_values("date") <= cutoff)
                                       & panel.quality.index.get_level_values("instrument").isin(common)]
    assert_frame_equal_missing_equivalent(quality_prefix.sort_index(), cut.quality.sort_index())
    # Validate each actual training prefix, including quality and funding;
    # later test dates have no route into any candidate objective.
    input_windows = []
    for mode in ("expanding", "rolling"):
        for window in quarterly_windows(config, mode, as_of=cutoff):
            a = panel.slice(window["train_start"], window["train_ledger_end"])
            b = cut.slice(window["train_start"], window["train_ledger_end"])
            for name in panel.names:
                compare_matrix(a.standardized[name], b.standardized[name], window["train_ledger_end"])
            input_windows.append({"mode": mode, **window, "training_inputs_equal": True})
    first = quarterly_windows(config, "expanding", as_of=cutoff)[0]
    replay = fit_window(cut, first, config)
    frozen = schedules["expanding"][0]
    if replay["weights"] != frozen["weights"] or replay["selected_candidate"] != frozen["selected_candidate"]:
        raise AssertionError("cutoff changed first-quarter selection")
    first_scores = [r["metrics"]["sharpe"] if r["metrics"]["sharpe"] is not None else np.nan
                    for r in replay["candidates"]]
    full_scores = [r["metrics"]["sharpe"] if r["metrics"]["sharpe"] is not None else np.nan
                   for r in frozen["candidates"]]
    np.testing.assert_allclose(first_scores, full_scores, rtol=0, atol=1e-10, equal_nan=True)
    signal_start = pd.Timestamp(config.test_start) - pd.Timedelta(days=1)
    test = cut.slice(signal_start, cutoff)
    for mode in results:
        rows = [r for r in schedules[mode] if pd.Timestamp(r["signal_date"]) <= cutoff]
        weights = (pd.DataFrame(1 / len(panel.names), index=test.opens.index, columns=panel.names)
                   if mode == "equal" else daily_weights(test, rows))
        target, _, _ = build_targets(test, weights)
        checks[f"{mode}/weights"] = compare_matrix(results[mode]["weights"], weights, cutoff)
        checks[f"{mode}/targets"] = compare_matrix(results[mode]["targets"], target, cutoff, absent_zero=True)
        account = account_targets(test, target, signal_start=signal_start,
                                  signal_end=pd.Timestamp(config.test_end) - pd.Timedelta(days=2), net_only=True)
        full_net = results[mode]["accounting"]["scenarios"]["all_costs"]
        net = account["scenarios"]["all_costs"]
        checks[f"{mode}/ledger"] = compare_matrix(full_net["ledger"], net["ledger"], cutoff)
        checks[f"{mode}/positions"] = compare_matrix(full_net["positions"], net["positions"], cutoff, absent_zero=True)
    return {"status": "passed", "cutoff": cutoff.date().isoformat(), "checks": checks,
            "training_windows": input_windows, "first_quarter_all_candidates_replayed": True,
            "scope": "factor/market/quality/funding prefixes, all past training inputs, first-quarter optimizer, scheduled targets and net ledger"}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strategy-config", default="daily_pipeline/configs/portfolio_composite_daily1.json")
    p.add_argument("--train-start", default="2024-01-01")
    p.add_argument("--test-start", default="2025-01-01")
    p.add_argument("--test-end", default="2026-06-30")
    p.add_argument("--rolling-months", type=int, default=12)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261003)
    p.add_argument("--min-weight", type=float, default=.01)
    p.add_argument("--max-weight", type=float, default=.30)
    p.add_argument("--min-training-days", type=int, default=180)
    p.add_argument("--fee-rate", type=float, default=.0005)
    p.add_argument("--slippage", type=float, default=.001)
    p.add_argument("--audit-cutoff", action="append")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    return p


def main():
    args = parser().parse_args()
    search = SearchConfig(**{k: getattr(args, k) for k in SearchConfig.__dataclass_fields__})
    strategy = load_strategy_config(args.strategy_config)
    path = args.run_dir or PROJECT_ROOT / "reports/portfolio" / datetime.now(timezone.utc).strftime("quarterly_sharpe_%Y%m%dT%H%M%SZ")
    path = path.resolve()
    if path.exists() and not args.resume:
        raise FileExistsError("run directory already exists; use --resume with identical inputs")
    path.mkdir(parents=True, exist_ok=True)
    code_paths = [__file__, Path(__file__).with_name("portfolio_builder") / "composite.py", args.strategy_config,
                  *[member.path for member in getattr(strategy, "factors", ())]]
    snapshot = code_snapshot(code_paths)
    invocation = {"search": asdict(search), "fee_rate": args.fee_rate, "slippage": args.slippage,
                  "strategy_config": str(Path(args.strategy_config).resolve()),
                  "strategy_config_sha256": file_hash(args.strategy_config), "code_hashes": snapshot,
                  "audit_cutoffs": args.audit_cutoff or ["2026-04-15"]}
    if any(not pd.Timestamp(search.test_start) <= pd.Timestamp(c) < pd.Timestamp(search.test_end)
           for c in invocation["audit_cutoffs"]):
        raise ValueError("audit cutoffs must lie inside the requested test period")
    frozen_source = path / "inputs/crypto_quant.h5"
    invocation_path = path / "experiment.json"
    if args.resume:
        saved = json.loads(invocation_path.read_text())
        if any(saved.get(k) != v for k, v in invocation.items()):
            raise ValueError("resume configuration or code differs from frozen experiment")
        if file_hash(frozen_source) != saved["h5_sha256"]:
            raise ValueError("frozen H5 changed")
    else:
        frozen_source.parent.mkdir(exist_ok=True)
        before = snapshot_source_stats([strategy.h5_path])
        shutil.copy2(strategy.h5_path, frozen_source)
        assert_source_unchanged([strategy.h5_path], before)
        invocation.update({"original_h5": str(strategy.h5_path), "source_stat": before,
                           "h5_sha256": file_hash(frozen_source), "environment": environment_metadata(),
                           "limitation": LIMITATION, "strict_strategy_oos": False})
        write_json(invocation_path, invocation)
    strategy = replace(strategy, h5_path=frozen_source)
    manifest = {"status": "running", "artifact_complete": False, "strict_strategy_oos": False,
                "experiment_sha256": file_hash(invocation_path)}
    write_json(path / "manifest.json", manifest)
    try:
        input_dir = path / "inputs/panel"
        if args.resume and (input_dir / "metadata.json").exists():
            panel = read_panel(strategy, input_dir)
        else:
            panel = load_panel(strategy, start=search.train_start, end=search.test_end, as_of=search.test_end,
                               fee_rate=args.fee_rate, slippage=args.slippage)
            save_panel(panel, input_dir)
        checkpoint_path = path / "fit_receipts.json"
        checkpoints = json.loads(checkpoint_path.read_text()) if args.resume and checkpoint_path.exists() else {}

        def save_fit(mode, row):
            name = f"fit_{mode}_{row['effective_date']}.json"
            write_json(path / name, row)
            checkpoints[name] = file_hash(path / name)
            write_json(checkpoint_path, checkpoints)

        def load_fit(mode, window, previous):
            from portfolio.walkforward import candidate_weights
            name = f"fit_{mode}_{window['effective_date']}.json"
            if not args.resume or name not in checkpoints:
                return None
            if file_hash(path / name) != checkpoints[name]:
                raise ValueError(f"training checkpoint changed: {name}")
            row = json.loads((path / name).read_text())
            if any(row[k] != v for k, v in window.items()):
                raise ValueError("checkpoint training window differs")
            seed = search.seed + int(pd.Timestamp(window["effective_date"]).strftime("%Y%m%d"))
            expected = candidate_weights(len(panel.names), search, seed=seed, previous=previous)
            np.testing.assert_array_equal(expected, [c["weights"] for c in row["candidates"]])
            print(f"  verified checkpoint {name}", flush=True)
            return row

        schedules, results = run_comparison(panel, search, on_fit=save_fit, load_fit=load_fit)
        summary = write_results(path, search, schedules, results)
        audits = []
        for cutoff in invocation["audit_cutoffs"]:
            print(f"AUDIT cutoff {cutoff}", flush=True)
            audits.append(audit_comparison(panel, strategy, search, schedules, results, cutoff))
            write_json(path / "audit.json", {"status": "passed", "records": audits})
        if code_snapshot(code_paths) != snapshot:
            raise RuntimeError("code changed during research run")
        if file_hash(frozen_source) != json.loads(invocation_path.read_text())["h5_sha256"]:
            raise RuntimeError("frozen input changed during research run")
        complete = all(result["accounting"]["status"] == "complete" for result in results.values())
        manifest.update({"status": "complete" if complete else "incomplete", "artifact_complete": True,
                         "audit_status": "passed", "factor_count": len(panel.names),
                         "summary": {mode: scenarios["all_costs"]["full"] for mode, scenarios in summary.items()}})
        write_json(path / "manifest.json", manifest)
        print(f"REPORT {path / 'report.html'}", flush=True)
        print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2), flush=True)
        return 0 if complete else 1
    except Exception as exc:
        manifest.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        write_json(path / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
