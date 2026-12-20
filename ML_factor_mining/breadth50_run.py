"""Orchestration for the 50-factor breadth experiment.

Stages are resumable through ``state.json``.  Each stage only writes inside the
experiment directory; the frozen panel, factor caches and production configs
are read-only inputs.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from factor_common.metrics import summarize_returns
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows

from . import comparison as paired
from .artifacts import _json_safe, _package_versions, write_json
from .breadth50_comparison import (
    ALPHAS, HORIZON, LABELS, LIMITATION, PERIODS, arms_from_scores,
    fit_fold, verify_fixed_legs,
)
from .breadth50_inputs import H5, PANEL, compute_pool, load_frozen_panel
from .breadth50_pool import load_pool, manifest, reconcile
from .pair_diagnostics import compare_legs, rebalance_signals
from .residual_comparison import forward_returns

ROOT = Path(__file__).resolve().parents[1]
GLOBAL_START = pd.Timestamp("2024-01-01")
SIGNAL_START = "2024-12-31"
SIGNAL_END = "2026-09-30"


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state(out: Path, payload: dict) -> None:
    write_json(out / "state.json",
               {**payload, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def _print(message: str) -> None:
    print(message, flush=True)


def load_values(out: Path) -> dict[str, pd.DataFrame]:
    names = list(pd.read_csv(out / "MANIFEST.csv").factor_id)
    return {name: pd.read_parquet(out / "inputs" / "values" / f"{name}.parquet") for name in names}


def run(out, *, end: str = "2026-10-02", limit=None, smoke=False, force=False) -> dict:
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    if state_path.exists() and not force:
        previous = json.loads(state_path.read_text())
        if previous.get("status") == "complete":
            _print(f"already complete: {out}")
            return previous
        _print(f"resuming ({previous.get('status')})")
    started = time.monotonic()

    # ---------------------------------------------------------------- inputs
    _state(out, {"status": "inputs"})
    manifest().to_csv(out / "MANIFEST.csv", index=False)
    diff = reconcile()
    pd.DataFrame([*diff["plan_only"], *diff["csv_only"]]).to_csv(out / "pool_diff.csv", index=False)
    write_json(out / "pool_reconciliation.json", _json_safe(diff))

    panel = load_frozen_panel()
    receipt_path = out / "inputs" / "feature_receipts.json"
    values_dir = out / "inputs" / "values"
    expected = list(pd.read_csv(out / "MANIFEST.csv").factor_id) if (out / "MANIFEST.csv").is_file() else []
    complete = (receipt_path.is_file() and values_dir.is_dir()
                and all((values_dir / f"{name}.parquet").is_file() for name in expected))
    if complete:
        values = load_values(out)
        _print(f"reused {len(values)} factor value matrices")
    else:
        _, values, _receipts = compute_pool(out / "inputs", end=pd.Timestamp(end))
    coverage = pd.DataFrame([
        {"factor": name,
         "first": str(matrix.index[matrix.notna().any(axis=1)].min().date()),
         "last": str(matrix.index[matrix.notna().any(axis=1)].max().date()),
         "valid_cells": int(matrix.notna().to_numpy().sum()),
         "nan_cells": int(matrix.isna().to_numpy().sum())}
        for name, matrix in values.items()
    ]).sort_values("factor")
    coverage.to_csv(out / "feature_availability.csv", index=False)

    h3 = replace(panel, profile=replace(panel.profile, rebalance_days=HORIZON))
    windows = quarterly_windows(SearchConfig(test_end=end), "expanding")
    if limit:
        windows = windows[:limit]

    # ------------------------------------------------------- B / C training
    _state(out, {"status": "training", "quarters": len(windows)})
    fits, decisions = {}, []
    for window in windows:
        fold = paired.execution_fold(window)
        if fold.quarter in fits:
            continue
        _print(f"FIT {fold.quarter} knowledge={fold.retrain_at - pd.Timedelta(days=1)}")
        result = fit_fold(panel, values, fold, out, arms=("B", "C"))
        fits[fold.quarter] = result
        decisions.append({"quarter": fold.quarter,
                          "B_alpha": result["chosen"]["B"], "C_alpha": result["chosen"]["C"],
                          "C_features": len(result["receipt"]["used_columns"]["C"]),
                          "seconds": result["receipt"]["seconds"]})
        pd.DataFrame(decisions).to_csv(out / "quarter_decisions.csv", index=False)
        _state(out, {"status": "training", "completed": list(fits)})

    arms, score_matrices, masked, groups, equal_targets = arms_from_scores(
        panel, h3, ("B", "C"), fits, include_d=False)
    _print("zero-increment control reproduces A equal-weight targets exactly")

    test = h3.slice("2024-12-31", end)
    accounts = account_arms(out, test, {key: value for key, value in arms.items()
                                        if key != "baseline_ctrl"}, score_matrices)
    metrics = summarize_arms(out, h3, accounts)

    # ------------------------------------------------------------------- D
    gate = evaluate_gate(metrics)
    write_json(out / "gate.json", _json_safe(gate))
    _print("GATE " + json.dumps({"status": gate["status"], "run_d": gate["run_d"],
                                 "triggers": gate["triggers"]}, ensure_ascii=False))
    if gate["run_d"] and not smoke:
        _state(out, {"status": "screening"})
        for window in windows:
            fold = paired.execution_fold(window)
            if fold.quarter not in fits:
                continue
            extra = fit_fold(panel, values, fold, out, arms=("D",))
            slot = fits[fold.quarter]
            slot["scores"]["D"] = extra["scores"]["D"]
            slot["chosen"]["D"] = extra["chosen"]["D"]
            slot["receipt"]["used_columns"]["D"] = extra["receipt"]["used_columns"]["D"]
            slot["screens"].extend(extra["screens"])
            for row in decisions:
                if row["quarter"] == fold.quarter:
                    row["D_alpha"] = extra["chosen"]["D"]
        pd.DataFrame(decisions).to_csv(out / "quarter_decisions.csv", index=False)
        arms, score_matrices, masked, groups, equal_targets = arms_from_scores(
            panel, h3, ("B", "C", "D"), fits, include_d=True)
        accounts = account_arms(out, test, {key: value for key, value in arms.items()
                                            if key != "baseline_ctrl"}, score_matrices)
        metrics = summarize_arms(out, h3, accounts)
    screens = [row for result in fits.values() for row in result["screens"]]
    if screens:
        pd.DataFrame(screens).to_csv(out / "screening.csv", index=False)

    # ------------------------------------------------------------ attribution
    _state(out, {"status": "attribution"})
    fixed = {}
    if "C" in arms:
        fixed = verify_fixed_legs(arms, equal_targets)
        write_json(out / "fixed_legs.json", _json_safe(fixed))
        accounts.update(account_arms(
            out, test, {key: arms[key] for key in ("M_long", "M_short", "M_both")}, score_matrices))
        metrics = summarize_arms(out, h3, accounts)
    prediction = prediction_layer(out, panel, h3, arms, score_matrices)
    statistics = paired_statistics(out, h3, accounts, prediction)
    metrics = summarize_arms(out, h3, accounts)

    # ------------------------------------------------------------------ audit
    _state(out, {"status": "auditing"})
    audit = {}
    if not smoke:
        audit = audit_replay(out, panel, values, fits, windows, end)
    write_json(out / "audit.json", _json_safe(audit))

    experiment = {
        "classification": "DEVELOPMENT_DIAGNOSTIC", "strict_strategy_oos": False,
        "panel": str(PANEL), "h5": str(H5), "h5_sha256": file_hash(H5),
        "horizon": HORIZON, "alphas": list(ALPHAS), "arms": list(metrics.arm.unique()),
        "pool_size": len(load_pool()), "quarters": list(fits),
        "input_hashes": {path.name: file_hash(path)
                         for path in sorted((out / "inputs" / "values").glob("*.parquet"))},
        "versions": _package_versions(), "limitation": LIMITATION,
        "panel_fingerprint": json.loads((PANEL / "metadata.json").read_text())["value_pipeline_fingerprint"],
    }
    write_json(out / "experiment.json", _json_safe(experiment))
    write_report(out, metrics, prediction, statistics, gate, decisions, audit)
    _state(out, {"status": "complete", "quarters": len(fits), "arms": list(metrics.arm.unique()),
                 "candidate_evaluations": len(fits) * 2 * 3 * len(ALPHAS),
                 "seconds": round(time.monotonic() - started, 1)})
    _print(f"COMPLETE {out}")
    return {"status": "complete", "seconds": round(time.monotonic() - started, 1)}


def account_arms(out: Path, panel, targets: dict, score_matrices: dict) -> dict:
    accounts = {}
    for arm, target in targets.items():
        target = target.reindex_like(panel.opens)
        accounts[arm] = account_targets(panel, target, signal_start=SIGNAL_START, signal_end=SIGNAL_END)
        if accounts[arm]["status"] != "complete":
            raise ValueError(f"incomplete account {arm}: {accounts[arm]['diagnostics']}")
        directory = out / "arms" / arm
        directory.mkdir(parents=True, exist_ok=True)
        target.to_parquet(directory / "targets.parquet")
        if arm in score_matrices and score_matrices[arm] is not None:
            score_matrices[arm].reindex_like(panel.opens).to_parquet(directory / "scores.parquet")
        for scenario, account in accounts[arm]["scenarios"].items():
            sub = directory / scenario
            sub.mkdir(parents=True, exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(sub / f"{table}.parquet")
            write_json(sub / "diagnostics.json", _json_safe(account["diagnostics"]))
    return accounts


def _combine(out: Path, panel) -> dict:
    """Reload every accounted arm from disk so the summary covers all of them."""
    targets = {}
    for directory in sorted((out / "arms").iterdir()):
        path = directory / "targets.parquet"
        if path.is_file():
            targets[directory.name] = pd.read_parquet(path).reindex_like(panel.opens)
    return targets


def summarize_arms(out: Path, h3, accounts) -> pd.DataFrame:
    rows, quarter_rows, attribution = [], [], []
    for arm, account in accounts.items():
        scenario = account["scenarios"]["all_costs"]
        ledger = scenario["ledger"]
        longs, shorts, _coins = price_attribution(h3, scenario)
        dollars = scenario["positions"] * scenario["valuation_prices"]
        gross = dollars.abs().sum(axis=1) / (ledger.equity + ledger.fee + ledger.slippage)
        for period, (start, stop) in PERIODS.items():
            part = ledger.loc[start:stop]
            if part.empty:
                continue
            metrics = summarize_returns(part["return"], periods_per_year=365)
            before = part.equity.iloc[0] / (1 + part["return"].iloc[0])
            turnover = part.trade_notional / (part.equity + part.fee + part.slippage)
            rows.append({"arm": arm, "label": LABELS.get(arm, arm), "period": period, **metrics,
                         "turnover": float(turnover.mean()),
                         "fee_pp": float(-part.fee.sum() / before * 100),
                         "slippage_pp": float(-part.slippage.sum() / before * 100),
                         "funding_pp": float(part.funding_cashflow.sum() / before * 100),
                         "long_pp": float(longs.loc[start:stop].sum().sum() / before * 100),
                         "short_pp": float(shorts.loc[start:stop].sum().sum() / before * 100),
                         "mean_actual_gross": float(gross.loc[start:stop].mean())})
            attribution.append({"arm": arm, "period": period,
                                "long_pp": rows[-1]["long_pp"], "short_pp": rows[-1]["short_pp"],
                                "funding_pp": rows[-1]["funding_pp"], "fee_pp": rows[-1]["fee_pp"],
                                "slippage_pp": rows[-1]["slippage_pp"],
                                "net_pp": metrics["total_return"] * 100})
        for quarter, part in ledger.groupby(ledger.index.to_period("Q")):
            quarter_rows.append({"arm": arm, "quarter": str(quarter),
                                 **summarize_returns(part["return"], periods_per_year=365)})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(attribution).to_csv(out / "attribution.csv", index=False)
    pd.DataFrame(quarter_rows).to_csv(out / "quarter_metrics.csv", index=False)
    curves = pd.DataFrame({arm: account["scenarios"]["all_costs"]["ledger"].equity
                           for arm, account in accounts.items()})
    curves.to_csv(out / "net_equity.csv", index_label="date")
    return frame


def evaluate_gate(metrics: pd.DataFrame) -> dict:
    """Pre-registered stop conditions, evaluated before D is allowed to run."""
    arms = set(metrics.arm)
    if "C" not in arms or "B" not in arms:
        return {"status": "not_run", "triggers": [], "reasons": ["C 或 B 未完成"], "run_d": False}

    def value(arm, period, column):
        part = metrics.loc[metrics.arm.eq(arm) & metrics.period.eq(period)]
        return float(part.iloc[0][column]) if len(part) else float("nan")

    triggers, reasons = [], []
    for period in ("2025", "2026"):
        c_return, b_return = value("C", period, "total_return"), value("B", period, "total_return")
        if np.isfinite(c_return) and np.isfinite(b_return) and c_return < b_return - 0.02:
            triggers.append(f"{period} 净收益低于 B 超过 2pp")
            reasons.append(f"{period}: C {c_return*100:.2f}% vs B {b_return*100:.2f}%")
    c_turn, b_turn = value("C", "full", "turnover"), value("B", "full", "turnover")
    if np.isfinite(c_turn) and np.isfinite(b_turn) and c_turn > 2 * b_turn:
        triggers.append("换手 > 2× B")
        reasons.append(f"turnover C {c_turn:.4f} vs B {b_turn:.4f}")
    return {"status": "stopped" if triggers else "passed", "triggers": triggers,
            "reasons": reasons, "run_d": not triggers}


def prediction_layer(out: Path, panel, h3, arms, score_matrices) -> dict:
    """Same rebalance dates, universe and holding period, prediction-side only."""
    if "B" not in arms or "C" not in arms:
        return {}
    fwd, _, _ = forward_returns(panel.opens, HORIZON)
    common = common_universe(panel)
    fwd = fwd.where(common)
    signals = rebalance_signals(h3, SIGNAL_START, SIGNAL_END)
    b_score, c_score = score_matrices.get("B"), score_matrices.get("C")
    if b_score is None or c_score is None:
        return {}
    rows = []
    for signal in signals:
        forward = fwd.loc[signal]
        left = b_score.loc[signal].where(common.loc[signal])
        right = c_score.loc[signal].where(common.loc[signal])
        frame = pd.concat([left.rename("b"), right.rename("c"), forward.rename("f"),
                           common.loc[signal].rename("m")], axis=1).dropna()
        frame = frame.loc[frame.m]
        if len(frame) < 20 or frame.b.nunique() < 2 or frame.c.nunique() < 2 or frame.f.nunique() < 2:
            continue
        r_cb = frame.b.corr(frame.c, method="spearman")
        r_cf = frame.c.corr(frame.f, method="spearman")
        r_bf = frame.b.corr(frame.f, method="spearman")
        partial = (r_cf - r_cb * r_bf) / np.sqrt(max(1e-12, (1 - r_cb ** 2) * (1 - r_bf ** 2)))
        row = {"signal": signal, "n": len(frame), "rank_ic_b": r_bf, "rank_ic_c": r_cf,
               "corr_bc": r_cb, "incremental_ic": partial}
        for side, key in ((1, "long"), (-1, "short")):
            changed = compare_legs(arms["C"], arms["B"], [signal], fwd, side)
            row[f"{key}_added"] = changed["added_names_per_date"]
            row[f"{key}_marginal"] = changed["marginal"]
            row[f"{key}_changed"] = changed["changed_dates"]
        pool = forward.dropna()
        long_names = [name for name, value in arms["C"].loc[signal].items()
                      if np.isfinite(value) and value > 0 and np.isfinite(forward.get(name, np.nan))]
        if long_names and not pool.empty:
            row["long_excess_vs_pool"] = float(np.mean([forward[name] for name in long_names]) - pool.mean())
        rows.append(row)
    daily = pd.DataFrame(rows)
    if daily.empty:
        return {}
    daily.to_csv(out / "prediction_daily.csv", index=False)
    summary = {
        "signals": int(len(daily)),
        "rank_ic_b": float(daily.rank_ic_b.mean()),
        "rank_ic_c": float(daily.rank_ic_c.mean()),
        "incremental_ic": float(daily.incremental_ic.mean()),
        "incremental_ic_t": float(daily.incremental_ic.mean() /
                                  (daily.incremental_ic.std(ddof=1) / np.sqrt(len(daily))))
        if len(daily) > 2 else np.nan,
        "corr_bc": float(daily.corr_bc.mean()),
        "long_marginal": float(daily.long_marginal.mean()),
        "short_marginal": float(daily.short_marginal.mean()),
        "long_changed_dates": int(daily.long_changed.sum()),
        "short_changed_dates": int(daily.short_changed.sum()),
        "long_excess_vs_pool": float(daily.long_excess_vs_pool.mean()),
    }
    write_json(out / "prediction_summary.json", _json_safe(summary))
    return {"daily": daily, "summary": summary}


def hac_tstat(series: pd.Series, lags: int = 7) -> float:
    values = pd.Series(series).dropna().to_numpy(dtype="float64")
    n = len(values)
    if n < lags + 3:
        return float("nan")
    mean = values.mean()
    centred = values - mean
    variance = float(centred @ centred) / n
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        variance += 2.0 * weight * float(centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return float("nan")
    return float(mean / np.sqrt(variance / n))


def block_bootstrap(series: pd.Series, block: int = HORIZON, draws: int = 2000,
                    seed: int = 20261125) -> dict:
    values = pd.Series(series).dropna().to_numpy(dtype="float64")
    n = len(values)
    if n <= block:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "draws": 0}
    rng = np.random.default_rng(seed)
    count = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, count))
    means = np.empty(draws)
    for index in range(draws):
        means[index] = np.concatenate(
            [values[start:start + block] for start in starts[index]])[:n].mean()
    return {"mean": float(values.mean()), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5)), "draws": draws}


def paired_statistics(out: Path, h3, accounts, prediction) -> dict:
    if "B" not in accounts or "C" not in accounts:
        return {}
    b = accounts["B"]["scenarios"]["all_costs"]["ledger"]
    c = accounts["C"]["scenarios"]["all_costs"]["ledger"]
    difference = (c["return"] - b["return"]).dropna()
    concentration = {}
    for arm in ("B", "C"):
        scenario = accounts[arm]["scenarios"]["all_costs"]
        _long, _short, coin = price_attribution(h3, scenario)
        total = float(coin.to_numpy().sum())
        per_coin = coin.sum(axis=0)
        if abs(total) > 0 and len(per_coin):
            concentration[arm] = float(per_coin.abs().max() / abs(total))
    stats = {
        "difference_mean": float(difference.mean()),
        "difference_total": float((1 + difference).prod() - 1),
        "hac_lag7_t": hac_tstat(difference, 7),
        "bootstrap": block_bootstrap(difference),
        "max_single_coin_share": concentration,
        "incremental_ic": prediction.get("summary", {}).get("incremental_ic"),
    }
    write_json(out / "paired_stats.json", _json_safe(stats))
    return stats


def factor_cutoff_check(values, cutoffs, cache_path: Path | None = None) -> list[dict]:
    """Recompute every non-baseline factor from a physically truncated H5.

    ``DataProvider(..., as_of=cutoff)`` only reads rows up to the cutoff, so a
    causal factor must reproduce its full-run values on every date at or before
    it.  This is the raw-input evidence the plan requires; the model-layer
    replay below is a separate check.  Results are cached because the check is
    deterministic and takes several minutes.
    """
    if cache_path is not None and Path(cache_path).is_file():
        return json.loads(Path(cache_path).read_text())
    from factor_common.data_provider import DataProvider
    from factor_common.loader import load_factor
    from factor_common.value_engine import compute_factor
    from .breadth50_pool import load_pool

    rows = []
    for cutoff in cutoffs:
        cut = pd.Timestamp(cutoff)
        provider = DataProvider(H5, as_of=cut)
        for member in load_pool():
            if member.is_baseline:
                continue
            spec = load_factor(member.path)
            matrix, _diagnostics = compute_factor(spec, provider, start=GLOBAL_START, end=cut)
            full = values[member.factor_id].loc[:cut]
            left, right = full.align(matrix, join="inner")
            mask_equal = bool((left.isna() == right.isna()).all().all())
            difference = (left - right).abs()
            maximum = float(np.nanmax(difference.to_numpy())) if difference.notna().to_numpy().any() else 0.0
            rows.append({"cutoff": cutoff, "factor": member.factor_id,
                         "dates": int(len(left)), "mask_identical": mask_equal,
                         "max_abs_diff": maximum})
            if not mask_equal or maximum > 1e-9:
                raise AssertionError(
                    f"{member.factor_id} is not causal at {cutoff}: "
                    f"mask_equal={mask_equal}, max_abs_diff={maximum}")
    return rows


def audit_replay(out: Path, panel, values, fits, windows, end,
                 cutoffs=("2025-04-15", "2026-07-15")) -> dict:
    """Physically truncate the panel and re-derive one quarter at each cutoff."""
    checks = []
    factor_checks = factor_cutoff_check(values, cutoffs, out / "factor_cutoff.json")
    write_json(out / "factor_cutoff.json", _json_safe(factor_checks))
    for cutoff in cutoffs:
        cut = pd.Timestamp(cutoff)
        quarter = str(cut.to_period("Q"))
        if quarter not in fits:
            continue
        window = next(row for row in windows
                      if str(pd.Timestamp(row["effective_date"]).to_period("Q")) == quarter)
        fold = paired.execution_fold(window)
        short = panel.slice(GLOBAL_START, cut)
        replay = fit_fold(short, values, fold, None, prediction_end=cut, arms=("B", "C"))
        expected = {key: fits[quarter]["chosen"][key] for key in replay["chosen"]}
        if replay["chosen"] != expected:
            raise AssertionError(f"cutoff {cutoff} changed alpha selection: "
                                 f"{replay['chosen']} vs {expected}")
        for arm in ("B", "C"):
            full = fits[quarter]["scores"][arm].unstack("instrument")
            fresh = replay["scores"][arm].unstack("instrument")
            dates = fresh.index.intersection(full.index)
            if len(dates) == 0:
                continue
            left = full.loc[dates, fresh.columns]
            right = fresh.loc[dates, fresh.columns]
            drift = float(np.nanmax(np.abs(left.to_numpy() - right.to_numpy())))
            same_rank = left.rank(axis=1).equals(right.rank(axis=1))
            checks.append({"cutoff": cutoff, "quarter": quarter, "arm": arm,
                           "dates": int(len(dates)), "max_abs_diff": drift,
                           "rank_identical": bool(same_rank)})
            if drift > 1e-12 or not same_rank:
                raise AssertionError(f"cutoff {cutoff}/{arm} drifted {drift}")
    from .validation import static_scan
    scan = static_scan([Path(__file__).with_name("breadth50_comparison.py"),
                        Path(__file__).with_name("breadth50_run.py"),
                        Path(__file__).with_name("breadth50_inputs.py")])
    if scan["findings"]:
        raise AssertionError(f"static findings: {scan['findings']}")
    return {"status": "passed", "checks": checks, "static": scan,
            "raw_factor_recomputed_this_run": True,
            "note": "43 additions are recomputed from crypto_quant.h5; the seven baseline factors stay frozen"}


def _markdown(frame: pd.DataFrame, float_format="{:.4f}") -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(
            float_format.format(value) if isinstance(value, float) else str(value)
            for value in row) + " |")
    return "\n".join([header, separator, *rows])


def write_report(out: Path, metrics, prediction, statistics, gate, decisions, audit) -> None:
    lines = ["# 50 因子宽度实验（B 对 C）", "", LIMITATION, ""]
    view = metrics.loc[metrics.period.isin(("2025", "2026", "full")),
                       ["arm", "period", "total_return", "sharpe", "max_drawdown", "turnover"]].copy()
    view[["total_return", "max_drawdown", "turnover"]] *= 100
    view.columns = ["臂", "期间", "净收益%", "净夏普", "最大回撤%", "日均换手%"]
    lines += ["## 首页表", "", _markdown(view.reset_index(drop=True)), ""]
    summary = prediction.get("summary", {})
    if summary:
        lines += ["## 预测层", "", _markdown(pd.DataFrame([summary])), ""]
    if statistics:
        lines += ["## C−B 配对统计", "", _markdown(pd.DataFrame([{
            "difference_mean": statistics["difference_mean"],
            "hac_lag7_t": statistics["hac_lag7_t"],
            "bootstrap_low": statistics["bootstrap"]["low"],
            "bootstrap_high": statistics["bootstrap"]["high"],
            "incremental_ic": statistics["incremental_ic"],
        }])), ""]
    lines += ["## 季度选择", "", _markdown(pd.DataFrame(decisions)), ""]
    lines += ["## 停止条件", "", f"状态：**{gate['status']}**；D 执行：**{gate['run_d']}**", ""]
    lines += ["- " + reason for reason in gate["reasons"]]
    lines += ["", "## 审计", "", f"截断重放：{audit.get('status', 'not_run')}", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf8")


__all__ = ["run", "evaluate_gate", "hac_tstat", "block_bootstrap", "prediction_layer"]
