"""Non-GA increment pool test: selection, quarterly Ridge refit, mapping, accounting.

The pre-registered rule lives in the run directory's ``PLAN.md``.  This module
implements exactly that rule and nothing else:  seven-factor baseline untouched,
only the increment features replaced, ``lambda`` fixed at 0.25, no buffer.

Reproduction anchors asserted before any new number is reported:

* ``B`` must reproduce the saved ``ml_breadth50_20261125T0340Z/arms/B/scores.parquet``
  to 1e-12;
* ``lambda = 0`` must reproduce the seven-factor equal-weight targets exactly.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from factor_common.grouping import assign_groups
from factor_common.metrics import summarize_returns
from portfolio.fixed_artifacts import TABLES, write_json
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.main_walkforward import read_panel
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows

from ML_factor_mining import comparison as paired
from ML_factor_mining.artifacts import _json_safe, _package_versions
from ML_factor_mining.breadth50_comparison import (
    ALPHAS, HORIZON, N_GROUPS, PANEL, WEIGHTS, FixedFeatures, _inner_metrics,
    date_mask, experiment_config, extend_features, fit_model_ridge, subset,
)
from ML_factor_mining.breadth50_inputs import H5, load_frozen_panel
from ML_factor_mining.breadth50_mapping import map_targets
from ML_factor_mining.comparison import execution_fold
from ML_factor_mining.nonga_pool import (
    BASELINE, LAMBDA, allocate_quota, candidates, select_pool,
)
from ML_factor_mining.pair_diagnostics import rebalance_signals
from ML_factor_mining.residual_comparison import baseline_scores, forward_returns
from ML_factor_mining.robust_comparison import validation_windows
from ML_factor_mining.targets import build_targets

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/portfolio/ml_breadth50_20261125T0340Z"
GLOBAL_START = pd.Timestamp("2024-01-01")
END = "2026-10-02"
SIGNAL_START = "2024-12-31"
SIGNAL_END = "2026-09-30"
SEED = 20261125
BOOTSTRAP_BLOCK = HORIZON
BOOTSTRAP_DRAWS = 2000
SIGN_OFFSET = pd.Timedelta(days=3)
LIMITATION = (
    "DEVELOPMENT_DIAGNOSTIC：2025/2026 已被多轮研究反复查看，不是未见样本外。"
    "本轮的选池规则只用 ≤2024-12-31 的数据，但币池、分组、槽位与七个基线因子均继承自原实验，"
    "基线自身的选池历史无法在本轮内部消除。"
    "所有臂共用冻结 2024-2026 日频面板、h=3 调仓日历（锚点 2024-01-01）、五分组、"
    "总名义敞口 50%、单币 5%、次日 open 执行、单边手续费 5bp、单边滑点 10bp、实际资金费；"
    "2026-10-02 开盘清仓并保留终止成本，365 天年化、无风险利率 0。"
)
PERIODS = {"2025": ("2025-01-01", "2025-12-31"),
           "2026": ("2026-01-01", END),
           "full": ("2025-01-01", END)}
COMPLETE_QUARTERS = ("2025Q1", "2025Q2", "2025Q3", "2025Q4",
                     "2026Q1", "2026Q2", "2026Q3")
ORDER = ("A_equal", "B_lam025", "C_new_lam025", "C_hist_lam050")
LABELS = {
    "A_equal": "A 七因子等权（h=3 同频）",
    "B_lam025": "B 七因子 Ridge λ=0.25",
    "C_new_lam025": "C_new 非GA增量池 λ=0.25（主实验）",
    "C_hist_lam050": "C 原50因子池 λ=0.50（历史对照）",
}


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_files() -> list[Path]:
    return [ROOT / "ML_factor_mining" / "nonga_pool.py",
            ROOT / "ML_factor_mining" / "nonga_pool_run.py",
            ROOT / "ML_factor_mining" / "breadth50_mapping.py",
            ROOT / "ML_factor_mining" / "breadth50_comparison.py",
            ROOT / "ML_factor_mining" / "residual_targets.py",
            ROOT / "portfolio" / "walkforward.py",
            ROOT / "factor_common" / "grouping.py",
            ROOT / "scripts" / "run_ml_nonga_pool.py"]


def _state(out: Path, payload: dict) -> None:
    write_json(out / "state.json",
               {**payload, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def _print(message: str) -> None:
    print(message, flush=True)


# ------------------------------------------------------------------ candidate values

def compute_candidates(out: Path, rows: pd.DataFrame, *, end: str = END):
    """Recompute every candidate from h5 on the frozen runtime; cache under ``out``.

    The cached ``data/factor_results`` parquets drift from a from-h5 recompute, so
    selection and modelling must not mix sources.  Values are recomputed once and
    reused across reruns of the same directory.
    """
    from factor_common.data_provider import DataProvider
    from factor_common.loader import load_factor
    from factor_common.value_engine import compute_factor

    values_dir = out / "inputs" / "values"
    values_dir.mkdir(parents=True, exist_ok=True)
    panel = load_frozen_panel()
    provider = DataProvider(H5)
    values, receipts, failures = {}, [], []
    for row in rows.itertuples(index=False):
        name = row.factor_id
        path = values_dir / f"{name}.parquet"
        if path.is_file():
            values[name] = pd.read_parquet(path).reindex(index=panel.opens.index,
                                                         columns=panel.opens.columns)
            receipts.append({"factor": name, "method": "reused", "family": row.family})
            continue
        started = time.monotonic()
        try:
            spec = load_factor(str(ROOT / "factor_analyse" / row.source_path))
            matrix, diagnostics = compute_factor(spec, provider, start=GLOBAL_START,
                                                 end=pd.Timestamp(end))
        except Exception as error:  # noqa: BLE001 - recorded, never silently dropped
            failures.append({"factor_id": name, "family": row.family,
                             "error": f"{type(error).__name__}: {error}"})
            _print(f"FAILED {name}: {type(error).__name__}")
            continue
        matrix = matrix.reindex(index=panel.opens.index, columns=panel.opens.columns)
        matrix.to_parquet(path)
        values[name] = matrix
        receipts.append({"factor": name, "method": "h5_recomputed", "family": row.family,
                         "source_path": row.source_path,
                         "source_sha256": spec.source_sha256,
                         "setting": _json_safe(dict(spec.setting)),
                         "valid_cells": int(matrix.notna().to_numpy().sum()),
                         "seconds": round(time.monotonic() - started, 2)})
        _print(f"FEATURE {name}: {int(matrix.notna().to_numpy().sum())} "
              f"({time.monotonic() - started:.1f}s)")
    write_json(out / "inputs" / "feature_receipts.json", _json_safe(receipts))
    if failures:
        pd.DataFrame(failures).to_csv(out / "compute_failures.csv", index=False)
    return values, receipts, failures


# ------------------------------------------------------------------ model fitting

def fit_fold_pool(panel, values, fold, names, trial_sets, directory=None,
                  prediction_end=None):
    """One quarter of Ridge training, with the trial feature sets injected.

    Identical to ``breadth50_comparison.fit_fold`` apart from ``trial_sets`` and
    the absence of the D screening arm.  Reproducing the saved B scores bit for
    bit is the contract that proves the copy is faithful.
    """
    config = experiment_config()
    known = fold.retrain_at - pd.Timedelta(days=1)
    history = panel.slice(GLOBAL_START, known)
    frame, common = extend_features(history, values, names)
    targets = build_targets(history.opens, common, config).reindex(frame.index)
    axis = pd.DatetimeIndex(frame.index.get_level_values("date").unique()).sort_values()
    records, fitted = [], {}
    started = time.monotonic()
    windows = validation_windows(fold, True)
    for arm, columns in trial_sets.items():
        for number, window in enumerate(windows):
            fit_dates = axis[date_mask(axis, GLOBAL_START, window.stop_start)]
            score_dates = axis[date_mask(axis, window.score_start, window.end_exclusive)]
            if len(fit_dates) < 60 or len(score_dates) < 20:
                raise ValueError(f"insufficient {fold.quarter}/{arm}/window{number}")
            base_fit = subset(frame, fit_dates)
            base_score = subset(frame, score_dates)
            X_fit = FixedFeatures(columns, arm).transform(base_fit)[0]
            X_score = FixedFeatures(columns, arm).transform(base_score)[0]
            y_fit = targets.loc[X_fit.index, "target"]
            keep = y_fit.notna().to_numpy()
            if not keep.any():
                raise ValueError(f"no supervised rows in {fold.quarter}/{arm}/window{number}")
            for alpha in ALPHAS:
                model = fit_model_ridge(alpha, X_fit.loc[keep], y_fit.loc[keep])
                score = pd.Series(model.predict(X_score), index=X_score.index)
                ic = _inner_metrics(score.to_frame("prediction"), targets.loc[X_score.index],
                                    None, window, panel)
                records.append({"arm": arm, "quarter": fold.quarter, "window": number,
                                "alpha": alpha, "rank_ic": ic,
                                "fit_dates": len(fit_dates), "score_dates": len(score_dates),
                                "features": X_fit.shape[1]})
    table = pd.DataFrame(records)
    chosen = {}
    for arm in trial_sets:
        part = table.loc[table.arm.eq(arm) & np.isfinite(table.rank_ic)]
        if part.empty:
            raise ValueError(f"no finite validation evidence for {arm}")
        summary = part.groupby("alpha").agg(rank_ic=("rank_ic", "mean"),
                                            worst=("rank_ic", "min"),
                                            windows=("rank_ic", "size")).reset_index()
        summary = summary.loc[summary.windows.eq(len(windows))]
        summary = summary.sort_values(["rank_ic", "worst", "alpha"],
                                      ascending=[False, False, True], kind="stable")
        chosen[arm] = float(summary.iloc[0].alpha)

    mature = axis[date_mask(axis, GLOBAL_START, known)]
    X_mature = subset(frame, mature)
    y_mature = targets.loc[X_mature.index, "target"]
    stop = (min(fold.prediction_end, pd.Timestamp(prediction_end))
            if prediction_end is not None else fold.prediction_end)
    predict_frame, _ = extend_features(panel.slice(fold.retrain_at, stop), values, names)
    predict_frame = predict_frame.reindex(columns=frame.columns)
    final, reloaded, used = {}, {}, {}
    for arm, columns in trial_sets.items():
        X_ref = FixedFeatures(columns, arm).transform(X_mature)[0]
        X_pred = FixedFeatures(columns, arm).transform(predict_frame)[0]
        keep = y_mature.notna().to_numpy()
        model = fit_model_ridge(chosen[arm], X_ref.loc[keep], y_mature.loc[keep])
        predictions = pd.Series(model.predict(X_pred), index=X_pred.index, name="factor")
        final[arm] = predictions
        used[arm] = list(X_pred.columns)
        if directory is not None:
            from ML_factor_mining.models import load_model, save_model
            dest = Path(directory) / "models" / fold.quarter / arm
            dest.mkdir(parents=True, exist_ok=True)
            save_model(model, dest)
            again = pd.Series(load_model(dest).predict(X_pred), index=X_pred.index)
            drift = float(np.nanmax(np.abs(again.to_numpy() - predictions.to_numpy())))
            if drift > 1e-12:
                raise AssertionError(f"{fold.quarter}/{arm} reload drift {drift}")
            reloaded[arm] = drift

    if directory is not None:
        dest = Path(directory) / "models" / fold.quarter
        dest.mkdir(parents=True, exist_ok=True)
        receipt = _json_safe({
            "quarter": fold.quarter, "knowledge_end": known,
            "effective_date": fold.retrain_at + pd.Timedelta(days=1),
            "history_start": GLOBAL_START, "chosen_alpha": chosen,
            "windows": len(windows), "used_columns": used,
            "records": records, "reload_max_abs_diff": reloaded,
            "max_label_exit": str(pd.Timestamp(targets.loc[X_mature.index, "exit_date"].max()).date()),
            "seconds": time.monotonic() - started,
        })
        write_json(dest / "audit.json", receipt)
        table.to_parquet(dest / "candidates.parquet")
        for arm, prediction in final.items():
            prediction.rename("score").reset_index().to_parquet(dest / f"{arm}_predictions.parquet")
    return {"records": table, "chosen": chosen, "scores": final, "used": used}


def build_score_matrix(panel, fits, arm) -> pd.DataFrame:
    matrix = pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
    for result in fits.values():
        values = result["scores"][arm].unstack("instrument")
        matrix.loc[values.index, values.columns] = values.values
    return matrix


# ------------------------------------------------------------------ accounting

def account_all(out: Path, panel, h3, targets, scores) -> dict:
    accounts = {}
    for arm, target in targets.items():
        target = target.reindex_like(panel.opens)
        account = account_targets(h3, target, signal_start=SIGNAL_START, signal_end=SIGNAL_END)
        if account["status"] != "complete":
            raise ValueError(f"incomplete account {arm}: {account['diagnostics']}")
        directory = out / "arms" / arm
        directory.mkdir(parents=True, exist_ok=True)
        target.to_parquet(directory / "targets.parquet")
        if scores.get(arm) is not None:
            scores[arm].reindex_like(panel.opens).to_parquet(directory / "scores.parquet")
        for scenario, payload in account["scenarios"].items():
            sub = directory / scenario
            sub.mkdir(parents=True, exist_ok=True)
            for table in TABLES:
                payload[table].to_parquet(sub / f"{table}.parquet")
            write_json(sub / "diagnostics.json", _json_safe(payload["diagnostics"]))
        accounts[arm] = account
    return accounts


def summarize(out: Path, h3, accounts) -> pd.DataFrame:
    rows, quarter_rows, attribution = [], [], []
    for arm, account in accounts.items():
        scenario = account["scenarios"]["all_costs"]
        ledger = scenario["ledger"]
        longs, shorts, _coin = price_attribution(h3, scenario)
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
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(attribution).to_csv(out / "attribution.csv", index=False)
    quarter_metrics = pd.DataFrame(quarter_rows)
    quarter_metrics.to_csv(out / "quarter_metrics.csv", index=False)
    pd.DataFrame({arm: account["scenarios"]["all_costs"]["ledger"].equity
                  for arm, account in accounts.items()}).to_csv(out / "net_equity.csv",
                                                               index_label="date")
    return metrics, quarter_metrics


# ------------------------------------------------------------------ statistics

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


def block_bootstrap(series: pd.Series, block: int = BOOTSTRAP_BLOCK,
                    draws: int = BOOTSTRAP_DRAWS, seed: int = SEED) -> dict:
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


def paired_block(out: Path, h3, accounts, left: str, right: str) -> dict:
    (Path(out) / "paired").mkdir(parents=True, exist_ok=True)
    a = accounts[left]["scenarios"]["all_costs"]["ledger"]["return"]
    b = accounts[right]["scenarios"]["all_costs"]["ledger"]["return"]
    difference = (a - b).dropna()
    concentration = {}
    for arm in (left, right):
        scenario = accounts[arm]["scenarios"]["all_costs"]
        _long, _short, coin = price_attribution(h3, scenario)
        total = float(coin.to_numpy().sum())
        per_coin = coin.sum(axis=0)
        if abs(total) > 0 and len(per_coin):
            concentration[arm] = float(per_coin.abs().max() / abs(total))
    quarters = difference.index.to_period("Q")
    contributions = difference.groupby(quarters).apply(
        lambda part: float((1 + part).prod() - 1) * 100)
    leave_one_out = {str(quarter): float((1 + difference.loc[quarters != quarter]).prod() - 1) * 100
                     for quarter in sorted(contributions.index.unique())}
    full_pct = float((1 + difference).prod() - 1) * 100
    best = contributions.idxmax()
    flipped = bool(np.sign(leave_one_out[str(best)]) != np.sign(full_pct))
    stats = {
        "left": left, "right": right,
        "difference_mean": float(difference.mean()),
        "difference_total": float((1 + difference).prod() - 1) * 100,
        "hac_lag7_t": hac_tstat(difference, 7),
        "bootstrap": block_bootstrap(difference),
        "max_single_coin_share": concentration,
        "leave_one_out_total_pct": leave_one_out,
        "sign_flips_without_best_quarter": flipped,
    }
    write_json(out / "paired" / f"{left}__vs__{right}.json", _json_safe(stats))
    return stats


def incremental_ic(panel, h3, targets, scores) -> dict:
    """Partial RankIC of the C_new score against h=3 returns, controlling for B."""
    fwd, _, _ = forward_returns(panel.opens, HORIZON)
    common = common_universe(panel)
    fwd = fwd.where(common)
    signals = rebalance_signals(h3, SIGNAL_START, SIGNAL_END)
    rows = []
    for signal in signals:
        forward = fwd.loc[signal]
        left = scores["B_lam025"].loc[signal].where(common.loc[signal])
        right = scores["C_new_lam025"].loc[signal].where(common.loc[signal])
        frame = pd.concat([left.rename("b"), right.rename("c"), forward.rename("f"),
                           common.loc[signal].rename("m")], axis=1).dropna()
        frame = frame.loc[frame.m]
        if len(frame) < 20 or frame.b.nunique() < 2 or frame.c.nunique() < 2 or frame.f.nunique() < 2:
            continue
        r_cb = frame.b.corr(frame.c, method="spearman")
        r_cf = frame.c.corr(frame.f, method="spearman")
        r_bf = frame.b.corr(frame.f, method="spearman")
        partial = (r_cf - r_cb * r_bf) / np.sqrt(max(1e-12, (1 - r_cb ** 2) * (1 - r_bf ** 2)))
        rows.append({"signal": signal, "quarter": str(signal.to_period("Q")),
                     "n": len(frame), "rank_ic_b": r_bf, "rank_ic_c": r_cf,
                     "corr_bc": r_cb, "incremental_ic": partial})
    daily = pd.DataFrame(rows)
    if daily.empty:
        return {}
    series = daily.incremental_ic.dropna()
    summary = {
        "signals": int(len(daily)),
        "rank_ic_b": float(daily.rank_ic_b.mean()),
        "rank_ic_c": float(daily.rank_ic_c.mean()),
        "incremental_ic": float(series.mean()),
        "incremental_ic_t": float(series.mean() / (series.std(ddof=1) / np.sqrt(len(series))))
        if len(series) > 2 else float("nan"),
        "hac_lag7_t": hac_tstat(series, 7),
        "corr_bc": float(daily.corr_bc.mean()),
        "positive_quarters": int((daily.groupby("quarter").incremental_ic.mean() > 0).sum()),
        "quarters": int(daily.quarter.nunique()),
        "by_quarter": daily.groupby("quarter").incremental_ic.mean().to_dict(),
    }
    return {"daily": daily, "summary": summary}


def quarter_deltas(quarter_metrics: pd.DataFrame, left: str, right: str) -> pd.Series:
    """Per-quarter net-return difference, restricted to the seven complete quarters."""
    pivot = quarter_metrics.pivot_table(index="quarter", columns="arm", values="total_return")
    if left not in pivot.columns or right not in pivot.columns:
        return pd.Series(dtype="float64")
    delta = (pivot[left] - pivot[right]).reindex(list(COMPLETE_QUARTERS)).dropna()
    return delta


# ------------------------------------------------------------------ report helpers

def _markdown(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    lines = [header, separator]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(float_format.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _metric(metrics, arm, period, column):
    part = metrics.loc[metrics.arm.eq(arm) & metrics.period.eq(period)]
    return float(part.iloc[0][column]) if len(part) else float("nan")


# ------------------------------------------------------------------ orchestration

def run(out: Path, *, force: bool = False) -> dict:
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    if state_path.exists() and not force:
        previous = json.loads(state_path.read_text())
        if previous.get("status") == "complete":
            _print(f"already complete: {out}")
            return previous
    started = time.monotonic()

    _state(out, {"status": "inputs"})
    manifest = {
        "classification": "DEVELOPMENT_DIAGNOSTIC", "lambda": LAMBDA, "delta": 0.0,
        "horizon": HORIZON, "n_additions": None, "panel": str(PANEL), "h5": str(H5),
        "h5_sha256": file_hash(H5),
        "panel_fingerprint": json.loads((PANEL / "metadata.json").read_text())["value_pipeline_fingerprint"],
        "code_hashes": {str(path): file_hash(path) for path in code_files()},
        "versions": _package_versions(), "limitation": LIMITATION,
    }

    panel = load_frozen_panel()
    h3 = replace(panel, profile=replace(panel.profile, rebalance_days=HORIZON))
    universe = common_universe(panel)

    candidate_rows = candidates()
    _print(f"candidates: {len(candidate_rows)}")
    values, _receipts, failures = compute_candidates(out, candidate_rows)
    _print(f"computed: {len(values)}, failed: {len(failures)}")

    # ------------------------------------------------------------- selection
    _state(out, {"status": "selecting"})
    candidates_frame = candidate_rows.loc[candidate_rows.factor_id.isin(values)]
    selected, rejected = select_pool(values, panel.opens, universe, candidates_frame)
    selected.assign(strategy="non_ga_increment").to_csv(out / "selected_pool.csv", index=False)
    rejected.to_csv(out / "selection_rejected.csv", index=False)
    manifest["n_additions"] = int(len(selected))
    manifest["selected"] = selected.factor_id.tolist()
    eligible_family = pd.concat([
        selected[["factor_id", "family"]],
        rejected.loc[rejected.status.eq("ok"), ["factor_id", "family"]],
    ])
    manifest["quota"] = allocate_quota(
        eligible_family.family.value_counts().to_dict(), int(len(selected)))
    manifest["selected_family"] = selected.family.value_counts().to_dict()
    manifest["compute_failures"] = [row["factor_id"] for row in failures]
    write_json(out / "experiment.json", _json_safe(manifest))
    _print("selected: " + ", ".join(selected.family.value_counts().astype(str)))

    directed = {}
    for row in selected.itertuples(index=False):
        directed[row.factor_id] = values[row.factor_id] * float(row.direction)

    # ------------------------------------------------------------- training
    _state(out, {"status": "training"})
    names = list(BASELINE) + list(selected.factor_id)
    trial_sets = {"B": list(BASELINE), "C_new": names}
    windows = quarterly_windows(SearchConfig(test_end=END), "expanding")
    fits, decisions = {}, []
    for window in windows:
        fold = execution_fold(window)
        if fold.quarter in fits:
            continue
        _print(f"FIT {fold.quarter} knowledge={fold.retrain_at - pd.Timedelta(days=1)}")
        result = fit_fold_pool(panel, directed, fold, names, trial_sets, out)
        fits[fold.quarter] = result
        decisions.append({"quarter": fold.quarter, "B_alpha": result["chosen"]["B"],
                          "C_new_alpha": result["chosen"]["C_new"],
                          "C_new_features": len(result["used"]["C_new"])})
        pd.DataFrame(decisions).to_csv(out / "quarter_decisions.csv", index=False)
        _state(out, {"status": "training", "completed": list(fits)})

    # ------------------------------------------------- reproduction endpoint
    saved_b = pd.read_parquet(SOURCE / "arms" / "B" / "scores.parquet").reindex_like(panel.opens)
    rebuilt_b = build_score_matrix(panel, fits, "B")
    overlap = rebuilt_b.notna() & saved_b.notna()
    if not bool(overlap.to_numpy().any()):
        raise AssertionError("B rebuild has no overlapping cells with the saved scores")
    drift = float(np.nanmax(np.abs(rebuilt_b.where(overlap).to_numpy()
                                   - saved_b.where(overlap).to_numpy())))
    endpoints = {"B_rebuild_compared_cells": int(overlap.to_numpy().sum()),
                 "B_rebuild_max_abs_diff": drift,
                 "B_reproduced": bool(drift <= 1e-12)}
    write_json(out / "endpoints.json", endpoints)
    if drift > 1e-12:
        raise AssertionError(f"B did not reproduce the saved scores: {drift}")

    # ------------------------------------------------------------- mapping
    _state(out, {"status": "mapping"})
    scores, _weights = baseline_scores(panel)
    masked = {key: value.where(universe) for key, value in scores.items()}
    equal_targets = paired.score_targets(h3, masked["equal"])[0]
    groups, _diagnostics = assign_groups(masked["equal"], N_GROUPS)
    control = map_targets(equal_targets, masked["equal"], None, groups, lam=0.0)
    pd.testing.assert_frame_equal(control, equal_targets, check_exact=True)

    c_new_score = build_score_matrix(panel, fits, "C_new").where(universe)
    b_score = rebuilt_b.where(universe)
    targets = {
        "A_equal": equal_targets,
        "B_lam025": map_targets(equal_targets, masked["equal"], b_score, groups, lam=LAMBDA),
        "C_new_lam025": map_targets(equal_targets, masked["equal"], c_new_score, groups, lam=LAMBDA),
        "C_hist_lam050": pd.read_parquet(SOURCE / "arms" / "C" / "targets.parquet")
        .reindex_like(panel.opens),
    }
    score_map = {"A_equal": masked["equal"], "B_lam025": b_score,
                 "C_new_lam025": c_new_score, "C_hist_lam050": None}

    # ------------------------------------------------------------- accounting
    _state(out, {"status": "accounting"})
    accounts = account_all(out, panel, h3, targets, score_map)
    metrics, quarter_metrics = summarize(out, h3, accounts)

    # ------------------------------------------------------------ statistics
    _state(out, {"status": "statistics"})
    pairs = (("C_new_lam025", "B_lam025"), ("C_new_lam025", "A_equal"),
             ("C_new_lam025", "C_hist_lam050"), ("B_lam025", "A_equal"))
    statistics = {f"{left}__vs__{right}": paired_block(out, h3, accounts, left, right)
                  for left, right in pairs}
    prediction = incremental_ic(panel, h3, targets, score_map)
    if prediction:
        prediction["daily"].to_csv(out / "prediction_daily.csv", index=False)
        write_json(out / "prediction_summary.json", _json_safe(prediction["summary"]))

    # ------------------------------------------------------------- verdict
    verdict = judge(metrics, quarter_metrics, statistics, prediction)
    write_json(out / "verdict.json", _json_safe(verdict))

    # ---------------------------------------------------------- reproducibility
    pd.testing.assert_frame_equal(
        targets["A_equal"].reindex_like(panel.opens),
        pd.read_parquet(SOURCE / "arms" / "equal_h3" / "targets.parquet").reindex_like(panel.opens),
        check_exact=True)

    write_report(out, metrics, quarter_metrics, statistics, prediction, verdict, selected,
                 rejected, decisions, endpoints)
    _state(out, {"status": "complete", "quarters": len(fits),
                 "selected": int(len(selected)),
                 "seconds": round(time.monotonic() - started, 1)})
    _print(f"COMPLETE {out}")
    return {"status": "complete", "seconds": round(time.monotonic() - started, 1)}


def judge(metrics, quarter_metrics, statistics, prediction) -> dict:
    """The three pre-registered pass conditions plus the quarter-stability count."""
    ic = prediction.get("summary", {}) if prediction else {}
    ic_t = float(ic.get("incremental_ic_t", float("nan")))
    delta = quarter_deltas(quarter_metrics, "C_new_lam025", "B_lam025")
    positive = int((delta > 0).sum())
    condition_1 = bool(np.isfinite(ic_t) and ic_t >= 2.0)
    condition_2 = bool(len(delta) == len(COMPLETE_QUARTERS) and positive >= 5)
    c_vs_a = statistics.get("C_new_lam025__vs__A_equal", {}).get("difference_total", float("nan"))
    condition_3 = bool(np.isfinite(c_vs_a) and c_vs_a > 0)
    return {"condition_incremental_ic_t": ic_t, "condition_1": condition_1,
            "condition_quarters_C_new_gt_B": positive,
            "condition_quarters_total": int(len(delta)),
            "condition_quarters_by_quarter_pp": {str(k): float(v) * 100 for k, v in delta.items()},
            "condition_2": condition_2,
            "condition_c_vs_a_pp": c_vs_a, "condition_3": condition_3,
            "pass": bool(condition_1 and condition_2 and condition_3)}


def write_report(out, metrics, quarter_metrics, statistics, prediction, verdict, selected,
                 rejected, decisions, endpoints) -> None:
    lines = ["# 非 GA 增量池的干净检验（结果）", "",
             "> 预登记规则见同目录 `PLAN.md`。", "", LIMITATION, ""]
    lines += ["## 0. 首页：三条预登记判据", ""]
    lines += [f"1. 增量 RankIC t = **{verdict['condition_incremental_ic_t']:.2f}**"
              f"（门槛 ≥ 2）→ {'通过' if verdict['condition_1'] else '未通过'}"]
    lines += [f"2. C_new − B 为正的完整季度 "
              f"**{verdict['condition_quarters_C_new_gt_B']}/{verdict['condition_quarters_total']}**"
              f"（门槛 ≥ 5/7）→ {'通过' if verdict['condition_2'] else '未通过'}"]
    lines += [f"3. C_new − A 全窗 = **{verdict['condition_c_vs_a_pp']:.2f}pp**"
              f"（门槛 > 0）→ {'通过' if verdict['condition_3'] else '未通过'}"]
    lines += ["", f"**总结论：{'通过' if verdict['pass'] else '未通过'}。**"]
    lines += ["", "### 逐季度 C_new − B（pp）", ""]
    rows = [{"季度": quarter, "C_new − B（pp）": value}
            for quarter, value in verdict["condition_quarters_by_quarter_pp"].items()]
    lines += [_markdown(pd.DataFrame(rows)), ""]
    lines += ["### 收益与风险（全成本）", ""]
    view = metrics.loc[metrics.period.isin(("2025", "2026", "full")),
                       ["arm", "label", "period", "total_return", "sharpe",
                        "max_drawdown", "turnover"]].copy()
    for column in ("total_return", "max_drawdown", "turnover"):
        view[column] = view[column] * 100
    lines += [_markdown(view.reset_index(drop=True)), ""]
    lines += ["### 配对统计", ""]
    rows = []
    for key, stats in statistics.items():
        rows.append({"比较": key.replace("__vs__", " − "),
                     "日均差bp": stats["difference_mean"] * 1e4,
                     "累计差%": stats["difference_total"],
                     "HAC lag7 t": stats["hac_lag7_t"],
                     "bootstrap_low": stats["bootstrap"]["low"] * 1e4,
                     "bootstrap_high": stats["bootstrap"]["high"] * 1e4,
                     "去最优季翻转": stats["sign_flips_without_best_quarter"]})
    lines += [_markdown(pd.DataFrame(rows)), ""]
    if prediction:
        summary = prediction["summary"]
        lines += ["### 增量预测", "",
                  f"- 信号日 {summary['signals']} 个，增量 RankIC 均值 "
                  f"{summary['incremental_ic']:.4f}，t = {summary['incremental_ic_t']:.2f}，"
                  f"HAC lag7 t = {summary['hac_lag7_t']:.2f}。",
                  f"- 正增量季度 {summary['positive_quarters']}/{summary['quarters']}。", ""]
    lines += ["### 选中的增量池", "",
              _markdown(selected[["rank", "factor_id", "family", "direction", "score",
                                  "coverage"]].reset_index(drop=True), "{:.4f}"), ""]
    lines += ["### 端点复现", "", _markdown(pd.DataFrame([endpoints])), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")


__all__ = ["run", "fit_fold_pool", "judge", "hac_tstat", "block_bootstrap"]
