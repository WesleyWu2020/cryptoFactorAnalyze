"""Monthly nested forward study of training-window and training-objective variants.

2026 stays frozen: this module never loads it and never uses it for feature
selection, tuning, objective choice or evaluation.  The outer loop is the twelve
months of 2025: each month is predicted by a model fitted strictly before that
month.  Six variants are compared, all restricted to the four pre-registered
shallow GBDT configurations and to the existing date-equal / causal-regime
sample weights:

A ``static_current_objective``   train 2024-01-01 .. test month - 6d
B ``rolling_current_objective``  train trailing one calendar year .. - 6d
C ``static_tail_objective``      A + top/bottom-20% label emphasis (weight x2)
D ``rolling_tail_objective``     B + top/bottom-20% label emphasis (weight x2)
E ``static_sharpe_selection``    A + inner model selection by penalised Sharpe
F ``rolling_sharpe_selection``   B + inner model selection by penalised Sharpe

C/D are an approximation implemented as reweighted pointwise MSE inside the
GBDT (``sample_weight``); they are NOT a differentiable ranking or portfolio
loss.  E/F keep the pointwise training objective and only change how the inner
forward folds choose among the four fixed shallow configurations.

This is historical development on an already exposed 2025 window, not an
untouched forward claim.  No result here is a 2027 acceptance result.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import (
    ceiling,
    joint,
    joint_head,
    ml_nested,
    ml_rolling,
    net_eval,
    source_panels,
    source_v4,
)
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.pool import normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_ml_objective_monthly_2024_2025_2026_12_16"
PRIOR = ml_nested.RUN
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-31")
PURGE_DAYS = ml_nested.PURGE_DAYS
TAIL_WEIGHT = 2.0
TAIL_CUT = 0.6
SHARPE_W_STD = 0.5
SHARPE_W_WORST_MONTH = 0.02
SHARPE_W_DRAWDOWN = 0.05
MIN_POSITIVE_FOLDS = 2
VARIANT_NAMES = {
    "current": "{scheme}_current_objective",
    "tail": "{scheme}_tail_objective",
    "sharpe": "{scheme}_sharpe_selection",
}
MODEL_ORDER = tuple(VARIANT_NAMES[variant].format(scheme=scheme)
                    for variant in ("current", "tail", "sharpe")
                    for scheme in ("static", "rolling"))


# --------------------------------------------------------------------- protocol
def outer_months():
    rows = []
    for month in range(1, 13):
        start = pd.Timestamp(year=2025, month=month, day=1)
        end = start + pd.offsets.MonthEnd(0)
        rows.append({"month": f"2025-{month:02d}", "test_start": start, "test_end": end})
    return rows


def train_bounds(test_start, scheme):
    """A: all history since 2024-01-01; B: trailing one calendar year.

    Both end six calendar days before the test month (purge), identical to
    ``ml_nested.train_bounds``.
    """
    return ml_nested.train_bounds(test_start, scheme)


def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("ml_objective_monthly.py", "ml_nested.py", "ml_rolling.py",
                 "ceiling.py", "source_panels.py", "source_v4.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-16",
        "scope": "historical development only; 2025 was previously exposed; 2026 is frozen "
                 "and never loaded, selected on, tuned on or evaluated",
        "data": {"role": "validation", "start": str(START.date()), "end": str(END.date()),
                 "snapshot": "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15/inputs/ext_v2_validation.h5",
                 "snapshot_sha256": runner.digest(source_panels.INPUTS / "ext_v2_validation.h5")},
        "outer": {"months": [row["month"] for row in outer_months()],
                  "purge_days": PURGE_DAYS,
                  "note": "each calendar month of 2025 is scored by a model fitted strictly "
                          "before that month; no future month enters any training window"},
        "inner": {"selection": "first half of each outer training window, three contiguous "
                               "date blocks (reuses ml_nested.feature_stability)",
                  "tuning": "second half, three forward folds with an eight-calendar-day embargo "
                            "(reuses ml_nested.inner_folds)"},
        "models": {"grid": list(ml_nested.SHALLOW_GRID),
                   "fixed": True,
                   "note": "all six variants are restricted to the four pre-registered shallow "
                           "GBDT configurations; no new hyperparameter search"},
        "weights": {"date": "1 / valid names per date", "regime": "sqrt inverse frequency, "
                    "clipped [0.5, 2] (past-only regimes, reuses ml_nested.training_weights)",
                    "tail": {"cut": TAIL_CUT, "factor": TAIL_WEIGHT,
                             "applies_to": ["static_tail_objective", "rolling_tail_objective"],
                             "rule": "samples with abs(rank label) >= 0.6 get weight x2 on top "
                                     "of date/regime weights, then renormalised to mean 1"}},
        "selection_rules": {
            "current_objective": "mean OOF rank IC - 0.5 * fold IC std + 0.002 * mean net proxy "
                                 "bp/day (identical to ml_nested.tune_family)",
            "tail_objective": "same selection rule as current_objective; only training weights "
                              "change",
            "sharpe_selection": "gate: at least 2/3 inner folds with positive net proxy bp/day; "
                                "then maximise mean(fold Sharpe) - 0.5 * std(fold Sharpe) "
                                f"- {SHARPE_W_WORST_MONTH} * abs(worst month net bp) "
                                f"- {SHARPE_W_DRAWDOWN} * abs(max drawdown pct), where fold "
                                "metrics come from the daily top/bottom-20% proxy with 15 bp per "
                                "unit turnover; funding/fees stay in the outer full-cost account"},
        "evaluation": {"rank_ic": "daily cross-sectional Spearman; at least eight valid names",
                       "accounts": "5-day full-cost standalone and paired A2 overlay",
                       "intervals": "10-day circular block bootstrap, 4000 draws, nominal 90%",
                       "references": ["nested_gbdt_shallow (annual nested run)",
                                      "legacy_static_gbdt"],
                       "multiplicity": "six development comparisons; no family-wise confirmatory "
                                       "claim; single-month results are not stable conclusions"},
        "code": files,
    }
    runner.dump(path, design)
    return design


# --------------------------------------------------------------------- objectives
def tail_weights(y, weights):
    """Emphasise top/bottom-20% rank labels by reweighting (pointwise MSE proxy).

    Row-local only: each sample's multiplier depends exclusively on its own
    label, so the transformation cannot introduce look-ahead.
    """
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    factor = np.where(np.abs(y) >= TAIL_CUT, TAIL_WEIGHT, 1.0)
    adjusted = weights * factor
    adjusted /= adjusted.mean()
    info = {"tail_samples": int((factor > 1).sum()), "tail_share": float((factor > 1).mean()),
            "tail_factor": TAIL_WEIGHT, "tail_cut": TAIL_CUT}
    return adjusted, info


def fit_variant(panel, train_dates, prediction_dates, features, params, regimes, *, tail=False):
    """Fit one shallow GBDT with date/regime weights, optionally tail-emphasised."""
    indices = np.where(panel.dates.isin(train_dates))[0]
    X, y, codes, weights, info = ml_nested.training_weights(panel, indices, regimes)
    tail_info = None
    if tail:
        weights, tail_info = tail_weights(y, weights)
    X = X[:, list(features)]
    model = ml_nested._estimator("gbdt", params, codes)
    model.fit(X, y, sample_weight=weights)
    info = {**info, **(tail_info or {})}
    return model, ml_nested.predict(model, panel, features, prediction_dates), info


def daily_proxy(panel, prediction, dates):
    """Per-day top/bottom-20% long-short proxy net of 15 bp per unit turnover.

    Mirrors ``ml_nested.prediction_metrics`` but keeps the daily series so the
    Sharpe-selection objective can compute fold Sharpe, worst month and drawdown.
    """
    rows = []
    previous = None
    for t in np.where(panel.dates.isin(dates))[0]:
        mask = (ml_nested._valid(panel, t) & np.isfinite(prediction[t])
                & np.isfinite(panel.labels[t]))
        if mask.sum() < 10:
            continue
        scores = prediction[t, mask]
        raw = panel.labels[t, mask]
        k = max(2, int(mask.sum() * 0.2))
        if 2 * k > mask.sum():
            continue
        order = np.argsort(scores)
        weights = np.zeros(mask.sum())
        weights[order[-k:]] = 0.5 / k
        weights[order[:k]] = -0.5 / k
        full_weights = np.zeros(panel.N)
        full_weights[np.where(mask)[0]] = weights
        gross_bp = float(np.sum(weights * raw) * 1e4 / ml_nested.HOLD_DAYS)
        turnover = 0.0 if previous is None else float(0.5 * np.abs(full_weights - previous).sum())
        rows.append({"date": panel.dates[t], "gross_bp": gross_bp,
                     "net_bp": gross_bp - ml_nested.COST_PER_TURNOVER_BP * turnover / ml_nested.HOLD_DAYS,
                     "turnover": turnover})
        previous = full_weights
    return pd.DataFrame(rows)


def fold_sharpe_stats(frame):
    net = pd.Series(frame.net_bp.to_numpy(dtype=float), index=pd.DatetimeIndex(frame.date))
    std = net.std(ddof=1)
    monthly = net.groupby(net.index.to_period("M")).mean()
    return {"sharpe": float(np.sqrt(365) * net.mean() / std) if std > 0 else np.nan,
            "mean_net_bp": float(net.mean()),
            "worst_month_net_bp": float(monthly.min()) if len(monthly) else np.nan,
            "max_drawdown_pct": ml_nested._drawdown(net) * 100}


def sharpe_selection_score(fold_frames):
    """Gate on positive net proxy in >=2/3 folds, then penalised Sharpe.

    Returns (score, gate_passed, stats).  Candidates failing the gate are still
    scored (so the table shows them) but rank below any candidate that passes
    when at least one passes.
    """
    stats = [fold_sharpe_stats(frame) for frame in fold_frames]
    sharpes = np.array([row["sharpe"] for row in stats], dtype=float)
    mean_sharpe = float(np.nanmean(sharpes))
    std_sharpe = float(np.nanstd(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0
    worst_month = float(np.nanmin([row["worst_month_net_bp"] for row in stats]))
    drawdown = float(np.nanmin([row["max_drawdown_pct"] for row in stats]))
    positive = int(sum(row["mean_net_bp"] > 0 for row in stats))
    gate = positive >= MIN_POSITIVE_FOLDS
    score = (mean_sharpe - SHARPE_W_STD * std_sharpe
             - SHARPE_W_WORST_MONTH * abs(worst_month)
             - SHARPE_W_DRAWDOWN * abs(drawdown))
    return score, gate, {"mean_fold_sharpe": mean_sharpe, "fold_sharpe_std": std_sharpe,
                         "worst_month_net_bp": worst_month, "max_drawdown_pct": drawdown,
                         "positive_net_folds": positive}


def _current_selection_score(fold_metrics):
    ics = [row["rank_ic"] for row in fold_metrics if np.isfinite(row["rank_ic"])]
    mean_ic = float(np.mean(ics)) if ics else np.nan
    fold_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    net = float(np.nanmean([row["net_proxy_bp"] for row in fold_metrics]))
    return mean_ic - 0.5 * fold_std + 0.002 * net, mean_ic, fold_std, net


def select_best(table, variant):
    """Pick the winning config from an inner tuning table.

    Sharpe-selection gates candidates to those with positive net proxy in at
    least 2/3 folds whenever any candidate passes; otherwise all candidates
    compete (an empty gate would leave the month without a model).
    """
    if variant == "sharpe":
        passed = table[table.gate_passed]
        pool = passed if len(passed) else table
        best_name = pool.sort_values("score", ascending=False).iloc[0].config
    else:
        best_name = table.sort_values("score", ascending=False).iloc[0].config
    return next(config for config in ml_nested.SHALLOW_GRID if config["name"] == best_name)


def tune_variant(panel, train_dates, features, regimes, variant, month, scheme):
    """Three forward folds over the four fixed shallow configs for one variant."""
    _, folds = ml_nested.inner_folds(train_dates)
    rows = []
    for config in ml_nested.SHALLOW_GRID:
        fold_metrics, fold_frames = [], []
        for fold in folds:
            _, prediction, _ = fit_variant(panel, fold["train"], fold["validation"],
                                           features, config, regimes,
                                           tail=(variant == "tail"))
            fold_frames.append(daily_proxy(panel, prediction, fold["validation"]))
            fold_metrics.append(ml_nested.prediction_metrics(panel, prediction,
                                                             fold["validation"]))
        row = {"month": month, "scheme": scheme, "variant": variant, "config": config["name"],
               "folds": len(fold_metrics),
               "positive_net_folds": int(sum(m["net_proxy_bp"] > 0 for m in fold_metrics)),
               "inner_gross_proxy_bp": float(np.nanmean([m["gross_proxy_bp"] for m in fold_metrics])),
               "inner_net_proxy_bp": float(np.nanmean([m["net_proxy_bp"] for m in fold_metrics])),
               "inner_turnover_proxy": float(np.nanmean([m["turnover_proxy"] for m in fold_metrics]))}
        if variant == "sharpe":
            score, gate, stats = sharpe_selection_score(fold_frames)
            row.update({"score": score, "gate_passed": gate, **stats})
            row["inner_oof_ic"] = float(np.nanmean([m["rank_ic"] for m in fold_metrics]))
            row["fold_ic_std"] = float(np.nanstd([m["rank_ic"] for m in fold_metrics], ddof=1))
        else:
            score, mean_ic, fold_std, net = _current_selection_score(fold_metrics)
            row.update({"score": score, "gate_passed": True, "inner_oof_ic": mean_ic,
                        "fold_ic_std": fold_std, "mean_fold_sharpe": np.nan,
                        "fold_sharpe_std": np.nan, "worst_month_net_bp": np.nan,
                        "max_drawdown_pct": np.nan})
        rows.append(row)
    table = pd.DataFrame(rows)
    best = select_best(table, variant)
    return best, table


# --------------------------------------------------------------------- outer fit
def fit_period(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    market = source_panels.data_market("validation")
    if market.open.index.max() > END or market.labels.index.max() > END:
        raise RuntimeError("2026 freeze violated: validation market contains post-2025 rows")
    panel = ceiling.PanelData(market)
    if panel.dates.max() > END:
        raise RuntimeError("2026 freeze violated: feature panel contains post-2025 rows")
    regimes = ml_nested.causal_regimes(market.open)
    shortlist = runner.load(source_panels.RUN / "shortlist.json")
    base = shortlist["base"]
    magnitude = float((shortlist.get("magnitude") or net_eval.magnitude_stats(base))["new"])
    base_scores = source_v4.base_scores(market, base)
    predictions = {name: np.full((panel.T, panel.N), np.nan, dtype=float) for name in MODEL_ORDER}
    fits, feature_tables, cv_tables = [], [], []

    for entry in outer_months():
        month, test_start, test_end = entry["month"], entry["test_start"], entry["test_end"]
        test_dates = panel.dates[(panel.dates >= test_start) & (panel.dates <= test_end)]
        test_indices = np.where(panel.dates.isin(test_dates))[0]
        for scheme in ("static", "rolling"):
            train_start, train_end = train_bounds(test_start, scheme)
            train_dates = panel.dates[(panel.dates >= train_start) & (panel.dates <= train_end)]
            selection_dates, _ = ml_nested.inner_folds(train_dates)
            features, stability = ml_nested.feature_stability(panel, selection_dates)
            stability["month"] = month
            stability["scheme"] = scheme
            feature_tables.append(stability)
            feature_names = [panel.names[index] for index in features]
            print(f"{month} {scheme}: train={len(train_dates)}d features={len(features)}",
                  flush=True)
            for variant in ("current", "tail", "sharpe"):
                model_name = VARIANT_NAMES[variant].format(scheme=scheme)
                best, table = tune_variant(panel, train_dates, features, regimes,
                                           variant, month, scheme)
                cv_tables.append(table)
                _, prediction, info = fit_variant(panel, train_dates, test_dates, features,
                                                  best, regimes, tail=(variant == "tail"))
                predictions[model_name][test_indices] = prediction[test_indices]
                best_row = table[table.config == best["name"]].iloc[0]
                fits.append({"month": month, "scheme": scheme, "variant": variant,
                             "model": model_name, "config": best["name"],
                             "feature_count": len(features), "features": ",".join(feature_names),
                             "train_start": str(train_start.date()),
                             "train_end": str(train_end.date()),
                             **best_row.drop(["month", "scheme", "variant", "config"]).to_dict(),
                             **info})
                print(f"  {model_name}: {best['name']} score={best_row.score:.4f}", flush=True)

    result, daily, daily_ic = evaluate(market, panel, predictions, base_scores, magnitude)
    result.to_csv(out / "results_2025.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits_2025.csv", index=False)
    pd.concat(feature_tables, ignore_index=True).to_csv(out / "feature_stability.csv", index=False)
    pd.concat(cv_tables, ignore_index=True).to_csv(out / "inner_cv_scores.csv", index=False)
    daily.to_parquet(out / "daily_2025.parquet", index=False)
    daily_ic.to_parquet(out / "daily_ic_2025.parquet", index=False)
    monthly_results(daily, daily_ic).to_csv(out / "monthly_2025.csv", index=False)
    quarterly_results(daily, daily_ic).to_csv(out / "quarterly_2025.csv", index=False)
    paired = paired_vs_references(daily, daily_ic)
    paired.to_csv(out / "paired_vs_references.csv", index=False)
    runner.dump(out / "analysis_summary.json", {
        "scope": "2024-2025 only; 2026 never loaded or used for selection",
        "market_min": str(market.open.index.min().date()),
        "market_max": str(market.open.index.max().date()),
        "feature_count": len(panel.names),
        "outer_predictions": list(predictions),
        "prior_run": str(PRIOR.relative_to(ROOT)),
        "prior_run_available": (PRIOR / "daily_2025.parquet").is_file(),
        "elapsed_seconds": time.perf_counter() - started,
        "prereg_sha256": runner.digest(out / "prereg.json")})
    print(f"monthly objective experiment done in {time.perf_counter() - started:.1f}s",
          flush=True)
    return result


# --------------------------------------------------------------------- evaluation
def evaluate(market, panel, predictions, base_scores, magnitude):
    account = common.Account(market, pd.Timestamp("2025-01-01"), END)
    base_book = account.run(account.targets(base_scores))
    base_ic = ml_rolling._ic_series(market, base_scores.to_numpy(dtype=float), "2025-01-01", END)
    rows, daily_frames, ic_frames = [], [], []
    eligible = market.eligible.to_numpy()
    for name in MODEL_ORDER:
        prediction = predictions[name]
        raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                           index=market.open.index, columns=market.open.columns)
        standalone = account.run(account.targets(raw))
        normed = normalize(prediction, eligible, fill=True)
        combined = normalize(base_scores.to_numpy(dtype=float) + magnitude * normed, eligible,
                             fill=True)
        overlay = account.run(account.targets(pd.DataFrame(
            combined, index=market.open.index, columns=market.open.columns)))
        diff = overlay.net_bp - base_book.net_bp
        ic = ml_rolling._ic_series(market, prediction, "2025-01-01", END)
        ic_stats = joint_head.block_stats(ic)
        net_stats = joint_head.block_stats(standalone.net_bp)
        diff_stats = joint_head.block_stats(diff)
        monthly = standalone.net_bp.groupby(standalone.net_bp.index.to_period("M")).mean()
        std = standalone.net_bp.std(ddof=1)
        rows.append({
            "model": name, "rank_ic": ic_stats["mean"], "ic_low90": ic_stats["low90"],
            "ic_high90": ic_stats["high90"], "ic_t": ic_stats["t"], "ic_days": ic_stats["days"],
            "standalone_net_bp": net_stats["mean"], "standalone_low90": net_stats["low90"],
            "standalone_high90": net_stats["high90"], "standalone_t": net_stats["t"],
            "total_return_pct": float((np.prod(1 + standalone.net_bp / 1e4) - 1) * 100),
            "sharpe": float(np.sqrt(365) * standalone.net_bp.mean() / std) if std > 0 else np.nan,
            "max_drawdown_pct": ml_nested._drawdown(standalone.net_bp) * 100,
            "price_bp": float(standalone.price_pnl_bp.mean()),
            "funding_bp": float(standalone.funding_bp.mean()),
            "fee_bp": float(standalone.fee_bp.mean()), "slip_bp": float(standalone.slip_bp.mean()),
            "turnover": float(standalone.turnover.mean()),
            "positive_months": int((monthly > 0).sum()), "months": len(monthly),
            "worst_month_net_bp": float(monthly.min()),
            "overlay_net_bp": diff_stats["mean"], "overlay_low90": diff_stats["low90"],
            "overlay_high90": diff_stats["high90"], "overlay_t": diff_stats["t"],
            "overlay_economic_pass": bool(diff_stats["mean"] >= 2.0 and diff_stats["low90"] > 0)})
        daily_frames.append(pd.DataFrame({
            "date": standalone.index, "model": name, "standalone_net_bp": standalone.net_bp.to_numpy(),
            "price_bp": standalone.price_pnl_bp.to_numpy(), "funding_bp": standalone.funding_bp.to_numpy(),
            "fee_bp": standalone.fee_bp.to_numpy(), "slip_bp": standalone.slip_bp.to_numpy(),
            "turnover": standalone.turnover.to_numpy(), "overlay_net_bp": overlay.net_bp.to_numpy(),
            "overlay_diff_bp": diff.to_numpy(), "base_net_bp": base_book.net_bp.to_numpy()}))
        ic_frames.append(pd.DataFrame({"date": ic.index, "model": name, "ic": ic.to_numpy(),
                                       "base_ic": base_ic.reindex(ic.index).to_numpy()}))
    return pd.DataFrame(rows), pd.concat(daily_frames, ignore_index=True), pd.concat(
        ic_frames, ignore_index=True)


def monthly_results(daily, daily_ic):
    rows = []
    for (model, month), frame in daily.groupby(["model", daily.date.dt.to_period("M")]):
        ic = daily_ic[(daily_ic.model == model) & (daily_ic.date.dt.to_period("M") == month)].ic
        std = frame.standalone_net_bp.std(ddof=1)
        # note: ``.ic`` above already selects the column from the filtered frame
        rows.append({"model": model, "month": str(month), "rank_ic": float(ic.mean()),
                     "standalone_net_bp": float(frame.standalone_net_bp.mean()),
                     "overlay_net_bp": float(frame.overlay_diff_bp.mean()),
                     "turnover": float(frame.turnover.mean()),
                     "sharpe": float(np.sqrt(365) * frame.standalone_net_bp.mean() / std)
                     if std > 0 else np.nan})
    return pd.DataFrame(rows)


def quarterly_results(daily, daily_ic):
    rows = []
    for (model, quarter), frame in daily.groupby(["model", daily.date.dt.to_period("Q")]):
        ic = daily_ic[(daily_ic.model == model) & (daily_ic.date.dt.to_period("Q") == quarter)].ic
        std = frame.standalone_net_bp.std(ddof=1)
        rows.append({"model": model, "quarter": str(quarter),
                     "rank_ic": float(ic.mean()) if len(ic) else np.nan,
                     "standalone_net_bp": float(frame.standalone_net_bp.mean()),
                     "overlay_net_bp": float(frame.overlay_diff_bp.mean()),
                     "sharpe": float(np.sqrt(365) * frame.standalone_net_bp.mean() / std)
                     if std > 0 else np.nan})
    return pd.DataFrame(rows)


def paired_vs_references(daily, daily_ic, out=RUN,
                         references=("nested_gbdt_shallow", "legacy_static_gbdt")):
    """Paired daily deltas versus the frozen prior-run reference models."""
    path = Path(out) / "daily_2025.parquet"
    if not path.is_file():
        return pd.DataFrame()
    prior_daily = pd.read_parquet(PRIOR / "daily_2025.parquet")
    prior_ic = pd.read_parquet(PRIOR / "daily_ic_2025.parquet")
    rows = []
    for reference in references:
        base = prior_daily[prior_daily.model == reference][
            ["date", "standalone_net_bp", "overlay_diff_bp", "turnover", "fee_bp", "slip_bp"]]
        base_ic = prior_ic[prior_ic.model == reference][["date", "ic"]]
        for model in daily.model.unique():
            current = daily[daily.model == model]
            merged = current.merge(base, on="date", suffixes=("", "_ref"), validate="one_to_one")
            net_stats = joint_head.block_stats(merged.standalone_net_bp - merged.standalone_net_bp_ref)
            overlay_stats = joint_head.block_stats(merged.overlay_diff_bp - merged.overlay_diff_bp_ref)
            left_ic = daily_ic[daily_ic.model == model][["date", "ic"]]
            pair = left_ic.merge(base_ic, on="date", suffixes=("", "_ref"), validate="one_to_one").dropna()
            ic_stats = joint_head.block_stats(pair.ic - pair.ic_ref)
            rows.append({"reference": reference, "model": model,
                         "delta_rank_ic": ic_stats["mean"], "delta_ic_low90": ic_stats["low90"],
                         "delta_ic_high90": ic_stats["high90"],
                         "delta_net_bp": net_stats["mean"], "delta_net_low90": net_stats["low90"],
                         "delta_net_high90": net_stats["high90"],
                         "delta_overlay_bp": overlay_stats["mean"],
                         "delta_overlay_low90": overlay_stats["low90"],
                         "delta_overlay_high90": overlay_stats["high90"],
                         "delta_turnover": float((merged.turnover - merged.turnover_ref).mean()),
                         "delta_fee_slip_bp": float(((merged.fee_bp + merged.slip_bp)
                                                     - (merged.fee_bp_ref + merged.slip_bp_ref)).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- report
def write_report(out=RUN):
    out = Path(out)
    result = pd.read_csv(out / "results_2025.csv")
    order = {name: i for i, name in enumerate(MODEL_ORDER)}
    result["order"] = result.model.map(order)
    result = result.sort_values("order")
    quarterly = pd.read_csv(out / "quarterly_2025.csv")
    paired = pd.read_csv(out / "paired_vs_references.csv")
    summary = runner.load(out / "analysis_summary.json")
    indexed = result.set_index("model")
    legacy = pd.read_csv(PRIOR / "results_2025.csv").set_index("model").loc["legacy_static_gbdt"]
    prior_shallow = pd.read_csv(PRIOR / "results_2025.csv").set_index("model").loc["nested_gbdt_shallow"]

    columns = ["model", "rank_ic", "standalone_net_bp", "sharpe", "total_return_pct",
               "max_drawdown_pct", "turnover", "positive_months", "worst_month_net_bp",
               "overlay_net_bp", "overlay_low90", "overlay_high90"]
    table = result[columns].copy()
    for column in columns[1:]:
        table[column] = table[column].map(lambda value: f"{value:.3f}")

    quarterly_pivot = quarterly.pivot_table(index="quarter", columns="model",
                                            values="standalone_net_bp").reset_index()
    for name in MODEL_ORDER:
        if name in quarterly_pivot:
            quarterly_pivot[name] = quarterly_pivot[name].map(lambda value: f"{value:.3f}")

    paired_table = paired.copy()
    for column in paired_table.columns:
        if column not in ("reference", "model"):
            paired_table[column] = paired_table[column].map(lambda value: f"{value:.3f}")

    a, b = indexed.loc["static_current_objective"], indexed.loc["rolling_current_objective"]
    c, d = indexed.loc["static_tail_objective"], indexed.loc["rolling_tail_objective"]
    e, f = indexed.loc["static_sharpe_selection"], indexed.loc["rolling_sharpe_selection"]

    def pair(ref, model):
        row = paired[(paired.reference == ref) & (paired.model == model)]
        return row.iloc[0] if len(row) else None

    def fmt(row, key):
        return f"{row[key]:+.3f}" if row is not None else "n/a"

    lines = [
        "# A–F 月度嵌套前向实验：训练窗口 × 训练目标（2024–2025）", "",
        "**边界：2026 全程冻结——未加载、未用于特征/参数/目标选择、未评估。外层为 2025 年 12 个月，"
        "每月只用更早的数据训练和选择模型。2025 是已曝光历史开发窗，不是干净前瞻验收；"
        "单月结果不构成稳定结论，必须结合季度汇总看。**", "",
        "## 六组定义", "",
        "| 组别 | 名称 | 训练窗口 | 训练目标 | 内层选择 |",
        "|---|---|---|---|---|", "",
        "| A | static_current_objective | 2024-01-01 → 测试月前 6 天 | 现有点wise加权MSE | 现规则（IC−0.5σ+0.002净代理） |",
        "| B | rolling_current_objective | 最近一年 → 测试月前 6 天 | 同上 | 同上 |",
        "| C | static_tail_objective | 同 A | 顶底20%标签权重×2（近似） | 同 A |",
        "| D | rolling_tail_objective | 同 B | 顶底20%标签权重×2（近似） | 同 A |",
        "| E | static_sharpe_selection | 同 A | 同 A | 折间Sharpe−0.5σ−0.02最差月−0.05回撤 |",
        "| F | rolling_sharpe_selection | 同 B | 同 A | 同 E |", "",
        "所有组共用：4 个预注册浅 GBDT 配置、日期等权 + 历史可知 regime 权重、"
        "每训练窗前三块时间稳定性特征筛选、后三折 8 天隔离前向调参。", "",
        "## 2025 全年外层样本外结果", "", table.to_markdown(index=False), "",
        "净收益、回撤、Sharpe 为全成本单式账户；overlay 为相对 A2 的每日净增量（bp/日），"
        "区间为 10 日块自助名义 90%。", "",
        "## 季度汇总（全成本净收益 bp/日）", "", quarterly_pivot.to_markdown(index=False), "",
        "## 相对参照模型的逐日配对差", "", paired_table.to_markdown(index=False), "",
        "参照：`nested_gbdt_shallow` = 上一轮年度嵌套浅 GBDT；`legacy_static_gbdt` = 原 static。"
        "ΔIC/Δ净收益/Δoverlay 均为逐日配对自助区间。", "",
        "## 对比结论", "",
        f"- **A vs B（rolling 一年）**：ΔIC={b.rank_ic - a.rank_ic:+.4f}，"
        f"Δ净收益={b.standalone_net_bp - a.standalone_net_bp:+.3f} bp/日，"
        f"ΔSharpe={b.sharpe - a.sharpe:+.3f}。",
        f"- **C vs A（顶底目标，static）**：ΔIC={c.rank_ic - a.rank_ic:+.4f}，"
        f"Δ净收益={c.standalone_net_bp - a.standalone_net_bp:+.3f} bp/日，"
        f"ΔSharpe={c.sharpe - a.sharpe:+.3f}。",
        f"- **D vs B（顶底目标，rolling）**：ΔIC={d.rank_ic - b.rank_ic:+.4f}，"
        f"Δ净收益={d.standalone_net_bp - b.standalone_net_bp:+.3f} bp/日，"
        f"ΔSharpe={d.sharpe - b.sharpe:+.3f}。",
        f"- **E vs A（Sharpe 选择，static）**：ΔIC={e.rank_ic - a.rank_ic:+.4f}，"
        f"Δ净收益={e.standalone_net_bp - a.standalone_net_bp:+.3f} bp/日，"
        f"ΔSharpe={e.sharpe - a.sharpe:+.3f}。",
        f"- **F vs B（Sharpe 选择，rolling）**：ΔIC={f.rank_ic - b.rank_ic:+.4f}，"
        f"Δ净收益={f.standalone_net_bp - b.standalone_net_bp:+.3f} bp/日，"
        f"ΔSharpe={f.sharpe - b.sharpe:+.3f}。",
        f"- **A–F vs 年度嵌套浅 GBDT**：A 的 ΔIC={fmt(pair('nested_gbdt_shallow', 'static_current_objective'), 'delta_rank_ic')}，"
        f"Δ净收益={fmt(pair('nested_gbdt_shallow', 'static_current_objective'), 'delta_net_bp')} bp/日；"
        f"E 的 ΔSharpe={e.sharpe - prior_shallow.sharpe:+.3f}（年度嵌套浅 GBDT Sharpe={prior_shallow.sharpe:.3f}）。",
        f"- **A–F vs 原 static**：原 static IC={legacy.rank_ic:.4f}、净收益={legacy.standalone_net_bp:.3f}、"
        f"Sharpe={legacy.sharpe:.3f}；A–F 中相对它的差异见配对表。", "",
        "## 预注册经济门槛", "",
        f"- A2 叠加通过（均值≥2 bp/日且 90% 区间>0）：{int(result.overlay_economic_pass.sum())}/6 组。", "",
        "## 时间与泄漏检查", "",
        "- 每个训练窗结束于测试月开始前 6 天（purge）；内层调参折间 embargo 8 天。",
        "- 顶底加权是行本地的：只依赖该样本自身标签，不引入任何未来信息。",
        "- Sharpe 选择只发生在内层前向折，且配置池固定为 4 个浅 GBDT。",
        f"- 数据窗：{summary['market_min']} → {summary['market_max']}（validation 快照，硬断言不含 2026）。", "",
        "## 文件", "",
        "- `results_2025.csv`：全年外层样本外指标；`monthly_2025.csv`：逐月；`quarterly_2025.csv`：逐季。",
        "- `paired_vs_references.csv`：相对年度嵌套浅 GBDT 和原 static 的逐日配对差。",
        "- `inner_cv_scores.csv`：内层前向评分（含 E/F 的折间 Sharpe 记录）；"
        "`feature_stability.csv`：逐月逐方案特征筛选记录。",
        "- `fits_2025.csv`：每个外层月的训练窗、配置、特征和样本权重信息。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, filename, title in (("rank_ic", "fig_ic.png", "2025 monthly-OOS rank IC"),
                                    ("standalone_net_bp", "fig_net.png",
                                     "2025 full-cost net bp/day"),
                                    ("sharpe", "fig_sharpe.png", "2025 full-cost Sharpe")):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(result.model, result[metric], color="#3572A5")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=65)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prereg", "run", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    if args.stage == "prereg":
        design = registration(args.out)
        print("prereg", args.out / "prereg.json", design["data"], flush=True)
    elif args.stage == "run":
        fit_period(args.out)
    else:
        write_report(args.out)


if __name__ == "__main__":
    main()
