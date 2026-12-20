"""Quarterly refit GBDT on the ext_v2 information set (direction 1 follow-up).

The v4 information-ceiling diagnostic fit one GBDT per year on 2024 (for 2025)
and on 2024-2025 (for 2026) and found a weak positive point estimate.  This
module turns that idea into a pre-registered quarterly refit experiment:

* features: all 31 ``ext_v2`` features cross-sectionally ranked per date
  (identically to ``ceiling.PanelData``);
* label: 5-day forward open-to-open return, cross-sectionally ranked to
  [-1, 1]; signal at ``t`` enters at ``open[t+1]`` and exits at ``open[t+6]``,
  so training dates stop six calendar days before the test quarter starts;
* models: the same shallow ``HistGradientBoostingRegressor`` as the ceiling
  plus a ridge benchmark, refit every quarter under three windows:
  ``static`` (one fit per evaluation year), ``extending`` (all history up to
  each quarter's purge date) and ``rolling4q`` (trailing one calendar year);
* evaluation: daily rank IC, a full-cost 5-day-rebalance long-short account
  (standalone) and a paired A2 overlay at the v3 magnitude, all on identical
  accounts and the same calendar; 2025 is read first, then 2026 Q1-Q3.

No hyperparameter is tuned here: the GBDT settings are copied from the v4
ceiling and the ridge alpha grid is the same five values.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import (
    ceiling,
    head_v3,
    joint,
    joint_head,
    net_eval,
    source_panels,
    source_v4,
)
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.pool import daily_ic, normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_ml_rolling_2026_12_16"
SOURCE = ROOT / "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15"
FEATURE_SET = "ext_v2"
FEATURES_TAG = "ext32"
START = pd.Timestamp("2024-01-01")
PURGE_DAYS = 6
SCHEMES = ("static", "extending", "rolling4q")
MODELS = ("gbdt", "ridge")
PRIMARY = ("gbdt_extending", "gbdt_rolling4q")
ECONOMIC_FLOOR = 2.0
BLOCK = 10
DRAWS = 4000
GBDT_PARAMS = {
    "max_iter": 80,
    "learning_rate": 0.08,
    "max_depth": 3,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 200,
    "max_bins": 64,
    "l2_regularization": 1.0,
    "random_state": 20261215,
}
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
PERIODS = {
    "2025": {"role": "validation", "quarters": (1, 2, 3, 4)},
    "2026Q1Q3": {"role": "test", "quarters": (1, 2, 3)},
}


# ----------------------------------------------------------------------- helpers
def _code_hashes():
    files = joint.code_hashes()
    for name in ("ml_rolling.py", "ceiling.py", "source_v4.py", "source_panels.py"):
        path = Path(__file__).resolve().parent / name
        if path.is_file():
            files[str(path.relative_to(ROOT))] = runner.digest(path)
    return files


def _snapshot_info():
    from Reinforcement_Learning.grammar import FEATURE_SETS
    shortlist = runner.load(SOURCE / "shortlist.json")
    return {
        "ext_v2_manifest": str((SOURCE / "inputs" / "ext_v2_manifest.json").relative_to(ROOT)),
        "ext_v2_manifest_sha256": runner.digest(SOURCE / "inputs" / "ext_v2_manifest.json"),
        "source_shortlist": str((SOURCE / "shortlist.json").relative_to(ROOT)),
        "source_shortlist_sha256": runner.digest(SOURCE / "shortlist.json"),
        "source_prereg_sha256": runner.digest(SOURCE / "prereg.json"),
        "base_members": shortlist["base"],
        "magnitude": shortlist.get("magnitude") or net_eval.magnitude_stats(shortlist["base"]),
        "features": list(FEATURE_SETS["ext_v2"]),
    }


def quarters_for(period):
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}")
    year = int(period[:4])
    rows = []
    for quarter in PERIODS[period]["quarters"]:
        start = pd.Timestamp(year=year, month=3 * (quarter - 1) + 1, day=1)
        end = start + pd.offsets.QuarterEnd(0)
        rows.append({"quarter": f"{year}Q{quarter}", "test_start": start, "test_end": end})
    return rows


def train_bounds(test_start, scheme):
    """Training date bounds for a quarter; purge at least label exit + 1 day."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}")
    end = pd.Timestamp(test_start) - pd.Timedelta(days=PURGE_DAYS)
    if scheme == "extending":
        start = START
    elif scheme == "rolling4q":
        start = pd.Timestamp(test_start) - pd.DateOffset(years=1)
    else:  # static: one fit per evaluation year, anchored at the first quarter
        start = START
    return start, end


def _prediction_panel(prediction, market):
    eligible = market.eligible.to_numpy()
    values = np.where(eligible, prediction, np.nan)
    return pd.DataFrame(values, index=market.open.index, columns=market.open.columns)


def _ic_series(market, prediction, start, end):
    dates = market.open.index
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    eligible = market.eligible.to_numpy()
    values = np.where(eligible[mask], prediction[mask], np.nan)
    labels = market.labels.loc[mask].to_numpy(dtype=float)
    ic, count = daily_ic(values, labels, rank=True)
    valid = np.isfinite(ic) & (count >= 8)
    return pd.Series(np.where(valid, ic, np.nan), index=dates[mask], name="ic")


def _mean(series):
    values = pd.Series(series).dropna()
    return float(values.mean()) if len(values) else None


def _count_positive(series, freq):
    values = pd.Series(series).dropna()
    if not len(values):
        return 0, 0
    grouped = values.groupby(values.index.to_period(freq)).mean()
    return int((grouped > 0).sum()), int(len(grouped))


def _block_stats(series):
    return joint_head.block_stats(pd.Series(series).dropna(), block=BLOCK, draws=DRAWS)


def _schedule(period):
    entries = quarters_for(period)
    if period == "2025":
        return entries, [
            {"window": "full", "start": pd.Timestamp("2025-01-01"), "end": pd.Timestamp("2025-12-31")},
            {"window": "q1q3", "start": pd.Timestamp("2025-01-01"), "end": pd.Timestamp("2025-09-30")},
        ]
    return entries, [{"window": "q1q3", "start": pd.Timestamp("2026-01-01"),
                      "end": pd.Timestamp("2026-09-30")}]


# ----------------------------------------------------------------------- prereg
def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = _snapshot_info()
    design = {
        "registered_on": "2026-12-16",
        "scope": "historical development: 2025 read first, then 2026 Q1-Q3; not a clean forward test",
        "direction": "direction 1: ext_v2 GBDT information ceiling turned into quarterly refit signal",
        "data": {key: value for key, value in info.items() if key != "features"},
        "feature_set": {"name": FEATURE_SET, "count": len(info["features"]),
                        "features": info["features"],
                        "transform": "per-date cross-sectional rank to [-1, 1]; missing/ineligible -> 0"},
        "label": {"horizon_days": 5,
                  "definition": "open[t+6]/open[t+1]-1 cross-sectionally ranked to [-1, 1]",
                  "purge_days": PURGE_DAYS,
                  "purge_rule": "training dates <= test_start - 6 calendar days (label exit <= test_start)"},
        "models": {"gbdt": {"estimator": "HistGradientBoostingRegressor", **GBDT_PARAMS},
                   "ridge": {"estimator": "Ridge", "alphas": list(RIDGE_ALPHAS),
                             "alpha_selection": "4 contiguous date-block CV inside training window"}},
        "schemes": {"static": "one fit per evaluation year on all history before Jan 1",
                    "extending": "refit at each quarter start on all history from 2024-01-01",
                    "rolling4q": "refit at each quarter start on trailing one calendar year"},
        "sign": "fixed +1; label rank is oriented so high = high forward return; no in-sample sign choice",
        "primary_models": list(PRIMARY),
        "auxiliary_models": ["ridge_rolling4q", "ridge_extending", "ridge_static",
                             "gbdt_static"],
        "windows": {"2025": [["2025-01-01", "2025-12-31"], ["2025-01-01", "2025-09-30"]],
                    "2026Q1Q3": [["2026-01-01", "2026-09-30"]]},
        "evaluation": {
            "ic": "daily cross-sectional Spearman rank IC, valid days >= 8 names",
            "standalone": "full-cost 5-day-rebalance long-short account from the raw prediction panel",
            "overlay": "A2 base score + magnitude * cross-sectional z-score of prediction, "
                       "paired daily full-cost net increment vs base account",
            "magnitude": "v3 corrected new-member magnitude = 10% * sum|base weights|",
            "intervals": {"block_days": BLOCK, "bootstrap_draws": DRAWS, "level": 0.90},
            "economic_gate": f"overlay mean net increment >= +{ECONOMIC_FLOOR} bp/day and 90% lower bound > 0",
        },
        "expected_risks": [
            "2025/2026 are already-exposed historical windows; results are development evidence only",
            "multiple models/endpoints; nominal 90% intervals are not multiplicity-adjusted",
            "rolling 2025Q1 and extending 2025Q1 use the same 2024 training window (labels start 2024-01-01)",
        ],
        "code": _code_hashes(),
    }
    runner.dump(out / "prereg.json", design)
    return design


# ----------------------------------------------------------------------- fit
def fit_period(period, out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    role = PERIODS[period]["role"]
    shortlist = runner.load(SOURCE / "shortlist.json")
    base = shortlist["base"]
    magnitudes = shortlist.get("magnitude") or net_eval.magnitude_stats(base)
    magnitude = float(magnitudes["new"])

    started = time.perf_counter()
    market = source_panels.data_market(role)
    print(f"{period}: market loaded in {time.perf_counter() - started:.1f}s "
          f"({market.open.shape[0]} days, {market.open.shape[1]} symbols)", flush=True)
    panel = ceiling.PanelData(market)
    print(f"{period}: feature panel X={panel.X.shape} labels={int(np.isfinite(panel.y).sum())}", flush=True)
    base_scores = source_v4.base_scores(market, base)
    dates = panel.dates
    schedule, windows = _schedule(period)

    keys = [f"{kind}_{scheme}" for kind in MODELS for scheme in SCHEMES]
    predictions = {key: np.full((panel.T, panel.N), np.nan) for key in keys}
    fits = []

    # One static model per period, predicting every test quarter in the period.
    period_start = schedule[0]["test_start"]
    tr_start, tr_end = train_bounds(period_start, "static")
    tr_mask = (dates >= tr_start) & (dates <= tr_end)
    X_static, y_static, codes_static, _ = panel.rows(tr_mask)
    if len(y_static) < 200:
        raise RuntimeError(f"{period}: too few static training rows {len(y_static)}")
    for kind in MODELS:
        started = time.perf_counter()
        if kind == "gbdt":
            model, fit_ic, info = ceiling._fit_gbdt(X_static, y_static, codes_static)
        else:
            model, fit_ic, info = ceiling._fit_ridge(X_static, y_static, codes_static)
        seconds = time.perf_counter() - started
        key = f"{kind}_static"
        for entry in schedule:
            mask = (dates >= entry["test_start"]) & (dates <= entry["test_end"])
            pred = panel.predict(model, 1.0, mask)
            predictions[key][mask] = pred[mask]
        fits.append({"period": period, "model": key, "scheme": "static",
                     "quarter": "all", "train_start": str(tr_start.date()),
                     "train_end": str(tr_end.date()), "test_start": str(schedule[0]["test_start"].date()),
                     "test_end": str(schedule[-1]["test_end"].date()),
                     "train_rows": int(len(y_static)), "train_dates": int(tr_mask.sum()),
                     "fit_ic": float(fit_ic) if fit_ic is not None else None,
                     "alpha": info.get("alpha"), "seconds": seconds})
        print(f"{period} {key}: rows={len(y_static)} fit_ic={fit_ic:.4f} "
              f"sec={seconds:.1f} {info}", flush=True)

    # Quarterly refits for extending and rolling4q.
    for entry in schedule:
        quarter, test_start, test_end = entry["quarter"], entry["test_start"], entry["test_end"]
        mask = (dates >= test_start) & (dates <= test_end)
        for scheme in ("extending", "rolling4q"):
            tr_start, tr_end = train_bounds(test_start, scheme)
            tr_mask = (dates >= tr_start) & (dates <= tr_end)
            X, y, codes, _ = panel.rows(tr_mask)
            if len(y) < 200:
                raise RuntimeError(f"{period} {quarter} {scheme}: too few rows {len(y)}")
            for kind in MODELS:
                started = time.perf_counter()
                if kind == "gbdt":
                    model, fit_ic, info = ceiling._fit_gbdt(X, y, codes)
                else:
                    model, fit_ic, info = ceiling._fit_ridge(X, y, codes)
                seconds = time.perf_counter() - started
                key = f"{kind}_{scheme}"
                pred = panel.predict(model, 1.0, mask)
                predictions[key][mask] = pred[mask]
                fits.append({"period": period, "model": key, "scheme": scheme,
                             "quarter": quarter, "train_start": str(tr_start.date()),
                             "train_end": str(tr_end.date()), "test_start": str(test_start.date()),
                             "test_end": str(test_end.date()), "train_rows": int(len(y)),
                             "train_dates": int(tr_mask.sum()),
                             "fit_ic": float(fit_ic) if fit_ic is not None else None,
                             "alpha": info.get("alpha"), "seconds": seconds})
                print(f"{period} {key} {quarter}: train {tr_start.date()}..{tr_end.date()} "
                      f"rows={len(y)} fit_ic={fit_ic:.4f} sec={seconds:.1f} {info}", flush=True)

    # ---- evaluation windows ------------------------------------------------
    summary_rows, quarterly_rows, monthly_rows, daily_frames, ic_frames = [], [], [], [], []
    for window in windows:
        label = window["window"]
        start, end = window["start"], window["end"]
        account = common.Account(market, start, end)
        base_book = account.run(account.targets(base_scores))
        base_ic_series = _ic_series(market, base_scores.to_numpy(dtype=float), start, end)
        base_ic_stats = _block_stats(base_ic_series)
        eligible = market.eligible.to_numpy()
        base_net = base_book.net_bp

        for key in keys:
            prediction = predictions[key]
            book_panel = _prediction_panel(prediction, market)
            standalone_book = account.run(account.targets(book_panel))
            normed = normalize(prediction, eligible, fill=True)
            combined = normalize(base_scores.to_numpy(dtype=float) + magnitude * normed,
                                 eligible, fill=True)
            overlay_book = account.run(account.targets(
                pd.DataFrame(combined, index=market.open.index, columns=market.open.columns)))
            diff = overlay_book.net_bp - base_net
            ic_series = _ic_series(market, prediction, start, end)
            ic_stats = _block_stats(ic_series)
            standalone_stats = _block_stats(standalone_book.net_bp)
            diff_stats = _block_stats(diff)
            standalone_pos_m, standalone_months = _count_positive(standalone_book.net_bp, "M")
            standalone_pos_q, standalone_quarters = _count_positive(standalone_book.net_bp, "Q")
            overlay_pos_m, overlay_months = _count_positive(diff, "M")
            overlay_pos_q, overlay_quarters = _count_positive(diff, "Q")
            summary_rows.append({
                "period": period, "window": label, "model": key,
                "feature_set": FEATURES_TAG,
                "rank_ic": ic_stats["mean"], "ic_low90": ic_stats["low90"],
                "ic_high90": ic_stats["high90"], "ic_t": ic_stats["t"],
                "ic_days": ic_stats["days"],
                "base_rank_ic": base_ic_stats["mean"], "base_ic_t": base_ic_stats["t"],
                "standalone_net_bp": standalone_stats["mean"],
                "standalone_low90": standalone_stats["low90"],
                "standalone_high90": standalone_stats["high90"],
                "standalone_t": standalone_stats["t"],
                "standalone_price_bp": _mean(standalone_book.price_pnl_bp),
                "standalone_funding_bp": _mean(standalone_book.funding_bp),
                "standalone_fee_bp": _mean(standalone_book.fee_bp),
                "standalone_slip_bp": _mean(standalone_book.slip_bp),
                "standalone_turnover": _mean(standalone_book.turnover),
                "standalone_positive_months": standalone_pos_m,
                "standalone_months": standalone_months,
                "standalone_positive_quarters": standalone_pos_q,
                "standalone_quarters": standalone_quarters,
                "base_net_bp": _mean(base_net),
                "base_fee_bp": _mean(base_book.fee_bp),
                "base_slip_bp": _mean(base_book.slip_bp),
                "base_turnover": _mean(base_book.turnover),
                "overlay_net_bp": diff_stats["mean"],
                "overlay_low90": diff_stats["low90"],
                "overlay_high90": diff_stats["high90"],
                "overlay_t": diff_stats["t"],
                "overlay_positive_months": overlay_pos_m,
                "overlay_months": overlay_months,
                "overlay_positive_quarters": overlay_pos_q,
                "overlay_quarters": overlay_quarters,
                "overlay_turnover_increment": _mean(overlay_book.turnover) - _mean(base_book.turnover),
                "overlay_fee_increment_bp": _mean(overlay_book.fee_bp) - _mean(base_book.fee_bp),
                "overlay_slip_increment_bp": _mean(overlay_book.slip_bp) - _mean(base_book.slip_bp),
                "overlay_economic_pass": bool(
                    diff_stats["mean"] is not None and diff_stats["low90"] is not None
                    and diff_stats["mean"] >= ECONOMIC_FLOOR and diff_stats["low90"] > 0),
                "overlay_ci_positive": bool(diff_stats["low90"] is not None and diff_stats["low90"] > 0),
                "standalone_ci_positive": bool(
                    standalone_stats["low90"] is not None and standalone_stats["low90"] > 0),
            })

            daily = pd.DataFrame({
                "date": standalone_book.index, "period": period, "window": label, "model": key,
                "standalone_net_bp": standalone_book.net_bp.to_numpy(),
                "standalone_price_bp": standalone_book.price_pnl_bp.to_numpy(),
                "standalone_funding_bp": standalone_book.funding_bp.to_numpy(),
                "standalone_fee_bp": standalone_book.fee_bp.to_numpy(),
                "standalone_slip_bp": standalone_book.slip_bp.to_numpy(),
                "standalone_turnover": standalone_book.turnover.to_numpy(),
                "overlay_net_bp": overlay_book.net_bp.reindex(standalone_book.index).to_numpy(),
                "overlay_diff_bp": diff.reindex(standalone_book.index).to_numpy(),
                "base_net_bp": base_net.reindex(standalone_book.index).to_numpy(),
                "overlay_turnover": overlay_book.turnover.reindex(standalone_book.index).to_numpy(),
                "overlay_fee_bp": overlay_book.fee_bp.reindex(standalone_book.index).to_numpy(),
                "overlay_slip_bp": overlay_book.slip_bp.reindex(standalone_book.index).to_numpy(),
                "overlay_funding_bp": overlay_book.funding_bp.reindex(standalone_book.index).to_numpy(),
            })
            daily_frames.append(daily)
            ic_frame = pd.DataFrame({"date": ic_series.index, "period": period, "window": label,
                                     "model": key, "ic": ic_series.to_numpy(),
                                     "base_ic": base_ic_series.reindex(ic_series.index).to_numpy()})
            ic_frames.append(ic_frame)

            for freq, target in (("Q", quarterly_rows), ("M", monthly_rows)):
                stand_groups = standalone_book.net_bp.groupby(standalone_book.net_bp.index.to_period(freq)).mean()
                diff_groups = diff.groupby(diff.index.to_period(freq)).mean()
                base_groups = base_net.groupby(base_net.index.to_period(freq)).mean()
                ic_groups = ic_series.dropna().groupby(ic_series.dropna().index.to_period(freq)).mean()
                for stamp in stand_groups.index:
                    row = {"period": period, "window": label, "model": key,
                           "bucket": str(stamp), "standalone_net_bp": float(stand_groups.get(stamp, np.nan)),
                           "overlay_net_bp": float(diff_groups.get(stamp, np.nan)),
                           "base_net_bp": float(base_groups.get(stamp, np.nan)),
                           "rank_ic": float(ic_groups.get(stamp, np.nan)) if stamp in ic_groups.index else None}
                    target.append(row)
            print(f"{period} {label} {key}: ic={summary_rows[-1]['rank_ic']:.4f} "
                  f"standalone={summary_rows[-1]['standalone_net_bp']:.3f} "
                  f"overlay={summary_rows[-1]['overlay_net_bp']:.3f} "
                  f"[{summary_rows[-1]['overlay_low90']:.2f}, {summary_rows[-1]['overlay_high90']:.2f}]",
                  flush=True)

    # ---- persist -----------------------------------------------------------
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / f"results_{period}.csv", index=False)
    pd.DataFrame(fits).to_csv(out / f"fits_{period}.csv", index=False)
    pd.DataFrame(quarterly_rows).to_csv(out / f"quarterly_{period}.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(out / f"monthly_{period}.csv", index=False)
    pd.concat(daily_frames, ignore_index=True).to_parquet(out / f"daily_{period}.parquet", index=False)
    pd.concat(ic_frames, ignore_index=True).to_parquet(out / f"daily_ic_{period}.parquet", index=False)
    runner.dump(out / f"results_{period}.json", {
        "period": period, "role": role, "windows": [w["window"] for w in windows],
        "summary": summary_rows, "magnitude": magnitudes,
        "prereg_sha256": runner.digest(out / "prereg.json") if (out / "prereg.json").exists() else None})
    print(f"{period} done; rows={len(summary)}", flush=True)
    del market, panel
    return summary


# ----------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prereg", "run", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--period", choices=tuple(PERIODS), default="2025")
    args = parser.parse_args()
    if args.stage == "prereg":
        design = registration(args.out)
        print("prereg written", runner.digest(args.out / "prereg.json"),
              "features", design["feature_set"]["count"], flush=True)
    elif args.stage == "run":
        fit_period(args.period, args.out)
    elif args.stage == "report":
        from Reinforcement_Learning.dfq_improvements import report_ml_rolling
        report_ml_rolling.write_report(args.out)


if __name__ == "__main__":
    main()
