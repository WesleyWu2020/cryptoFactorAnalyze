"""Post-hoc descriptive review of the ``gbdt_static`` signal in ml_rolling.

This module does NOT re-run model selection, does NOT tune anything and does
not change the pre-registered rules.  It only adds descriptive artefacts for
the already-registered ``gbdt_static`` signal (2025 full year + 2026 Q1-Q3):

* reconstructs the static predictions (refit with the exact registered code
  and verify IC and full-cost account against the stored daily files);
* cumulative net-value / drawdown curves with and without costs;
* cumulative IC curves;
* horizon IC decay and IC half-life (h = 1..10 forward open-to-open days) plus
  daily-IC autocorrelation half-life;
* monthly performance tables with price PnL / funding / fee / slippage splits;
* permutation feature importance on the frozen static GBDT.

Cost identity (same as ``common.Account``)::

    net_bp = price_pnl_bp + funding_bp - fee_bp - slip_bp

The label for horizon h is ``open[t+1+h] / open[t+1] - 1``, identical to
``factor_common.labels.make_labels`` with ``hold_days=h``; h=5 reproduces the
registered evaluation label.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import rankdata

from factor_common.labels import make_labels
from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import ceiling, ml_rolling, source_panels, source_v4
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.grammar import EXT_FEATURES, EXT_V2_FEATURES, FEATURES
from Reinforcement_Learning.pool import daily_ic

RUN = Path(__file__).resolve().parents[1] / "runs/dfq_ml_rolling_2026_12_16"
SOURCE = ml_rolling.SOURCE
HORIZONS = tuple(range(1, 31))
PERIODS = {
    "2025": {"role": "validation", "window": "full", "label": "2025 全年",
             "start": pd.Timestamp("2025-01-01"), "end": pd.Timestamp("2025-12-31")},
    "2026Q1Q3": {"role": "test", "window": "q1q3", "label": "2026 Q1–Q3",
                 "start": pd.Timestamp("2026-01-01"), "end": pd.Timestamp("2026-09-30")},
}
GBDT_SIGNALS = ("gbdt_static", "gbdt_extending", "gbdt_rolling4q")
ALL_MODELS = ("gbdt_static", "gbdt_extending", "gbdt_rolling4q",
              "ridge_static", "ridge_extending", "ridge_rolling4q")
SIGNAL_LABELS = {
    "gbdt_static": "gbdt_static",
    "gbdt_extending": "gbdt_extending",
    "gbdt_rolling4q": "gbdt_rolling4q",
    "base_A2": "A2 基准",
}
COLORS = {
    "gbdt_static": "#1f4e79",
    "gbdt_static_gross": "#7f8c8d",
    "base_A2": "#d35400",
    "overlay": "#8e44ad",
    "gbdt_extending": "#2e86c1",
    "gbdt_rolling4q": "#16a085",
}
FEATURE_GROUPS = {
    "core14": list(FEATURES),
    "intraday9": list(EXT_FEATURES),
    "new8": list(EXT_V2_FEATURES),
}
FEATURE_GROUP_LABEL = {
    "core14": "核心价量/衍生（14）",
    "intraday9": "5 分钟日内（ext_v1，9）",
    "new8": "v4 新增（ext_v2，8）",
}


# ----------------------------------------------------------------------- style
def _setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#444444",
        "axes.grid": True,
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "lines.linewidth": 1.6,
    })


# ----------------------------------------------------------------------- helpers
def _load_daily(out, period):
    frame = pd.read_parquet(out / f"daily_{period}.parquet")
    return frame[frame.window == PERIODS[period]["window"]].copy()


def _load_ic(out, period):
    frame = pd.read_parquet(out / f"daily_ic_{period}.parquet")
    return frame[frame.window == PERIODS[period]["window"]].copy()


def _model_ic(stored_ic, model):
    part = stored_ic[stored_ic.model == model].copy()
    part["date"] = pd.to_datetime(part["date"])
    return part.set_index("date")["ic"].sort_index()


def _base_ic(stored_ic):
    part = stored_ic[stored_ic.model == "gbdt_static"].copy()
    part["date"] = pd.to_datetime(part["date"])
    return part.set_index("date")["base_ic"].sort_index()


def _daily_ic_series(market, values_panel, start, end, labels=None):
    dates = market.open.index
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    eligible = market.eligible.to_numpy()
    values = np.where(eligible[mask], values_panel[mask], np.nan)
    label_panel = market.labels if labels is None else labels
    targets = label_panel.loc[mask].to_numpy(dtype=float)
    ic, count = daily_ic(values, targets, rank=True)
    valid = np.isfinite(ic) & (count >= 8)
    return pd.Series(np.where(valid, ic, np.nan), index=dates[mask], name="ic")


def _horizon_labels(market, horizon):
    usable = market.open.where(np.isfinite(market.open) & (market.open > 0))
    values = make_labels(usable, horizon)
    values = values.where(market.eligible)
    dates = values.index
    selected = (dates >= market.start) & (dates + pd.Timedelta(days=1 + horizon) <= market.maturity)
    values.loc[~selected] = np.nan
    return values


def _cmp_series(name, left, right, tol=1e-8):
    left = pd.Series(left).sort_index()
    right = pd.Series(right).sort_index()
    if not left.index.equals(right.index):
        raise AssertionError(f"{name}: index mismatch ({len(left)} vs {len(right)})")
    finite_match = left.notna().eq(right.notna())
    if not bool(finite_match.all()):
        raise AssertionError(f"{name}: finite mask mismatch on {int((~finite_match).sum())} dates")
    diff = float((left - right).abs().max()) if len(left) else 0.0
    if diff > tol:
        raise AssertionError(f"{name}: max abs diff {diff:.3e} > {tol:.1e}")
    return {"n": int(len(left)), "max_abs_diff": diff, "tolerance": tol, "pass": True}


def _fit_predict_gbdt(panel):
    """Refit the registered GBDT static / extending / rolling4q predictions."""
    dates = panel.dates
    schedule, _ = ml_rolling._schedule(PERIOD_CTX["period"])
    keys = list(GBDT_SIGNALS)
    predictions = {key: np.full((panel.T, panel.N), np.nan) for key in keys}
    models_info = {}
    # static: one fit per evaluation period (anchored at the first test date)
    period_start = schedule[0]["test_start"]
    tr_start, tr_end = ml_rolling.train_bounds(period_start, "static")
    tr_mask = (dates >= tr_start) & (dates <= tr_end)
    X, y, codes, _ = panel.rows(tr_mask)
    model, fit_ic, _ = ceiling._fit_gbdt(X, y, codes)
    mask = (dates >= PERIOD_CTX["start"]) & (dates <= PERIOD_CTX["end"])
    pred = panel.predict(model, 1.0, mask)
    predictions["gbdt_static"][mask] = pred[mask]
    models_info["gbdt_static"] = {
        "model": model, "fit_ic": float(fit_ic) if fit_ic is not None else None,
        "train_rows": int(len(y)), "train_dates": int(tr_mask.sum()),
        "train_start": str(tr_start.date()), "train_end": str(tr_end.date()),
        "test_start": str(PERIOD_CTX["start"].date()), "test_end": str(PERIOD_CTX["end"].date()),
    }
    for entry in schedule:
        quarter, test_start, test_end = entry["quarter"], entry["test_start"], entry["test_end"]
        qmask = (dates >= test_start) & (dates <= test_end)
        for scheme in ("extending", "rolling4q"):
            key = f"gbdt_{scheme}"
            tr_start, tr_end = ml_rolling.train_bounds(test_start, scheme)
            tr_mask = (dates >= tr_start) & (dates <= tr_end)
            X, y, codes, _ = panel.rows(tr_mask)
            model, fit_ic, _ = ceiling._fit_gbdt(X, y, codes)
            pred = panel.predict(model, 1.0, qmask)
            predictions[key][qmask] = pred[qmask]
            models_info.setdefault(key, {"fits": []})["fits"].append({
                "quarter": quarter, "train_start": str(tr_start.date()),
                "train_end": str(tr_end.date()), "train_rows": int(len(y)),
                "fit_ic": float(fit_ic) if fit_ic is not None else None})
    return predictions, models_info


def _half_life_from_ratio(horizons, ratios):
    """Linear-interpolated horizon where ratio first crosses 0.5 downward."""
    hs = np.asarray(horizons, dtype=float)
    rs = np.asarray(ratios, dtype=float)
    if not np.isfinite(rs[0]) or rs[0] <= 0:
        return None, "IC(h=1) 非正，不适用"
    for index in range(1, len(hs)):
        if not (np.isfinite(rs[index]) and np.isfinite(rs[index - 1])):
            continue
        if rs[index] <= 0.5 < rs[index - 1]:
            frac = (rs[index - 1] - 0.5) / (rs[index - 1] - rs[index])
            value = hs[index - 1] + frac * (hs[index] - hs[index - 1])
            return float(value), f"在 h={hs[index - 1]:.0f}~{hs[index]:.0f} 间线性插值"
    return None, f"> h={hs[-1]:.0f}（h={hs[-1]:.0f} 保留 {rs[-1]:.2%}）"


def _half_life_vs_peak(horizons, means):
    """Peak horizon and horizon where IC falls to half the peak after it."""
    hs = np.asarray(horizons, dtype=float)
    ms = np.asarray(means, dtype=float)
    finite = np.isfinite(ms)
    if not finite.any():
        return None, None, None, "无有效 IC"
    peak_index = int(np.nanargmax(ms))
    peak = float(ms[peak_index])
    if peak <= 0:
        return float(hs[peak_index]), peak, None, "峰值 IC ≤ 0，不适用"
    for index in range(peak_index + 1, len(hs)):
        if not (np.isfinite(ms[index]) and np.isfinite(ms[index - 1])):
            continue
        if ms[index] <= 0.5 * peak < ms[index - 1]:
            frac = (ms[index - 1] - 0.5 * peak) / (ms[index - 1] - ms[index])
            value = hs[index - 1] + frac * (hs[index] - hs[index - 1])
            return float(hs[peak_index]), peak, float(value), "峰值后 h 间线性插值"
    return float(hs[peak_index]), peak, None, f"峰值后未回落至一半（h={hs[-1]:.0f} 为峰值的 {ms[-1] / peak:.1%}）"


def _acf_half_life(series, max_lag=10):
    values = pd.Series(series).dropna()
    if len(values) < 20:
        return None, None, None
    acfs = []
    for lag in range(1, max_lag + 1):
        value = values.autocorr(lag=lag)
        acfs.append(value if np.isfinite(value) else np.nan)
    if not np.isfinite(acfs[0]):
        return None, None, None
    if acfs[0] <= 0.5:
        return float(acfs[0]), 1.0, "ACF(lag1) ≤ 0.5（≤1 天）"
    for lag in range(2, max_lag + 1):
        if np.isfinite(acfs[lag - 1]) and np.isfinite(acfs[lag - 2]) and acfs[lag - 1] <= 0.5 < acfs[lag - 2]:
            frac = (acfs[lag - 2] - 0.5) / (acfs[lag - 2] - acfs[lag - 1])
            return float(acfs[0]), float(lag - 1 + frac), "lag 间线性插值"
    return float(acfs[0]), None, f"> {max_lag} 天（lag{max_lag} ACF={acfs[-1]:.3f}）"


def _ranks_rows(prediction, target, groups, target_ranks):
    ics = []
    for idx, rb in zip(groups, target_ranks):
        if len(idx) < 8:
            continue
        a = prediction[idx]
        ra = rankdata(a, method="average")
        sa = ra.std()
        sb = rb.std()
        if sa == 0 or sb == 0:
            continue
        ics.append(float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb)))
    return float(np.mean(ics)) if ics else float("nan")


def _feature_importance(panel, model, mask, market, start, end, period):
    X = panel.X
    eligible = panel.eligible
    y = panel.y
    rows, targets, codes = [], [], []
    for code, t in enumerate(np.where(mask)[0]):
        keep = eligible[t] & np.isfinite(y[t])
        if int(keep.sum()) < 8:
            continue
        rows.append(X[t, keep])
        targets.append(y[t, keep])
        codes.append(np.full(int(keep.sum()), code, dtype=np.int32))
    Xr = np.concatenate(rows).astype(np.float32)
    yr = np.concatenate(targets).astype(np.float32)
    cr = np.concatenate(codes)
    groups = [np.where(cr == code)[0] for code in np.unique(cr)]
    target_ranks = [rankdata(yr[idx], method="average") for idx in groups]
    base_ic = _ranks_rows(model.predict(Xr), yr, groups, target_ranks)
    rng = np.random.default_rng(20261216 + (0 if period == "2025" else 1))
    names = list(panel.names)
    importance = {}
    for j, name in enumerate(names):
        drops = []
        for _ in range(3):
            shuffled = Xr.copy()
            for idx in groups:
                shuffled[idx, j] = Xr[idx[rng.permutation(len(idx))], j]
            perm_ic = _ranks_rows(model.predict(shuffled), yr, groups, target_ranks)
            drops.append(base_ic - perm_ic)
        importance[name] = float(np.mean(drops))
    univariate = {}
    for j, name in enumerate(names):
        series = _daily_ic_series(market, X[:, :, j], start, end)
        univariate[name] = float(series.mean()) if series.notna().any() else None
    return base_ic, univariate, importance


def _nav_from_bp(series):
    values = pd.Series(series).dropna().astype(float)
    nav = np.cumprod(1.0 + values.to_numpy() / 1e4)
    dates = pd.DatetimeIndex([values.index[0] - pd.Timedelta(days=1), *values.index])
    return pd.Series(np.concatenate([[1.0], nav]), index=dates)


def _drawdown(nav):
    return nav / np.maximum.accumulate(nav.to_numpy()) - 1.0


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.date().isoformat()
    return obj


# ----------------------------------------------------------------------- period analysis
PERIOD_CTX = {}


def _monthly_rows(frame, ic_series, period, window, model_name, diff_series=None):
    frame = frame.dropna(subset=["net"]).sort_values("date").copy()
    frame["month"] = pd.to_datetime(frame["date"]).dt.to_period("M").astype(str)
    month_ic = {}
    if ic_series is not None:
        values = pd.Series(ic_series).dropna()
        by_month = values.groupby(values.index.to_period("M").astype(str)).mean()
        month_ic = by_month.to_dict()
    diff_by_month = {}
    if diff_series is not None:
        diff_values = pd.Series(diff_series).dropna()
        diff_by_month = diff_values.groupby(diff_values.index.to_period("M").astype(str)).mean().to_dict()
    rows = []
    for month, chunk in frame.groupby("month", sort=True):
        net = chunk["net"].to_numpy(dtype=float)
        nav = np.cumprod(1.0 + net / 1e4)
        peak = np.maximum.accumulate(nav)
        mdd = float((nav / peak - 1.0).min() * 100.0)
        mean = lambda column: float(chunk[column].mean()) if column in chunk and chunk[column].notna().any() else None
        rows.append({
            "period": period, "window": window, "model": model_name, "month": month,
            "days": int(len(chunk)),
            "net_bp_day": float(net.mean()),
            "net_sum_bp": float(net.sum()),
            "net_return_pct": float((nav[-1] - 1.0) * 100.0),
            "price_bp_day": mean("price"), "funding_bp_day": mean("funding"),
            "fee_bp_day": mean("fee"), "slip_bp_day": mean("slip"),
            "turnover_day": mean("turnover"),
            "win_rate": float((net > 0).mean()),
            "max_drawdown_pct": mdd,
            "rank_ic": month_ic.get(month),
            "diff_vs_base_bp_day": diff_by_month.get(month),
        })
    return rows


def _summary_row(frame, period, window, name, ic_series=None, diff_series=None):
    frame = frame.dropna(subset=["net"]).sort_values("date")
    net = frame["net"].to_numpy(dtype=float)
    nav = np.cumprod(1.0 + net / 1e4)
    peak = np.maximum.accumulate(nav)
    days = len(net)
    std = net.std(ddof=1) if days > 1 else np.nan
    total = float((nav[-1] - 1.0) * 100.0) if days else None
    mean = lambda column: float(frame[column].mean()) if column in frame and frame[column].notna().any() else None
    row = {
        "period": period, "window": window, "instrument": name, "days": int(days),
        "total_return_pct": total,
        "annualized_return_pct": float(((1 + total / 100.0) ** (365.0 / days) - 1) * 100.0) if days and total is not None else None,
        "max_drawdown_pct": float((nav / peak - 1.0).min() * 100.0) if days else None,
        "sharpe_ann": float(np.sqrt(365.0) * net.mean() / std) if std and std > 0 else None,
        "win_rate": float((net > 0).mean()) if days else None,
        "mean_net_bp": float(net.mean()) if days else None,
        "sum_net_bp": float(net.sum()) if days else None,
        "mean_price_bp": mean("price"), "mean_funding_bp": mean("funding"),
        "mean_fee_bp": mean("fee"), "mean_slip_bp": mean("slip"),
        "mean_cost_bp": (mean("fee") + mean("slip")) if mean("fee") is not None and mean("slip") is not None else None,
        "mean_turnover": mean("turnover"),
        "mean_rank_ic": float(pd.Series(ic_series).dropna().mean()) if ic_series is not None and pd.Series(ic_series).notna().any() else None,
        "mean_diff_vs_base_bp": float(pd.Series(diff_series).dropna().mean()) if diff_series is not None and pd.Series(diff_series).notna().any() else None,
    }
    return row


def analyze_period(period, out):
    global PERIOD_CTX
    out = Path(out)
    cfg = PERIODS[period]
    PERIOD_CTX = {"period": period, **cfg}
    started = time.perf_counter()
    print(f"[{period}] loading market ...", flush=True)
    market = source_panels.data_market(cfg["role"])
    print(f"[{period}] market loaded in {time.perf_counter() - started:.1f}s "
          f"({market.open.shape[0]} days, {market.open.shape[1]} symbols, maturity={market.maturity.date()})", flush=True)
    started = time.perf_counter()
    panel = ceiling.PanelData(market)
    print(f"[{period}] feature panel X={panel.X.shape} in {time.perf_counter() - started:.1f}s", flush=True)

    started = time.perf_counter()
    predictions, models_info = _fit_predict_gbdt(panel)
    print(f"[{period}] static/extending/rolling refit in {time.perf_counter() - started:.1f}s "
          f"static_rows={models_info['gbdt_static']['train_rows']} "
          f"static_fit_ic={models_info['gbdt_static']['fit_ic']:.4f}", flush=True)

    daily = _load_daily(out, period)
    stored_ic = _load_ic(out, period)
    checks = {}

    # --- refit vs stored daily IC / account ---------------------------------
    for signal in GBDT_SIGNALS:
        recomputed = _daily_ic_series(market, predictions[signal], cfg["start"], cfg["end"])
        checks[f"ic_{period}_{signal}"] = _cmp_series(
            f"ic {period} {signal}", recomputed, _model_ic(stored_ic, signal))
    shortlist = runner.load(SOURCE / "shortlist.json")
    base_members = shortlist["base"]
    base_scores = source_v4.base_scores(market, base_members)
    base_ic_series = _daily_ic_series(market, base_scores.to_numpy(dtype=float), cfg["start"], cfg["end"])
    checks[f"ic_{period}_base_A2"] = _cmp_series(
        f"ic {period} base", base_ic_series, _base_ic(stored_ic))

    account = common.Account(market, cfg["start"], cfg["end"])
    static_prediction = pd.DataFrame(predictions["gbdt_static"],
                                     index=market.open.index, columns=market.open.columns)
    static_book = account.run(account.targets(static_prediction))
    stored_static = daily[daily.model == "gbdt_static"].copy()
    stored_static["date"] = pd.to_datetime(stored_static["date"])
    stored_static_net = stored_static.set_index("date")["standalone_net_bp"].sort_index()
    checks[f"account_{period}_static"] = _cmp_series(
        f"account {period} static", static_book.net_bp, stored_static_net)
    base_book = account.run(account.targets(base_scores))
    stored_base_net = stored_static.set_index("date")["base_net_bp"].sort_index()
    checks[f"account_{period}_base"] = _cmp_series(
        f"account {period} base", base_book.net_bp, stored_base_net)
    print(f"[{period}] consistency checks: "
          + ", ".join(f"{k.split('_')[-1]} diff={v['max_abs_diff']:.2e}" for k, v in checks.items()), flush=True)

    # --- horizon IC decay & half-life ---------------------------------------
    wave = {**{s: predictions[s] for s in GBDT_SIGNALS},
            "base_A2": base_scores.to_numpy(dtype=float)}
    horizon_frames = {}
    horizon_rows, half_rows = [], []
    for name, scores in wave.items():
        columns = {}
        for h in HORIZONS:
            labels_h = _horizon_labels(market, h)
            columns[h] = _daily_ic_series(market, scores, cfg["start"], cfg["end"], labels=labels_h)
        frame = pd.DataFrame(columns)
        horizon_frames[name] = frame
        common_mask = frame.notna().all(axis=1)
        full_mean = frame.mean()
        common_mean = frame[common_mask].mean()
        stored_mean = float(pd.Series(
            base_ic_series if name == "base_A2" else _model_ic(stored_ic, name)).dropna().mean())
        checks[f"h5_{period}_{name}"] = {
            "recomputed_h5": float(full_mean[5]), "stored_rank_ic": stored_mean,
            "max_abs_diff": abs(float(full_mean[5]) - stored_mean),
            "pass": abs(float(full_mean[5]) - stored_mean) <= 1e-8,
        }
        if not checks[f"h5_{period}_{name}"]["pass"]:
            raise AssertionError(f"h=5 IC mismatch for {period} {name}: {checks[f'h5_{period}_{name}']}")
        ratio = common_mean / common_mean[1] if common_mean[1] and np.isfinite(common_mean[1]) else common_mean * np.nan
        half, note = _half_life_from_ratio(HORIZONS, ratio.to_numpy())
        peak_h, peak_ic, peak_half, peak_note = _half_life_vs_peak(HORIZONS, common_mean.to_numpy())
        peak_ratio = common_mean / peak_ic if peak_ic and np.isfinite(peak_ic) and peak_ic > 0 else common_mean * np.nan
        acf1, acf_half, acf_note = _acf_half_life(frame[5])
        for h in HORIZONS:
            horizon_rows.append({
                "period": period, "window": cfg["window"], "signal": name, "horizon": int(h),
                "mean_ic_full": float(full_mean[h]) if np.isfinite(full_mean[h]) else None,
                "days_full": int(frame[h].notna().sum()),
                "mean_ic_common": float(common_mean[h]) if np.isfinite(common_mean[h]) else None,
                "days_common": int(common_mask.sum()),
                "ratio_to_h1": float(ratio[h]) if np.isfinite(ratio[h]) else None,
                "ratio_to_peak": float(peak_ratio[h]) if np.isfinite(peak_ratio[h]) else None,
            })
        half_rows.append({
            "period": period, "window": cfg["window"], "signal": name,
            "ic_h1": float(common_mean[1]) if np.isfinite(common_mean[1]) else None,
            "ic_h5": float(common_mean[5]) if np.isfinite(common_mean[5]) else None,
            "ic_h10": float(common_mean[10]) if np.isfinite(common_mean[10]) else None,
            "ic_h30": float(common_mean[30]) if np.isfinite(common_mean[30]) else None,
            "full_ic_h5": float(full_mean[5]) if np.isfinite(full_mean[5]) else None,
            "retention_h5": float(ratio[5]) if np.isfinite(ratio[5]) else None,
            "retention_h10": float(ratio[10]) if np.isfinite(ratio[10]) else None,
            "retention_h30": float(ratio[30]) if np.isfinite(ratio[30]) else None,
            "half_life_days": half, "half_life_note": note,
            "peak_horizon": peak_h, "peak_ic": peak_ic,
            "half_life_vs_peak_days": peak_half, "half_life_vs_peak_note": peak_note,
            "peak_retention_h30": float(common_mean[30] / peak_ic) if peak_ic and np.isfinite(common_mean[30]) else None,
            "days_common": int(common_mask.sum()),
            "acf_lag1": acf1, "acf_half_life_days": acf_half, "acf_note": acf_note,
        })
        print(f"[{period}] IC decay {name}: h1={common_mean[1]:.4f} h5={common_mean[5]:.4f} "
              f"h10={common_mean[10]:.4f} h30={common_mean[30]:.4f} peak_h={peak_h} peak_ic={peak_ic:.4f} "
              f"half_life(h1)={half if half is None else round(half, 2)} ({note}); "
              f"half_life(peak)={peak_half if peak_half is None else round(peak_half, 2)} ({peak_note}); "
              f"ACF1={acf1 if acf1 is None else round(acf1, 3)} ACF_half={acf_half if acf_half is None else round(acf_half, 2)} ({acf_note})",
              flush=True)

    # --- feature importance -------------------------------------------------
    started = time.perf_counter()
    static_mask = ((panel.dates >= cfg["start"]) & (panel.dates <= cfg["end"]))
    base_imp_ic, univariate, importance = _feature_importance(
        panel, models_info["gbdt_static"]["model"], static_mask, market,
        cfg["start"], cfg["end"], period)
    stored_static_mean = float(_model_ic(stored_ic, "gbdt_static").dropna().mean())
    checks[f"importance_base_ic_{period}"] = {
        "rows_ic": base_imp_ic, "stored_rank_ic": stored_static_mean,
        "max_abs_diff": abs(base_imp_ic - stored_static_mean),
        "pass": abs(base_imp_ic - stored_static_mean) <= 1e-6,
    }
    if not checks[f"importance_base_ic_{period}"]["pass"]:
        raise AssertionError(f"importance baseline IC mismatch: {checks[f'importance_base_ic_{period}']}")
    print(f"[{period}] feature importance done in {time.perf_counter() - started:.1f}s "
          f"(baseline rows IC={base_imp_ic:.4f})", flush=True)

    # --- monthly & summary tables ------------------------------------------
    base_dates = pd.DatetimeIndex(base_book.index)
    base_frame = pd.DataFrame({
        "date": base_dates, "net": base_book.net_bp.to_numpy(),
        "price": base_book.price_pnl_bp.to_numpy(), "funding": base_book.funding_bp.to_numpy(),
        "fee": base_book.fee_bp.to_numpy(), "slip": base_book.slip_bp.to_numpy(),
        "turnover": base_book.turnover.to_numpy(),
    })
    stored_base_ic_series = _base_ic(stored_ic)
    monthly_rows, summary_rows = [], []
    monthly_rows += _monthly_rows(base_frame, stored_base_ic_series, period, cfg["window"], "base_A2")
    summary_rows.append(_summary_row(base_frame, period, cfg["window"], "base_A2", stored_base_ic_series))

    for model in ALL_MODELS:
        part = daily[daily.model == model].copy()
        part["date"] = pd.to_datetime(part["date"])
        part = part.sort_values("date")
        frame = pd.DataFrame({
            "date": part["date"].to_numpy(),
            "net": part["standalone_net_bp"].to_numpy(),
            "price": part["standalone_price_bp"].to_numpy(),
            "funding": part["standalone_funding_bp"].to_numpy(),
            "fee": part["standalone_fee_bp"].to_numpy(),
            "slip": part["standalone_slip_bp"].to_numpy(),
            "turnover": part["standalone_turnover"].to_numpy(),
        })
        ic_series = _model_ic(stored_ic, model)
        monthly_rows += _monthly_rows(frame, ic_series, period, cfg["window"], model)
        summary_rows.append(_summary_row(frame, period, cfg["window"], model, ic_series))
        if model in GBDT_SIGNALS:
            overlay = part.set_index("date")
            overlay_price = (overlay["overlay_net_bp"] + overlay["overlay_fee_bp"]
                             + overlay["overlay_slip_bp"] - overlay["overlay_funding_bp"])
            overlay_frame = pd.DataFrame({
                "date": overlay.index, "net": overlay["overlay_net_bp"].to_numpy(),
                "price": overlay_price.to_numpy(),
                "funding": overlay["overlay_funding_bp"].to_numpy(),
                "fee": overlay["overlay_fee_bp"].to_numpy(),
                "slip": overlay["overlay_slip_bp"].to_numpy(),
                "turnover": overlay["overlay_turnover"].to_numpy(),
            })
            diff_series = overlay["overlay_diff_bp"]
            monthly_rows += _monthly_rows(overlay_frame, ic_series, period, cfg["window"],
                                          f"overlay_{model}", diff_series=diff_series)
            summary_rows.append(_summary_row(overlay_frame, period, cfg["window"],
                                             f"overlay_{model}", ic_series, diff_series))

    return {
        "period": period, "models_info": models_info, "checks": checks,
        "horizon_rows": horizon_rows, "half_rows": half_rows,
        "importance": {"base_rows_ic": base_imp_ic, "univariate": univariate,
                       "importance": importance},
        "monthly_rows": monthly_rows, "summary_rows": summary_rows,
    }


# ----------------------------------------------------------------------- plots
def _date_ticks(ax, start, end):
    ax.set_xlim(pd.Timestamp(start) - pd.Timedelta(days=2), pd.Timestamp(end) + pd.Timedelta(days=3))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))


def plot_performance(out):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4))
    for ax, period in zip(axes, PERIODS):
        cfg = PERIODS[period]
        daily = _load_daily(out, period)
        part = daily[daily.model == "gbdt_static"].copy()
        part["date"] = pd.to_datetime(part["date"])
        part = part.sort_values("date").set_index("date")
        curves = [
            ("gbdt_static 单式·全成本", part["standalone_net_bp"], COLORS["gbdt_static"], 2.3, "-"),
            ("gbdt_static 单式·仅价格 PnL（未扣成本）", part["standalone_price_bp"], COLORS["gbdt_static_gross"], 1.4, "--"),
            ("A2 基准·全成本", part["base_net_bp"], COLORS["base_A2"], 1.7, "-"),
            ("gbdt_static 叠加 A2·全成本", part["overlay_net_bp"], COLORS["overlay"], 1.7, "-"),
        ]
        for label, series, color, lw, style in curves:
            nav = _nav_from_bp(series)
            ax.plot(nav.index, nav.values, color=color, lw=lw, ls=style,
                    label=f"{label}（终值 {nav.iloc[-1]:.2f}）")
        ax.axhline(1.0, color="#8a8a8a", lw=0.8, ls="-")
        _date_ticks(ax, cfg["start"], cfg["end"])
        ax.set_title(f"{cfg['label']}：累计净值（起始 = 1.0，日复利）")
        ax.set_ylabel("累计净值")
        ax.legend(loc="upper left")
    fig.suptitle("gbdt_static 总绩效走势（全成本：净收益 = 价格 PnL + 融资 − 费用 − 滑点）",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig_performance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_drawdown(out):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 4.9))
    for ax, period in zip(axes, PERIODS):
        cfg = PERIODS[period]
        daily = _load_daily(out, period)
        part = daily[daily.model == "gbdt_static"].copy()
        part["date"] = pd.to_datetime(part["date"])
        part = part.sort_values("date").set_index("date")
        curves = [
            ("gbdt_static 单式·全成本", part["standalone_net_bp"], COLORS["gbdt_static"], 2.0, "-"),
            ("gbdt_static 单式·仅价格 PnL", part["standalone_price_bp"], COLORS["gbdt_static_gross"], 1.2, "--"),
            ("A2 基准·全成本", part["base_net_bp"], COLORS["base_A2"], 1.5, "-"),
            ("gbdt_static 叠加 A2·全成本", part["overlay_net_bp"], COLORS["overlay"], 1.5, "-"),
        ]
        for label, series, color, lw, style in curves:
            nav = _nav_from_bp(series)
            dd = _drawdown(nav) * 100.0
            ax.plot(nav.index, dd, color=color, lw=lw, ls=style,
                    label=f"{label}（最大回撤 {dd.min():.1f}%）")
            if label.startswith("gbdt_static 单式·全成本"):
                ax.fill_between(nav.index, dd, 0, color=color, alpha=0.10)
        ax.axhline(0, color="#8a8a8a", lw=0.8)
        _date_ticks(ax, cfg["start"], cfg["end"])
        ax.set_title(f"{cfg['label']}：回撤（%）")
        ax.set_ylabel("回撤（%）")
        ax.legend(loc="lower left")
    fig.suptitle("gbdt_static 净值回撤对比（成本口径同上）", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig_drawdown.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ic_cum(out):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))
    for ax, period in zip(axes, PERIODS):
        cfg = PERIODS[period]
        stored_ic = _load_ic(out, period)
        lines = [
            ("gbdt_static", _model_ic(stored_ic, "gbdt_static"), COLORS["gbdt_static"], 2.2, "-"),
            ("gbdt_extending", _model_ic(stored_ic, "gbdt_extending"), COLORS["gbdt_extending"], 1.4, "-"),
            ("gbdt_rolling4q", _model_ic(stored_ic, "gbdt_rolling4q"), COLORS["gbdt_rolling4q"], 1.4, "-"),
            ("A2 基准", _base_ic(stored_ic), COLORS["base_A2"], 1.5, "--"),
        ]
        static_values = None
        for label, series, color, lw, style in lines:
            values = series.dropna()
            if label == "gbdt_static":
                static_values = values
            cum = values.cumsum()
            ax.plot(cum.index, cum.values, color=color, lw=lw, ls=style,
                    label=f"{label}（均值 {values.mean():.3f}，终值 {cum.iloc[-1]:.1f}）")
        ax.axhline(0, color="#8a8a8a", lw=0.8)
        _date_ticks(ax, cfg["start"], cfg["end"])
        ax.set_title(f"{cfg['label']}：累计日度 rank IC（有效日 {int(static_values.notna().sum())}）")
        ax.set_ylabel("累计 rank IC（日度 IC 之和）")
        ax.legend(loc="upper left")
    fig.suptitle("IC 累计图（日度横截面 Spearman rank IC；2025/2026 分别展示）",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig_ic_cum.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ic_half_life(out, horizon, half):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.5))
    line_styles = {
        "gbdt_static": (COLORS["gbdt_static"], 2.4, "-"),
        "gbdt_extending": (COLORS["gbdt_extending"], 1.4, "-"),
        "gbdt_rolling4q": (COLORS["gbdt_rolling4q"], 1.4, "-"),
        "base_A2": (COLORS["base_A2"], 1.5, "--"),
    }
    for ax, period in zip(axes, PERIODS):
        cfg = PERIODS[period]
        part = horizon[horizon.period == period]
        half_part = half[half.period == period]
        for signal in ("gbdt_static", "gbdt_extending", "gbdt_rolling4q", "base_A2"):
            chunk = part[part.signal == signal].sort_values("horizon")
            if not len(chunk):
                continue
            color, lw, style = line_styles[signal]
            hrow = half_part[half_part.signal == signal]
            peak_h = hrow.iloc[0]["peak_horizon"] if len(hrow) else None
            peak_ic = hrow.iloc[0]["peak_ic"] if len(hrow) else None
            peak_text = f"峰值 h={int(peak_h)}" if pd.notna(peak_h) else ""
            ax.plot(chunk["horizon"], chunk["mean_ic_common"], color=color, lw=lw, ls=style,
                    marker="o" if signal == "gbdt_static" else None,
                    markersize=3.2 if signal == "gbdt_static" else None,
                    label=f"{SIGNAL_LABELS.get(signal, signal)}（{peak_text}，峰值 IC={peak_ic:.3f}）")
        static_half = half_part[half_part.signal == "gbdt_static"].iloc[0]
        peak_h = int(static_half["peak_horizon"])
        peak_ic = float(static_half["peak_ic"])
        ax.axhline(0.5 * peak_ic, color="#777777", lw=1.0, ls=":", label="static 峰值 IC 的 50%")
        if pd.notna(static_half["half_life_vs_peak_days"]):
            ax.axvline(static_half["half_life_vs_peak_days"], color=COLORS["gbdt_static"], lw=1.0, ls=":")
            ax.annotate(f"峰值后半衰期 = {static_half['half_life_vs_peak_days']:.1f} 天",
                        xy=(static_half["half_life_vs_peak_days"], 0.5 * peak_ic),
                        xytext=(12, 10), textcoords="offset points",
                        fontsize=9, color=COLORS["gbdt_static"])
        ax.axvline(5, color="#c9c9c9", lw=0.9)
        ax.text(5.3, 0.97, "h=5（评估标签）", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color="#666666")
        ax.set_xticks(list(range(1, 31, 1)))
        ax.set_xticklabels([str(v) if v in (1, 5, 10, 15, 20, 25, 30) else "" for v in range(1, 31)])
        ax.set_xlabel("前向持有期 h（天；open[t+1] → open[t+1+h]）")
        ax.set_ylabel("平均 rank IC（共同有效日）")
        ax.set_title(f"{cfg['label']}：IC 随持有期变化（1–30 天）")
        note = (f"static 相对 h=1 的半衰期：{static_half['half_life_note']}\n"
                f"static 相对峰值的半衰期：{static_half['half_life_vs_peak_note']}\n"
                f"日度 IC ACF(1)={static_half['acf_lag1']:.2f}，"
                f"ACF 半衰期：{static_half['acf_note']}")
        ax.text(0.98, 0.03, note, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.0, color="#333333",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"))
        bottom = float(part["mean_ic_common"].min())
        top = float(part["mean_ic_common"].max())
        ax.set_ylim(bottom - 0.02 * max(top - bottom, 0.05), top + 0.06 * max(top - bottom, 0.05))
        ax.legend(loc="upper left", fontsize=8.0)
    fig.suptitle("IC 半衰期：前瞻收益窗口 1–30 天的 rank IC 衰减（标签为 open[t+1+h]/open[t+1]−1）",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig_ic_half_life.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_monthly(out, monthly):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [12, 9]})
    for ax, period in zip(axes, PERIODS):
        cfg = PERIODS[period]
        part = monthly[monthly.period == period]
        static = part[part.model == "gbdt_static"].sort_values("month").reset_index(drop=True)
        base = part[part.model == "base_A2"].sort_values("month").reset_index(drop=True)
        months = static["month"].tolist()
        x = np.arange(len(months))
        static_vals = static["net_return_pct"].to_numpy(dtype=float)
        base_vals = base["net_return_pct"].to_numpy(dtype=float)
        static_colors = ["#c0392b" if v >= 0 else "#1e8449" for v in static_vals]
        ax.bar(x - 0.19, static_vals, width=0.36, color=static_colors, label="gbdt_static 单式净收益（含全部成本）")
        ax.bar(x + 0.19, base_vals, width=0.36, color="#a7b0b7", label="A2 基准净收益（含全部成本）")
        ax.axhline(0, color="#555555", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(months, rotation=45, ha="right")
        ax.set_ylabel("月净收益率（%）")
        ax.set_title(f"{cfg['label']}：每月绩效（红=正、绿=负）")
        ymax = max(static_vals.max(), base_vals.max())
        ymin = min(static_vals.min(), base_vals.min())
        span = max(ymax - ymin, 1e-6)
        for xi, value in zip(x, static_vals):
            offset = 0.015 * span if value >= 0 else -0.025 * span
            ax.text(xi - 0.19, value + offset, f"{value:.1f}", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=7.2, color="#333333")
        ax.set_ylim(ymin - 0.12 * span, ymax + 0.18 * span)
        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.plot(x, static["rank_ic"].to_numpy(dtype=float), color=COLORS["gbdt_static"],
                 lw=1.6, marker="o", markersize=3.2, label="static 月均 rank IC（右轴）")
        ax2.plot(x, base["rank_ic"].to_numpy(dtype=float), color=COLORS["base_A2"],
                 lw=1.3, ls="--", marker="s", markersize=2.8, label="base 月均 rank IC（右轴）")
        ax2.set_ylabel("月均 rank IC")
        ax2.axhline(0, color="#999999", lw=0.6, ls=":")
        handles, labels = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles + handles2, labels + labels2, loc="upper left", fontsize=8.0)
        ax2.set_xlim(-0.7, len(months) - 0.3)
    fig.suptitle("月度绩效：净收益已扣除交易手续费、滑点与融资（月内日复利）",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig_monthly.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cost_bridge(out, monthly):
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), gridspec_kw={"width_ratios": [12, 9]})
    components = [
        ("price", "价格 PnL", "#2e86c1"),
        ("funding", "融资", "#8e44ad"),
        ("neg_fee", "费用（−）", "#e67e22"),
        ("neg_slip", "滑点（−）", "#c0392b"),
    ]
    for ax, period in zip(axes, PERIODS):
        cfg = PERIODS[period]
        part = monthly[(monthly.period == period) & (monthly.model == "gbdt_static")].sort_values("month").reset_index(drop=True)
        months = part["month"].tolist()
        x = np.arange(len(months))
        pos_bottom = np.zeros(len(months))
        neg_bottom = np.zeros(len(months))
        for key, label, color in components:
            if key == "price":
                values = part["price_bp_day"].to_numpy(dtype=float)
            elif key == "funding":
                values = part["funding_bp_day"].to_numpy(dtype=float)
            elif key == "neg_fee":
                values = -part["fee_bp_day"].to_numpy(dtype=float)
            else:
                values = -part["slip_bp_day"].to_numpy(dtype=float)
            pos = np.maximum(values, 0.0)
            neg = np.minimum(values, 0.0)
            ax.bar(x, pos, bottom=pos_bottom, width=0.68, color=color, label=label)
            ax.bar(x, neg, bottom=neg_bottom, width=0.68, color=color)
            pos_bottom += pos
            neg_bottom += neg
        net = part["net_bp_day"].to_numpy(dtype=float)
        ax.scatter(x, net, color="black", marker="D", s=28, zorder=5, label="净收益（含全部成本）")
        ax.axhline(0, color="#555555", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(months, rotation=45, ha="right")
        ax.set_ylabel("月内日均 bp/日")
        ax.set_title(f"{cfg['label']}：月度成本桥（月内日均）")
        ax.legend(loc="lower left", ncol=2, fontsize=7.8)
    fig.suptitle("gbdt_static 单式：价格 PnL 与融资/费用/滑点的月度拆解（bp/日）",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig_cost_bridge.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(out, importance):
    frame = importance.sort_values("mean_importance", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    y = np.arange(len(frame))
    ax.barh(y + 0.19, frame["importance_2025"], height=0.36, color="#1f4e79", label="2025 全年")
    ax.barh(y - 0.19, frame["importance_2026"], height=0.36, color="#e67e22", label="2026 Q1–Q3")
    ax.axvline(0, color="#777777", lw=0.9)
    labels = [f"{name}  [{group}]" for name, group in zip(frame["feature"], frame["group"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("置换重要性：打乱该特征后日均 rank IC 的下降量（越大越重要；可为负）")
    ax.set_title("gbdt_static 特征重要性（按两期均值排序，Top 15 / 31）")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------- main
def run(out=RUN):
    out = Path(out)
    _setup_style()
    period_results = {}
    monthly_rows, summary_rows, horizon_rows, half_rows, imp_rows = [], [], [], [], []
    summary = {"generated_on": "2026-12-16", "scope": "post-hoc descriptive review of gbdt_static; "
               "does not alter prereg thresholds or conclusions", "periods": {}}
    for period in PERIODS:
        result = analyze_period(period, out)
        period_results[period] = result
        monthly_rows += result["monthly_rows"]
        summary_rows += result["summary_rows"]
        horizon_rows += result["horizon_rows"]
        half_rows += result["half_rows"]
        imp = result["importance"]
        tag = "2025" if period == "2025" else "2026"
        features = list(imp["importance"].keys())
        imp_rows.append(pd.DataFrame({
            "feature": features,
            "group": ["core14" if f in FEATURE_GROUPS["core14"] else
                      ("intraday9" if f in FEATURE_GROUPS["intraday9"] else "new8") for f in features],
            f"univariate_ic_{tag}": [imp["univariate"][f] for f in features],
            f"importance_{tag}": [imp["importance"][f] for f in features],
        }))
        summary["periods"][period] = {
            "fit": {k: {kk: vv for kk, vv in v.items() if kk != "model"}
                    for k, v in result["models_info"].items()},
            "checks": result["checks"],
            "feature_base_rows_ic": imp["base_rows_ic"],
        }
        # free memory before next market
        gc.collect()

    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(out / "monthly_performance_all.csv", index=False)
    for period in PERIODS:
        monthly[monthly.period == period].to_csv(out / f"monthly_performance_{period}.csv", index=False)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(out / "performance_summary.csv", index=False)
    horizon_frame = pd.DataFrame(horizon_rows)
    horizon_frame.to_csv(out / "ic_horizon.csv", index=False)
    half_frame = pd.DataFrame(half_rows)
    half_frame.to_csv(out / "ic_half_life.csv", index=False)
    importance = imp_rows[0].merge(imp_rows[1], on="feature", suffixes=("", "_dup"))
    importance = importance.drop(columns=[c for c in importance.columns if c.endswith("_dup")])
    # merge kept group from first frame; check second group matches
    importance["mean_importance"] = 0.5 * (importance["importance_2025"] + importance["importance_2026"])
    importance = importance.sort_values("mean_importance", ascending=False).reset_index(drop=True)
    importance.to_csv(out / "feature_importance.csv", index=False)

    # figures
    plot_performance(out)
    plot_drawdown(out)
    plot_ic_cum(out)
    plot_ic_half_life(out, horizon_frame, half_frame)
    plot_monthly(out, monthly)
    plot_cost_bridge(out, monthly)
    plot_feature_importance(out, importance)

    summary["static_fit"] = {k: v for k, v in period_results["2025"]["models_info"]["gbdt_static"].items()
                             if k != "model"}
    summary["generated_files"] = [
        "monthly_performance_all.csv", "monthly_performance_2025.csv",
        "monthly_performance_2026Q1Q3.csv", "performance_summary.csv", "ic_horizon.csv",
        "ic_half_life.csv", "feature_importance.csv", "fig_performance.png",
        "fig_drawdown.png", "fig_ic_cum.png", "fig_ic_half_life.png", "fig_monthly.png",
        "fig_cost_bridge.png", "fig_feature_importance.png", "analysis_summary.json",
    ]
    runner.dump(out / "analysis_summary.json", _jsonable(summary))
    print("done", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("run",))
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
