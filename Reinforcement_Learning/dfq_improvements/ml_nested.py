"""Nested forward ML study using only the 2024-2025 ext_v2 snapshot.

The 2026 snapshot is frozen: this module never loads it and never uses it for
feature selection, tuning, blending or evaluation.  Outer quarters are 2025Q1-Q4.
Within each outer training window, the first half selects temporally stable
features and the second half tunes models with purged forward folds.

Improvements over ``ml_rolling.py``:
1. nested forward validation with an eight-calendar-day inner purge/embargo;
2. fold-stable feature selection, performed independently in every outer window;
3. Ridge/current GBDT/shallow GBDT comparison and five offset non-overlap bagging;
4. date-equal and causal volatility/trend regime-balanced sample weights;
5. model selection by rank IC plus a cost/turnover-aware long-short proxy;
6. extending, trailing-one-year and pre-registered 50/50 blended predictions.

This is historical development on an already exposed 2025 window, not an
untouched forward claim.  No result in this module is a 2027 acceptance result.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import (
    ceiling,
    joint,
    joint_head,
    ml_rolling,
    net_eval,
    source_panels,
    source_v4,
)
from Reinforcement_Learning.dfq_robustness import common
from Reinforcement_Learning.pool import normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_ml_nested_2024_2025_2026_12_16"
PRIOR = ml_rolling.RUN
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-31")
PURGE_DAYS = 6
INNER_GAP_DAYS = 8
INNER_FOLDS = 3
SELECTION_BLOCKS = 3
MIN_FEATURES = 8
MAX_FEATURES = 20
MIN_ABS_IC = 0.005
BAG_OFFSETS = 5
COST_PER_TURNOVER_BP = 15.0
HOLD_DAYS = 5
CURRENT_GBDT = dict(ml_rolling.GBDT_PARAMS)
RIDGE_GRID = tuple({"name": f"ridge_{alpha:g}", "alpha": alpha}
                   for alpha in (1.0, 10.0, 100.0, 1000.0))
SHALLOW_GRID = (
    {"name": "stump40", "max_depth": 1, "max_leaf_nodes": 3, "max_iter": 40,
     "learning_rate": 0.05, "min_leaf_days": 10, "l2_regularization": 5.0, "max_bins": 64},
    {"name": "stump80", "max_depth": 1, "max_leaf_nodes": 3, "max_iter": 80,
     "learning_rate": 0.05, "min_leaf_days": 20, "l2_regularization": 5.0, "max_bins": 64},
    {"name": "depth2_40", "max_depth": 2, "max_leaf_nodes": 7, "max_iter": 40,
     "learning_rate": 0.05, "min_leaf_days": 20, "l2_regularization": 10.0, "max_bins": 64},
    {"name": "depth2_80", "max_depth": 2, "max_leaf_nodes": 7, "max_iter": 80,
     "learning_rate": 0.05, "min_leaf_days": 20, "l2_regularization": 10.0, "max_bins": 64},
)
MODEL_ORDER = (
    "legacy_static_gbdt", "baseline_gbdt_extending",
    "nested_ridge", "nested_gbdt_current", "nested_gbdt_shallow", "nested_gbdt_shallow_bag5",
    "rolling_ridge", "rolling_gbdt_current", "rolling_gbdt_shallow", "rolling_gbdt_shallow_bag5",
    "blend_gbdt_shallow", "blend_gbdt_shallow_bag5",
)


# --------------------------------------------------------------------- protocol
def outer_quarters():
    return ml_rolling.quarters_for("2025")


def train_bounds(test_start, scheme):
    if scheme not in ("static", "rolling"):
        raise ValueError(scheme)
    start = START if scheme == "static" else pd.Timestamp(test_start) - pd.DateOffset(years=1)
    return max(start, START), pd.Timestamp(test_start) - pd.Timedelta(days=PURGE_DAYS)


def inner_folds(dates):
    """Return forward folds from the second half; first half selects features."""
    dates = pd.DatetimeIndex(dates).sort_values().unique()
    if len(dates) < 180:
        raise ValueError("at least 180 training dates are required")
    split = len(dates) // 2
    selection = dates[:split]
    tuning = dates[split:]
    folds = []
    for number, validation in enumerate(np.array_split(tuning, INNER_FOLDS), 1):
        validation = pd.DatetimeIndex(validation)
        start = validation[0]
        train = dates[dates <= start - pd.Timedelta(days=INNER_GAP_DAYS)]
        if len(train) < 60 or len(validation) < 20:
            raise ValueError("inner fold is too small")
        folds.append({"fold": number, "train": train, "validation": validation,
                      "train_end": train[-1], "validation_start": start,
                      "validation_end": validation[-1]})
    return selection, folds


def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prereg.json"
    if path.exists():
        return runner.load(path)
    files = joint.code_hashes()
    for name in ("ml_nested.py", "ml_rolling.py", "ceiling.py", "source_panels.py", "source_v4.py"):
        file = Path(__file__).resolve().parent / name
        files[str(file.relative_to(ROOT))] = runner.digest(file)
    design = {
        "registered_on": "2026-12-16",
        "scope": "historical development only; 2025 was previously exposed; 2026 is frozen and never loaded",
        "data": {"role": "validation", "start": str(START.date()), "end": str(END.date()),
                 "snapshot": "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15/inputs/ext_v2_validation.h5",
                 "snapshot_sha256": runner.digest(source_panels.INPUTS / "ext_v2_validation.h5")},
        "outer": {"quarters": ["2025Q1", "2025Q2", "2025Q3", "2025Q4"], "purge_days": PURGE_DAYS,
                  "windows": {"static": "all history since 2024-01-01", "rolling": "trailing one calendar year"}},
        "inner": {"selection": "first half of each outer training window, three contiguous date blocks",
                  "tuning": "second half, three forward folds", "folds": INNER_FOLDS,
                  "purge_embargo_days": INNER_GAP_DAYS},
        "feature_stability": {"minimum": MIN_FEATURES, "maximum": MAX_FEATURES,
                              "minimum_abs_mean_ic": MIN_ABS_IC,
                              "rule": "same sign as full-selection IC in at least two of three blocks; "
                                      "rank by abs(mean IC) * sign consistency; fill to eight only if needed"},
        "models": {"ridge": list(RIDGE_GRID), "current_gbdt": CURRENT_GBDT,
                   "shallow_gbdt": list(SHALLOW_GRID),
                   "bag5": "five models on date-index modulo five; each fit uses non-overlapping 5-day labels"},
        "weights": {"date": "1 / valid names per date", "regime": "sqrt inverse frequency, clipped [0.5, 2]",
                    "regime_definition": "past-only 20d market return trend and 20d volatility vs prior 120d median"},
        "selection_metric": {"formula": "mean OOF IC - 0.5 * fold IC std + 0.002 * mean net proxy bp/day",
                             "proxy": "20% tails, raw 5d open-to-open labels, gross/5 - 15bp * turnover/5",
                             "note": "funding enters the outer full-cost account, not the fast inner proxy"},
        "blends": {"weight_static": 0.5, "weight_rolling": 0.5, "tuned": False},
        "evaluation": {"rank_ic": "daily cross-sectional Spearman; at least eight valid names",
                       "accounts": "5-day full-cost standalone and paired A2 overlay",
                       "intervals": "10-day circular block bootstrap, 4000 draws, nominal 90%",
                       "multiplicity": "all models are development comparisons; no family-wise confirmatory claim"},
        "code": files,
    }
    runner.dump(path, design)
    return design


# --------------------------------------------------------------------- features and weights
def _valid(panel, t):
    return panel.eligible[t] & np.isfinite(panel.y[t])


def _date_ic(x, y):
    if len(x) < 8 or np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def feature_stability(panel, dates):
    """Univariate IC stability on selection dates only; no model is fitted."""
    indices = np.where(panel.dates.isin(dates))[0]
    blocks = np.array_split(indices, SELECTION_BLOCKS)
    rows = []
    for feature, name in enumerate(panel.names):
        block_means = []
        total = []
        for block in blocks:
            values = []
            for t in block:
                mask = _valid(panel, t)
                value = _date_ic(panel.X[t, mask, feature], panel.y[t, mask])
                if np.isfinite(value):
                    values.append(value)
            block_means.append(float(np.mean(values)) if values else np.nan)
            total.extend(values)
        mean_ic = float(np.mean(total)) if total else 0.0
        direction = np.sign(mean_ic)
        consistency = int(sum(np.sign(value) == direction and value != 0
                              for value in block_means if np.isfinite(value)))
        score = abs(mean_ic) * consistency / SELECTION_BLOCKS
        rows.append({"feature": name, "feature_index": feature, "mean_ic": mean_ic,
                     **{f"block_{i}_ic": value for i, value in enumerate(block_means)},
                     "sign_consistency": consistency, "stability_score": score,
                     "valid_days": len(total)})
    table = pd.DataFrame(rows)
    qualified = table[(table.mean_ic.abs() >= MIN_ABS_IC) & (table.sign_consistency >= 2)]
    qualified = qualified.sort_values(["stability_score", "feature"], ascending=[False, True])
    selected_names = qualified.head(MAX_FEATURES).feature.tolist()
    relaxed = False
    if len(selected_names) < MIN_FEATURES:
        relaxed = True
        selected_names = table.sort_values(["stability_score", "feature"], ascending=[False, True]) \
            .head(MIN_FEATURES).feature.tolist()
    table["selected"] = table.feature.isin(selected_names)
    table["threshold_relaxed"] = relaxed
    selected = table.set_index("feature").loc[selected_names, "feature_index"].astype(int).tolist()
    return selected, table


def causal_regimes(open_panel):
    """Four past-only trend/volatility states; unknown receives neutral weight."""
    returns = open_panel.median(axis=1).pct_change(fill_method=None)
    trend = returns.rolling(20, min_periods=10).mean()
    vol = returns.rolling(20, min_periods=10).std()
    threshold = vol.rolling(120, min_periods=20).median().shift(1)
    out = pd.Series("unknown", index=open_panel.index, dtype="object")
    known = trend.notna() & vol.notna() & threshold.notna()
    out.loc[known] = ("trend_" + np.where(trend.loc[known] >= 0, "up_", "down_")
                      + np.where(vol.loc[known] >= threshold.loc[known], "hivol", "lovol"))
    return out


def _rows(panel, dates):
    mask = panel.dates.isin(dates)
    return (*panel.rows(mask), np.where(mask)[0])


def training_weights(panel, indices, regimes, *, regime_balance=True, stride=1, offset=0):
    indices = np.asarray(indices, dtype=int)[np.arange(len(indices)) % stride == offset]
    mask = np.zeros(panel.T, dtype=bool)
    mask[indices] = True
    X, y, codes, _ = panel.rows(mask)
    counts = np.bincount(codes)
    weights = (1.0 / counts[codes]).astype(float)
    regime_values = regimes.iloc[indices].to_numpy() if regime_balance else np.repeat("all", len(indices))
    unique, counts_by_regime = np.unique(regime_values, return_counts=True)
    multiplier = {name: 1.0 for name in unique}
    known = [name for name in unique if name != "unknown"]
    if regime_balance and len(known) > 1:
        raw = {name: np.sqrt(len(indices) / (len(known) * counts_by_regime[list(unique).index(name)]))
               for name in known}
        mean = np.mean(list(raw.values()))
        multiplier.update({name: float(np.clip(value / mean, 0.5, 2.0)) for name, value in raw.items()})
    weights *= np.array([multiplier[name] for name in regime_values])[codes]
    weights /= weights.mean()
    info = {"train_dates": int(len(indices)), "train_rows": int(len(y)),
            "median_names_per_date": float(np.median(counts)),
            "weight_min": float(weights.min()), "weight_max": float(weights.max()),
            "regimes": {name: int((regime_values == name).sum()) for name in unique},
            "stride": stride, "offset": offset}
    return X, y, codes, weights, info


# --------------------------------------------------------------------- models and inner scoring
def _min_leaf(params, codes, stride):
    if "min_leaf_days" not in params:
        return int(params.get("min_samples_leaf", 200))
    counts = np.bincount(codes)
    days = float(params["min_leaf_days"]) / stride
    return max(50, int(np.ceil(days * np.median(counts))))


def _estimator(family, params, codes, stride=1):
    if family == "ridge":
        return Ridge(alpha=float(params["alpha"]), fit_intercept=True)
    values = dict(params)
    values.pop("name", None)
    values.pop("min_leaf_days", None)
    values["min_samples_leaf"] = _min_leaf(params, codes, stride)
    values.setdefault("random_state", 20261215)
    return HistGradientBoostingRegressor(**values)


def predict(model, panel, features, dates):
    out = np.full((panel.T, panel.N), np.nan, dtype=float)
    indices = np.where(panel.dates.isin(dates))[0]
    columns = list(features)
    for t in indices:
        mask = panel.eligible[t]
        if mask.any():
            out[t, mask] = model.predict(panel.X[t, mask][:, columns])
    return out


def fit_predict(panel, train_dates, prediction_dates, features, family, params, regimes,
                *, weighted=True, stride=1, offset=0):
    indices = np.where(panel.dates.isin(train_dates))[0]
    if weighted:
        X, y, codes, weights, info = training_weights(
            panel, indices, regimes, stride=stride, offset=offset)
    else:
        indices = indices[np.arange(len(indices)) % stride == offset]
        mask = np.zeros(panel.T, dtype=bool)
        mask[indices] = True
        X, y, codes, _ = panel.rows(mask)
        weights = None
        counts = np.bincount(codes)
        info = {"train_dates": len(indices), "train_rows": len(y),
                "median_names_per_date": float(np.median(counts)),
                "weight_min": 1.0, "weight_max": 1.0, "regimes": {}, "stride": stride, "offset": offset}
    X = X[:, list(features)]
    model = _estimator(family, params, codes, stride)
    model.fit(X, y, sample_weight=weights)
    info["min_samples_leaf"] = _min_leaf(params, codes, stride) if family != "ridge" else None
    return model, predict(model, panel, features, prediction_dates), info


def prediction_metrics(panel, prediction, dates):
    ics, gross, net, turnovers = [], [], [], []
    previous = None
    for t in np.where(panel.dates.isin(dates))[0]:
        mask = _valid(panel, t) & np.isfinite(prediction[t]) & np.isfinite(panel.labels[t])
        if mask.sum() >= 8:
            ic = _date_ic(prediction[t, mask], panel.y[t, mask])
            if np.isfinite(ic):
                ics.append(ic)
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
        gross_bp = float(np.sum(weights * raw) * 1e4 / HOLD_DAYS)
        turnover = 0.0 if previous is None else float(0.5 * np.abs(full_weights - previous).sum())
        net_bp = gross_bp - COST_PER_TURNOVER_BP * turnover / HOLD_DAYS
        gross.append(gross_bp)
        net.append(net_bp)
        turnovers.append(turnover)
        previous = full_weights
    return {"days": len(ics), "rank_ic": float(np.mean(ics)) if ics else np.nan,
            "gross_proxy_bp": float(np.mean(gross)) if gross else np.nan,
            "net_proxy_bp": float(np.mean(net)) if net else np.nan,
            "turnover_proxy": float(np.mean(turnovers)) if turnovers else np.nan}


def tune_family(panel, train_dates, selection_dates, features, family, candidates, regimes, outer, scheme):
    _, folds = inner_folds(train_dates)
    rows = []
    for config in candidates:
        fold_metrics = []
        for fold in folds:
            _, prediction, _ = fit_predict(panel, fold["train"], fold["validation"], features,
                                           family, config, regimes, weighted=True)
            metric = prediction_metrics(panel, prediction, fold["validation"])
            fold_metrics.append(metric)
        valid_ics = [row["rank_ic"] for row in fold_metrics if np.isfinite(row["rank_ic"])]
        mean_ic = float(np.mean(valid_ics))
        fold_std = float(np.std(valid_ics, ddof=1)) if len(valid_ics) > 1 else 0.0
        net = float(np.nanmean([row["net_proxy_bp"] for row in fold_metrics]))
        score = mean_ic - 0.5 * fold_std + 0.002 * net
        row = {"outer": outer, "scheme": scheme, "family": family, "config": config["name"],
               "score": score, "inner_oof_ic": mean_ic, "fold_ic_std": fold_std,
               "inner_net_proxy_bp": net,
               "inner_gross_proxy_bp": float(np.nanmean([row["gross_proxy_bp"] for row in fold_metrics])),
               "inner_turnover_proxy": float(np.nanmean([row["turnover_proxy"] for row in fold_metrics])),
               "positive_net_folds": int(sum(row["net_proxy_bp"] > 0 for row in fold_metrics)),
               "folds": len(fold_metrics)}
        rows.append(row)
    scores = pd.DataFrame(rows).sort_values("score", ascending=False)
    best_name = scores.iloc[0].config
    best = next(config for config in candidates if config["name"] == best_name)
    return best, scores


# --------------------------------------------------------------------- outer fit
def _average(predictions):
    stack = np.stack(predictions)
    count = np.isfinite(stack).sum(axis=0)
    total = np.nansum(stack, axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def fit_period(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    registration(out)
    started = time.perf_counter()
    # This is the only market-loading call in the experiment.  The test role is
    # deliberately never referenced, and the hard assertion guards the boundary.
    market = source_panels.data_market("validation")
    if market.open.index.max() > END or market.labels.index.max() > END:
        raise RuntimeError("2026 freeze violated: validation market contains post-2025 rows")
    panel = ceiling.PanelData(market)
    if panel.dates.max() > END:
        raise RuntimeError("2026 freeze violated: feature panel contains post-2025 rows")
    regimes = causal_regimes(market.open)
    shortlist = runner.load(source_panels.RUN / "shortlist.json")
    base = shortlist["base"]
    magnitude = float((shortlist.get("magnitude") or net_eval.magnitude_stats(base))["new"])
    base_scores = source_v4.base_scores(market, base)
    all_features = list(range(len(panel.names)))
    all_2025 = panel.dates[(panel.dates >= "2025-01-01") & (panel.dates <= END)]
    predictions = {name: np.full((panel.T, panel.N), np.nan, dtype=float) for name in MODEL_ORDER}
    fits, feature_tables, cv_tables = [], [], []

    # Exact legacy annual static baseline: all features, fixed GBDT, no weights.
    legacy_dates = panel.dates[(panel.dates >= START) & (panel.dates <= "2024-12-26")]
    _, legacy_prediction, info = fit_predict(panel, legacy_dates, all_2025, all_features,
                                             "gbdt", CURRENT_GBDT, regimes, weighted=False)
    predictions["legacy_static_gbdt"] = legacy_prediction
    fits.append({"outer": "2025_all", "scheme": "legacy_static", "model": "legacy_static_gbdt",
                 "family": "gbdt", "config": "current80", "feature_count": len(all_features),
                 "features": ",".join(panel.names), "inner_oof_ic": np.nan, **info})
    print(f"legacy static fitted in {time.perf_counter() - started:.1f}s", flush=True)

    for entry in outer_quarters():
        outer, test_start, test_end = entry["quarter"], entry["test_start"], entry["test_end"]
        test_dates = panel.dates[(panel.dates >= test_start) & (panel.dates <= test_end)]
        static_start, static_end = train_bounds(test_start, "static")
        baseline_train = panel.dates[(panel.dates >= static_start) & (panel.dates <= static_end)]
        _, baseline_prediction, info = fit_predict(panel, baseline_train, test_dates, all_features,
                                                   "gbdt", CURRENT_GBDT, regimes, weighted=False)
        predictions["baseline_gbdt_extending"][np.where(panel.dates.isin(test_dates))[0]] = \
            baseline_prediction[np.where(panel.dates.isin(test_dates))[0]]
        fits.append({"outer": outer, "scheme": "static", "model": "baseline_gbdt_extending",
                     "family": "gbdt", "config": "current80", "feature_count": len(all_features),
                     "features": ",".join(panel.names), "inner_oof_ic": np.nan, **info})

        for scheme in ("static", "rolling"):
            train_start, train_end = train_bounds(test_start, scheme)
            train_dates = panel.dates[(panel.dates >= train_start) & (panel.dates <= train_end)]
            selection_dates, _ = inner_folds(train_dates)
            features, stability = feature_stability(panel, selection_dates)
            stability["outer"] = outer
            stability["scheme"] = scheme
            stability["selection_start"] = selection_dates[0]
            stability["selection_end"] = selection_dates[-1]
            feature_tables.append(stability)
            feature_names = [panel.names[index] for index in features]
            print(f"{outer} {scheme}: train={len(train_dates)}d features={len(features)}", flush=True)

            candidates = {
                "ridge": RIDGE_GRID,
                "gbdt_current": ({"name": "current80", **CURRENT_GBDT},),
                "gbdt_shallow": SHALLOW_GRID,
            }
            prefix = "nested" if scheme == "static" else "rolling"
            best_shallow = None
            for family, grid in candidates.items():
                model_name = f"{prefix}_{family}" if family == "ridge" else f"{prefix}_{family}"
                best, scores = tune_family(panel, train_dates, selection_dates, features,
                                           family, grid, regimes, outer, scheme)
                cv_tables.append(scores)
                _, prediction, info = fit_predict(panel, train_dates, test_dates, features,
                                                  family, best, regimes, weighted=True)
                test_indices = np.where(panel.dates.isin(test_dates))[0]
                predictions[model_name][test_indices] = prediction[test_indices]
                best_row = scores.iloc[0]
                fits.append({"outer": outer, "scheme": scheme, "model": model_name,
                             "family": family, "config": best["name"], "feature_count": len(features),
                             "features": ",".join(feature_names), **best_row.drop(
                                 ["outer", "scheme", "family", "config"]).to_dict(), **info})
                if family == "gbdt_shallow":
                    best_shallow = best
                print(f"  {model_name}: {best['name']} inner_ic={best_row.inner_oof_ic:.4f} "
                      f"inner_net={best_row.inner_net_proxy_bp:.2f}bp", flush=True)

            bag_name = f"{prefix}_gbdt_shallow_bag5"
            bag_predictions = []
            for offset in range(BAG_OFFSETS):
                _, bag_prediction, info = fit_predict(panel, train_dates, test_dates, features,
                                                      "gbdt", best_shallow, regimes, weighted=True,
                                                      stride=BAG_OFFSETS, offset=offset)
                bag_predictions.append(bag_prediction)
                fits.append({"outer": outer, "scheme": scheme, "model": f"{bag_name}_offset{offset}",
                             "family": "gbdt", "config": best_shallow["name"],
                             "feature_count": len(features), "features": ",".join(feature_names),
                             "inner_oof_ic": np.nan, **info})
            bag_prediction = _average(bag_predictions)
            test_indices = np.where(panel.dates.isin(test_dates))[0]
            predictions[bag_name][test_indices] = bag_prediction[test_indices]

        # Pre-registered fixed 50/50 blends: no 2025 outcome chooses the weight.
        for short, static_name, rolling_name in (
            ("gbdt_shallow", "nested_gbdt_shallow", "rolling_gbdt_shallow"),
            ("gbdt_shallow_bag5", "nested_gbdt_shallow_bag5", "rolling_gbdt_shallow_bag5"),
        ):
            predictions[f"blend_{short}"] = _average([
                predictions[static_name], predictions[rolling_name]])

    predictions = {name: values for name, values in predictions.items() if np.isfinite(values).any()}
    summary, daily, daily_ic = evaluate(market, panel, predictions, base_scores, magnitude)
    summary.to_csv(out / "results_2025.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fits_2025.csv", index=False)
    pd.concat(feature_tables, ignore_index=True).to_csv(out / "feature_stability.csv", index=False)
    pd.concat(cv_tables, ignore_index=True).to_csv(out / "inner_cv_scores.csv", index=False)
    daily.to_parquet(out / "daily_2025.parquet", index=False)
    daily_ic.to_parquet(out / "daily_ic_2025.parquet", index=False)
    quarterly = quarterly_results(daily, daily_ic)
    quarterly.to_csv(out / "quarterly_2025.csv", index=False)
    paired_comparisons(daily, daily_ic).to_csv(out / "paired_vs_legacy.csv", index=False)

    checks = baseline_reproduction_checks(daily)
    metadata = {"scope": "2024-2025 only; 2026 never loaded", "market_min": str(market.open.index.min().date()),
                "market_max": str(market.open.index.max().date()), "feature_count": len(panel.names),
                "outer_predictions": list(predictions), "baseline_checks": checks,
                "elapsed_seconds": time.perf_counter() - started,
                "prereg_sha256": runner.digest(out / "prereg.json")}
    runner.dump(out / "analysis_summary.json", metadata)
    print(f"2025 nested experiment done in {metadata['elapsed_seconds']:.1f}s; checks={checks}", flush=True)
    return summary


# --------------------------------------------------------------------- full-cost evaluation
def _drawdown(net_bp):
    nav = np.r_[1.0, np.cumprod(1.0 + np.asarray(net_bp, dtype=float) / 1e4)]
    return float((nav / np.maximum.accumulate(nav) - 1.0).min()) if len(nav) > 1 else np.nan


def evaluate(market, panel, predictions, base_scores, magnitude):
    account = common.Account(market, pd.Timestamp("2025-01-01"), END)
    base_book = account.run(account.targets(base_scores))
    base_ic = ml_rolling._ic_series(market, base_scores.to_numpy(dtype=float), "2025-01-01", END)
    rows, daily_frames, ic_frames = [], [], []
    eligible = market.eligible.to_numpy()
    for name in MODEL_ORDER:
        if name not in predictions:
            continue
        prediction = predictions[name]
        raw = pd.DataFrame(np.where(eligible, prediction, np.nan),
                           index=market.open.index, columns=market.open.columns)
        standalone = account.run(account.targets(raw))
        normed = normalize(prediction, eligible, fill=True)
        combined = normalize(base_scores.to_numpy(dtype=float) + magnitude * normed, eligible, fill=True)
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
            "max_drawdown_pct": _drawdown(standalone.net_bp) * 100,
            "price_bp": float(standalone.price_pnl_bp.mean()),
            "funding_bp": float(standalone.funding_bp.mean()),
            "fee_bp": float(standalone.fee_bp.mean()), "slip_bp": float(standalone.slip_bp.mean()),
            "turnover": float(standalone.turnover.mean()),
            "positive_months": int((monthly > 0).sum()), "months": len(monthly),
            "worst_month_net_bp": float(monthly.min()),
            "overlay_net_bp": diff_stats["mean"], "overlay_low90": diff_stats["low90"],
            "overlay_high90": diff_stats["high90"], "overlay_t": diff_stats["t"],
            "overlay_economic_pass": bool(diff_stats["mean"] >= 2.0 and diff_stats["low90"] > 0),
        })
        daily_frames.append(pd.DataFrame({
            "date": standalone.index, "model": name, "standalone_net_bp": standalone.net_bp.to_numpy(),
            "price_bp": standalone.price_pnl_bp.to_numpy(), "funding_bp": standalone.funding_bp.to_numpy(),
            "fee_bp": standalone.fee_bp.to_numpy(), "slip_bp": standalone.slip_bp.to_numpy(),
            "turnover": standalone.turnover.to_numpy(), "overlay_net_bp": overlay.net_bp.to_numpy(),
            "overlay_diff_bp": diff.to_numpy(), "base_net_bp": base_book.net_bp.to_numpy(),
        }))
        ic_frames.append(pd.DataFrame({"date": ic.index, "model": name, "ic": ic.to_numpy(),
                                       "base_ic": base_ic.reindex(ic.index).to_numpy()}))
    return pd.DataFrame(rows), pd.concat(daily_frames, ignore_index=True), pd.concat(ic_frames, ignore_index=True)


def quarterly_results(daily, daily_ic):
    rows = []
    for (model, quarter), frame in daily.groupby(["model", daily.date.dt.to_period("Q")]):
        ic = daily_ic[(daily_ic.model == model) & (daily_ic.date.dt.to_period("Q") == quarter)]
        std = frame.standalone_net_bp.std(ddof=1)
        rows.append({"model": model, "quarter": str(quarter),
                     "rank_ic": float(ic.ic.mean()),
                     "standalone_net_bp": float(frame.standalone_net_bp.mean()),
                     "overlay_net_bp": float(frame.overlay_diff_bp.mean()),
                     "sharpe": float(np.sqrt(365) * frame.standalone_net_bp.mean() / std) if std > 0 else np.nan})
    return pd.DataFrame(rows)


def paired_comparisons(daily, daily_ic, reference="legacy_static_gbdt"):
    """Paired daily deltas versus the exactly reproduced legacy static model."""
    base = daily[daily.model == reference][
        ["date", "standalone_net_bp", "overlay_diff_bp", "turnover", "fee_bp", "slip_bp"]]
    base_ic = daily_ic[daily_ic.model == reference][["date", "ic"]]
    rows = []
    for model in daily.model.unique():
        if model == reference:
            continue
        current = daily[daily.model == model]
        merged = current.merge(base, on="date", suffixes=("", "_ref"), validate="one_to_one")
        net_delta = merged.standalone_net_bp - merged.standalone_net_bp_ref
        overlay_delta = merged.overlay_diff_bp - merged.overlay_diff_bp_ref
        net_stats = joint_head.block_stats(net_delta)
        overlay_stats = joint_head.block_stats(overlay_delta)
        left_ic = daily_ic[daily_ic.model == model][["date", "ic"]]
        ic_pair = left_ic.merge(base_ic, on="date", suffixes=("", "_ref"), validate="one_to_one").dropna()
        ic_stats = joint_head.block_stats(ic_pair.ic - ic_pair.ic_ref)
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


def baseline_reproduction_checks(daily):
    path = PRIOR / "daily_2025.parquet"
    if not path.is_file():
        return {"available": False}
    prior = pd.read_parquet(path)
    checks = {"available": True}
    for new, old in (("legacy_static_gbdt", "gbdt_static"),
                     ("baseline_gbdt_extending", "gbdt_extending")):
        left = daily[daily.model == new][["date", "standalone_net_bp"]]
        right = prior[(prior.model == old) & (prior.window == "full")][["date", "standalone_net_bp"]]
        merged = left.merge(right, on="date", suffixes=("_new", "_old"), validate="one_to_one")
        delta = float((merged.standalone_net_bp_new - merged.standalone_net_bp_old).abs().max())
        checks[new] = {"days": len(merged), "max_abs_diff": delta, "pass": bool(delta <= 1e-8)}
    return checks


# --------------------------------------------------------------------- report
def write_report(out=RUN):
    out = Path(out)
    result = pd.read_csv(out / "results_2025.csv")
    result["order"] = result.model.map({name: i for i, name in enumerate(MODEL_ORDER)})
    result = result.sort_values("order")
    checks = runner.load(out / "analysis_summary.json")["baseline_checks"]
    daily = pd.read_parquet(out / "daily_2025.parquet")
    daily_ic = pd.read_parquet(out / "daily_ic_2025.parquet")
    paired = paired_comparisons(daily, daily_ic)
    paired.to_csv(out / "paired_vs_legacy.csv", index=False)
    columns = ["model", "rank_ic", "standalone_net_bp", "sharpe", "total_return_pct",
               "max_drawdown_pct", "turnover", "overlay_net_bp", "overlay_low90", "overlay_high90"]
    table = result[columns].copy()
    for column in columns[1:]:
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    indexed = result.set_index("model")
    best_ic = result.loc[result.rank_ic.idxmax()]
    best_net = result.loc[result.standalone_net_bp.idxmax()]
    best_overlay = result.loc[result.overlay_net_bp.idxmax()]
    legacy = indexed.loc["legacy_static_gbdt"]
    paired["delta_sharpe"] = paired.model.map(indexed.sharpe) - legacy.sharpe
    paired_table = paired[["model", "delta_rank_ic", "delta_ic_low90", "delta_ic_high90",
                           "delta_net_bp", "delta_net_low90", "delta_net_high90", "delta_sharpe",
                           "delta_turnover", "delta_fee_slip_bp", "delta_overlay_bp"]].copy()
    for column in paired_table.columns[1:]:
        paired_table[column] = paired_table[column].map(lambda value: f"{value:.3f}")
    shallow = indexed.loc["nested_gbdt_shallow"]
    shallow_pair = paired.set_index("model").loc["nested_gbdt_shallow"]
    ridge = indexed.loc["nested_ridge"]
    bag = indexed.loc["nested_gbdt_shallow_bag5"]
    blend = indexed.loc["blend_gbdt_shallow"]
    lines = [
        "# 2024–2025 嵌套前向 ML 改进实验", "",
        "**边界：2026 未加载、未筛选、未调参、未融合、未评估。2025 是已曝光历史开发窗，不是干净前瞻验收。**", "",
        "## 结果摘要", "",
        f"- 最高样本外 rank IC：`{best_ic.model}` = **{best_ic.rank_ic:.4f}**。",
        f"- 最高全成本单式日均净收益：`{best_net.model}` = **{best_net.standalone_net_bp:.3f} bp/日**，Sharpe **{best_net.sharpe:.3f}**。",
        f"- 最高 A2 叠加增量：`{best_overlay.model}` = **{best_overlay.overlay_net_bp:.3f} bp/日**，90% 区间 [{best_overlay.overlay_low90:.3f}, {best_overlay.overlay_high90:.3f}]。",
        "- 这些‘最高’均是 2025 开发窗内的事后描述，不构成 2027 晋级结论。", "",
        "## 效果判断", "",
        f"- **浅 GBDT 的 IC 改善最明确**：{legacy.rank_ic:.4f} → {shallow.rank_ic:.4f}；逐日配对 ΔIC={shallow_pair.delta_rank_ic:+.4f}，90% 区间 [{shallow_pair.delta_ic_low90:+.4f}, {shallow_pair.delta_ic_high90:+.4f}]。",
        f"- **但净收益和 Sharpe 没提高**：浅 GBDT 净收益差 {shallow.standalone_net_bp - legacy.standalone_net_bp:+.3f} bp/日，Sharpe 差 {shallow.sharpe - legacy.sharpe:+.3f}；A2 叠加增量 {shallow.overlay_net_bp:.3f}，仍低于原 static 的 {legacy.overlay_net_bp:.3f}。",
        f"- **交易摩擦改善**：浅 GBDT 换手 {legacy.turnover:.3f} → {shallow.turnover:.3f}，最差月净 {legacy.worst_month_net_bp:.3f} → {shallow.worst_month_net_bp:.3f} bp/日；Ridge 的最大回撤 {legacy.max_drawdown_pct:.3f}% → {ridge.max_drawdown_pct:.3f}%。",
        f"- **集成和融合未带来经济增益**：bag5 净收益 {bag.standalone_net_bp:.3f}、Sharpe {bag.sharpe:.3f}；融合虽取得最高 IC {blend.rank_ic:.4f}，但净收益 {blend.standalone_net_bp:.3f}、叠加 {blend.overlay_net_bp:.3f}，均不优于原 static。",
        f"- **预注册经济门槛**：{int(result.overlay_economic_pass.sum())}/{len(result)} 个模型通过；所有 A2 叠加区间仍跨零。", "",
        "## 全年外层样本外结果", "", table.to_markdown(index=False), "",
        "净收益、回撤和 Sharpe 均为全成本单式账户；overlay 为相对 A2 的每日净增量，单位 bp/日。", "",
        "## 相对原 static 的逐日配对差", "", paired_table.to_markdown(index=False), "",
        "IC、净收益和叠加差均为 10 日块自助的逐日配对结果；区间为名义 90%，未做模型族多重比较校正。", "",
        "## 六项优先级如何实现", "",
        "1. 外层 2025 四季度；内层前三块稳定性筛选、后三折前向调参，间隔 8 天。",
        "2. 每个训练窗独立按三时段 IC 方向一致性筛选 8–20 个特征。",
        "3. 比较 Ridge、原 GBDT、浅 GBDT；浅 GBDT 另有五个非重叠日期偏移模型集成。",
        "4. 每日等权，并只用历史 20 日趋势/波动和此前 120 日波动中位数做状态平衡。",
        "5. 内层评分同时包含 OOF IC、折间波动及扣换手代理成本的顶底 20% 多空收益；外层使用真实全成本账户。",
        "6. static、rolling 和固定 50/50 融合并列，融合权重不看 2025 结果。", "",
        "## 基线复现校验", "", f"```json\n{checks}\n```", "",
        "## 文件", "",
        "- `results_2025.csv`：全年外层样本外指标；`quarterly_2025.csv`：分季度指标。",
        "- `paired_vs_legacy.csv`：相对原 static 的逐日配对 IC、净收益、叠加和成本差。",
        "- `inner_cv_scores.csv`：内层前向 OOF 评分；`feature_stability.csv`：逐窗特征筛选记录。",
        "- `fits_2025.csv`：最终训练窗、参数、样本权重与特征；`daily_*.parquet`：日度结果。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, filename, title in (("rank_ic", "fig_ic.png", "2025 outer-OOS rank IC"),
                                    ("standalone_net_bp", "fig_net.png", "2025 full-cost net bp/day")):
        fig, ax = plt.subplots(figsize=(13, 5))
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
