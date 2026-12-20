"""50-factor breadth experiment: A / B / C / D on one h=3 calendar.

Every arm shares the frozen 2024-2026 daily panel, the h=3 execution calendar
anchored on 2024-01-01, the seven-factor common universe, five groups, 50%
gross, 5% single-name cap, next-open execution, 5bp fee, 10bp slippage and
actual funding.  ``B`` and ``C`` differ only in the input feature set;
``C`` and ``D`` differ only in the in-window screening rule.

``A`` is the seven-factor baseline (equal weight primary, quarterly Expanding
strong control).  ``B`` is Ridge on the seven factors.  ``C`` is Ridge on the
frozen 50-factor pool.  ``D`` applies coverage and redundancy screening inside
each training window and then the same Ridge.

Nothing here writes to factor caches, the frozen panel or production configs.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.grouping import assign_groups
from factor_common.metrics import _daily_ic, summarize_returns
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.main_walkforward import file_hash, read_panel
from portfolio.portfolio_builder.composite import weighted_composite_score
from portfolio.walkforward import SearchConfig, account_targets, quarterly_windows
from portfolio.walkforward_data import build_targets as build_composite_targets

from . import comparison as paired
from .artifacts import _json_safe, _package_versions, write_json
from .breadth50_pool import load_pool
from .config import Config
from .dataset import rank_panel, stack_matrix
from .models import load_model, save_model
from .residual_comparison import baseline_scores, forward_returns
from .residual_targets import group_labels, map_pool_targets, pool_members
from .robust_comparison import validation_windows
from .targets import build_targets

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "reports/portfolio/quarterly_sharpe_oos_20260701_20261002/inputs/panel"
WEIGHTS = ROOT / "reports/portfolio/quarterly_sharpe_oos_20260701_20261002/expanding/weights.parquet"
GLOBAL_START = pd.Timestamp("2024-01-01")
HORIZON = 3
N_GROUPS = 5
ALPHAS = (1e-4, 1e-2, 1.0)
COVERAGE_FLOOR = 0.90
CORRELATION_CAP = 0.85
ARMS = ("equal_h3", "expanding_h3", "B", "C", "D", "M_long", "M_short", "M_both")
LABELS = {
    "equal_h3": "A 七因子等权（h=3同频）",
    "expanding_h3": "A 七因子Expanding（h=3同频）",
    "B": "B 七因子 Ridge",
    "C": "C 50因子 Ridge",
    "D": "D 50因子 筛选后 Ridge",
    "M_long": "M-long 只换多头（空头沿用A）",
    "M_short": "M-short 只换空头（多头沿用A）",
    "M_both": "M-both 两边都换（= C）",
}
PERIODS = {"2025": ("2025-01-01", "2025-12-31"),
           "2026": ("2026-01-01", "2026-10-02"),
           "full": ("2025-01-01", "2026-10-02")}
LIMITATION = (
    "DEVELOPMENT_DIAGNOSTIC：2025/2026 已被多轮研究反复查看，不是未见样本外；"
    "50 因子池本身是事后构建的，家族配额参考了评估期数据。"
    "所有臂共用冻结 2024-2026 日频面板、h=3 调仓日历（锚点 2024-01-01）、五分组、"
    "总名义敞口 50%、单币 5%、次日 open 执行、单边手续费 5bp、单边滑点 10bp、实际资金费；"
    "2026-10-02 开盘清仓并保留终止成本，365 天年化、无风险利率 0。"
    "B→C 只改特征集；C→D 只改训练窗内的筛选规则。"
    "不含盘口冲击、保证金与强平建模；2026Q4 只覆盖到面板末端。"
)


def experiment_config() -> Config:
    return Config(holding_days=HORIZON, target_type="rank_return",
                  candidate_overrides={"ridge": [{"alpha": alpha} for alpha in ALPHAS]})


def date_mask(index, start, end_exclusive, holding_days=HORIZON) -> np.ndarray:
    dates = pd.DatetimeIndex(index)
    exits = dates + pd.Timedelta(days=holding_days + 1)
    return ((dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end_exclusive))
            & (exits < pd.Timestamp(end_exclusive)))


def subset(frame, dates):
    dates = dates if isinstance(dates, pd.DatetimeIndex) else pd.DatetimeIndex(dates)
    return frame.loc[frame.index.get_level_values("date").isin(dates)]


class FixedFeatures:
    """Explicit ordered feature list with missing indicators, never dropping rows."""

    def __init__(self, factors, name):
        self.factors = tuple(factors)
        self.name = name

    @property
    def columns(self):
        return self.factors + tuple(f"__missing__{factor}" for factor in self.factors)

    def transform(self, panel: pd.DataFrame):
        if not self.factors:
            raise ValueError("feature set is empty")
        missing = [factor for factor in self.factors if factor not in panel.columns]
        if missing:
            raise ValueError(f"panel is missing factors: {missing}")
        values = panel.loc[:, list(self.factors)].astype("float64")
        present = values.notna().any(axis=1).rename("present")
        indicators = values.isna().astype("float64")
        indicators.columns = [f"__missing__{factor}" for factor in self.factors]
        features = pd.concat([values.fillna(0.0), indicators], axis=1).loc[:, list(self.columns)]
        return features.astype("float64"), present


def extend_features(panel, values, names):
    """Rank-panel for ``names`` on the seven-factor common universe of ``panel``.

    Each factor's frozen direction is applied exactly once, here.  The seven
    baseline factors take their direction from ``BASELINE_DIRECTION``; the 43
    additions take theirs from ``final_pool.csv``.
    """
    directions = {member.factor_id: member.direction for member in load_pool()}
    base, common = paired.feature_panel(panel)
    frame = pd.DataFrame(index=base.index)
    for name in names:
        direction = float(directions.get(name, 1))
        if name in base.columns:
            frame[name] = base[name] * direction
        else:
            matrix = values[name].reindex_like(panel.opens).where(common)
            frame[name] = rank_panel(stack_matrix(matrix)).reindex(base.index) * direction
    return frame.sort_index(), common


def supervised_labels(history, common, config):
    return build_targets(history.opens, common, config)


def screen_features(frame, rows, baseline_columns):
    """Coverage filter then redundancy clustering, using fit rows only.

    The seven baseline factors are always retained: they define the universe
    and the mapping, so removing them would change the experiment, not the
    feature set.  Ties inside a correlation cluster are broken by coverage
    and then by the frozen pool order, never by realised returns.
    """
    fit = frame.loc[rows]
    eligible = list(frame.columns)
    coverage = fit.notna().mean()
    kept = [name for name in eligible if name in baseline_columns or coverage[name] >= COVERAGE_FLOOR]
    if not kept:
        raise ValueError("screening removed every feature")
    excluded = [name for name in eligible if name not in kept]
    order = {name: index for index, name in enumerate(eligible)}
    subset_frame = fit.loc[:, kept]
    ranks = subset_frame.rank(axis=0, method="average")
    corr = ranks.corr(method="pearson")
    parent = {name: name for name in kept}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    for i, left in enumerate(kept):
        for right in kept[i + 1:]:
            value = corr.at[left, right]
            if np.isfinite(value) and abs(value) >= CORRELATION_CAP:
                union(left, right)
    groups: dict[str, list[str]] = {}
    for name in kept:
        groups.setdefault(find(name), []).append(name)
    retained = []
    dropped = []
    for members in groups.values():
        members.sort(key=lambda name: (-float(coverage[name]), order[name]))
        retained.append(members[0])
        dropped.extend(members[1:])
    retained.sort(key=lambda name: order[name])
    return {"retained": retained, "dropped": excluded + dropped,
            "coverage": {name: float(coverage[name]) for name in eligible},
            "clusters": {root: members for root, members in groups.items() if len(members) > 1}}


def _inner_metrics(prediction, label_frame, groups, window, panel):
    """Mean RankIC on the score window (labels already matured by masking)."""
    if isinstance(prediction, pd.DataFrame):
        prediction = prediction.iloc[:, 0]
    score = prediction.unstack("instrument")
    labels = label_frame["raw_return"].unstack("instrument").reindex_like(score)
    daily = _daily_ic(score, labels).set_index("date")
    daily["rank_ic"] = pd.to_numeric(daily["rank_ic"], errors="coerce")
    daily["n_pairs"] = pd.to_numeric(daily["n_pairs"], errors="coerce")
    daily = daily.loc[daily.n_pairs.ge(20) & np.isfinite(daily.rank_ic)]
    if daily.empty:
        return float("nan")
    return float(daily.rank_ic.mean())


def fit_fold(panel, values, fold, directory=None, prediction_end=None,
             arms=("B", "C"), residual_only=False):
    """Train the requested arms for one quarter, refit winners, and predict."""
    config = experiment_config()
    known = fold.retrain_at - pd.Timedelta(days=1)
    history = panel.slice(GLOBAL_START, known)
    names = [member.factor_id for member in load_pool()]
    frame, common = extend_features(history, values, names)
    baseline_columns = [name for name in names[:7]]
    targets = supervised_labels(history, common, config).reindex(frame.index)
    axis = pd.DatetimeIndex(frame.index.get_level_values("date").unique()).sort_values()
    records, fitted, screens = [], {}, []
    started = time.monotonic()
    windows = validation_windows(fold, True)
    trial_sets = {"B": baseline_columns, "C": names, "D": names}
    for arm in arms:
        columns = trial_sets[arm]
        for number, window in enumerate(windows):
            fit_dates = axis[date_mask(axis, GLOBAL_START, window.stop_start)]
            score_dates = axis[date_mask(axis, window.score_start, window.end_exclusive)]
            if len(fit_dates) < 60 or len(score_dates) < 20:
                raise ValueError(f"insufficient {fold.quarter}/{arm}/window{number}")
            base_fit = subset(frame, fit_dates)
            base_score = subset(frame, score_dates)
            kept = columns
            if arm == "D":
                screen = screen_features(base_fit, np.ones(len(base_fit), dtype=bool),
                                         baseline_columns)
                kept = screen["retained"]
                screens.append({"quarter": fold.quarter, "arm": arm, "window": number,
                                "kept": len(kept), "dropped": len(screen["dropped"]),
                                "features": kept})
            X_fit = FixedFeatures(kept, arm).transform(base_fit)[0]
            X_score = FixedFeatures(kept, arm).transform(base_score)[0]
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
    for arm in arms:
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
    # Refit on every mature row, then predict the quarter.
    mature = axis[date_mask(axis, GLOBAL_START, known)]
    X_mature = subset(frame, mature)
    y_mature = targets.loc[X_mature.index, "target"]
    stop = min(fold.prediction_end, pd.Timestamp(prediction_end)) if prediction_end is not None else fold.prediction_end
    predict_frame, _ = extend_features(panel.slice(fold.retrain_at, stop), values, names)
    predict_frame = predict_frame.reindex(columns=frame.columns)
    final, models, reloaded, used = {}, {}, {}, {}
    for arm in arms:
        columns = trial_sets[arm]
        kept = columns
        if arm == "D":
            screen = screen_features(X_mature, np.ones(len(X_mature), dtype=bool), baseline_columns)
            kept = screen["retained"]
            screens.append({"quarter": fold.quarter, "arm": arm, "phase": "refit",
                            "kept": len(kept), "dropped": len(screen["dropped"]),
                            "features": kept})
        X_ref = FixedFeatures(kept, arm).transform(X_mature)[0]
        X_pred = FixedFeatures(kept, arm).transform(predict_frame)[0]
        keep = y_mature.notna().to_numpy()
        model = fit_model_ridge(chosen[arm], X_ref.loc[keep], y_mature.loc[keep])
        predictions = pd.Series(model.predict(X_pred), index=X_pred.index, name="factor")
        final[arm] = predictions
        models[arm] = model
        used[arm] = list(X_pred.columns)
        if directory is not None:
            dest = Path(directory) / "models" / fold.quarter / arm
            dest.mkdir(parents=True, exist_ok=True)
            save_model(model, dest)
            restored = load_model(dest)
            again = pd.Series(restored.predict(X_pred), index=X_pred.index)
            drift = float(np.nanmax(np.abs(again.to_numpy() - predictions.to_numpy())))
            if drift > 1e-12:
                raise AssertionError(f"{fold.quarter}/{arm} reload drift {drift}")
            reloaded[arm] = drift
    receipt = _json_safe({
        "quarter": fold.quarter, "knowledge_end": known,
        "effective_date": fold.retrain_at + pd.Timedelta(days=1),
        "history_start": GLOBAL_START, "chosen_alpha": chosen,
        "windows": len(windows), "records": records, "used_columns": used,
        "screens": screens,
        "max_label_exit": str(pd.Timestamp(targets.loc[X_mature.index, "exit_date"].max()).date()),
        "seconds": time.monotonic() - started,
    })
    if directory is not None:
        dest = Path(directory) / "models" / fold.quarter
        dest.mkdir(parents=True, exist_ok=True)
        # Per-arm receipts, so a later screening pass cannot clobber the B/C
        # evidence with its own single-arm record.
        for arm in arms:
            arm_receipt = _json_safe({
                "quarter": fold.quarter, "arm": arm, "knowledge_end": known,
                "effective_date": fold.retrain_at + pd.Timedelta(days=1),
                "history_start": GLOBAL_START, "chosen_alpha": chosen[arm],
                "windows": len(windows), "used_columns": used[arm],
                "records": [row for row in records if row["arm"] == arm],
                "screens": [row for row in screens if row.get("arm") == arm],
                "max_label_exit": str(pd.Timestamp(targets.loc[X_mature.index, "exit_date"].max()).date()),
                "seconds": time.monotonic() - started,
                "reload_max_abs_diff": reloaded,
            })
            write_json(dest / f"audit_{arm}.json", arm_receipt)
            table.loc[table.arm.eq(arm)].to_parquet(dest / f"candidates_{arm}.parquet")
        for arm, prediction in final.items():
            prediction.rename("score").reset_index().to_parquet(dest / f"{arm}_predictions.parquet")
        merged = {path.stem.replace("audit_", ""): json.loads(path.read_text())
                  for path in sorted(dest.glob("audit_*.json"))}
        write_json(dest / "audit.json", merged)
    return {"records": table, "chosen": chosen, "scores": final, "receipt": receipt,
            "reload_max_abs_diff": reloaded, "screens": screens}


def fit_model_ridge(alpha, X, y):
    from .models import fit_model
    return fit_model("ridge", {"alpha": alpha}, X, y.to_numpy(), experiment_config())


def build_score_matrix(panel, fits, arm):
    matrix = pd.DataFrame(np.nan, index=panel.opens.index, columns=panel.opens.columns)
    for result in fits.values():
        score = result["scores"][arm]
        values = score.unstack("instrument")
        matrix.loc[values.index, values.columns] = values.values
    return matrix


def leg_split(target):
    long = target.clip(lower=0)
    short = target.clip(upper=0)
    return long, short


def blend_legs(target_long, target_short):
    return target_long.add(target_short, fill_value=0.0)


def arms_from_scores(panel, h3, arms, fits, include_d):
    """Map model scores through the identical baseline pool re-ranking rule."""
    scores, weights = baseline_scores(panel)
    common = common_universe(panel)
    masked = {key: value.where(common) for key, value in scores.items()}
    equal_targets = paired.score_targets(h3, masked["equal"])[0]
    expanding_targets = build_composite_targets(h3, weights)[0]
    groups, _ = assign_groups(masked["equal"], N_GROUPS)
    control = map_pool_targets(equal_targets, masked["equal"], None, groups)
    pd.testing.assert_frame_equal(control, equal_targets, check_exact=True)
    zero = pd.DataFrame(0.0, index=masked["equal"].index, columns=masked["equal"].columns)
    zero_control = map_pool_targets(equal_targets, masked["equal"], zero, groups)
    pd.testing.assert_frame_equal(zero_control, equal_targets, check_exact=True)
    out = {"equal_h3": equal_targets, "expanding_h3": expanding_targets,
           "baseline_ctrl": control}
    score_matrices = {"equal_h3": masked["equal"], "expanding_h3": masked["expanding"],
                      "baseline_ctrl": masked["equal"]}
    for arm in arms:
        if arm == "D" and not include_d:
            continue
        matrix = build_score_matrix(panel, fits, arm)
        masked_score = matrix.where(common)
        out[arm] = map_pool_targets(equal_targets, masked["equal"], masked_score, groups)
        score_matrices[arm] = masked_score
    if "C" in out:
        long_c, short_c = leg_split(out["C"])
        long_a, short_a = leg_split(equal_targets)
        out["M_both"] = out["C"].copy()
        out["M_long"] = blend_legs(long_c, short_a)
        out["M_short"] = blend_legs(long_a, short_c)
        score_matrices["M_both"] = score_matrices["C"]
        score_matrices["M_long"] = score_matrices["C"].where(long_c > 0, masked["equal"])
        score_matrices["M_short"] = score_matrices["C"].where(short_c < 0, masked["equal"])
    return out, score_matrices, masked, groups, equal_targets


def verify_fixed_legs(targets, equal_targets):
    """M-long must keep the baseline short leg exactly and vice versa."""
    long_m, short_m = leg_split(targets["M_long"])
    long_a, short_a = leg_split(equal_targets)
    pd.testing.assert_frame_equal(short_m, short_a, check_exact=True)
    long_s, short_s = leg_split(targets["M_short"])
    pd.testing.assert_frame_equal(long_s, long_a, check_exact=True)
    pd.testing.assert_frame_equal(targets["M_both"], targets["C"], check_exact=True)
    return {"M_long_short_leg_exact": True, "M_short_long_leg_exact": True,
            "M_both_equals_C": True}


__all__ = [
    "ARMS", "ALPHAS", "LABELS", "LIMITATION", "PERIODS", "HORIZON",
    "FixedFeatures", "arms_from_scores", "build_score_matrix", "experiment_config",
    "extend_features", "fit_fold", "screen_features", "verify_fixed_legs",
]
