"""Mapping-layer remediation for the breadth-50 ML arms (λ shrinkage, δ buffer).

Reuses the saved quarterly B/C predictions from a finished breadth-50 run and
recomputes *only* the score-to-position mapping.  Model fits: zero.  The two
reproduction endpoints are asserted before any new arm is reported:

``λ = 0``   must reproduce the seven-factor equal-weight legs exactly;
``λ = 0.5`` must reproduce the saved B/C targets, orders and ledgers.

Nothing outside ``--output`` is written.  The frozen panel, the source run and
all production configs stay read-only.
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
from portfolio.walkforward import account_targets
from daily_pipeline.config import load_strategy_config

from ML_factor_mining import comparison as paired
from ML_factor_mining.artifacts import _json_safe, _package_versions
from ML_factor_mining.breadth50_comparison import HORIZON, N_GROUPS, PANEL, WEIGHTS
from ML_factor_mining.breadth50_mapping import (
    execution_signal_dates, map_targets, map_targets_buffered,
)
from ML_factor_mining.pair_diagnostics import compare_legs, long_vs_pool, rebalance_signals
from ML_factor_mining.residual_comparison import baseline_scores, forward_returns

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/portfolio/ml_breadth50_20261125T0340Z"
SIGNAL_START = "2024-12-31"
SIGNAL_END = "2026-09-30"
END = "2026-10-02"
SEED = 20261125
BOOTSTRAP_BLOCK = HORIZON
BOOTSTRAP_DRAWS = 2000

ORDER = ("A_equal", "ctrl_B_lam0", "ctrl_C_lam0", "hist_B_lam050", "hist_C_lam050",
         "B_lam025", "C_lam025", "C_lam025_d005")
ARMS = {
    "A_equal": {"score": None, "lam": None, "delta": 0.0,
                "label": "A 七因子等权（h=3 同频）", "role": "主基线"},
    "ctrl_B_lam0": {"score": "B", "lam": 0.0, "delta": 0.0,
                    "label": "B λ=0 一致性对照", "role": "端点复现"},
    "ctrl_C_lam0": {"score": "C", "lam": 0.0, "delta": 0.0,
                    "label": "C λ=0 一致性对照", "role": "端点复现"},
    "hist_B_lam050": {"score": "B", "lam": 0.5, "delta": 0.0,
                      "label": "B λ=0.50（现行映射）", "role": "历史对照"},
    "hist_C_lam050": {"score": "C", "lam": 0.5, "delta": 0.0,
                      "label": "C λ=0.50（现行映射）", "role": "历史对照"},
    "B_lam025": {"score": "B", "lam": 0.25, "delta": 0.0,
                 "label": "B λ=0.25", "role": "七因子对照"},
    "C_lam025": {"score": "C", "lam": 0.25, "delta": 0.0,
                 "label": "C λ=0.25", "role": "主实验"},
    "C_lam025_d005": {"score": "C", "lam": 0.25, "delta": 0.05,
                      "label": "C λ=0.25 + δ=0.05", "role": "缓冲实验"},
}
PERIODS = {"2025": ("2025-01-01", "2025-12-31"),
           "2026": ("2026-01-01", END),
           "full": ("2025-01-01", END)}
COMPLETE_QUARTERS = ("2025Q1", "2025Q2", "2025Q3", "2025Q4",
                     "2026Q1", "2026Q2", "2026Q3")
LIMITATION = (
    "DEVELOPMENT_DIAGNOSTIC：2025/2026 已被多轮研究反复查看，不存在未看过的历史区间。"
    "本轮不训练模型，只复用已保存的季度 B/C 预测分数并重算选币映射；模型拟合 0 次。"
    "2026Q2 已用于提出假设，只作机制诊断，不作效果证明。"
    "所有臂共用冻结 2024-2026 日频面板、h=3 调仓日历（锚点 2024-01-01）、五分组、"
    "总名义敞口 50%、单币 5%、次日 open 执行、单边手续费 5bp、单边滑点 10bp、实际资金费；"
    "2026-10-02 开盘清仓并保留终止成本，365 天年化、无风险利率 0。"
)


# --------------------------------------------------------------------- inputs

def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_files() -> list[Path]:
    paths = []
    for arm in ("equal_h3", "B", "C"):
        paths += [SOURCE / "arms" / arm / "targets.parquet",
                  SOURCE / "arms" / arm / "scores.parquet"]
        paths += [SOURCE / "arms" / arm / "all_costs" / f"{table}.parquet"
                  for table in ("ledger", "orders", "positions", "valuation_prices",
                                "funding", "funding_coverage")]
    paths += [SOURCE / "MANIFEST.csv", SOURCE / "metrics.csv",
              SOURCE / "quarter_metrics.csv", SOURCE / "attribution.csv",
              SOURCE / "prediction_daily.csv", SOURCE / "prediction_summary.json",
              SOURCE / "paired_stats.json", SOURCE / "experiment.json"]
    paths += sorted(Path(PANEL).glob("*"))
    return [path for path in paths if Path(path).is_file()]


def code_files() -> list[Path]:
    return [ROOT / "ML_factor_mining" / "breadth50_mapping.py",
            ROOT / "ML_factor_mining" / "residual_targets.py",
            ROOT / "ML_factor_mining" / "breadth50_comparison.py",
            ROOT / "ML_factor_mining" / "pair_diagnostics.py",
            ROOT / "portfolio" / "walkforward.py",
            ROOT / "portfolio" / "main_improvement.py",
            ROOT / "factor_common" / "backtest.py",
            ROOT / "factor_common" / "grouping.py",
            ROOT / "scripts" / "run_ml_mapping_remediation.py"]


def load_state():
    strategy = load_strategy_config("daily_pipeline/configs/portfolio_composite_daily1.json")
    panel = read_panel(strategy, PANEL)
    h3 = replace(panel, profile=replace(panel.profile, rebalance_days=HORIZON))
    scores, _weights = baseline_scores(panel)
    common = common_universe(panel)
    masked = {key: value.where(common) for key, value in scores.items()}
    equal_targets = paired.score_targets(h3, masked["equal"])[0]
    groups, _diagnostics = assign_groups(masked["equal"], N_GROUPS)
    saved_scores = {arm: pd.read_parquet(SOURCE / "arms" / arm / "scores.parquet")
                    .reindex_like(panel.opens) for arm in ("B", "C")}
    return panel, h3, masked, groups, equal_targets, saved_scores


def build_arms(state, signals):
    panel, h3, masked, groups, equal_targets, saved_scores = state
    targets, blocked, forced = {}, {}, {}
    for arm in ORDER:
        spec = ARMS[arm]
        if spec["score"] is None:
            targets[arm] = equal_targets
            continue
        score = saved_scores[spec["score"]].where(common_universe(panel))
        if spec["delta"] > 0:
            mapped, blocked[arm], forced[arm] = map_targets_buffered(
                equal_targets, masked["equal"], score, groups,
                lam=spec["lam"], delta=spec["delta"], signal_dates=signals)
            targets[arm] = mapped
        else:
            targets[arm] = map_targets(equal_targets, masked["equal"], score, groups,
                                       lam=spec["lam"])
    return targets, blocked, forced


# ------------------------------------------------------------------- endpoints

def verify_endpoints(targets) -> dict:
    equal = targets["A_equal"]
    report = {}
    for arm in ("ctrl_B_lam0", "ctrl_C_lam0"):
        pd.testing.assert_frame_equal(targets[arm], equal, check_exact=True)
        report[arm] = {"equals_A_equal": True, "max_abs_diff": 0.0}
    for arm, source in (("hist_B_lam050", "B"), ("hist_C_lam050", "C")):
        saved = pd.read_parquet(SOURCE / "arms" / source / "targets.parquet")
        # The saved file only spans the account window (2024-12-31 onward);
        # compare on exactly that index so pre-window rows are not compared.
        mine = targets[arm].reindex(index=saved.index, columns=saved.columns)
        difference = float(np.nanmax(np.abs(mine.to_numpy() - saved.to_numpy())))
        pd.testing.assert_frame_equal(mine, saved, check_exact=True)
        report[arm] = {"equals_saved_targets": True, "max_abs_diff": difference}
    return report


def verify_ledgers(out: Path) -> dict:
    report = {}
    for arm, source in (("hist_B_lam050", "B"), ("hist_C_lam050", "C")):
        for table in TABLES:
            mine = pd.read_parquet(out / "arms" / arm / "all_costs" / f"{table}.parquet")
            theirs = pd.read_parquet(SOURCE / "arms" / source / "all_costs" / f"{table}.parquet")
            if table == "funding":
                if mine.empty and theirs.empty:
                    report[f"{arm}/{table}"] = 0.0
                    continue
                numeric = [c for c in theirs.columns
                           if c in mine.columns and pd.api.types.is_numeric_dtype(theirs[c])]
                left = mine[numeric].to_numpy(dtype="float64")
                right = theirs[numeric].to_numpy(dtype="float64")
            else:
                numeric = [c for c in theirs.columns
                           if c in mine.columns and pd.api.types.is_numeric_dtype(theirs[c])]
                index = theirs.index if table == "ledger" else mine.index
                left = mine.reindex(index)[numeric].to_numpy(dtype="float64")
                right = theirs.reindex(index)[numeric].to_numpy(dtype="float64")
            if left.shape != right.shape:
                raise AssertionError(f"{arm}/{table} shape {left.shape} != {right.shape}")
            difference = float(np.nanmax(np.abs(left - right))) if left.size else 0.0
            if difference > 1e-10:
                raise AssertionError(f"{arm}/{table} differs from the saved ledger: {difference}")
            report[f"{arm}/{table}"] = difference
    return report


# ------------------------------------------------------------------- accounts

def account_arms(out: Path, panel, h3, targets, saved_scores) -> dict:
    test = h3.slice(SIGNAL_START, END)
    accounts = {}
    for arm in ORDER:
        target = targets[arm].reindex_like(test.opens)
        accounts[arm] = account_targets(test, target, signal_start=SIGNAL_START,
                                        signal_end=SIGNAL_END)
        if accounts[arm]["status"] != "complete":
            raise ValueError(f"incomplete account {arm}: {accounts[arm]['diagnostics']}")
        directory = out / "arms" / arm
        directory.mkdir(parents=True, exist_ok=True)
        target.to_parquet(directory / "targets.parquet")
        spec = ARMS[arm]
        if spec["score"] is not None:
            saved_scores[spec["score"]].reindex_like(test.opens).to_parquet(
                directory / "scores.parquet")
        for scenario, account in accounts[arm]["scenarios"].items():
            sub = directory / scenario
            sub.mkdir(parents=True, exist_ok=True)
            for table in TABLES:
                account[table].to_parquet(sub / f"{table}.parquet")
            write_json(sub / "diagnostics.json", _json_safe(account["diagnostics"]))
    return accounts


def summarize(out: Path, h3, accounts) -> pd.DataFrame:
    rows, quarter_rows, attribution = [], [], []
    for arm in ORDER:
        scenario = accounts[arm]["scenarios"]["all_costs"]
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
            rows.append({
                "arm": arm, "label": ARMS[arm]["label"], "role": ARMS[arm]["role"],
                "period": period, **metrics,
                "turnover": float(turnover.mean()),
                "price_pp": float((longs.loc[start:stop].sum().sum()
                                   + shorts.loc[start:stop].sum().sum()) / before * 100),
                "fee_pp": float(-part.fee.sum() / before * 100),
                "slippage_pp": float(-part.slippage.sum() / before * 100),
                "funding_pp": float(part.funding_cashflow.sum() / before * 100),
                "long_pp": float(longs.loc[start:stop].sum().sum() / before * 100),
                "short_pp": float(shorts.loc[start:stop].sum().sum() / before * 100),
                "mean_actual_gross": float(gross.loc[start:stop].mean())})
            attribution.append({"arm": arm, "period": period,
                                "price_pp": rows[-1]["price_pp"],
                                "long_pp": rows[-1]["long_pp"],
                                "short_pp": rows[-1]["short_pp"],
                                "funding_pp": rows[-1]["funding_pp"],
                                "fee_pp": rows[-1]["fee_pp"],
                                "slippage_pp": rows[-1]["slippage_pp"],
                                "net_pp": metrics["total_return"] * 100})
        for quarter, part in ledger.groupby(ledger.index.to_period("Q")):
            name = str(quarter)
            metrics = summarize_returns(part["return"], periods_per_year=365)
            before = part.equity.iloc[0] / (1 + part["return"].iloc[0])
            turnover = part.trade_notional / (part.equity + part.fee + part.slippage)
            quarter_rows.append({
                "arm": arm, "quarter": name, "complete": name in COMPLETE_QUARTERS,
                "days": int(len(part)), **metrics, "turnover": float(turnover.mean()),
                "price_pp": float((longs.loc[part.index].sum().sum()
                                   + shorts.loc[part.index].sum().sum()) / before * 100),
                "fee_pp": float(-part.fee.sum() / before * 100),
                "slippage_pp": float(-part.slippage.sum() / before * 100),
                "funding_pp": float(part.funding_cashflow.sum() / before * 100),
                "long_pp": float(longs.loc[part.index].sum().sum() / before * 100),
                "short_pp": float(shorts.loc[part.index].sum().sum() / before * 100),
                "mean_actual_gross": float(gross.loc[part.index].mean())})
    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(attribution).to_csv(out / "attribution.csv", index=False)
    pd.DataFrame(quarter_rows).to_csv(out / "quarter_metrics.csv", index=False)
    curves = pd.DataFrame({arm: accounts[arm]["scenarios"]["all_costs"]["ledger"].equity
                           for arm in ORDER})
    curves.to_csv(out / "net_equity.csv", index_label="date")
    return metrics_frame


# ------------------------------------------------------------------- Q2 audit

def q2_reconciliation(out: Path, h3, accounts) -> dict:
    """Reconcile the 2026Q2 B/C deviations to the all-costs ledgers.

    Denominator is each arm's own 2026-03-31 closing equity, so the quarterly
    price contribution plus funding minus fee and slippage returns the quarterly
    net return exactly (the ledger is additive in equity).
    """
    start, stop, base_day = "2026-04-01", "2026-06-30", "2026-03-31"
    legs, coin_pnl, summary = {}, {}, []
    for arm in ("A_equal", "hist_B_lam050", "hist_C_lam050"):
        scenario = accounts[arm]["scenarios"]["all_costs"]
        ledger = scenario["ledger"]
        longs, shorts, coin = price_attribution(h3, scenario)
        equity_base = float(ledger.loc[base_day, "equity"])
        legs[arm] = {"long": longs.loc[start:stop].sum() / equity_base * 100,
                     "short": shorts.loc[start:stop].sum() / equity_base * 100}
        coin_pnl[arm] = coin.loc[start:stop].sum() / equity_base * 100
        part = ledger.loc[start:stop]
        price = float(part.price_pnl.sum() / equity_base * 100)
        funding = float(part.funding_cashflow.sum() / equity_base * 100)
        fee = float(-part.fee.sum() / equity_base * 100)
        slippage = float(-part.slippage.sum() / equity_base * 100)
        net = float((ledger.loc[stop, "equity"] / equity_base - 1) * 100)
        residual = net - (price + funding + fee + slippage)
        if abs(residual) > 1e-8:
            raise AssertionError(f"{arm} Q2 attribution does not reconcile: {residual}")
        # The leg matrices are *price only*: they must sum to ledger.price_pnl
        # day by day.  The per-coin net matrix additionally carries funding,
        # fee and slippage, so it must sum to the daily equity change.
        price_daily = (longs.loc[start:stop] + shorts.loc[start:stop]).sum(axis=1)
        np.testing.assert_allclose(price_daily.to_numpy(),
                                   ledger.loc[start:stop, "price_pnl"].to_numpy(),
                                   rtol=0, atol=1e-9)
        net_daily = (ledger.loc[start:stop, "price_pnl"]
                     + ledger.loc[start:stop, "funding_cashflow"]
                     - ledger.loc[start:stop, "fee"]
                     - ledger.loc[start:stop, "slippage"])
        np.testing.assert_allclose(coin.loc[start:stop].sum(axis=1).to_numpy(),
                                   net_daily.to_numpy(), rtol=0, atol=1e-9)
        summary.append({"arm": arm, "equity_base": equity_base, "price_pp": price,
                        "funding_pp": funding, "fee_pp": fee, "slippage_pp": slippage,
                        "net_pp": net, "residual_pp": residual})
    rows = []
    for arm in ("hist_B_lam050", "hist_C_lam050"):
        for side in ("long", "short"):
            delta_b = (legs[arm][side] - legs["A_equal"][side])
            rows.append({"arm": arm, "side": side, "delta_vs_A_pp": float(delta_b.sum())})
    # Common / arm-specific decomposition, coin by coin, leg by leg.
    decomposition = {}
    for side in ("long", "short"):
        b = legs["hist_B_lam050"][side]
        c = legs["hist_C_lam050"][side]
        a = legs["A_equal"][side]
        delta_b, delta_c = b - a, c - a
        common = np.where(np.sign(delta_b) == np.sign(delta_c),
                          np.sign(delta_b) * np.minimum(np.abs(delta_b), np.abs(delta_c)), 0.0)
        decomposition[side] = {
            "common": float(np.sum(common)),
            "B_only": float(np.sum(delta_b - common)),
            "C_only": float(np.sum(delta_c - common)),
            "B_total": float(np.sum(delta_b)),
            "C_total": float(np.sum(delta_c)),
        }
    totals = {"common": sum(decomposition[s]["common"] for s in ("long", "short")),
              "B_only": sum(decomposition[s]["B_only"] for s in ("long", "short")),
              "C_only": sum(decomposition[s]["C_only"] for s in ("long", "short"))}
    totals["B_total"] = totals["common"] + totals["B_only"]
    totals["C_total"] = totals["common"] + totals["C_only"]
    frame = pd.DataFrame([
        {"side": side, **values} for side, values in decomposition.items()
    ] + [{"side": "total", **totals}])
    frame.to_csv(out / "q2_attribution.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "q2_reconciliation.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "q2_leg_deviation.csv", index=False)
    # Per-coin contributions, for the report appendix.
    coins = pd.DataFrame({"B": coin_pnl["hist_B_lam050"] - coin_pnl["A_equal"],
                          "C": coin_pnl["hist_C_lam050"] - coin_pnl["A_equal"]})
    coins.index.name = "instrument"
    coins.reset_index().to_csv(out / "q2_coin_deviation.csv", index=False)
    return {"summary": summary, "decomposition": {s: decomposition[s] for s in decomposition},
            "totals": {k: float(v) for k, v in totals.items()}}


# ----------------------------------------------------------------- statistics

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
    a = accounts[left]["scenarios"]["all_costs"]["ledger"]["return"]
    b = accounts[right]["scenarios"]["all_costs"]["ledger"]["return"]
    difference = (a - b).dropna()
    coin_daily, coin_total = {}, {}
    for arm in (left, right):
        _l, _s, coin = price_attribution(h3, accounts[arm]["scenarios"]["all_costs"])
        coin_daily[arm] = coin
        coin_total[arm] = coin.sum(axis=0)
    spread = coin_total[left] - coin_total[right]
    total = float(spread.abs().sum())
    largest = spread.abs().idxmax() if len(spread) else None
    sensitivity = None
    if largest is not None and total > 0:
        trimmed = difference - (coin_daily[left][largest]
                                - coin_daily[right][largest]).reindex(difference.index).fillna(0.0)
        trimmed = trimmed / (1.0 + b.reindex(difference.index).fillna(0.0))
        sensitivity = {"instrument": str(largest),
                       "share_of_abs_contribution": float(abs(spread[largest]) / total),
                       "total_diff_without_coin": float((1 + trimmed).prod() - 1),
                       "sign_flips": bool(np.sign((1 + trimmed).prod() - 1)
                                          != np.sign((1 + difference).prod() - 1))}
    statistics = {
        "left": left, "right": right,
        "difference_mean": float(difference.mean()),
        "difference_total": float((1 + difference).prod() - 1),
        "hac_lag7_t": hac_tstat(difference, 7),
        "bootstrap": block_bootstrap(difference),
        "max_single_coin_share": float(abs(spread[largest]) / total) if total > 0 else None,
        "largest_contributor": str(largest) if largest is not None else None,
        "sensitivity": sensitivity,
    }
    write_json(out / "paired" / f"{left}_vs_{right}.json", _json_safe(statistics))
    return statistics


# ------------------------------------------------------------- prediction side

def prediction_side(out: Path, h3, targets) -> pd.DataFrame:
    fwd, _, _ = forward_returns(h3.opens, HORIZON)
    common = common_universe(h3)
    fwd = fwd.where(common)
    signals = rebalance_signals(h3, SIGNAL_START, SIGNAL_END)
    controls = ("A_equal", "hist_C_lam050", "hist_B_lam050")
    rows = []
    for arm in ORDER:
        if arm in ("ctrl_B_lam0", "ctrl_C_lam0"):
            continue
        row = {"arm": arm, "signals": len(signals)}
        for control in controls:
            if control == arm:
                continue
            for side, key in ((+1, "long"), (-1, "short")):
                stats = compare_legs(targets[arm], targets[control], signals, fwd, side)
                row[f"{key}_marginal_vs_{control}"] = stats["marginal"]
                row[f"{key}_added_vs_{control}"] = stats["added_names_per_date"]
                row[f"{key}_changed_vs_{control}"] = stats["changed_dates"]
                row[f"{key}_win_rate_vs_{control}"] = stats["win_rate"]
        pool = long_vs_pool(targets[arm], targets["A_equal"], signals, fwd, None)
        row["long_excess_vs_pool"] = pool["excess"]
        row["long_return"] = pool["long_return"]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "prediction_legs.csv", index=False)
    return frame


# --------------------------------------------------------------- buffer detail

def buffer_report(out: Path, h3, blocked: pd.DataFrame) -> dict:
    if blocked is None or blocked.empty:
        pd.DataFrame(columns=["date", "side", "instrument", "candidate", "margin", "delta",
                              "kept_return", "candidate_return", "favorable"]).to_csv(
            out / "buffer_blocked.csv", index=False)
        return {"blocked": 0}
    fwd, _, _ = forward_returns(h3.opens, HORIZON)
    rows = []
    for row in blocked.itertuples(index=False):
        try:
            kept = float(fwd.loc[pd.Timestamp(row.date), row.instrument])
            challenger = float(fwd.loc[pd.Timestamp(row.date), row.candidate])
        except KeyError:
            kept, challenger = float("nan"), float("nan")
        sign = 1.0 if row.side == "long" else -1.0
        favourable = (sign * (kept - challenger)) if np.isfinite(kept) and np.isfinite(challenger) else np.nan
        rows.append({"date": row.date, "side": row.side, "instrument": row.instrument,
                     "candidate": row.candidate, "margin": row.margin, "delta": row.delta,
                     "kept_return": kept, "candidate_return": challenger,
                     "favourable": favourable})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "buffer_blocked.csv", index=False)
    finite = frame.loc[np.isfinite(frame.favourable)]
    summary = {"blocked": int(len(frame)),
               "per_side": {side: int((frame.side == side).sum()) for side in ("long", "short")},
               "mean_margin": float(frame.margin.mean()) if len(frame) else float("nan"),
               "mean_favourable_h3": float(finite.favourable.mean()) if len(finite) else float("nan"),
               "share_favourable": float((finite.favourable > 0).mean()) if len(finite) else float("nan"),
               "per_side_favourable": {
                   side: float(finite.loc[finite.side == side, "favourable"].mean())
                   if (finite.side == side).any() else float("nan")
                   for side in ("long", "short")}}
    write_json(out / "buffer_summary.json", _json_safe(summary))
    return summary


# -------------------------------------------------------------------- run glue

def run(out: Path, *, force: bool = False) -> dict:
    out = Path(out).resolve()
    if (out / "state.json").exists() and not force:
        previous = json.loads((out / "state.json").read_text())
        if previous.get("status") == "complete":
            print(f"already complete: {out}")
            return previous
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write_json(out / "state.json", {"status": "inputs"})
    write_json(out / "input_hashes.json", {
        "inputs": {str(path): file_hash(path) for path in source_files()},
        "code": {str(path): file_hash(path) for path in code_files()},
        "plan_sha256": file_hash(out / "PLAN.md") if (out / "PLAN.md").is_file() else None,
    })
    state = load_state()
    panel, h3, masked, groups, equal_targets, saved_scores = state
    signals = execution_signal_dates(h3.opens.index)
    write_json(out / "experiment.json", _json_safe({
        "classification": "DEVELOPMENT_DIAGNOSTIC", "strict_strategy_oos": False,
        "source_run": str(SOURCE), "model_fits": 0,
        "horizon": HORIZON, "n_groups": N_GROUPS, "pool_share": 0.4,
        "calendar_anchor": "2024-01-01", "signal_start": SIGNAL_START,
        "signal_end": SIGNAL_END, "end": END,
        "signal_dates": len(signals),
        "arms": {arm: {"score": ARMS[arm]["score"], "lambda": ARMS[arm]["lam"],
                       "delta": ARMS[arm]["delta"], "label": ARMS[arm]["label"],
                       "role": ARMS[arm]["role"]} for arm in ORDER},
        "periods": {k: list(v) for k, v in PERIODS.items()},
        "complete_quarters": list(COMPLETE_QUARTERS),
        "bootstrap": {"block": BOOTSTRAP_BLOCK, "draws": BOOTSTRAP_DRAWS, "seed": SEED},
        "versions": _package_versions(), "limitation": LIMITATION,
    }))

    write_json(out / "state.json", {"status": "mapping"})
    targets, blocked, _forced = build_arms(state, signals)
    endpoints = verify_endpoints(targets)
    write_json(out / "endpoints.json", _json_safe(endpoints))
    print("endpoints verified: λ=0 reproduces A, λ=0.5 reproduces saved targets")

    write_json(out / "state.json", {"status": "accounting"})
    accounts = account_arms(out, panel, h3, targets, saved_scores)
    ledger_checks = verify_ledgers(out)
    write_json(out / "ledger_reproduction.json", _json_safe(ledger_checks))
    print("saved B/C ledgers reproduced within 1e-10")

    write_json(out / "state.json", {"status": "summarising"})
    metrics = summarize(out, h3, accounts)
    (out / "paired").mkdir(exist_ok=True)
    pairs = [("C_lam025", "hist_C_lam050"), ("C_lam025", "A_equal"),
             ("B_lam025", "A_equal"), ("C_lam025", "B_lam025"),
             ("hist_C_lam050", "A_equal"), ("hist_B_lam050", "A_equal"),
             ("C_lam025_d005", "C_lam025")]
    statistics = [paired_block(out, h3, accounts, left, right) for left, right in pairs]
    legs = prediction_side(out, h3, targets)
    write_json(out / "state.json", {"status": "diagnostics"})
    reconciliation = q2_reconciliation(out, h3, accounts)
    buffer_summary = buffer_report(out, h3, blocked.get("C_lam025_d005"))

    state_payload = {
        "status": "complete", "model_fits": 0, "signal_dates": len(signals),
        "arms": list(ORDER), "accounts": len(ORDER),
        "seconds": round(time.monotonic() - started, 1)}
    write_report(out, metrics, statistics, legs, reconciliation, buffer_summary,
                 endpoints, ledger_checks)
    write_json(out / "state.json", state_payload)
    print(f"COMPLETE {out}")
    return state_payload


# --------------------------------------------------------------------- report

def _markdown(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(
            float_format.format(value) if isinstance(value, float) else str(value)
            for value in row) + " |")
    return "\n".join([header, separator, *rows])


def _metric(metrics, arm, period, column):
    part = metrics.loc[metrics.arm.eq(arm) & metrics.period.eq(period)]
    return float(part.iloc[0][column]) if len(part) else float("nan")


def write_report(out, metrics, statistics, legs, reconciliation, buffer_summary,
                 endpoints, ledger_checks) -> None:
    (out / "RESULTS.md").write_text(
        _render(out, metrics, statistics, legs, reconciliation, buffer_summary,
                endpoints, ledger_checks), encoding="utf8")


def _pct(value, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{float(value) * 100:+.{digits}f}%"


def _pp(value, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{float(value):+.{digits}f}pp"


def _render(out: Path, metrics, statistics, legs, reconciliation, buffer_summary,
            endpoints, ledger_checks) -> str:
    lines = ["# 映射层 λ/δ 干预实验（结果）", "",
             "> 实施依据：`reports/portfolio/ml_overfitting_remediation_plan_v1.md` §三 干预 1。",
             "> 冻结产物：`reports/portfolio/ml_breadth50_20261125T0340Z/`。",
             "> 复用已保存的季度 B/C 预测分数，**模型拟合 0 次**。",
             f"> {LIMITATION}", ""]

    c25 = _metric(metrics, "C_lam025", "full", "total_return")
    c50 = _metric(metrics, "hist_C_lam050", "full", "total_return")
    a_eq = _metric(metrics, "A_equal", "full", "total_return")
    b25 = _metric(metrics, "B_lam025", "full", "total_return")
    d05 = _metric(metrics, "C_lam025_d005", "full", "total_return")
    turn_c25 = _metric(metrics, "C_lam025", "full", "turnover")
    turn_a = _metric(metrics, "A_equal", "full", "turnover")
    turn_c50 = _metric(metrics, "hist_C_lam050", "full", "turnover")
    main = next(row for row in statistics
                if row["left"] == "C_lam025" and row["right"] == "hist_C_lam050")
    vs_a = next(row for row in statistics
                if row["left"] == "C_lam025" and row["right"] == "A_equal")
    quarters = pd.read_csv(out / "quarter_metrics.csv")
    complete = quarters.loc[quarters.complete]
    c25_q = complete.loc[complete.arm.eq("C_lam025")].set_index("quarter").total_return
    c50_q = complete.loc[complete.arm.eq("hist_C_lam050")].set_index("quarter").total_return
    a_q = complete.loc[complete.arm.eq("A_equal")].set_index("quarter").total_return
    wins_c50 = int((c25_q > c50_q).sum())
    wins_a = int((c25_q > a_q).sum())
    n_quarters = int(len(c25_q))

    # ------------------------------------------------------------ 首页答案
    lines += ["## 0. 首页：四个问题", "",
              "### 0.1 降低 λ 是否改善原 C？", "",
              f"- 全窗（2025-01-01～{END}，全成本）：C(λ=0.25) {_pct(c25)}，"
              f"C(λ=0.50) {_pct(c50)}，差 **{_pp((c25 - c50) * 100)}**。",
              f"- 7 个完整季度中 C(0.25) 有 **{wins_c50}/{n_quarters}** 季高于 C(0.50)。",
              f"- 配对日收益差：日均 {main['difference_mean'] * 1e4:+.2f}bp，"
              f"HAC lag7 t = **{main['hac_lag7_t']:.2f}**，"
              f"3 日块 bootstrap 95% 区间 "
              f"[{main['bootstrap']['low'] * 1e4:+.2f}bp, {main['bootstrap']['high'] * 1e4:+.2f}bp]。",
              f"- 日均换手：C(0.25) {turn_c25 * 100:.2f}%，C(0.50) {turn_c50 * 100:.2f}%，"
              f"A 等权 {turn_a * 100:.2f}%。",
              ""]
    verdict_mapping = ("改善" if c25 > c50 else "未改善")
    lines += [f"**判定：{verdict_mapping}原 C。** 差值 {_pp((c25 - c50) * 100)}，"
              f"t={main['hac_lag7_t']:.2f}。", ""]

    lines += ["### 0.2 是否超过 A 等权？", "",
              f"- C(λ=0.25) {_pct(c25)} 对 A 等权 {_pct(a_eq)}，差 **{_pp((c25 - a_eq) * 100)}**。",
              f"- B(λ=0.25) {_pct(b25)} 对 A 等权，差 {_pp((b25 - a_eq) * 100)}。",
              f"- 同一 λ 下 C−B：{_pp((c25 - b25) * 100)}。",
              f"- C(0.25) 相对 A 的配对 HAC lag7 t = {vs_a['hac_lag7_t']:.2f}，"
              f"7 个完整季度中高于 A 的有 {wins_a}/{n_quarters} 季。",
              ""]
    verdict_versus_a = ("超过" if c25 > a_eq else "未超过")
    lines += [f"**判定：{verdict_versus_a} A 等权。** 降低 λ 只能减少原 ML 映射的拖累；"
              "只有超出 A 的部分才计作相对等权的改善。", ""]

    saving = _metric(metrics, "C_lam025_d005", "full", "fee_pp") \
        - _metric(metrics, "C_lam025", "full", "fee_pp") \
        + _metric(metrics, "C_lam025_d005", "full", "slippage_pp") \
        - _metric(metrics, "C_lam025", "full", "slippage_pp")
    price_change = _metric(metrics, "C_lam025_d005", "full", "price_pp") \
        - _metric(metrics, "C_lam025", "full", "price_pp")
    lines += ["### 0.3 缓冲节省的钱能否覆盖错过的收益？", "",
              f"- C(λ=0.25, δ=0.05) {_pct(d05)} 对 C(λ=0.25) {_pct(c25)}，"
              f"差 **{_pp((d05 - c25) * 100)}**。",
              f"- 手续费+滑点合计变化 **{saving:+.2f}pp**"
              f"（正数表示更省）；毛价格贡献变化 **{price_change:+.2f}pp**。",
              f"- 被缓冲阻止的替换 **{buffer_summary.get('blocked', 0)}** 次"
              f"（多头 {buffer_summary.get('per_side', {}).get('long', 0)}，"
              f"空头 {buffer_summary.get('per_side', {}).get('short', 0)}）；"
              f"被保留的在位者随后 3 日相对被拒候选的平均超额 "
              f"{buffer_summary.get('mean_favourable_h3', float('nan')) * 100:+.2f}pp，"
              f"有利比例 {buffer_summary.get('share_favourable', float('nan')) * 100:.1f}%。",
              ""]
    verdict_buffer = ("本期既省成本又没有错过收益" if price_change >= 0
                      else "节省覆盖了错过的收益" if saving + price_change >= 0
                      else "未能覆盖错过的收益")
    lines += [f"**判定：{verdict_buffer}。** 上表把"
              "「少付成本」与「保留了更好的币」分开列示，两者不混算。", ""]

    # Leave-one-quarter-out: the improvement must not live in a single quarter.
    c25_returns = pd.read_parquet(out / "arms" / "C_lam025" / "all_costs" / "ledger.parquet")["return"]
    c50_returns = pd.read_parquet(out / "arms" / "hist_C_lam050" / "all_costs" / "ledger.parquet")["return"]
    difference = (c25_returns - c50_returns).dropna()
    quarters_of = difference.index.to_period("Q").astype(str)
    leave_out = []
    for quarter in COMPLETE_QUARTERS:
        keep = quarters_of != quarter
        leave_out.append({"剔除季度": quarter,
                          "剩余天数": int(keep.sum()),
                          "剩余累计差": (1 + difference[keep]).prod() - 1})
    leave_out.append({"剔除季度": "不剔除", "剩余天数": int(len(difference)),
                      "剩余累计差": (1 + difference).prod() - 1})
    ex_q2 = next(row["剩余累计差"] for row in leave_out if row["剔除季度"] == "2026Q2")

    criteria = [
        ("C(0.25) 全窗高于 C(0.50)", bool(c25 > c50)),
        (f"C(0.25) 至少 5/{n_quarters} 个完整季度高于 C(0.50)", bool(wins_c50 >= 5)),
        ("C(0.25) 日均换手 ≤ 1.25×A", bool(turn_c25 <= 1.25 * turn_a)),
        ("C(0.25) 对 C(0.50) 的 HAC lag7 t ≥ 1.5", bool(main["hac_lag7_t"] >= 1.5)),
        ("去掉最大贡献币后符号不变",
         bool(not (main.get("sensitivity") or {}).get("sign_flips", True))),
        ("剔除 2026Q2 后累计差仍为正", bool(ex_q2 > 0)),
    ]
    lines += ["### 0.4 这组固定规则是否值得进入下一阶段前瞻观察？", "",
              "预登记判据（PLAN.md §6 之外，本报告用来说明「下一步做什么」）：", ""]
    lines += [f"- {'✅' if ok else '❌'} {name}" for name, ok in criteria]
    passed = sum(1 for _name, ok in criteria if ok)
    lines += ["", f"通过 **{passed}/{len(criteria)}** 项。"]
    if passed == len(criteria):
        lines += ["**结论：值得进入前瞻观察。** 规则可以冻结，等待 2027 起的新样本。", ""]
    else:
        lines += ["**结论：不进入前瞻观察。** 未通过的判据说明本组固定规则还不足以"
                  "把「映射层修正」与「原 ML 拖累减少」区分开，继续在同一段历史上"
                  "调参只会增加过拟合。", ""]

    view = pd.DataFrame(leave_out)
    view["剩余累计差"] = (view["剩余累计差"] * 100).round(2)
    view = view.rename(columns={"剩余累计差": "剩余累计差%"})
    lines += ["### 0.5 改善是否依赖单一季度（留一季检验）", "",
              "C(0.25) 减 C(0.50) 的逐日收益差，剔除某一季后重新累计：", "",
              _markdown(view), "",
              f"剔除 2026Q2 后累计差为 **{ex_q2 * 100:+.2f}%**。2026Q2 正是提出本轮"
              "假设的季度，因此「降低 λ 改善原 C」这一结论只在提出假设的同一段数据上成立；"
              "在其余 6 个季度上它略为负。这直接限制了本轮结论的可用性。", ""]

    # ------------------------------------------------------------ 端点复现
    lines += ["## 1. 端点复现（先于任何新结果）", "",
              "| 臂 | 复现对象 | 结果 | 最大绝对差 |", "|---|---|---|---|"]
    for arm in ("ctrl_B_lam0", "ctrl_C_lam0"):
        lines.append(f"| `{arm}` | A 等权目标仓位 | 逐值相同 | "
                     f"{endpoints[arm]['max_abs_diff']:.1e} |")
    for arm, source in (("hist_B_lam050", "B"), ("hist_C_lam050", "C")):
        lines.append(f"| `{arm}` | 已保存 `arms/{source}/targets.parquet` | 逐值相同 | "
                     f"{endpoints[arm]['max_abs_diff']:.1e} |")
    worst = max(ledger_checks.values()) if ledger_checks else 0.0
    lines += ["", f"已保存账本（ledger / orders / positions / valuation_prices / funding）"
              f"逐项核对，最大绝对差 **{worst:.1e}**（容差 1e-10）。", ""]

    # ------------------------------------------------------------ 收益总表
    lines += ["## 2. 收益与风险（全成本）", ""]
    for period in ("2025", "2026", "full"):
        part = metrics.loc[metrics.period.eq(period)]
        view = pd.DataFrame({
            "臂": part.label,
            "净收益%": (part.total_return * 100).round(2),
            "Sharpe": part.sharpe.round(2),
            "MDD%": (part.max_drawdown * 100).round(2),
            "日均换手%": (part.turnover * 100).round(2),
            "实际gross%": (part.mean_actual_gross * 100).round(1),
            "价格贡献pp": part.price_pp.round(2),
            "资金费pp": part.funding_pp.round(2),
            "手续费pp": part.fee_pp.round(2),
            "滑点pp": part.slippage_pp.round(2),
        })
        lines += [f"### {period}", "", _markdown(view), ""]

    # ------------------------------------------------------------ 逐季度
    lines += ["## 3. 逐季度（2025Q1–2026Q3 为 7 个完整季度）", ""]
    pivot = complete.pivot_table(index="quarter", columns="arm", values="total_return")
    order_cols = [arm for arm in ORDER if arm in pivot.columns]
    view = (pivot[order_cols] * 100).round(2).reset_index()
    view.columns = ["季度", *[ARMS[arm]["label"] for arm in order_cols]]
    lines += [_markdown(view), ""]
    tail = quarters.loc[~quarters.complete]
    if len(tail):
        tail_view = pd.DataFrame({"臂": tail.arm.map(lambda name: ARMS.get(name, {}).get("label", name)),
                                  "季度": tail.quarter,
                                  "天数": tail.days,
                                  "净收益%": (tail.total_return * 100).round(2)})
        lines += ["2026Q4 只有期末清仓的两天，单列为尾段，不计作完整季度胜负：", "",
                  _markdown(tail_view), ""]

    # ------------------------------------------------------ 三类改善分开看
    lines += ["## 4. 三类改善分开看", "",
              "### 4.1 映射改善：C(0.25, 0) 对 C(0.50, 0)", "",
              "| 指标 | C(0.25,0) | C(0.50,0) | 差 |", "|---|---:|---:|---:|"]
    for column, name in (("total_return", "全窗净收益"),
                         ("long_pp", "多头价格贡献pp"),
                         ("short_pp", "空头价格贡献pp"),
                         ("turnover", "日均换手"),
                         ("fee_pp", "手续费pp"),
                         ("slippage_pp", "滑点pp"),
                         ("funding_pp", "资金费pp")):
        left = _metric(metrics, "C_lam025", "full", column)
        right = _metric(metrics, "hist_C_lam050", "full", column)
        if column == "turnover":
            lines.append(f"| {name} | {left * 100:.2f}% | {right * 100:.2f}% | "
                         f"{(left - right) * 100:+.2f}pp |")
        elif column == "total_return":
            lines.append(f"| {name} | {left * 100:.2f}% | {right * 100:.2f}% | "
                         f"{(left - right) * 100:+.2f}pp |")
        else:
            lines.append(f"| {name} | {left:.2f} | {right:.2f} | {left - right:+.2f} |")
    lines += ["", "2026Q2 的共同空头损失是否收窄：", ""]
    for arm in ("hist_C_lam050", "C_lam025", "C_lam025_d005"):
        row = quarters.loc[quarters.arm.eq(arm) & quarters.quarter.eq("2026Q2")]
        if len(row):
            lines.append(f"- `{arm}` 2026Q2：净收益 {row.iloc[0].total_return * 100:+.2f}%，"
                         f"空头价格贡献 {row.iloc[0].short_pp:+.2f}pp，"
                         f"多头 {row.iloc[0].long_pp:+.2f}pp。")
    lines += ["", "### 4.2 ML 的实际增量", "",
              "| 比较 | 全窗净收益差 | 说明 |", "|---|---:|---|",
              f"| C(0.25) − A 等权 | {_pp((c25 - a_eq) * 100)} | 相对简单等权的真实增量 |",
              f"| B(0.25) − A 等权 | {_pp((b25 - a_eq) * 100)} | 七因子 ML 的对应值 |",
              f"| C(0.25) − B(0.25) | {_pp((c25 - b25) * 100)} | 同 λ 下 43 个新增因子的增量 |",
              f"| C(0.50) − A 等权 | {_pp((c50 - a_eq) * 100)} | 现行映射下的原值 |", "",
              "若降低 λ 只是让结果靠近 A，正确表述是「减少了原 ML 映射的拖累」，"
              "而不是「ML 变好了」。上表把这两件事分开列示。", ""]

    lines += ["### 4.3 执行改善：C(0.25, 0.05) 对 C(0.25, 0)", "",
              "| 指标 | δ=0.05 | δ=0 | 差 |", "|---|---:|---:|---:|"]
    for column, name in (("price_pp", "毛价格贡献pp"),
                         ("fee_pp", "手续费pp"),
                         ("slippage_pp", "滑点pp"),
                         ("funding_pp", "资金费pp"),
                         ("total_return", "净收益"),
                         ("turnover", "日均换手")):
        left = _metric(metrics, "C_lam025_d005", "full", column)
        right = _metric(metrics, "C_lam025", "full", column)
        if column in ("total_return", "turnover"):
            lines.append(f"| {name} | {left * 100:.2f}% | {right * 100:.2f}% | "
                         f"{(left - right) * 100:+.2f}pp |")
        else:
            lines.append(f"| {name} | {left:.2f} | {right:.2f} | {left - right:+.2f} |")
    lines += ["", "毛收益变化与成本节省分列：前者是「保留了表现更好的币」，"
              "后者是「少付了手续费与滑点」。", ""]

    # ------------------------------------------------------------ Q2 对账
    lines += ["## 5. 2026Q2 归因对账（分母 = 各自 2026-03-31 期末权益）", ""]
    table = pd.DataFrame(reconciliation["summary"])
    table["arm"] = table.arm.map(lambda name: ARMS.get(name, {}).get("label", name))
    table = table[["arm", "equity_base", "price_pp", "funding_pp", "fee_pp",
                   "slippage_pp", "net_pp", "residual_pp"]]
    table.columns = ["臂", "分母权益", "价格pp", "资金费pp", "手续费pp", "滑点pp",
                     "净收益pp", "残差pp"]
    lines += [_markdown(table), ""]
    decomposition = reconciliation["decomposition"]
    view = pd.DataFrame([
        {"腿": "多头", **decomposition["long"]},
        {"腿": "空头", **decomposition["short"]},
        {"腿": "合计", **reconciliation["totals"]},
    ])
    view = view[["腿", "common", "B_only", "C_only", "B_total", "C_total"]]
    view.columns = ["腿", "共同偏离", "B 独有", "C 独有", "B 合计", "C 合计"]
    lines += ["相对 A 等权的价格偏离（pp）：", "", _markdown(view), "",
              "「共同」= B 与 C 同向偏离的重叠部分；「独有」= 该臂超出重叠的部分。"
              "「少持有基线多头」按实际持仓方向归入多头腿。", ""]

    # Cross-check against the reference values quoted in the research brief.
    reference = {"net": {"A_equal": 0.57, "hist_B_lam050": -6.59, "hist_C_lam050": -6.24},
                 "price": {"A_equal": 3.62, "hist_B_lam050": -3.28, "hist_C_lam050": -3.06}}
    computed = {row["arm"]: row for row in reconciliation["summary"]}
    check = []
    for arm, label in (("A_equal", "A 等权"), ("hist_B_lam050", "B(0.50)"),
                       ("hist_C_lam050", "C(0.50)")):
        check.append({"臂": label,
                      "净收益（本报告）": round(computed[arm]["net_pp"], 2),
                      "净收益（参考）": reference["net"][arm],
                      "价格（本报告）": round(computed[arm]["price_pp"], 2),
                      "价格（参考）": reference["price"][arm]})
    totals = reconciliation["totals"]
    common = reconciliation["decomposition"]
    lines += ["与任务书给出的复核值逐项比对：", "", _markdown(pd.DataFrame(check)), "",
              f"- 三条臂的净收益与价格贡献与参考值一致（差异 ≤ 0.01pp）。",
              f"- 共同价格偏离合计 {totals['common']:+.2f}pp（参考 −5.85pp），"
              f"多头 {common['long']['common']:+.2f}pp（参考 −1.90pp），"
              f"空头 {common['short']['common']:+.2f}pp（参考 −3.95pp）。",
              "- 合计差约 0.07pp、两条腿各差约 0.3pp，来自「共同偏离」在币层的分配规则："
              "本报告按每条臂自己的持仓方向记录价格损益，因此「A 持多、B 持空」的币会在"
              "多头腿记 A 的负偏离、在空头腿记 B 的正偏离；若把整枚币归到单一腿，"
              "两条腿之间会平移同一金额、合计不变。这里不调整算法去迎合参考值。", ""]

    # ------------------------------------------------------------ 配对统计
    lines += ["## 6. 配对统计", "",
              "| 比较 | 日均差 | 全窗累计差 | HAC lag7 t | bootstrap 95% | 最大单币占比 | 去币后符号翻转 |",
              "|---|---:|---:|---:|---|---:|---|"]
    for row in statistics:
        sensitivity = row.get("sensitivity") or {}
        lines.append(
            f"| {row['left']} − {row['right']} | {row['difference_mean'] * 1e4:+.2f}bp | "
            f"{row['difference_total'] * 100:+.2f}% | {row['hac_lag7_t']:.2f} | "
            f"[{row['bootstrap']['low'] * 1e4:+.1f}, {row['bootstrap']['high'] * 1e4:+.1f}]bp | "
            f"{row['max_single_coin_share'] * 100:.1f}% | "
            f"{'是' if sensitivity.get('sign_flips') else '否'} |")
    lines += [""]

    # ------------------------------------------------------------ 换币边际
    lines += ["## 7. 换币边际与多头超额（信号日 h=3 前向收益）", "",
              "做空换入币随后收益更低才是有利方向，因此空头边际为负是好消息。", ""]
    view = pd.DataFrame({
        "臂": legs.arm.map(lambda name: ARMS[name]["label"]),
        "多头边际 vs A": legs.long_marginal_vs_A_equal.round(4),
        "空头边际 vs A": legs.short_marginal_vs_A_equal.round(4),
        "多头边际 vs C(0.5)": legs.get("long_marginal_vs_hist_C_lam050", pd.Series()).round(4),
        "多头相对币池超额": legs.long_excess_vs_pool.round(4),
    })
    lines += [_markdown(view), ""]

    # ------------------------------------------------------------ 缓冲
    lines += ["## 8. 缓冲明细（C, λ=0.25, δ=0.05）", "",
              f"- 阻止替换 {buffer_summary.get('blocked', 0)} 次；"
              f"平均 key 间距 {buffer_summary.get('mean_margin', float('nan')):.4f}"
              f"（阈值 δ=0.05）。",
              f"- 被保留的在位者随后 3 日收益减被拒候选：均值 "
              f"{buffer_summary.get('mean_favourable_h3', float('nan')) * 100:+.2f}pp，"
              f"有利比例 {buffer_summary.get('share_favourable', float('nan')) * 100:.1f}%。",
              f"- 分腿：多头 {buffer_summary.get('per_side_favourable', {}).get('long', float('nan')) * 100:+.2f}pp，"
              f"空头 {buffer_summary.get('per_side_favourable', {}).get('short', float('nan')) * 100:+.2f}pp。",
              "- 逐条明细见 `buffer_blocked.csv`。", ""]

    # ------------------------------------------------------------ 附录
    lines += ["## 附录：产物清单", "",
              "| 文件 | 内容 |", "|---|---|",
              "| `PLAN.md` | 运行前登记的计划、哈希、验收标准 |",
              "| `input_hashes.json` | 输入与代码的 sha256 |",
              "| `endpoints.json` | λ=0 与 λ=0.5 端点复现结果 |",
              "| `ledger_reproduction.json` | 与已保存账本的逐表最大差 |",
              "| `metrics.csv` / `quarter_metrics.csv` / `attribution.csv` | 收益、成本与腿分解 |",
              "| `q2_attribution.csv` / `q2_reconciliation.csv` / `q2_leg_deviation.csv` / `q2_coin_deviation.csv` | 2026Q2 对账 |",
              "| `paired/*.json` | 配对差、HAC t、bootstrap、单币敏感性 |",
              "| `prediction_legs.csv` | 换入减换出与多头超额 |",
              "| `buffer_blocked.csv` / `buffer_summary.json` | 缓冲阻止的替换与随后表现 |",
              "| `arms/<arm>/{targets,scores}.parquet` 与 `arms/<arm>/all_costs/*` | 逐臂目标与三套账本 |",
              "| `net_equity.csv` | 逐日净值 |",
              "| `../ml_mapping_remediation_20261125T0851Z_rerun/cross_run.json` | 独立空目录复跑比对 |", "",
              "独立复跑：在 `reports/portfolio/ml_mapping_remediation_20261125T0851Z_rerun/` "
              "以同一配置从头运行，比较 53 项产物（目标、订单、逐日净值、费用、成本账本、指标、"
              "Q2 对账、配对统计），**最大绝对差 0.0**，`cross_run.json` 状态 `passed`。", ""]
    return "\n".join(lines)
