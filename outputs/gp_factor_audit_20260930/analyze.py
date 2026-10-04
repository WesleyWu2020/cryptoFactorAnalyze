"""Signal/return correlations and equal-weight composite marginal comparisons."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.crypto_quant.universe import HISTORICAL_CONTRACT_END_DATES
from factor_common.backtest import run_target_backtest
from factor_common.data_provider import DataProvider
from factor_common.grouping import target_weights
from factor_common.loader import load_factor
from factor_common.metrics import summarize_returns
from factor_common.profiles import resolve_profile
from factor_common.validation import scan_future_leaks
from factor_common.value_engine import compute_factor
from portfolio.portfolio_builder.composite import composite_score, composite_targets
from portfolio.portfolio_builder.fixed_weights import combine_targets
from daily_pipeline.config import load_strategy_config

OUT = Path(__file__).resolve().parent
H5 = OUT / "crypto_quant_snapshot.h5"
START = pd.Timestamp("2024-01-01")
VALUE_END = pd.Timestamp("2025-12-31")
END = VALUE_END - pd.Timedelta(days=2)
TAIL = END + pd.Timedelta(days=2)
LIVE_CONFIG = ROOT / "daily_pipeline" / "configs" / "portfolio_composite_daily1.json"
RETAIL_PATH = ROOT / "factor_analyse" / "factor_mining" / "Retail_Friction_Illiquidity_Factor.py"


def save_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")


def correlations(values: dict[str, pd.DataFrame], ledgers: dict[str, pd.DataFrame], directions: dict[str, int]) -> None:
    names = sorted(values)
    signal = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    raw_signal = signal.copy()
    return_corr = signal.copy()
    overlap_days = pd.DataFrame(0, index=names, columns=names)
    pair_rows = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = values[left].align(values[right], join="inner", axis=None)
            overlap = (a.notna() & b.notna()).sum(axis=1)
            daily = a.corrwith(b, axis=1, method="spearman").where(overlap >= 10).dropna()
            rho = float(daily.mean()) if len(daily) else float("nan")
            oriented_rho = rho * directions[left] * directions[right]
            lr = ledgers[left]["return"]
            rr = ledgers[right]["return"]
            joined = pd.concat([lr, rr], axis=1, join="inner").dropna()
            rc = float(joined.iloc[:, 0].corr(joined.iloc[:, 1])) if len(joined) > 2 else float("nan")
            signal.loc[left, right] = signal.loc[right, left] = oriented_rho
            raw_signal.loc[left, right] = raw_signal.loc[right, left] = rho
            return_corr.loc[left, right] = return_corr.loc[right, left] = rc
            overlap_days.loc[left, right] = overlap_days.loc[right, left] = len(daily)
            pair_rows.append({
                "left": left, "right": right, "mean_daily_spearman": oriented_rho,
                "raw_mean_daily_spearman": rho,
                "mean_abs_daily_spearman": float(daily.abs().mean()) if len(daily) else float("nan"),
                "overlap_days": len(daily), "min_common_instruments": int(overlap.loc[daily.index].min()) if len(daily) else 0,
                "trading_net_return_pearson": rc, "return_days": len(joined),
            })
    signal.to_csv(OUT / "signal_rank_corr.csv")
    raw_signal.to_csv(OUT / "raw_signal_rank_corr.csv")
    return_corr.to_csv(OUT / "net_return_corr.csv")
    overlap_days.to_csv(OUT / "signal_corr_overlap_days.csv")
    pd.DataFrame(pair_rows).sort_values("mean_abs_daily_spearman", ascending=False).to_csv(
        OUT / "pairs.csv", index=False
    )


def _turnover(ledger: pd.DataFrame) -> float | None:
    if ledger.empty:
        return None
    equity = ledger["equity"] + ledger["fee"] + ledger["slippage"]
    valid = equity > 0
    return float((ledger.loc[valid, "trade_notional"] / equity.loc[valid]).mean()) if valid.any() else None


def combo(name: str, members: list[str], values: dict[str, pd.DataFrame], directions: dict[str, int],
          cfg, profile, opens, closes, events, quality) -> dict:
    subset = {key: values[key] for key in members}
    alloc = {key: 1.0 / len(members) for key in members}
    score = composite_score(subset, directions, alloc)
    unit_profile = replace(profile, gross_exposure=1.0, factor_direction=1)
    weights, diag = composite_targets(score, unit_profile, cfg.min_valid_instruments)
    combined, risk = combine_targets({"composite": weights}, {"composite": 1.0}, cfg)
    calendar = pd.date_range(START, TAIL, freq="D", name="date")
    targets = combined.loc[:END].reindex(calendar)
    targets.loc[END + pd.Timedelta(days=1)] = 0.0
    settlement = pd.DataFrame(np.nan, index=calendar, columns=targets.columns)
    for instrument, terminal_date in HISTORICAL_CONTRACT_END_DATES.items():
        terminal = pd.Timestamp(terminal_date).normalize()
        if instrument in settlement.columns and terminal in settlement.index:
            settlement.loc[terminal, instrument] = closes.loc[terminal, instrument]
    accounting = run_target_backtest(
        targets, opens.reindex(index=calendar, columns=targets.columns), events, quality, profile,
        signal_start=START, signal_end=END, settlement_prices=settlement,
    )
    result = {"name": name, "members": members, "member_count": len(members),
              "invalid_signal_days": int((~diag.loc[:END, "valid_signal"]).sum()),
              "valid_instruments_median": float(diag.loc[:END, "valid_count"].median()),
              "risk_scale_mean": float(risk.loc[:END, "scale"].mean()), "status": accounting["status"],
              "scenarios": {}}
    for scenario_name, scenario in accounting["scenarios"].items():
        ledger = scenario["ledger"]
        result["scenarios"][scenario_name] = {
            "status": scenario["status"],
            **summarize_returns(ledger["return"], periods_per_year=365),
            "turnover": _turnover(ledger),
        }
        if scenario_name == "trading_net":
            ledger.to_parquet(OUT / "combo_ledgers" / f"{name}.parquet")
    return result


def main() -> int:
    gp_paths = sorted((ROOT / "factor_analyse" / "factor_mining" / "GP_Factor").glob("*.py"))
    names = [path.stem for path in gp_paths]
    records = {name: json.loads((OUT / "results" / f"{name}.json").read_text()) for name in names}
    valid_names = [name for name in names if records[name]["status"] == "complete"
                   and not records[name]["static_findings"]
                   and records[name]["cutoff"]["status"] == "verified"]
    if len(valid_names) != len(names):
        print("VALID", len(valid_names), "OF", len(names), flush=True)
    values = {name: pd.read_parquet(OUT / "matrices" / f"{name}.parquet") for name in valid_names}
    ledgers = {name: pd.read_parquet(OUT / "ledgers" / f"{name}.parquet") for name in valid_names}
    directions = {name: records[name]["direction"] for name in valid_names}
    correlations(values, ledgers, directions)
    print("pairwise correlations saved", flush=True)

    cfg = load_strategy_config(LIVE_CONFIG)
    live_names = [member.path.stem for member in cfg.factors]
    retail_name = RETAIL_PATH.stem
    if not set(live_names) - {retail_name} <= set(valid_names):
        raise RuntimeError("live GP factor failed validation")
    if scan_future_leaks([RETAIL_PATH]):
        raise RuntimeError("retail factor static scan failed")
    provider = DataProvider(H5)
    retail_spec = load_factor(RETAIL_PATH)
    retail, _ = compute_factor(retail_spec, provider, start=START, end=VALUE_END)
    values[retail_name] = retail
    directions[retail_name] = retail_spec.setting["factor_direction"]
    profile = resolve_profile("perp_1d", {
        "rebalance_days": 1, "n_groups": 5, "anchor_date": "2024-01-01",
        "gross_exposure": cfg.gross_limit, "fee_rate": 0.0005, "slippage": 0.001,
        "include_funding": True, "funding_price_mode": "strict",
    })
    calendar = pd.date_range(START, TAIL, freq="D", name="date")
    opens = provider.get_single_data("open", start=START, end=TAIL).reindex(calendar)
    closes = provider.get_single_data("close", start=START, end=TAIL).reindex(calendar)
    events = provider.get_funding(start=START, end=TAIL, symbols=provider.symbols)
    quality = provider.get_quality(start=START - pd.Timedelta(days=1), end=TAIL, symbols=provider.symbols)
    (OUT / "combo_ledgers").mkdir(exist_ok=True)
    cases = [("live7_equal", live_names)]
    cases += [("add_" + name, live_names + [name]) for name in valid_names if name not in live_names]
    cases += [("gp14_equal", valid_names)] if len(valid_names) == len(names) else []
    cases += [("drop_" + name, [item for item in live_names if item != name])
              for name in ("GP_77282e814dac81a8", "GP_ed2c09f43439ff39")]
    previous_path = OUT / "combinations.json"
    previous = {item["name"]: item for item in json.loads(previous_path.read_text())} if previous_path.is_file() else {}
    outcomes = []
    for case, members in cases:
        result = previous.get(case)
        if result is None:
            result = combo(case, members, values, directions, cfg, profile, opens, closes, events, quality)
            print(case, result["status"], result["scenarios"]["trading_net"]["annual_return"], flush=True)
        outcomes.append(result)
        save_json(OUT / "combinations.json", outcomes)
    baseline = outcomes[0]["scenarios"]["trading_net"]
    combo_returns = pd.concat(
        {outcome["name"]: pd.read_parquet(OUT / "combo_ledgers" / f"{outcome['name']}.parquet")["return"]
         for outcome in outcomes}, axis=1
    )
    combo_corr = combo_returns.corr()
    combo_corr.to_csv(OUT / "combo_net_return_corr.csv")
    rows = []
    for outcome in outcomes:
        net = outcome["scenarios"]["trading_net"]
        rows.append({"name": outcome["name"], "status": outcome["status"],
                     "members": outcome["member_count"], "invalid_signal_days": outcome["invalid_signal_days"],
                    "annual_return": net["annual_return"], "sharpe": net["sharpe"],
                    "max_drawdown": net["max_drawdown"], "turnover": net["turnover"],
                    "return_corr_to_live7": combo_corr.loc[outcome["name"], "live7_equal"],
                     "delta_annual_return": None if net["annual_return"] is None or baseline["annual_return"] is None else net["annual_return"] - baseline["annual_return"],
                     "delta_sharpe": None if net["sharpe"] is None or baseline["sharpe"] is None else net["sharpe"] - baseline["sharpe"],
                     "delta_turnover": None if net["turnover"] is None or baseline["turnover"] is None else net["turnover"] - baseline["turnover"]})
    pd.DataFrame(rows).to_csv(OUT / "combination_comparison.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
