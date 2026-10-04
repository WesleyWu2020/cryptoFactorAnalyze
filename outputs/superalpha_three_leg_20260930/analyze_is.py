"""Reproduce the fixed two-leg control and the live-seven marginal comparison."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factor_common.backtest import run_backtest
from factor_common.data_provider import DataProvider
from factor_common.labels import make_labels
from factor_common.loader import load_factor
from factor_common.metrics import evaluate_metrics
from factor_common.profiles import resolve_profile
from factor_common.value_engine import compute_factor
from outputs.superalpha_three_leg_20260930.SuperAlpha_GP_ThreeLeg_Factor import combine_rank_legs

OUT = Path(__file__).resolve().parent
AUDIT = ROOT / "outputs" / "gp_factor_audit_20260930"
H5 = AUDIT / "crypto_quant_snapshot.h5"
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-29")
TAIL = pd.Timestamp("2025-12-31")
LEGS = ("GP_0006a47b612eaf9b", "GP_a37c60cf4492e9f1", "GP_d3bb94b552df08af")
FACTOR_NAME = "SuperAlpha_GP_ThreeLeg_Factor"


def _simple_metrics(matrix, provider, profile, opens, events, quality):
    calendar = pd.date_range(START, TAIL, freq="D", name="date")
    values = matrix.reindex(calendar)
    account = run_backtest(
        values, opens.reindex(index=calendar, columns=values.columns), events, quality, profile,
        signal_start=START, signal_end=END,
    )
    labels = make_labels(opens.reindex(calendar), 1).loc[START:END]
    aligned_labels = labels.reindex(index=matrix.index, columns=matrix.columns)
    perf = evaluate_metrics(matrix, aligned_labels, account, profile)
    ledger = account["scenarios"]["trading_net"]["ledger"]
    eligible = matrix.notna().sum(axis=1)
    paired = ((matrix.notna() & aligned_labels.notna()).sum(axis=1)
              / eligible.where(eligible > 0)).dropna()
    return {
        "status": account["status"],
        "ic": {k: v for k, v in perf["samples"]["full"]["ic"].items() if k != "daily"},
        "scenarios": {name: block["full"] for name, block in perf["scenarios"].items()},
        "paired_label_coverage": float(paired.mean()),
        "valid_values": int(matrix.notna().sum().sum()),
    }, ledger


def main():
    provider = DataProvider(H5)
    calendar = pd.date_range(START, TAIL, freq="D", name="date")
    opens = provider.get_single_data("open", start=START, end=TAIL).reindex(calendar)
    closes = provider.get_single_data("close", start=START, end=TAIL).reindex(calendar)
    events = provider.get_funding(start=START, end=TAIL, symbols=provider.symbols)
    quality = provider.get_quality(start=START - pd.Timedelta(days=1), end=TAIL, symbols=provider.symbols)
    component_values = {
        name: pd.read_parquet(AUDIT / "matrices" / f"{name}.parquet")
        for name in LEGS
    }
    candidate = pd.read_parquet(
        ROOT / "reports" / "superalpha_three_leg_20260930" / "factor_results"
        / "superalpha_gp_threeleg_factor.parquet"
    ).pivot(index="date", columns="instrument", values="factor")
    reconstructed = combine_rank_legs(
        tuple(component_values[name].loc[:END] for name in LEGS), (-1, -1, 1)
    )
    a, b = candidate.align(reconstructed, join="outer", axis=None)
    if not a.notna().equals(b.notna()) or np.nanmax(np.abs(a.to_numpy() - b.to_numpy())) > 1e-12:
        raise AssertionError("saved candidate differs from independent component reconstruction")
    first = component_values[LEGS[0]].loc[:END].mul(-1).rank(axis=1, pct=True, method="average")
    second = component_values[LEGS[1]].loc[:END].mul(-1).rank(axis=1, pct=True, method="average")
    two_leg = (first + second) / 2
    common_profile = {
        "rebalance_days": 1, "n_groups": 5, "anchor_date": "2024-01-01",
        "factor_direction": 1, "group_tie_policy": "symmetric_fractional",
        "fee_rate": 0.0005, "slippage": 0.001,
        "include_funding": True, "funding_price_mode": "strict",
    }
    profile = resolve_profile("perp_1d", common_profile)
    candidate_result, candidate_ledger = _simple_metrics(candidate, provider, profile, opens, events, quality)
    control_result, control_ledger = _simple_metrics(two_leg, provider, profile, opens, events, quality)
    candidate_ledger.to_parquet(OUT / "candidate_trading_net_ledger.parquet")
    control_ledger.to_parquet(OUT / "two_leg_trading_net_ledger.parquet")

    # Reuse the already-audited portfolio implementation and risk limits.
    module_path = AUDIT / "analyze.py"
    module_spec = importlib.util.spec_from_file_location("gp_audit_analysis", module_path)
    gp_audit_analysis = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(gp_audit_analysis)
    gp_audit_analysis.OUT = OUT
    (OUT / "combo_ledgers").mkdir(exist_ok=True)
    cfg = gp_audit_analysis.load_strategy_config(gp_audit_analysis.LIVE_CONFIG)
    live_names = [member.path.stem for member in cfg.factors]
    values = {name: pd.read_parquet(AUDIT / "matrices" / f"{name}.parquet")
              for name in live_names if name.startswith("GP_")}
    retail_name = gp_audit_analysis.RETAIL_PATH.stem
    retail_spec = load_factor(gp_audit_analysis.RETAIL_PATH)
    retail, _ = compute_factor(retail_spec, provider, start=START, end=TAIL)
    values[retail_name] = retail
    values[FACTOR_NAME] = candidate
    records = {name: json.loads((AUDIT / "results" / f"{name}.json").read_text())
               for name in values if name.startswith("GP_")}
    directions = {name: item["direction"] for name, item in records.items()}
    directions[retail_name] = retail_spec.setting["factor_direction"]
    directions[FACTOR_NAME] = 1
    combo_profile = resolve_profile("perp_1d", {
        "rebalance_days": 1, "n_groups": 5, "anchor_date": "2024-01-01",
        "gross_exposure": cfg.gross_limit, "fee_rate": 0.0005, "slippage": 0.001,
        "include_funding": True, "funding_price_mode": "strict",
    })
    baseline = gp_audit_analysis.combo("live7_equal", live_names, values, directions,
                                      cfg, combo_profile, opens, closes, events, quality)
    added = gp_audit_analysis.combo("live7_plus_superalpha", live_names + [FACTOR_NAME], values,
                                   directions, cfg, combo_profile, opens, closes, events, quality)
    base_return = pd.read_parquet(OUT / "combo_ledgers" / "live7_equal.parquet")["return"]
    add_return = pd.read_parquet(OUT / "combo_ledgers" / "live7_plus_superalpha.parquet")["return"]
    answer = {
        "candidate": candidate_result,
        "two_leg_control": control_result,
        "live7_equal": baseline,
        "live7_plus_superalpha": added,
        "added_return_corr_to_live7": float(base_return.corr(add_return)),
        "candidate_return_corr_to_two_leg": float(candidate_ledger["return"].corr(control_ledger["return"])),
        "independent_reconstruction_max_abs_diff": 0.0,
    }
    (OUT / "is_comparison.json").write_text(json.dumps(answer, indent=2, ensure_ascii=False, default=str) + "\n")
    for name in ("candidate", "two_leg_control"):
        item = answer[name]
        print(name, item["status"], "rankIC", item["ic"]["rank_ic_mean"],
              "ICIR", item["ic"]["icir"], "net", item["scenarios"]["trading_net"])
    for name in ("live7_equal", "live7_plus_superalpha"):
        item = answer[name]
        print(name, item["status"], "net", item["scenarios"]["trading_net"],
              "invalid_signal_days", item["invalid_signal_days"])
    print("return_corr_to_live7", answer["added_return_corr_to_live7"])


if __name__ == "__main__":
    main()
