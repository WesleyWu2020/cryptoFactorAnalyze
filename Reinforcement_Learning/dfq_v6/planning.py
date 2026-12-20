"""Planning diagnostics from existing accounts. Never run an account here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.metrics import _mean_turnover
from Reinforcement_Learning.dfq_v4.power import mde

from . import common, inference


def read_daily(path: Path) -> pd.DataFrame:
    frame = inference.utc_frame(pd.read_csv(path, index_col="date", float_precision="round_trip"))
    if frame.empty or frame.index.max() >= pd.Timestamp("2026-01-01"):
        raise ValueError(f"{path}: expected nonempty development dates through 2025")
    return frame


def account_costs(frame: pd.DataFrame) -> dict:
    equity_before_day = frame["equity"] / (1 + frame["return"])
    return {
        "turnover": _mean_turnover(frame),
        "trading_cost_bp_day": float(((frame["fee"] + frame["slippage"])
                                      / equity_before_day).mean()) * inference.BP,
        "funding_cashflow_bp_day": float((frame["funding_cashflow"]
                                         / equity_before_day).mean()) * inference.BP,
    }


def reference_accounts(runs: Path, v6_dir: Path, pooled: dict, folds, options: dict) -> dict:
    sources = []

    def load_daily(path):
        sources.append(common.file_receipt(path))
        return read_daily(path)

    def load_metadata(path):
        sources.append(common.file_receipt(path))
        return common.load(path)

    def compare(frame, candidate, direct, segments, block):
        return inference.paired_controls(
            frame, candidate=candidate, direct=direct, placebos=[], segments=segments,
            block=block, draws=options["draws"], seed=options["seed"], alpha=options["alpha"],
            target_bp=options["target_bp"])["comparisons"]

    candspace = runs / "candspace_sample_2026-12-10"
    overlay_protocol = load_metadata(candspace / "prereg.json")["registration"]
    overlay_meta = load_metadata(candspace / "ledger/window.json")
    overlay_names = list(overlay_meta["candidates"])
    base = "base"
    overlay_dir = candspace / "ledger"
    overlay_ledgers = {name: load_daily(overlay_dir / f"pooled_is_{name}_long_short_all_costs.csv")
                       for name in [base, "zeroweight", *overlay_names]}
    overlay_returns = pd.DataFrame({name: ledger["return"] for name, ledger in overlay_ledgers.items()})
    zero_weight_max_diff = float((overlay_returns["zeroweight"] - overlay_returns[base]).abs().max())
    overlay_returns = overlay_returns.drop(columns="zeroweight")
    # Reverse all signs so the common-base contrast is overlay minus base.
    overlay = {
        str(block): compare(-overlay_returns, base, overlay_names, [overlay_meta["window"]], block)
        for block in options["sensitivity"]
    }
    for estimates in overlay.values():
        for name, estimate in estimates.items():
            dates = overlay_returns[[base, name]].dropna().index
            estimate["accounts"] = {arm: account_costs(overlay_ledgers[arm].loc[dates])
                                    for arm in (base, name)}
            estimate["same_dates_as_v6_primary"] = (
                estimate["paired_dates_sha256"] == pooled["primary"]["paired_dates_sha256"])
            estimate["daily_return_corr_with_base"] = float(
                overlay_returns.loc[dates, [base, name]].corr().iloc[0, 1])

    direct = {}
    for key, path, candidate, control in (
        ("v4_search_account", runs / "dfq_v4_2026-12-09/fold_ledgers/ledgers/oof_paired_daily.csv",
         "dfq1024", "initial1024"),
        ("v5_search_account", runs / "dfq_v5_verify_2026-12-10/block0/oof_daily.csv",
         "dfq1024_delivered", "base_delivered"),
    ):
        daily = load_daily(path)
        direct[key] = compare(daily, candidate, [control], folds, options["block_days"])[control]

    v4_mech5m = load_metadata(runs / "dfq_v4_2026-12-09/mech5m/summary.json")
    v5_plan = load_metadata(runs / "dfq_v5_recheck_2026-12-10/power_budget.json")
    v6_arms = (pooled["strongest_control"], "flow_price_location_5m_daily_v6")
    v6_ledgers = {name: load_daily(v6_dir / f"pooled_is_{name}_long_short_all_costs.csv")
                  for name in v6_arms}
    v6_returns = pd.DataFrame({name: frame["return"] for name, frame in v6_ledgers.items()})
    v6_dates = v6_returns.dropna().index
    v6_sensitivity = {str(block): compare(v6_returns, v6_arms[1], [v6_arms[0]],
                                          options["pooled_segments"], block)[v6_arms[0]]
                      for block in options["sensitivity"]}
    check = v6_sensitivity[str(options["block_days"])]
    primary = pooled["primary"]
    if (check["paired_dates_sha256"] != primary["paired_dates_sha256"]
            or not np.isclose(check["point_bp"], primary["point_bp"], rtol=0, atol=1e-10)
            or not np.isclose(check["se_block_bp"], primary["se_block_bp"], rtol=0, atol=1e-10)):
        raise ValueError("v6 direct cost accounts differ from the daily comparison CSV")
    v6 = {name: account_costs(frame.loc[v6_dates]) for name, frame in v6_ledgers.items()}
    target = options["target_bp"]
    alpha = options["alpha"]
    family = pooled["inference"]["simultaneous"]["family"]
    ceiling = {str(arms): target / mde(1.0, alpha=alpha / arms)["mde_bp"]
               for arms in sorted({1, family})}
    overlay_ranges = {}
    for block, estimates in overlay.items():
        overlay_ranges[block] = {key: [float(value) for value in
                                       np.quantile([row[key] for row in estimates.values()], [0, .5, 1])]
                                 for key in ("sigma_daily_bp", "se_block_bp", "se_boot_bp", "mde_bp")}
    return {
        "source_files": sources,
        "target_mde_bp_day": target,
        "se_ceiling_bp_day": ceiling,
        "v6_direct_account_costs": v6,
        "v6_direct_sensitivity": v6_sensitivity,
        "other_search_account_references": direct,
        "v4_mech5m_archived": v4_mech5m.get("test_window_constructed") is False,
        "v5_recheck_power_reference": v5_plan["power_budget"],
        "candspace": {
            "protocol": overlay_protocol, "base": overlay_meta["base_members"],
            "eligible_coin_days": overlay_meta["eligible_coin_days"], "names": overlay_names,
            "zero_weight_max_abs_diff": zero_weight_max_diff,
            "ranges_min_median_max": overlay_ranges, "comparisons_by_block": overlay,
        },
        "comparable_same_construction_overlay": False,
        "budget_decision": "hold; matched same-mechanism net returns at fixed economic scale missing",
    }
