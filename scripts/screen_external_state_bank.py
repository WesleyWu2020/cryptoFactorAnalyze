#!/usr/bin/env python
"""S2.5 screen the frozen external-state template bank by daily rank-IC HAC t.

Evaluates every hypothesis in ``Genetic_Algorithm.external_state_bank`` on the
2024 train stage and the 2025 validation stage using only the existing
point-in-time loader and evaluator. Direction is frozen from 2024Q1 (the same
calibration quarter the GA uses). No portfolio backtest, no 2026 access.

Usage:
    ./.venv/bin/python scripts/screen_external_state_bank.py \
        --input-dir Genetic_Algorithm/runs/<run>.inputs \
        --config Genetic_Algorithm/configs/external_daily_cmc100_repaired_deep_p3_mixed_dispersion_library.json \
        --output-dir outputs/external_state_bank_screen
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.labels import make_labels
from factor_common.metrics import _daily_ic

from Genetic_Algorithm.config import STAGES, load_config
from Genetic_Algorithm.cost_fitness import rank_ic_t_summary
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.features import stage_fields
from Genetic_Algorithm.data import load_stage
from Genetic_Algorithm.external_state_bank import research_bank


def render(node) -> str:
    if not node.children:
        return node.field or node.op
    inner = ", ".join(render(child) for child in node.children)
    if node.window is not None:
        inner = f"{inner}, {node.window}" if inner else str(node.window)
    return f"{node.op}({inner})"


def daily_ic_frame(stage, config, values) -> pd.DataFrame:
    labels = make_labels(stage.opens, config.hold_days)
    periods = stage.opens.index.to_period("Q")
    usable = stage.opens.index + pd.Timedelta(days=1 + config.hold_days) <= periods.end_time.normalize()
    purged = labels.copy()
    purged.loc[~usable] = np.nan
    quality = stage.quality_eligible.fillna(False).astype(bool)
    signal = values.replace([np.inf, -np.inf], np.nan).where(quality)
    daily = _daily_ic(signal, purged)
    return daily.loc[(daily["n_pairs"] >= config.min_pairs) & daily["rank_ic"].notna()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True,
                        help="directory holding crypto_quant.h5 and external_daily_cmc100/")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    input_dir = Path(args.input_dir)
    h5 = input_dir / "crypto_quant.h5"
    fields = stage_fields(config)
    train = load_stage(h5, STAGES["train"], config.max_history, fields)
    validation = load_stage(h5, STAGES["validation"], config.max_history, fields)

    bank = research_bank()
    rows = []
    for identifier, tree in sorted(bank.items()):
        train_values = evaluate_tree(tree, train.features, train.eligible,
                                     cache_bytes=config.cache_bytes).loc[train.opens.index]
        validation_values = evaluate_tree(tree, validation.features, validation.eligible,
                                          cache_bytes=config.cache_bytes).loc[validation.opens.index]
        train_daily = daily_ic_frame(train, config, train_values)
        validation_daily = daily_ic_frame(validation, config, validation_values)
        train_quarters = list(pd.PeriodIndex(train.opens.index, freq="Q").unique().sort_values())
        validation_quarters = list(pd.PeriodIndex(validation.opens.index, freq="Q").unique().sort_values())
        train_summary = rank_ic_t_summary(
            train_daily, calibration_quarter=train_quarters[0],
            scoring_quarters=train_quarters[1:], lags=config.net_hac_lags)
        if train_summary is None:
            rows.append({"id": identifier, "expression": render(tree), "status": "train_ic_unavailable"})
            continue
        direction = int(train_summary["direction"])
        validation_summary = rank_ic_t_summary(
            validation_daily, calibration_quarter=validation_quarters[0],
            scoring_quarters=validation_quarters, lags=config.net_hac_lags, direction=direction)
        rows.append({
            "id": identifier, "expression": render(tree), "direction": direction,
            "train_mean_rank_ic": train_summary["mean_rank_ic"], "train_t": train_summary["t"],
            "train_days": train_summary["days"],
            "validation_mean_rank_ic": validation_summary["mean_rank_ic"] if validation_summary else None,
            "validation_t": validation_summary["t"] if validation_summary else None,
            "validation_days": validation_summary["days"] if validation_summary else None,
            "same_sign_both_periods": bool(
                validation_summary is not None and validation_summary["mean_rank_ic"] > 0),
        })

    usable = [row for row in rows if row.get("train_t") is not None]
    usable.sort(key=lambda row: row["train_t"], reverse=True)
    positive_both = [row for row in usable if row["same_sign_both_periods"] and row["train_t"] > 0]
    validation_ts = [row["validation_t"] for row in usable if row["validation_t"] is not None]
    report = {
        "config": args.config,
        "input_dir": str(input_dir),
        "hypotheses": len(bank),
        "scored": len(usable),
        "train_t_positive": int(sum(row["train_t"] > 0 for row in usable)),
        "positive_train_and_validation_mean_ic": len(positive_both),
        "validation_t_positive_among_train_positive": int(sum(
            1 for row in usable if row["train_t"] > 0 and (row["validation_t"] or 0) > 0)),
        "validation_t_median": float(np.median(validation_ts)) if validation_ts else None,
        "spearman_train_t_vs_validation_t": (
            float(pd.Series([row["train_t"] for row in usable]).corr(
                pd.Series([row["validation_t"] for row in usable]), method="spearman"))
            if len(usable) > 2 else None),
        "top_by_train_t": usable[:15],
        "rows": usable,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "screen.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(f"bank={len(bank)} scored={len(usable)} train_t>0={report['train_t_positive']} "
          f"both_periods_same_sign={len(positive_both)} "
          f"spearman={report['spearman_train_t_vs_validation_t']}")
    for row in usable[:10]:
        print(f"{row['train_t']:.2f} -> {row['validation_t']:.2f}  {row['id']}  {row['expression']}")
    print(f"wrote {output / 'screen.json'}")


if __name__ == "__main__":
    main()
