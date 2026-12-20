"""P1 verification for the ext_v3 feature set (no labels, no test window).

Checks:
1. the sealed snapshot exposes no date after 2025-12-31;
2. Stage(feature_set="ext_v3") serves every audited external field, masked by
   the eligible universe and identical to the snapshot panel on finite cells;
3. rolling / cross-sectional formulas using external fields are cutoff
   invariant (full-history computation vs a truncated Stage);
4. static future-leak scan over the DFQ evaluation path.

Usage:
    ./.venv/bin/python scripts/verify_dfq_ext_v3.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_common.validation import check_cutoff, scan_future_leaks  # noqa: E402
from Reinforcement_Learning.grammar import EXTERNAL_FEATURES, Grammar  # noqa: E402
from Reinforcement_Learning.market import Stage  # noqa: E402
from Reinforcement_Learning.mining.external_panels import DATA, SEALED_END  # noqa: E402
from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels  # noqa: E402
from Reinforcement_Learning.runner import make_grammar, read_config  # noqa: E402

CONFIG = ROOT / "Reinforcement_Learning/configs/dfq_external_v1_a2.json"
CUTOFF = "2024-06-30"
FORMULAS = {
    "rank_oi": "Rank(oi_chg_intraday_1d)",
    "mean_funding": "TsMean(bybit_funding_mean_1d, 5)",
    "corr_lsr": "TsCorr(TsMean(top_sum_lsr_mean_1d, 5), ret1, 10)",
    "neg_basis": "Neg(spot_perp_basis_1d)",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path,
                        default=ROOT / "outputs/dfq_ext_v3_2026_12_20/market_snapshot_ext_v3.h5")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/dfq_ext_v3_2026_12_20/verification.json")
    args = parser.parse_args(argv)
    snapshot = args.snapshot
    config = read_config(CONFIG)
    grammar = make_grammar(config)
    assert grammar.feature_set == "ext_v3"
    assert isinstance(grammar, Grammar)

    # 1. sealed snapshot axis
    with pd.HDFStore(snapshot, "r") as store:
        latest = max((store[key].index.max() for key in store.keys()
                      if key.startswith("/ext_features/")), default=None)
    assert latest is not None and latest <= SEALED_END, latest

    # 2/3. Stage panels and cutoff invariance
    full = Stage(DATA, config, "train", feature_set="ext_v3", ext_path=snapshot, with_labels=False)
    prefix = Stage(DATA, config, "train", feature_set="ext_v3", ext_path=snapshot,
                   cutoff=CUTOFF, with_labels=False)
    panels = read_feature_panels(snapshot, EXTERNAL_FEATURES)
    masked_report = {}
    for name in EXTERNAL_FEATURES:
        served = full.evaluator.features[name]
        raw = panels[name].reindex(index=full.open.index, columns=full.open.columns)
        raw = raw.where(np.isfinite(raw.to_numpy(dtype="float64")))
        expected = raw.where(full.eligible)
        same_mask = np.array_equal(np.isfinite(served.to_numpy()), np.isfinite(expected.to_numpy()))
        finite = np.isfinite(served.to_numpy(dtype="float64")) & np.isfinite(expected.to_numpy(dtype="float64"))
        diff = np.abs(served.to_numpy(dtype="float64")[finite] - expected.to_numpy(dtype="float64")[finite])
        masked_report[name] = {
            "eligible_cells": int(full.eligible.to_numpy().sum()),
            "finite_cells": int(finite.sum()),
            "mask_equal": bool(same_mask),
            "max_abs_diff_vs_snapshot": float(diff.max(initial=0.0)),
        }
        if not same_mask or masked_report[name]["max_abs_diff_vs_snapshot"] > 1e-12:
            raise RuntimeError(f"stage panel disagrees with snapshot for {name}")

    cutoff_report = {}
    for label, formula in FORMULAS.items():
        node = grammar.parse_formula(formula)
        values = {"full": full.evaluator(node), "prefix": prefix.evaluator(node)}

        def compute(cutoff, values=values):
            return values["full"] if cutoff is None else values["prefix"]

        report = check_cutoff(compute, [pd.Timestamp(CUTOFF)], atol=1e-12)
        cutoff_report[label] = {"formula": formula, **report}

    # 4. static scan of the evaluation path
    findings = scan_future_leaks([
        ROOT / "Reinforcement_Learning/grammar.py",
        ROOT / "Reinforcement_Learning/market.py",
        ROOT / "Reinforcement_Learning/mining/external_panels.py",
        ROOT / "Reinforcement_Learning/mining/snapshot_ext.py",
        ROOT / "Genetic_Algorithm/operators.py",
    ])
    if findings:
        raise RuntimeError(f"static future-leak findings: {findings}")

    report = {
        "snapshot": str(snapshot.relative_to(ROOT)),
        "sealed_latest_panel_date": latest.date().isoformat(),
        "feature_set": grammar.feature_set,
        "features": len(grammar.feature_names),
        "external_features": list(EXTERNAL_FEATURES),
        "cutoff": CUTOFF,
        "masked_panel_check": masked_report,
        "cutoff_checks": cutoff_report,
        "static_findings": findings,
        "labels_read": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"cutoff_checks": cutoff_report, "static_findings": findings}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
