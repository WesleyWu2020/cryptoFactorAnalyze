"""White Reality Check re-verification of the two ACCEPTED semantic factors.

Recomputes each factor's daily rank IC over the registered IS window and runs
``white_reality_check`` (centred block bootstrap on the per-day rank IC series)
to ask whether the factor's in-sample mean IC survives the multiple-comparison
correction that DFQ's checkpoint selection now enforces.

This is a read-only audit: it loads the factor scripts, recomputes values and
labels from the live store, and prints the WRC p-values. It writes nothing to
the research ledger and does not consume OOS budget.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from factor_common.data_provider import DataProvider
from factor_common.labels import make_labels
from factor_common.loader import load_factor
from factor_common.metrics import _daily_ic
from factor_common.value_engine import compute_factor
from Reinforcement_Learning.mining.inference import white_reality_check

DEFAULT_DATA = ROOT / "data" / "crypto_quant.h5"

IS_START = "2024-01-01"
IS_END = "2025-12-31"
HORIZON = 1  # the factors' primary "rb=1" convention (label = open[t+2]/open[t+1] - 1)


def daily_rank_ic(factor_path: Path, dp: DataProvider, direction: int) -> pd.DataFrame:
    spec = load_factor(factor_path)
    values, _ = compute_factor(spec, dp, start=pd.Timestamp(IS_START), end=pd.Timestamp(IS_END))
    opens = dp.get_single_data("open", start=pd.Timestamp(IS_START), end=pd.Timestamp(IS_END))
    labels = make_labels(opens.reindex(index=values.index, columns=values.columns), HORIZON)
    daily = _daily_ic(values, labels)
    # The framework's rank IC is signed; the factor's direction tells us the
    # trading orientation. WRC tests the *magnitude of the priced effect*, so we
    # flip onto the factor's own direction so a positive mean means "pays".
    daily["directed_rank_ic"] = direction * daily["rank_ic"]
    return daily


def wrc_one(factor_path: Path, direction: int, dp: DataProvider) -> dict:
    daily = daily_rank_ic(factor_path, dp, direction)
    series = pd.Series(daily["directed_rank_ic"].to_numpy(), index=pd.to_datetime(daily["date"]))
    series = series.dropna()
    if len(series) < 2:
        return {"factor": factor_path.stem, "n_days": len(series), "error": "insufficient days"}
    result = white_reality_check(series.to_frame(name="ic"), draws=10_000)
    result.update(factor=factor_path.stem, n_days=int(len(series)),
                  mean_directed_rank_ic=float(series.mean()),
                  signed_rank_ic=float(daily["rank_ic"].mean()),
                  sign=direction)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    dp = DataProvider(args.data, as_of=pd.Timestamp(IS_END))
    factors = [
        (ROOT / "factor_analyse/factor_mining/Idio_Vol_Factor.py", -1),
        (ROOT / "factor_analyse/factor_mining/Retail_Friction_Illiquidity_Factor.py", -1),
    ]
    print(f"IS window {IS_START}..{IS_END}, horizon {HORIZON}, WRC draws=10000")
    print()
    for path, direction in factors:
        result = wrc_one(path, direction, dp)
        if "error" in result:
            print(f"{result['factor']}: ERROR {result['error']}")
            continue
        print(f"=== {result['factor']} (direction {result['sign']:+d}) ===")
        print(f"  n_days                  = {result['n_days']}")
        print(f"  mean directed rank IC   = {result['mean_directed_rank_ic']:+.5f}")
        print(f"  signed rank IC (raw)    = {result['signed_rank_ic']:+.5f}")
        print(f"  WRC statistic (max mean)= {result['statistic']:+.5f}")
        print(f"  WRC p-value             = {result['p_value']:.4f}")
        print(f"  null mean               = {result['null_mean']:+.5f}")
        print(f"  null q90/q95/q99        = {result['null_quantiles']['q90']:+.5f} / "
              f"{result['null_quantiles']['q95']:+.5f} / {result['null_quantiles']['q99']:+.5f}")
        verdict = "SURVIVES multiple-comparison (p<=0.05)" if result["p_value"] <= 0.05 \
            else "DOES NOT survive multiple-comparison (p>0.05)"
        print(f"  VERDICT                 = {verdict}")
        print()


if __name__ == "__main__":
    main()
