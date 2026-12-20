"""Calibrate the measurement with generated values only. No market I/O."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .dfq_v6 import common, inference
from .preflight_dfq_measurement import common_scores


def calibrate() -> dict:
    rng = np.random.default_rng(common.SEED)
    dates = pd.date_range("2000-01-01", periods=250)
    axes = {"index": dates, "columns": [f"S{i:02}" for i in range(50)]}
    base = pd.DataFrame(rng.normal(size=(250, 50)), **axes)
    candidate = .4 * base + pd.DataFrame(rng.normal(size=base.shape), **axes)
    mask = base.notna()
    design = common_scores(base, candidate, mask, mask, mask)
    targets = design["targets"]
    candidate = design["scores"]["replacement"]
    # Five UTC days share a shock. Coin-level noise is independent of both
    # registered scores. Only the explicit signal multiplier adds predictability.
    shock = rng.normal(0, .006, size=(50, 50)).repeat(5, axis=0)
    noise = pd.DataFrame(shock + rng.normal(0, .012, size=base.shape), **axes)
    load = (targets["overlay"] - targets["base"]) * candidate
    exposure = float(load.sum(axis=1).mean())
    utc_segment = [(str(dates[0].date()), str(dates[-1].date()))]
    scenarios = []
    for target_bp in (0., 2., 5.):
        synthetic = noise + candidate * (target_bp / 10000. / exposure)
        account = pd.DataFrame({arm: (weights * synthetic).sum(axis=1)
                                for arm, weights in targets.items()})
        np.testing.assert_array_equal(account["base"], account["zero"])
        paired = inference.paired_controls(
            account, candidate="overlay", direct=["base"], placebos=[], segments=utc_segment,
            draws=common.DRAWS, seed=common.SEED,
        )["comparisons"]["base"]
        rank_ic = candidate.rank(axis=1).corrwith(synthetic.rank(axis=1), axis=1).mean()
        scenarios.append({"implanted_bp": target_bp, "synthetic_candidate_rank_ic": float(rank_ic),
                          **paired})

    # Estimate false positives over independent synthetic histories under an
    # explicit block-mean null. This calibrates the SE test, not moving-block CI.
    trials = 2000
    null_blocks = rng.normal(0, 1., size=(trials, 50))
    s = null_blocks.std(axis=1, ddof=1) / np.sqrt(50)
    critical = float(t.ppf(.95, df=49))
    false_positive = float((null_blocks.mean(axis=1) / s > critical).mean())
    return {"scope": "synthetic only; no real labels, account returns or evidence of market precision",
            "seed": common.SEED, "overlay_candidate_loading": exposure,
            "null": {"trials": trials, "blocks_per_trial": 50, "nominal_alpha": .05,
                     "observed_false_positive_share": false_positive,
                     "test": "one-sided Student t on independent synthetic five-day block means"},
            "implants": scenarios}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import json

    from .dfq_v6.common import _json_default

    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(calibrate(), stream, indent=2, default=_json_default, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
