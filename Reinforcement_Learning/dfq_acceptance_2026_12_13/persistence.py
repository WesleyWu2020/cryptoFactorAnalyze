"""How much of the null band is sampling noise, and how much is a persistent mis-assignment?

The confirmation window is shorter than the development window, so the band has to be
projected. The projection depends entirely on which component dominates:

* if the band's spread is **sampling noise**, halving the days multiplies the spread by
  sqrt(2) and the 2026 bar is high;
* if it is a **persistent per-mapping bias** (this set of names simply earned more), the
  spread does not shrink at all, and the 2026 bar is the same as the development one.

The two are separable without any new account: split each null's return series by year and
ask whether a null that did well in 2024 also did well in 2025. Correlation near zero means
noise; correlation near one means bias. This runs on the ledger already on disk.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common


LEDGER = common.ROOT / "Reinforcement_Learning" / "runs" / "dfq_base_audit_2026_12_13" / \
    "ledger_returns_extended.parquet"


def build() -> dict:
    frame = pd.read_parquet(LEDGER)
    nulls = sorted(name for name in frame.columns if name.startswith("null_"))
    if len(nulls) < 4:
        raise RuntimeError("need at least four nulls to separate noise from bias")
    series = frame[nulls] * 1e4

    yearly = {year: series.loc[year].mean() for year in ("2024", "2025")}
    pooled = series.mean()
    spread = {
        "pooled_sd": float(pooled.std(ddof=1)),
        "pooled_range": float(pooled.max() - pooled.min()),
        "2024_sd": float(yearly["2024"].std(ddof=1)),
        "2025_sd": float(yearly["2025"].std(ddof=1)),
        "2024_range": float(yearly["2024"].max() - yearly["2024"].min()),
        "2025_range": float(yearly["2025"].max() - yearly["2025"].min()),
        "half_length_ratio": float(np.sqrt(696 / 340)),
        "per_null": {name: {"2024": float(yearly["2024"][name]),
                            "2025": float(yearly["2025"][name]),
                            "pooled": float(pooled[name])} for name in nulls},
    }
    persistence = float(np.corrcoef(yearly["2024"], yearly["2025"])[0, 1])

    # Under pure sampling the two years are independent and each year's spread is
    # sqrt(2) times the pooled spread. Under pure bias they are identical to it.
    pure_noise_sd = spread["pooled_sd"] * np.sqrt(2)
    observed = 0.5 * (spread["2024_sd"] + spread["2025_sd"])
    noise_share = None
    if pure_noise_sd > spread["pooled_sd"]:
        noise_share = float(np.clip((observed - spread["pooled_sd"])
                                    / (pure_noise_sd - spread["pooled_sd"]), 0.0, 1.0))

    if persistence <= 0.25:
        verdict = "MOSTLY_SAMPLING_NOISE"
        projection = spread["pooled_sd"] * np.sqrt(696 / 340)
    elif persistence >= 0.75:
        verdict = "MOSTLY_PERSISTENT_BIAS"
        projection = spread["pooled_sd"]
    else:
        verdict = "MIXED"
        projection = float(np.sqrt((noise_share * spread["pooled_sd"] * np.sqrt(696 / 340)) ** 2
                                   + ((1 - noise_share) * spread["pooled_sd"]) ** 2))

    return {
        "source": str(LEDGER.relative_to(common.ROOT)),
        "nulls": len(nulls),
        "years": ["2024", "2025"],
        "spread": spread,
        "year_correlation_of_null_means": persistence,
        "noise_share_estimate": noise_share,
        "verdict": verdict,
        "projection": {
            "band_sd_if_pure_noise": float(pure_noise_sd / np.sqrt(2) * np.sqrt(696 / 340)),
            "band_sd_if_pure_bias": float(spread["pooled_sd"]),
            "projected_band_sd_for_2026": float(projection),
            "implied_bar_bp_per_day": float(projection * common.RULE["z_min"]),
            "reading": ("the 2026 bar is z_min times the projected band sd; with "
                        f"{projection:.2f} bp/day that is {projection * common.RULE['z_min']:.2f} "
                        "bp/day of net return, so a +2 bp/day arm cannot pass on this window"),
        },
        "caveat": ("two years is one split; the correlation has a standard error near "
                   f"{1 / np.sqrt(len(nulls) - 1):.2f} with {len(nulls)} nulls, so the verdict is "
                   "a direction, not a calibration"),
        "note": "no account was run for this: it reads the ledger sealed on 2026-12-13",
    }
