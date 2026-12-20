"""Does ``base`` qualify as a reference, and if not, what replaces it?"""
from __future__ import annotations

import math

import numpy as np

from . import common

Z_ONE_SIDED = 1.6448536269514722
Z_POWER = 0.8416212335729143


def _power(effect: float, se: float) -> float | None:
    if not np.isfinite(se) or se <= 0:
        return None
    return float(0.5 * (1 - math.erf((Z_ONE_SIDED - effect / se) / math.sqrt(2))))


def decide(build: dict, ic: dict, anatomy: dict) -> dict:
    base = build["accounts"]["base"]
    halves = base["by_half"]
    se = base["block_se_bp_per_day"]
    values = [halves[label]["mean_bp_per_day"] for label in sorted(halves)]
    yearly_se = [halves[label]["block_se_bp_per_day"] for label in sorted(halves)]
    sign_flip = bool(np.sign(values[0]) != np.sign(values[1]))
    both_resolved = all(abs(value) > error for value, error in zip(values, yearly_se))
    net = base["mean_bp_per_day"]

    checks = {
        "net_bp_per_day": net,
        "block_se_bp_per_day": se,
        "by_half": halves,
        "yearly_se": yearly_se,
        "year_sign_flip": sign_flip,
        "year_sign_flip_resolved": bool(sign_flip and both_resolved),
        "reference_bar_bp_per_day": common.REFERENCE_MIN_ABS_BP,
        "bar_resolvable": bool(se < common.REFERENCE_MIN_ABS_BP),
        "beats_null": {},
    }
    null_mean = build["null_mean_bp_per_day"]
    for seed in common.NULL_SEEDS:
        row = build["versus"]["base"][f"null_{seed}"]
        checks["beats_null"][f"null_{seed}"] = {
            "difference_bp_per_day": row["mean_bp_per_day"],
            "block_se_bp_per_day": row["block_se_bp_per_day"],
            "clears_one_se": bool(row["mean_bp_per_day"] > row["block_se_bp_per_day"]),
        }
    checks["beats_null_mean_bp_per_day"] = net - null_mean
    checks["null_band"] = build.get("null_band")

    band = build.get("null_band") or {}
    inside_band = None
    if band.get("sd_bp_per_day"):
        share = band["share_at_or_above_base"]
        inside_band = bool(0.15 < share < 0.85)
        checks["null_band_share_at_or_above_base"] = share
        checks["sits_inside_null_band"] = inside_band

    if inside_band:
        verdict = "BASE_IS_NOT_A_REFERENCE"
        reason = ("the composite is indistinguishable from its own information-free version: with "
                  "the same scores, the same eligibility and the same turnover, reassigning the "
                  "score to neighbouring coins produces a band that contains the composite "
                  f"(base {net:+.2f} bp/day, null band {build['null_mean_bp_per_day']:+.2f} "
                  f"+- {band['sd_bp_per_day']:.2f}, spread {band['range_bp_per_day']:.2f}, "
                  f"{100 * band['share_at_or_above_base']:.0f}% of nulls at or above base)")
    elif checks["year_sign_flip_resolved"]:
        verdict = "BASE_IS_NOT_A_REFERENCE"
        reason = ("the composite's net return changes sign across the year boundary and both "
                  "yearly means exceed their own block SE; a reference with a period-dependent "
                  "sign cannot support a pooled increment test")
    elif not checks["bar_resolvable"]:
        verdict = "PRECISION_INSUFFICIENT"
        reason = "the block SE exceeds the 1 bp/day bar the rule has to separate"
    elif not all(abs(value) >= common.REFERENCE_MIN_ABS_BP for value in values):
        verdict = "BASE_IS_NOT_A_REFERENCE"
        reason = "the composite does not clear +-1 bp/day in both years"
    elif sign_flip:
        verdict = "BASE_IS_NOT_A_REFERENCE"
        reason = "the composite's net return changes sign across the year boundary"
    elif not all(row["clears_one_se"] for row in checks["beats_null"].values()):
        verdict = "BASE_IS_NOT_A_REFERENCE"
        reason = "the composite does not beat the turnover-matched permutation null"
    else:
        verdict = "BASE_IS_A_REFERENCE"
        reason = "the composite is stable and clears the null in both years"

    information = {}
    for name, rows in build["versus"].items():
        row = rows.get("null_mean")
        if row is None:
            continue
        information[name] = {
            "mean_bp_per_day": row["mean_bp_per_day"],
            "block_se_bp_per_day": row["block_se_bp_per_day"],
            "t": (row["mean_bp_per_day"] / row["block_se_bp_per_day"]
                  if row["block_se_bp_per_day"] > 0 else None),
            "by_half": row["by_half"],
            "sign_stable": row["sign_stable"],
        }

    resolution = None
    if band.get("sd_bp_per_day"):
        sd = band["sd_bp_per_day"]
        resolution = {
            "null_sd_bp_per_day": sd,
            "null_range_bp_per_day": band["range_bp_per_day"],
            "nulls": len(band["means"]),
            "plus_2_in_null_sd": 2.0 / sd,
            "percentile_of_plus_2_in_the_band": float(
                0.5 * (1 + math.erf(2.0 / (sd * math.sqrt(2))))),
            "reading": ("a +2 bp/day claim has to be read against this band, not against zero: "
                        "+2 is less than one null sd from the band mean, so an arm at +2 would "
                        "sit inside the range that name reassignment alone produces"),
        }

    base_vs_null = build["versus"]["base"]["null_mean"]
    se_difference = base_vs_null["block_se_bp_per_day"]
    return {
        "verdict": verdict,
        "reason": reason,
        "checks": checks,
        "anatomy": {"dominant_member": anatomy["dominant_member"],
                    "dominant_r_squared": anatomy["dominant_r_squared"],
                    "largest_weight_member": anatomy["largest_weight_member"]},
        "ic": {name: {"mean_rank_ic": row["mean_rank_ic"], "by_half": row["by_half"],
                      "sign_stable": row["sign_stable"]}
               for name, row in ic["arms"].items()},
        "information_versus_null": information,
        "null_resolution": resolution,
        "replacement_estimator": {
            "definition": "arm - null_mean, same grid, same turnover, same costs",
            "base_minus_null": base_vs_null["mean_bp_per_day"],
            "base_minus_null_se": se_difference,
            "mde_bp_per_day": float((Z_ONE_SIDED + Z_POWER) * se_difference),
            "power_at_plus_2": _power(2.0, se_difference),
            "verdict_rule": ("an arm counts as informative only if arm - null is positive and "
                             "positive in both years; pooled significance alone is not enough, "
                             "because the reference itself moves between years"),
        },
    }
