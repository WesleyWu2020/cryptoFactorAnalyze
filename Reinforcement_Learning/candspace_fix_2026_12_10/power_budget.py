"""Power budget and calendar reality check, from archived ledgers plus the store's dates.

Three quantities are kept separate because they are three different questions
and the previous report collapsed them:

``detect_vs_zero``
    With a true effect of +2 bp/day, what is the chance of a one-sided 5%
    rejection of ``H0: effect = 0``? This is what "80% power at the MDE" means,
    and it is *not* the chance of claiming "at least +2".

``joint_threshold``
    What is the chance that the **registered decision** fires, i.e. that the
    point estimate reaches +2 bp/day **and** the lower bound clears zero? It is
    weaker than the first because the point-estimate condition can fail even
    when the lower bound clears zero, and it is weaker than the third because
    clearing zero is not the same as clearing +2.

``prove_at_least_two``
    What is the chance that the lower bound itself clears +2 bp/day? With a
    true effect exactly at the floor this is alpha, so a study can never prove
    its own detection floor. It needs a true effect above the floor by
    ``(z_alpha + z_power) * SE``.

Sample size is expressed in *calendar days*, derived from the archived series'
own dispersion, and then checked against the dates the store actually holds. A
3-day hold with daily scoring overlaps labels; the block bootstrap is what
absorbs that overlap, and the count of *unique* paired days is reported next to
the count of independent blocks so the two are never confused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import archives, correction

BP = 1e4
Z_ALPHA = norm.ppf(0.95)
Z_POWER = norm.ppf(0.80)
MDE_FACTOR = Z_ALPHA + Z_POWER          # 2.4865 for one-sided 5%, 80% power


def block_standard_errors(*, block: int = archives.BLOCK, draws: int = 10000,
                          seed: int = archives.SEED) -> dict:
    frame = archives.paired_panel()
    pooled = correction.fold_pooled_bootstrap(frame, block=block, draws=draws, seed=seed)
    observed, boot = pooled["observed"], pooled["draws"]
    counts = np.isfinite(boot).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(counts > 1, np.nanstd(boot, axis=0, ddof=1), np.nan)
    return {
        "block": block,
        "days": int(pooled["days"]),
        "blocks": int(pooled["blocks"]),
        "per_candidate": {
            name: {"mean_bp": float(observed[index]) * BP,
                   "se_bp": float(se[index]) * BP if np.isfinite(se[index]) else None}
            for index, name in enumerate(frame.columns)},
    }


def quantities(se_bp: float, *, effect_bp: float = archives.BAR_BP_PER_DAY,
               floor_bp: float = 0.0, block: int = archives.BLOCK,
               blocks_now: int | None = None, days_now: int | None = None) -> dict:
    """The three questions, answered on one standard error."""
    if se_bp is None or not np.isfinite(se_bp) or se_bp <= 0:
        return {}
    detect = float(norm.cdf(effect_bp / se_bp - Z_ALPHA))
    # Joint: mean >= bar AND mean - z*se > 0  <=>  mean >= max(bar, z*se).
    gate = max(floor_bp if floor_bp else archives.BAR_BP_PER_DAY, Z_ALPHA * se_bp)
    joint = float(1.0 - norm.cdf((gate - effect_bp) / se_bp))
    required_effect = archives.BAR_BP_PER_DAY + MDE_FACTOR * se_bp
    target_se = archives.BAR_BP_PER_DAY / MDE_FACTOR
    scale = (se_bp / target_se) ** 2
    out = {
        "se_bp": se_bp,
        "mde_bp": MDE_FACTOR * se_bp,
        "detect_vs_zero_at_bar": detect,
        "joint_threshold_at_bar": joint,
        "joint_gate_bp": gate,
        "prove_at_least_two_power_at_bar": float(
            norm.cdf((effect_bp - archives.BAR_BP_PER_DAY) / se_bp - Z_ALPHA)),
        "required_true_effect_bp": required_effect,
        "sample_multiplier": float(scale),
    }
    if blocks_now:
        out["required_blocks"] = float(blocks_now * scale)
    if days_now and blocks_now:
        out["required_days"] = float(days_now * scale)
    return out


def calendar_audit() -> dict:
    """How many dates the store actually offers, split by the count that matters."""
    with pd.HDFStore(archives.ROOT / "data" / "crypto_quant.h5", "r") as store:
        raw = store.select("klines_daily", columns=["date"])
    dates = pd.DatetimeIndex(pd.to_datetime(raw["date"]).drop_duplicates().sort_values())
    count = lambda a, b: int(((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))).sum())  # noqa: E731
    archived = pd.concat(archives.fold_series("base")).sort_index()
    return {
        "store_first": dates.min().date().isoformat(),
        "store_last": dates.max().date().isoformat(),
        "market_data_days_in_is_2024": count("2024-01-01", "2024-12-31"),
        "market_data_days_in_is_2024_2025": count("2024-01-01", "2025-12-31"),
        "market_data_days_in_2026": count("2026-01-01", "2026-12-31"),
        "scorable_after_warmup_2024": count("2024-01-22", "2024-12-31"),
        "scorable_after_warmup_2024_2025": count("2024-01-22", "2025-12-31"),
        "unique_paired_days_archived": int(len(archived)),
        "archived_span": [archived.index.min().date().isoformat(),
                          archived.index.max().date().isoformat()],
        "label_maturity_lag_days": archives.prior.HORIZON,
        "note": (
            "Scorable days after the 60-day beta warmup; the 3-day label needs three "
            "further dates to mature, so the last usable score date sits HORIZON days "
            "before the store's last date. 2026 is counted only to show it exists and is "
            "not touched."
        ),
    }


def execute(*, draws: int = 10000, seed: int = archives.SEED) -> dict:
    audit = calendar_audit()
    per_block = {}
    for block in archives.BLOCKS:
        errors = block_standard_errors(block=block, draws=draws, seed=seed)
        ordered = sorted(((name, row["se_bp"]) for name, row in errors["per_candidate"].items()
                          if row["se_bp"] is not None), key=lambda kv: kv[1])
        weak, mid, strong = ordered[0], ordered[len(ordered) // 2], ordered[-1]
        representatives = {
            "low_volatility": {"candidate": weak[0], **quantities(
                weak[1], block=block, blocks_now=errors["blocks"], days_now=errors["days"])},
            "median_volatility": {"candidate": mid[0], **quantities(
                mid[1], block=block, blocks_now=errors["blocks"], days_now=errors["days"])},
            "high_volatility": {"candidate": strong[0], **quantities(
                strong[1], block=block, blocks_now=errors["blocks"], days_now=errors["days"])},
        }
        per_block[str(block)] = {
            "days": errors["days"], "blocks": errors["blocks"],
            "se_range_bp": [weak[1], strong[1]],
            "representatives": representatives,
            "all_candidates": errors["per_candidate"],
        }

    # What the maximum window the IS protocol allows could buy, at 5-day blocks.
    feasible = {}
    for label, days in (("2024_only", audit["scorable_after_warmup_2024"]),
                        ("2024_2025_pooled", audit["scorable_after_warmup_2024_2025"])):
        blocks = days // archives.BLOCK
        entry = {"days": days, "blocks_at_5d": blocks}
        for name in ("low_volatility", "median_volatility", "high_volatility"):
            se_now = per_block["5"]["representatives"][name]["se_bp"]
            factor = np.sqrt(per_block["5"]["blocks"] / blocks)
            entry[name] = {"se_bp_if_pooled": se_now * factor,
                           "mde_bp_if_pooled": MDE_FACTOR * se_now * factor,
                           "reaches_mde_2": bool(MDE_FACTOR * se_now * factor < archives.BAR_BP_PER_DAY)}
        feasible[label] = entry

    best = min(per_block["5"]["representatives"][name]["se_bp"]
               for name in per_block["5"]["representatives"])
    return {
        "bar_bp_per_day": archives.BAR_BP_PER_DAY,
        "alpha_one_sided": 0.05,
        "target_power": 0.80,
        "mde_factor": MDE_FACTOR,
        "calendar": audit,
        "per_block": per_block,
        "feasible_windows": feasible,
        "verdict": (
            "The 232 archived days give a minimum detectable effect of "
            f"{MDE_FACTOR * best:.2f} bp/day at the least volatile candidate. Reaching "
            "MDE < 2 bp/day needs roughly "
            f"{per_block['5']['representatives']['low_volatility']['required_days']:.0f} paired days "
            "for the least volatile candidate and "
            f"{per_block['5']['representatives']['high_volatility']['required_days']:.0f} for the most "
            "volatile. The IS calendar offers 345 scorable days in 2024 and 710 if 2025 is "
            "pooled in as an exposed sample."
        ),
    }
