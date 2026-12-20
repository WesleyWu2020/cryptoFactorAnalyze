"""Pre-registration, minimum detectable effect and the v3 acceptance decision.

Everything in :data:`PREREG` is fixed *before* the 2025 window is read and is
written to disk with its own SHA-256. The gate is deliberately stricter than the
v2 one: besides "beats random" and "beats the initial five", it requires the
2025 increment to clear a registered **economic** floor in basis points per day,
because a statistically positive but economically trivial increment is not a
reason to continue.

Registered definitions
    primary arm        ``residual_anchor`` (residual reward, frozen anchors)
    ablation arm       ``residual_refit`` (reward only; weights as in v1)
    control arm        ``control_v1`` re-run on the same data snapshot
    selection          shared checkpoint from the primary arm's 2024 OOF curve,
                       ties to the earlier step (same rule as v2)
    economic floor     ``+2.0 bp/day`` on the all-cost long-short daily net return,
                       ≈ 7.5 % a year on the book, i.e. the smallest increment this
                       study would act on
    inference          one-sided 5 %, 5-day block bootstrap, 10,000 draws,
                       seed 20261209, HAC lag 3
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

PREREG = {
    "id": "dfq_v3_residual_v1",
    "registered_utc": None,
    "splits_utc": {
        "train": ["2024-01-01", "2024-12-31"],
        "validation": ["2025-01-01", "2025-12-31"],
        "test": ["2026-01-01", "2026-11-30"],
    },
    "folds": [
        {"fit": ["2024-01-01", "2024-03-31"], "score": ["2024-04-01", "2024-05-31"]},
        {"fit": ["2024-01-01", "2024-04-30"], "score": ["2024-06-01", "2024-07-31"]},
        {"fit": ["2024-01-01", "2024-06-30"], "score": ["2024-08-01", "2024-09-30"]},
        {"fit": ["2024-01-01", "2024-08-31"], "score": ["2024-10-01", "2024-11-30"]},
    ],
    "folds_rule": ("sequential expanding folds inside 2024; a fold scores only after its fit window; "
                   "labels whose exit falls outside a window are dropped by market.Stage"),
    "primary_arm": "residual_anchor",
    "ablation_arm": "residual_refit",
    "control_arm": "control_v1",
    "selection_rule": "shared_step_primary_oof_argmax_ties_earlier",
    "token_budget": 4096,
    "seeds": [41, 42, 43, 44, 45],
    "economic_floor_bp_per_day": 2.0,
    "inference": {"sided": "one", "alpha": 0.05, "block_days": 5, "draws": 10000,
                  "seed": 20261209, "hac_lag": 3},
    "power": {"target": 0.8, "alpha": 0.05, "method": "block-mean SE on 2024 daily net returns"},
    "checks": {
        "V1_no_budget_degradation": ("2024 OOF score IC at 4096 is not more than 0.005 below 1024",
                                     -0.005),
        "V2_beats_random": ("2025 dfq-random all-cost daily paired difference: 5-day block 95% "
                            "lower bound > 0", 0.0),
        "V3_beats_initial": ("2025 dfq-initial all-cost daily paired difference: 5-day block 95% "
                             "lower bound > 0", 0.0),
        "V4_economic_floor": ("2025 dfq-initial point estimate >= 2.0 bp/day", 0.0002),
    },
    "checks_rule": "all four must hold; any failure keeps 2026 sealed",
    "negative_control": ("re-run the full search/select/accept loop on a label panel shuffled "
                         "inside each day; registered once, before the 2025 read"),
    "stopping": ("no PPO budget expansion in this round; 2026 is opened only if V1-V4 all hold "
                 "and the existing seal authorisation is quoted"),
    "multiplicity": ("one primary arm, one ablation arm; both enter 2025 and the family is "
                     "corrected with a centred White reality check over the same 5-day blocks"),
}


def write(path: Path) -> dict:
    import pandas as pd

    payload = {**PREREG, "registered_utc": pd.Timestamp.utcnow().isoformat()}
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    Path(path).write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    Path(path).with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": digest}


def verify(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(payload, indent=2, ensure_ascii=False,
                                       sort_keys=True).encode("utf-8")).hexdigest()
    recorded = Path(path).with_suffix(".sha256").read_text().strip()
    return {"ok": digest == recorded, "sha256": digest, "recorded": recorded}


def block_means(values: np.ndarray, block_days: int) -> np.ndarray:
    values = values[np.isfinite(values)]
    blocks = len(values) // block_days
    if blocks < 2:
        return np.empty(0)
    return values[: blocks * block_days].reshape(blocks, block_days).mean(axis=1)


def mde(series, *, block_days: int = 5, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Minimum detectable daily increment, from the dispersion of date blocks.

    ``se = sd(block means) / sqrt(#blocks)``; the MDE at one-sided ``alpha`` and
    the requested power is ``(z_{1-alpha} + z_{power}) * se``. Blocks of 5 days
    cover the 3-day holding period, so the overlap-induced dependence is already
    inside ``sd(block means)`` rather than assumed away.
    """
    from scipy.stats import norm

    values = np.asarray(series, dtype=float)
    means = block_means(values, block_days)
    if len(means) < 2:
        return {"blocks": int(len(means)), "se": None, "mde": None, "sd_daily": None}
    se = float(means.std(ddof=1) / np.sqrt(len(means)))
    factor = float(norm.ppf(1 - alpha) + norm.ppf(power))
    return {"blocks": int(len(means)), "se": se, "mde": factor * se,
            "sd_daily": float(np.nanstd(values)), "factor": factor}


def decide(paired: dict, oof: dict, *, floor_bp: float = 2.0) -> dict:
    """Apply the four registered checks to the frozen numbers."""
    from .stats import bp_per_day

    def row(key):
        return paired.get(key) or {}

    vs_random = row("dfq-random")
    vs_initial = row("dfq-initial")
    budget_gap = (oof.get("4096", float("nan")) - oof.get("1024", float("nan")))
    checks = {
        "V1_no_budget_degradation": {
            "observed": budget_gap, "threshold": -0.005,
            "pass": bool(np.isfinite(budget_gap) and budget_gap >= -0.005)},
        "V2_beats_random": {
            "observed_bp_per_day": bp_per_day(vs_random.get("mean_daily")),
            "block_low_bp": bp_per_day(vs_random.get("block_low")),
            "pass": bool((vs_random.get("block_low") or 0) > 0)},
        "V3_beats_initial": {
            "observed_bp_per_day": bp_per_day(vs_initial.get("mean_daily")),
            "block_low_bp": bp_per_day(vs_initial.get("block_low")),
            "pass": bool((vs_initial.get("block_low") or 0) > 0)},
        "V4_economic_floor": {
            "observed_bp_per_day": bp_per_day(vs_initial.get("mean_daily")),
            "threshold_bp_per_day": floor_bp,
            "pass": bool(bp_per_day(vs_initial.get("mean_daily")) >= floor_bp)},
    }
    return {"checks": checks, "all_pass": all(c["pass"] for c in checks.values()),
            "verdict": ("open 2026 once under the existing seal authorisation"
                        if all(c["pass"] for c in checks.values())
                        else "2026 stays sealed; report which checks failed")}
