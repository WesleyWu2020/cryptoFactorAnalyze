"""Robust head scoring and near-duplicate diversification for DFQ candidates.

Two post-search controls sit on top of the frozen Full reward:

* the high-score tail is penalised when the reward is fragile (fold dispersion,
  sign break, or an extreme tail-return component), so the head of the ranking
  cannot be filled by one lucky quarter or an in-sample tail outlier;
* candidates are ranked with a global diversity pass: one formula per structural
  skeleton (numeric windows abstracted), sign-invariant holding-target overlap
  below a threshold, and per-arm caps on mechanism family and leading operator.

Both controls use 2024 training information only.  They are frozen before 2025
is opened, so the validation family is fixed by the rule, not by the outcome.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_robustness.temporal_reward import reward_score

SKELETON_PATTERN = re.compile(r"(?<![A-Za-z0-9_])\d+(?![A-Za-z0-9_])")
WINDOW_TOKEN = "W"
TAIL_CAP = 1.0              # clip(tail_bp / 10) above 1.0 is treated as fragile tail
DISPERSION_SCALE = 0.5      # fold-score dispersion that saturates the fragility term
SIGN_BREAK_WEIGHT = 0.5
DISPERSION_WEIGHT = 0.5
TAIL_WEIGHT = 0.5
SIGN_BREAK_FLAT = 0.15
TAU_QUANTILE = 0.80


def skeleton(formula: str) -> str:
    """Structural skeleton: numeric window literals are replaced by ``W``.

    Digits inside identifiers (``rv_5m``, ``ret1``) are preserved because ``_``
    and letters are word characters; only standalone integer literals change.
    """
    return SKELETON_PATTERN.sub(WINDOW_TOKEN, str(formula))


def lead_operator(formula: str) -> str:
    return str(formula).split("(", 1)[0]


def fold_metrics(row: dict) -> dict:
    """Cross-fold robustness diagnostics from a Full ``TemporalReward`` result."""
    folds = [fold for fold in row.get("folds", ()) if fold.get("status") == "ok"]
    components = row.get("components") or {}
    if not folds or not components:
        return {"usable_folds": 0, "fold_scores": [], "fold_rank_ic": [], "fold_net_bp": [],
                "mean_fold_score": float("nan"), "worst_fold_score": float("nan"),
                "fold_dispersion": 0.0, "sign_break": False, "worst_rank_ic": float("nan"),
                "worst_net_bp": float("nan"), "positive_net_folds": 0, "tail_excess": 0.0,
                "direction_breaks": int(row.get("direction_changes") or 0)}
    scores, ranks, nets = [], [], []
    for fold in folds:
        score = reward_score(fold["rank_ic"], fold["tail_bp"], fold["net_bp"],
                             2.0 * (fold["rank_ic"] > 0) - 1.0, fold["novelty"],
                             components["tokens"], components["token_limit"],
                             fold["turnover"], fold["coverage"])
        scores.append(float(score))
        ranks.append(float(fold["rank_ic"]))
        nets.append(float(fold["net_bp"]))
    signs = {1 if value > 0 else -1 if value < 0 else 0 for value in ranks}
    sign_break = bool(any(value <= 0 for value in ranks) or len(signs) > 1
                      or int(row.get("direction_changes") or 0) > 0)
    tail_z = float(np.clip(float(components["h"]) / 10.0, -3.0, 3.0))
    return {"usable_folds": len(folds), "fold_scores": scores, "fold_rank_ic": ranks,
            "fold_net_bp": nets, "mean_fold_score": float(np.mean(scores)),
            "worst_fold_score": float(np.min(scores)),
            "fold_dispersion": float(np.mean(scores) - np.min(scores)),
            "sign_break": sign_break, "worst_rank_ic": float(np.min(ranks)),
            "worst_net_bp": float(np.min(nets)),
            "positive_net_folds": int(sum(value > 0 for value in nets)),
            "tail_excess": max(0.0, tail_z - TAIL_CAP),
            "direction_breaks": int(row.get("direction_changes") or 0)}


def head_penalty(full_reward: float, metrics: dict, tau: float) -> dict:
    """Penalise the high-score tail in proportion to its fragility.

    Scores at or below ``tau`` are untouched.  Above ``tau`` the excess is
    multiplied by (0.5 fold dispersion + 0.5 tail excess + 0.5 sign break),
    and a sign break additionally carries a flat penalty.
    """
    head = max(0.0, float(full_reward) - float(tau))
    dispersion = min(1.0, max(0.0, float(metrics.get("fold_dispersion", 0.0))) / DISPERSION_SCALE)
    tail = float(metrics.get("tail_excess", 0.0))
    sign_break = 1.0 if metrics.get("sign_break") else 0.0
    fragility = (DISPERSION_WEIGHT * dispersion + TAIL_WEIGHT * tail
                 + SIGN_BREAK_WEIGHT * sign_break)
    penalty = head * fragility + SIGN_BREAK_FLAT * sign_break
    return {"head_excess": head, "head_fragility": fragility, "head_penalty": float(penalty),
            "robust_reward": float(full_reward) - float(penalty)}


def robust_record(item: dict, full: dict, tau: float) -> dict:
    """Flatten one candidate with its Full result into a robust ranking row."""
    metrics = fold_metrics(full)
    adjustment = head_penalty(full["full_reward"], metrics, tau)
    components = full.get("components") or {}
    return {
        "arm": item["arm"], "key": item["key"], "formula": item["formula"], "ast": item["ast"],
        "rpn": item["rpn"], "direction": int(item["direction"]),
        "fast_reward": float(item["fast_reward"]), "family": item.get("family"),
        "full_status": full.get("status"), "full_reward": float(full["full_reward"]),
        "available_folds": full.get("available_folds"),
        "direction_changes": full.get("direction_changes"),
        "components": components, "train_ic_signed": full.get("train_ic_signed"),
        "train_ic_days": full.get("train_ic_days"),
        "skeleton": skeleton(item["formula"]), "lead": lead_operator(item["formula"]),
        **metrics, **adjustment,
    }


def _signed_overlap_sign(x: np.ndarray, y: np.ndarray) -> float | None:
    active = (x != 0).any(axis=1) & (y != 0).any(axis=1)
    if active.sum() < 5:
        return None
    denom = (x != 0).sum(axis=1) + (y != 0).sum(axis=1)
    same = ((x != 0) & (x == y)).sum(axis=1)
    reverse = ((x != 0) & (x == -y)).sum(axis=1)
    return max(float((2 * same[active] / denom[active]).mean()),
               float((2 * reverse[active] / denom[active]).mean()))


class OverlapBook:
    """Precomputed sign matrices for fast sign-invariant holding overlap."""

    def __init__(self, targets: dict[str, pd.DataFrame]):
        self.sign = {}
        self.columns = None
        self.index = None
        for key, frame in targets.items():
            if self.index is None:
                self.index, self.columns = frame.index, frame.columns
            else:
                frame = frame.reindex(index=self.index, columns=self.columns)
            self.sign[key] = np.sign(frame.fillna(0.0).to_numpy())

    def signed_overlap(self, left: str, right: str) -> float | None:
        return _signed_overlap_sign(self.sign[left], self.sign[right])

    def overlap_with(self, left: str, frame: pd.DataFrame) -> float | None:
        y = np.sign(frame.reindex(index=self.index, columns=self.columns).fillna(0.0).to_numpy())
        return _signed_overlap_sign(self.sign[left], y)


@dataclass(frozen=True)
class DiversityConfig:
    per_arm: int = 20
    skeleton_cap: int = 1
    family_cap: int = 4
    lead_cap: int = 5
    overlap_limit: float = 0.70
    base_limit: float = 0.70


def diversify(records: list[dict], book: OverlapBook | None, base=None, *,
              config: DiversityConfig | None = None) -> tuple[list[dict], list[dict]]:
    """Global greedy diversity pass ordered by robust reward.

    ``records`` must carry arm, key, skeleton, family, lead, rpn and robust_reward.
    ``book`` maps keys to holding-target frames; when ``base`` is provided the
    candidate's standalone target must also stay below ``base_limit`` of the base.
    Every attempted rejection is logged in the audit list.
    """
    config = config or DiversityConfig()
    ordered = sorted(records, key=lambda row: (-float(row["robust_reward"]), len(row["rpn"]),
                                               row["key"], row["arm"]))
    accepted: list[dict] = []
    skeletons = Counter()
    arm_counts = Counter()
    arm_families: dict[str, Counter] = defaultdict(Counter)
    arm_leads: dict[str, Counter] = defaultdict(Counter)
    audit = []
    arms = sorted({row["arm"] for row in records})
    for row in ordered:
        arm = row["arm"]
        if arm_counts[arm] >= config.per_arm:
            continue
        decision = {"arm": arm, "key": row["key"], "formula": row["formula"],
                    "robust_reward": float(row["robust_reward"]),
                    "full_reward": float(row["full_reward"]),
                    "skeleton": row["skeleton"], "family": row.get("family"), "lead": row["lead"]}
        if skeletons[row["skeleton"]] >= config.skeleton_cap:
            audit.append({**decision, "reason": "skeleton"})
            continue
        if arm_families[arm][row.get("family")] >= config.family_cap:
            audit.append({**decision, "reason": "family_cap", "nearest": None})
            continue
        if arm_leads[arm][row["lead"]] >= config.lead_cap:
            audit.append({**decision, "reason": "lead_cap", "nearest": None})
            continue
        nearest, overlap = None, None
        if base is not None and book is not None:
            overlap = book.overlap_with(row["key"], base)
            if overlap is None or overlap > config.base_limit:
                audit.append({**decision, "reason": "base_overlap", "nearest": "base",
                              "overlap": overlap})
                continue
        if book is not None:
            rejected = False
            for kept in accepted:
                value = book.signed_overlap(row["key"], kept["key"])
                if value is None or value > config.overlap_limit:
                    nearest, overlap, rejected = kept["key"], value, True
                    break
            if rejected:
                audit.append({**decision, "reason": "target_overlap", "nearest": nearest,
                              "overlap": overlap})
                continue
        accepted.append(row)
        skeletons[row["skeleton"]] += 1
        arm_counts[arm] += 1
        arm_families[arm][row.get("family")] += 1
        arm_leads[arm][row["lead"]] += 1
        audit.append({**decision, "reason": "accepted", "nearest": None, "overlap": overlap})
        if arms and all(arm_counts[name] >= config.per_arm for name in arms):
            break
    return accepted, audit
