"""Three training-window scorers, frozen rankings, and the machine-readable prereg.

The scorers are computed on a fold's **fit window only**, on labels that have
actually matured inside that window. Nothing here reads the score window.
``freeze`` writes ``prereg.json`` and ``rankings.json`` and refuses to overwrite
an existing prereg, so the order "freeze then read" is enforced rather than
promised.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v2 import grammar2, windows
from Reinforcement_Learning.pool import daily_ic, normalize

from . import common, panels

_ONE_WAY_BP = 15.0            # fee 5 bp + slippage 10 bp
_GROUPS = 5


def _z(frame: pd.DataFrame, eligible: pd.DataFrame) -> np.ndarray:
    return normalize(frame.to_numpy(dtype=float), eligible.to_numpy(dtype=bool), fill=False)


def _rank_ic(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    corr, _ = daily_ic(values, labels, rank=True)
    return corr


def _pearson_ic(candidate: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
                eligible: pd.DataFrame, sample: np.ndarray) -> float:
    z = _z(candidate, eligible)[sample]
    y = labels.to_numpy(dtype=float)[sample]
    corr, _ = daily_ic(z, y, rank=False)
    finite = corr[np.isfinite(corr)]
    return float(finite.mean()) if len(finite) else float("nan")


def _residual_ic(candidate: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
                 eligible: pd.DataFrame, sample: np.ndarray) -> float:
    z_candidate = _z(candidate, eligible)
    z_base = _z(base, eligible)
    y_all = labels.to_numpy(dtype=float)
    residual = np.full_like(z_candidate, np.nan)
    for day in sample:
        pair = np.isfinite(z_candidate[day]) & np.isfinite(z_base[day])
        if pair.sum() < 5:
            continue
        design = np.column_stack([np.ones(int(pair.sum())), z_base[day][pair]])
        beta, *_ = np.linalg.lstsq(design, z_candidate[day][pair], rcond=None)
        residual[day, pair] = z_candidate[day][pair] - design @ beta
    corr = _rank_ic(residual[sample], y_all[sample])
    finite = corr[np.isfinite(corr)]
    return float(finite.mean()) if len(finite) else float("nan")


def _group_weights(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight long (top group) and short (bottom group) masks on one day."""
    finite = np.isfinite(values)
    if finite.sum() < _GROUPS * 2:
        return np.zeros_like(values, dtype=bool), np.zeros_like(values, dtype=bool)
    order = np.argsort(-values, kind="stable")
    ranked = order[finite[order]]
    count = len(ranked)
    size = max(1, count // _GROUPS)
    long_mask = np.zeros_like(values, dtype=bool)
    short_mask = np.zeros_like(values, dtype=bool)
    long_mask[ranked[:size]] = True
    short_mask[ranked[-size:]] = True
    return long_mask, short_mask


def _basket(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weights = np.zeros_like(values, dtype=float)
    if mask.any():
        weights[mask] = 1.0 / mask.sum()
    return weights


def _rebalance_days(stage, sample: np.ndarray) -> list[int]:
    """Sample rows that sit on the frozen 3-day execution grid."""
    profile = stage.profile
    anchor = pd.Timestamp(profile.anchor_date)
    delay = pd.Timedelta(days=profile.signal_delay_days)
    dates = stage.open.index
    rows = []
    for row in sample:
        date = dates[row]
        if ((date + delay - anchor).days % profile.rebalance_days) == 0:
            rows.append(int(row))
    return rows


def trading_proxy(candidate: pd.DataFrame, base: pd.DataFrame, raw_label: pd.DataFrame,
                  eligible: pd.DataFrame, stage, sample: np.ndarray,
                  weight: float = common.WEIGHT) -> dict:
    """Five-group gross increment net of the turnover-derived cost increment.

    Units: the group spread is a three-day open-to-open return; dividing by the
    hold length turns it into a per-day figure, reported in bp/day.
    """
    rows = _rebalance_days(stage, sample)
    if len(rows) < 3:
        return {"score": float("nan"), "increments": [], "days": len(rows)}
    eligible_arr = eligible.to_numpy(dtype=bool)
    z_base = _z(base, eligible)
    z_candidate = _z(candidate, eligible)
    contribution = np.where(np.isfinite(z_candidate), z_candidate, 0.0)
    mixed = (1.0 - weight) * z_base + weight * contribution
    z_mixed = normalize(np.where(eligible_arr, mixed, np.nan), eligible_arr, fill=False)
    label = raw_label.to_numpy(dtype=float)

    previous_mixed = None
    previous_base = None
    per_period = []
    for row in rows:
        day_label = label[row]
        base_long, base_short = _group_weights(np.where(eligible_arr[row], z_base[row], np.nan))
        mixed_long, mixed_short = _group_weights(np.where(eligible_arr[row], z_mixed[row], np.nan))
        w_base_long, w_base_short = _basket(day_label, base_long), _basket(day_label, base_short)
        w_mix_long, w_mix_short = _basket(day_label, mixed_long), _basket(day_label, mixed_short)
        usable = np.isfinite(day_label) & eligible_arr[row]
        if usable.sum() < _GROUPS * 2:
            continue
        long_base = float(np.nansum(w_base_long * day_label))
        short_base = float(np.nansum(w_base_short * day_label))
        long_mix = float(np.nansum(w_mix_long * day_label))
        short_mix = float(np.nansum(w_mix_short * day_label))
        spread_base = long_base - short_base
        spread_mix = long_mix - short_mix
        increment = spread_mix - spread_base

        turnover_increment = 0.0
        if previous_mixed is not None:
            # long leg + short leg, one-sided, overlay minus base
            for leg_previous, leg_current in ((previous_mixed[0], w_mix_long), (previous_mixed[1], w_mix_short)):
                turnover_increment += 0.5 * float(np.abs(leg_current - leg_previous).sum())
            for leg_previous, leg_current in ((previous_base[0], w_base_long), (previous_base[1], w_base_short)):
                turnover_increment -= 0.5 * float(np.abs(leg_current - leg_previous).sum())
        previous_mixed = (w_mix_long, w_mix_short)
        previous_base = (w_base_long, w_base_short)
        cost = turnover_increment * (_ONE_WAY_BP / 1e4)
        per_period.append({"row": int(row), "increment": float(increment), "cost": float(cost)})
    if not per_period:
        return {"score": float("nan"), "increments": [], "days": 0}
    increments = np.array([item["increment"] for item in per_period], dtype=float)
    costs = np.array([item["cost"] for item in per_period], dtype=float)
    # First period has no turnover estimate; its cost is zero by construction.
    net = increments - costs
    score = float(np.mean(net) / stage.profile.rebalance_days * 1e4)
    return {"score": score, "days": len(per_period),
            "gross_bp_per_day": float(np.mean(increments) / stage.profile.rebalance_days * 1e4),
            "cost_bp_per_day": float(np.mean(costs) / stage.profile.rebalance_days * 1e4)}


def score_fold(variant: dict, fold: int) -> dict:
    """All three scorers for every candidate, on the fold's fit window only."""
    fit, _ = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, common.DATA, "fit", fit, cache=32)
    grammar = grammar2.make_grammar(variant)
    members = common.load(common.V3 / "residual_anchor" / "folds" / f"fold{fold}" /
                          "search" / "initial_pool.json")["members"]
    base = stage.values([members], grammar)
    candidate_panels = panels.build(stage)
    raw = panels.raw_labels(stage)
    eligible = stage.eligible
    sample = stage.sample

    rows = {}
    for name in common.CANDIDATE_NAMES:
        panel = candidate_panels[name]
        finite = int(np.isfinite(panel.to_numpy()[sample]).sum())
        eligible_cells = int(eligible.to_numpy()[sample].sum())
        rows[name] = {
            "pearson_ic": _pearson_ic(panel, base, stage.labels, eligible, sample),
            "residual_ic": _residual_ic(panel, base, stage.labels, eligible, sample),
            "trading_proxy": trading_proxy(panel, base, raw, eligible, stage, sample)["score"],
            "raw_coverage": float(finite / max(eligible_cells, 1)),
            "finite_coin_days": finite,
            "eligible_coin_days": eligible_cells,
        }
    return {"fold": fold, "fit": list(fit), "fit_days": int(len(sample)),
            "columns": int(stage.open.shape[1]), "scores": rows}


def _rankings(scores: dict) -> dict:
    out = {}
    for scorer in common.SCORERS:
        ordered = sorted(common.CANDIDATE_NAMES,
                         key=lambda name: _sort_key(scores[name][scorer]), reverse=True)
        out[scorer] = {"ranking": ordered, "top_k": ordered[:common.TOP_K]}
    return out


def _sort_key(value):
    return (-np.inf if value is None or not np.isfinite(value) else float(value))


def freeze(out: Path | None = None) -> dict:
    """Compute fit-window scores, freeze the prereg and the rankings."""
    out = Path(out) if out is not None else common.RUNS / "scoring"
    out.mkdir(parents=True, exist_ok=True)
    prereg_path = out / "prereg.json"
    if prereg_path.exists():
        raise RuntimeError(f"{prereg_path} already exists; the prereg is frozen and must not be overwritten")
    variant = common.load(common.V3 / "residual_anchor" / "variant.json")

    folds = []
    for fold in range(4):
        record = score_fold(variant, fold)
        record["rankings"] = _rankings(record["scores"])
        folds.append(record)
        print(f"fold{fold}: scored {len(record['scores'])} candidates on {record['fit_days']} fit days",
              flush=True)

    payload = {
        "registration": common.REGISTRATION,
        "digest": common.registration_digest(),
        "folds": folds,
    }
    common.dump(out / "rankings.json", payload)
    common.dump(prereg_path, {"registration": common.REGISTRATION,
                              "digest": common.registration_digest(),
                              "fingerprints": {"data": common.data_fingerprint(),
                                               "code": common.digests()}})
    return payload


def load_frozen(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.RUNS / "scoring"
    payload = common.load(out / "rankings.json")
    prereg = common.load(out / "prereg.json")
    if payload["digest"] != prereg["digest"]:
        raise RuntimeError("rankings and prereg digests disagree")
    if prereg["digest"] != common.registration_digest():
        raise RuntimeError("the registered design changed after the freeze")
    return payload
