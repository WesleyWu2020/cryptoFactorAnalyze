"""Block 1's second round: rebuild one candidate without reading a label.

The registration this round follows is narrow on purpose. Of the eight probes the
first round raised, exactly one is rebuilt — ``rv_semivariance_asymmetry_amplitude_gated``
(H-A) — against one fixed neighbour, ``downside_share_persistence_factor``. No PPO,
no refit, no new grammar member, no second candidate.

The question is not "does H-A predict returns". It is: **does H-A rank the
cross-section differently from the thing the archive already tested?** If the
amplitude gate does not move the traded book, the candidate is a renaming and there
is nothing to read a label for. That question is answered entirely without labels,
so the round is free up to the point where a label would be spent.

Everything below is computed from
``downside_share_5m_daily``, ``realized_vol_5m_daily`` and daily OHLC, through the
repository's own grouping engine (``factor_common.grouping.group_weights`` with the
delivered ``symmetric_fractional`` tie policy) — never through a re-implementation
of the ranking rule, which would make the comparison a test of my re-implementation
rather than of the signals.

Frozen before the first comparison is produced, and written to disk by
:func:`freeze_design` before :func:`compare` is ever called:

* the body, the gate, the neutral-value convention and the direction;
* the replacement metric and its denominator;
* the day-fraction threshold and the two halves it has to hold in;
* the correlation hard gate and the sample it is measured on.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import windows
from . import common, fixed_set

CANDIDATE = "rv_semivariance_asymmetry_amplitude_gated"
NEIGHBOUR = "downside_share_persistence_factor"
NEIGHBOUR_PATH = common.ROOT / "factor_analyse" / "factor_mining" / (
    "downside_share_persistence_factor.py")

BODY_WINDOW = 20
BODY_MIN_PERIODS = 15
GATE_QUANTILE = 0.5
"""Top half of same-day cross-sectional ``range_fraction`` among names whose body is
valid. ``>=`` the median, so the boundary name is inside the gate; declared here
because ``>`` and ``>=`` differ by one name per day and that is a free parameter."""
MIN_MINORITY = 10
"""Fewest names with a finite value on both sides before a day's rank correlation
counts. Matches the library's own cross-sectional minimum."""
REPLACEMENT_THRESHOLD = 0.20
DAY_FRACTION_THRESHOLD = 0.50
RHO_HARD = 0.85
"""``factor_common/research/runner.py:200``. Applied to the **complete factors**,
which is the only correlation allowed to reject anything."""
N_GROUPS = 5
DIRECTION = -1

RECHECK_RUNS = common.ROOT / "Reinforcement_Learning" / "runs" / "dfq_v5_recheck_2026-12-10"

DESIGN = {
    "candidate": CANDIDATE,
    "neighbour": NEIGHBOUR,
    "hypothesis": "downside-share level is informative only where the day's amplitude is "
                  "high: in a quiet tape the downside composition is sampling noise",
    "body": {"field": "downside_share_5m_daily", "transform": "rolling mean",
             "window": BODY_WINDOW, "min_periods": BODY_MIN_PERIODS,
             "semantics": "calendar days, same as the neighbour's own 20d mean"},
    "gate": {"field": "range_fraction", "definition": "(high - low) / close, same-day OHLC",
             "quantile": GATE_QUANTILE, "inclusive": True,
             "population": "eligible names with a finite body that day",
             "reused_from": "Reinforcement_Learning/grammar.py:234"},
    "neutral": {"value": "that day's cross-sectional median of the body",
                "reason": "keeps the comparison on one universe; a NaN variant is reported "
                          "as a sensitivity, not as the primary"},
    "direction": DIRECTION,
    "variants": {"gated": "body on the gate, neutral elsewhere (primary)",
                 "ungated": "the body itself",
                 "nan_gated": "body on the gate, NaN elsewhere (sensitivity only)"},
    "grouping": {"engine": "factor_common.grouping.group_weights",
                 "n_groups": N_GROUPS, "tie_policy": "symmetric_fractional",
                 "reason": "the delivered execution profile; reimplementing the sort would "
                           "test the reimplementation"},
    "replacement": {"metric": "0.5 * sum_i |w_A(i) - w_B(i)| over the common tradable set, "
                              "each side renormalised to sum to 1 on that set",
                    "denominator": "one group's own book on that day (unit gross)",
                    "groups": "group 1 and group 5 both reported; a day hits if either side "
                              "reaches the threshold",
                    "name_level": "reported alongside as |symmetric difference| / |A|"},
    "threshold_days": DAY_FRACTION_THRESHOLD,
    "threshold_replacement": REPLACEMENT_THRESHOLD,
    "segments": {"early": "folds 0-1, 2024-04-01..2024-07-31",
                 "late": "folds 2-3, 2024-08-01..2024-11-30"},
    "repetition_rule": "the day fraction must clear the threshold in the pooled set AND in "
                       "each half separately",
    "correlation": {"metric": "daily cross-sectional Spearman, mean over days",
                    "min_names": MIN_MINORITY, "hard_gate": RHO_HARD,
                    "population": "comparable PIT sample, both signals finite, same dates"},
    "label_reads": 0,
    "sample_note": "2024 is already-exposed IS (29 log rows share it); nothing here is a "
                   "clean out-of-sample claim",
}


def freeze_design(out: Path = RECHECK_RUNS) -> dict:
    """Write the design before any comparison exists. Refuses to overwrite."""
    path = Path(out) / "design.json"
    if path.is_file():
        raise FileExistsError(f"{path} is already frozen; a design is written once")
    return common.dump(path, common.seal({"design": DESIGN}))


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

def _axes(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    return frame.reindex(index=reference.index, columns=reference.columns)


def apply_neutral_gate(body: pd.DataFrame, gate: pd.DataFrame) -> pd.DataFrame:
    """The primary H-A construction, isolated so it can be pinned by a test.

    Triggered names keep the body; every other valid name is set to that day's
    cross-sectional median of the body. Two consequences matter and are asserted in
    the suite: the triggered names keep their original order among themselves, and
    every non-triggered name on a day carries one identical value — so their group
    placement is decided by the tie policy, not by the signal.
    """
    neutral = body.median(axis=1)
    fill = pd.DataFrame(np.repeat(neutral.to_numpy(dtype=float)[:, None], body.shape[1], axis=1),
                        index=body.index, columns=body.columns)
    return body.where(gate.fillna(False), fill).where(body.notna())


def build(variant: dict, data: Path, window, *, with_labels: bool = False) -> dict:
    """Every panel the round needs, aligned on the stage's own PIT axes."""
    stage = windows.stage_for(variant, data, "score", window, with_labels=with_labels, cache=16)
    dp = stage.dp
    start = pd.Timestamp(variant["history_start"])
    end = pd.Timestamp(window[1])
    down = _axes(dp.get_single_data("downside_share_5m_daily", start=start, end=end), stage.open)
    rv = _axes(dp.get_single_data("realized_vol_5m_daily", start=start, end=end), stage.open)
    high, low, close = (_axes(stage.context[name], stage.open) for name in ("high", "low", "close"))

    eligible = stage.eligible.reindex_like(down).fillna(False).astype(bool)
    body = down.rolling(BODY_WINDOW, min_periods=BODY_MIN_PERIODS).mean().where(eligible)
    amplitude = ((high - low) / close).where(eligible)

    rf_valid = amplitude.where(body.notna())
    median_amp = rf_valid.median(axis=1)
    gate = rf_valid.ge(median_amp, axis=0) & body.notna()

    gated = apply_neutral_gate(body, gate)
    ungated = body.where(body.notna())
    nan_gated = body.where(gate)

    from factor_common.loader import load_factor
    spec = load_factor(NEIGHBOUR_PATH)
    neighbour = _axes(spec.calc_factor({"downside_share_5m_daily": down,
                                        "realized_vol_5m_daily": rv}), stage.open)

    # Every panel above is built on the provider's full history so the 20-day window
    # is warm at the window's first day; only the window's own dates survive into the
    # pooled frame, because the four score windows are disjoint and stacking the warm
    # prefixes would duplicate dates.
    span = (stage.open.index >= pd.Timestamp(window[0])) & (stage.open.index <= pd.Timestamp(window[1]))
    keep = stage.open.index[span]
    trimmed = {key: frame.loc[keep] for key, frame in
               (("down", down), ("rv", rv), ("body", body), ("amplitude", amplitude),
                ("gate", gate), ("gated", gated), ("ungated", ungated),
                ("nan_gated", nan_gated), ("neighbour", neighbour),
                ("eligible", eligible))}

    return {"stage": stage, "window": [str(window[0]), str(window[1])], **trimmed,
            "warmup_days": int(len(stage.open.index) - len(keep)),
            "neighbour_direction": int(spec.setting["factor_direction"]),
            "neighbour_source": spec.source_sha256}


PANEL_KEYS = ("down", "rv", "body", "amplitude", "gate", "eligible",
              "gated", "ungated", "nan_gated", "neighbour")


def build_all(variant: dict, data: Path) -> list[dict]:
    """One panel per fold, in fold order. The four score windows are disjoint."""
    return [build(variant, data, score) for _fit, score in windows.fold_windows(variant)]


def pool(panels: list[dict]) -> dict:
    """Stack the folds. Seams stay seams: no value crosses a window boundary."""
    pooled = {key: pd.concat([p[key] for p in panels]).sort_index() for key in PANEL_KEYS}
    pooled["stage"] = None
    pooled["window"] = [panels[0]["window"][0], panels[-1]["window"][1]]
    pooled["neighbour_direction"] = panels[0]["neighbour_direction"]
    pooled["neighbour_source"] = panels[0]["neighbour_source"]
    pooled["seams"] = [p["window"] for p in panels]
    return pooled


def diagnostics(panel: dict) -> dict:
    """Missing, eligible-but-not-triggered, and true zero, kept apart.

    A NaN that means "the tape was not eligible" and a NaN that means "the 20-day
    window was not full" are different facts, and a zero downside share is a third.
    Collapsing them would let a data gap read as a signal condition.
    """
    body, gate, eligible = panel["body"], panel["gate"], panel["eligible"]
    valid = body.notna()
    triggered = gate.fillna(False)
    return {
        "eligible_cells": int(eligible.to_numpy().sum()),
        "body_valid_cells": int(valid.to_numpy().sum()),
        "input_missing_cells": int((eligible & ~valid).to_numpy().sum()),
        "triggered_cells": int((valid & triggered).to_numpy().sum()),
        "eligible_not_triggered_cells": int((valid & ~triggered).to_numpy().sum()),
        "true_zero_cells": int((body == 0).to_numpy().sum()),
        "median_trigger_fraction": float(triggered.to_numpy()[valid.to_numpy()].mean())
        if valid.to_numpy().any() else None,
        "neutral_is_a_tie": "every non-triggered name shares one value per day, so the "
                            "tie block is the whole non-triggered set",
    }


def fringe(panel: dict, dates) -> dict:
    """How big the neutral tie block is, and how the fractional policy spreads it."""
    body, gate = panel["body"], panel["gate"].fillna(False)
    rows, sizes = [], []
    for t in dates:
        valid = body.loc[t].notna()
        n = int(valid.sum())
        untriggered = int((valid & ~gate.loc[t]).sum())
        sizes.append(untriggered / n if n else np.nan)
        rows.append({"date": str(t.date()), "valid": n, "neutral": untriggered})
    return {"days": len(rows), "mean_neutral_share": float(np.nanmean(sizes)) if sizes else None,
            "max_neutral_share": float(np.nanmax(sizes)) if sizes else None,
            "sample": rows[:3] + rows[-2:] if len(rows) > 5 else rows}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _groups(values: pd.DataFrame, dates) -> dict:
    from factor_common.grouping import group_weights
    window = values.loc[[d for d in dates if d in values.index]]
    weights, diag = group_weights(window, N_GROUPS, "symmetric_fractional")
    return weights, diag


def _book(weights: dict, group: int, names, t) -> pd.Series:
    return weights[f"group_{group}"].loc[t].reindex(names).fillna(0.0)


def _replacement(a: pd.Series, b: pd.Series) -> dict:
    """Half-L1 on the common set, renormalised; plus the name-level symmetric difference.

    The two sides are union-aligned first. Without that, subtracting Series with
    different indexes silently drops the names that exist on one side only and the
    replacement rate comes out too small — the metric would understate exactly the
    coverage difference it is supposed to expose.
    """
    index = a.index.union(b.index)
    a = a.reindex(index).fillna(0.0)
    b = b.reindex(index).fillna(0.0)
    gross = 0.5 * (a.abs().sum() + b.abs().sum())
    if gross <= 0:
        return {"turnover": None, "names_a": 0, "names_b": 0, "name_replacement": None}
    left, right = a / a.abs().sum(), b / b.abs().sum()
    overlap = 0.5 * float((left - right).abs().sum())
    sa, sb = set(a[a > 0].index), set(b[b > 0].index)
    denom = len(sa) or 1
    return {"turnover": overlap, "names_a": len(sa), "names_b": len(sb),
            "name_replacement": len(sa ^ sb) / denom}


def compare(panel: dict, other_panel: dict | None, dates, *, label: str) -> dict:
    """Daily rank correlation, group overlap and replacement for one pair.

    ``other_panel`` is ``None`` for the gated-vs-ungated comparison inside one panel.
    """
    subject = panel["gated"]
    other = other_panel["neighbour"] if other_panel is not None else panel["ungated"]
    a_w, a_diag = _groups(subject, dates)
    b_w, b_diag = _groups(other, dates)

    rows = []
    for t in dates:
        x, y = subject.loc[t], other.loc[t]
        common = x.notna() & y.notna()
        n_common = int(common.sum())
        row = {"date": str(t.date()), "common": n_common}
        if n_common >= MIN_MINORITY:
            row["rho"] = float(x[common].corr(y[common], method="spearman"))
        else:
            row["rho"] = None
        names = list(common[common].index)
        for g in range(1, N_GROUPS + 1):
            a, b = _book(a_w, g, names, t), _book(b_w, g, names, t)
            row[f"g{g}"] = _replacement(a, b)
        row["comparable"] = bool(
            row["rho"] is not None
            and row[f"g{1}"]["turnover"] is not None and row[f"g{N_GROUPS}"]["turnover"] is not None)
        if row["comparable"]:
            row["hit"] = max(row[f"g{1}"]["turnover"], row[f"g{N_GROUPS}"]["turnover"]) >= REPLACEMENT_THRESHOLD
        else:
            row["hit"] = None
        rows.append(row)

    return _summarise(rows, label, a_diag, b_diag)


def _summarise(rows: list[dict], label: str, a_diag: dict, b_diag: dict) -> dict:
    comparable = [r for r in rows if r["comparable"]]
    rhos = [r["rho"] for r in comparable]
    hits = [r for r in comparable if r["hit"]]
    halves = {"early": [], "late": []}
    split = pd.Timestamp(DESIGN["segments"]["late"].split(",")[1].split("..")[0].strip())
    for r in comparable:
        halves["early" if pd.Timestamp(r["date"]) < split else "late"].append(r["hit"])
    def frac(values):
        return float(np.mean(values)) if values else None
    return {
        "label": label,
        "days_scored": len(rows),
        "comparable_days": len(comparable),
        "rho_mean": float(np.mean(rhos)) if rhos else None,
        "rho_median": float(np.median(rhos)) if rhos else None,
        "rho_mean_early": frac([r["rho"] for r in comparable if r["date"] < split.isoformat()]),
        "rho_mean_late": frac([r["rho"] for r in comparable if r["date"] >= split.isoformat()]),
        "rho_hard_gate_hit": bool(rhos) and abs(float(np.mean(rhos))) >= RHO_HARD,
        "median_common": float(np.median([r["common"] for r in rows])) if rows else None,
        "turnover_g1_median": float(np.median([r[f"g{1}"]["turnover"] for r in comparable]))
        if comparable else None,
        "turnover_g5_median": float(np.median([r[f"g{N_GROUPS}"]["turnover"] for r in comparable]))
        if comparable else None,
        "name_replacement_g1_median": float(np.median([r[f"g{1}"]["name_replacement"] for r in comparable]))
        if comparable else None,
        "name_replacement_g5_median": float(np.median([r[f"g{N_GROUPS}"]["name_replacement"] for r in comparable]))
        if comparable else None,
        "hit_days": len(hits),
        "hit_fraction": frac([r["hit"] for r in comparable]),
        "hit_fraction_early": frac(halves["early"]),
        "hit_fraction_late": frac(halves["late"]),
        "insufficient_dates_a": len(a_diag.get("insufficient_dates") or []),
        "insufficient_dates_b": len(b_diag.get("insufficient_dates") or []),
        "groups": {str(g): {
            "turnover_median": float(np.median([r[f"g{g}"]["turnover"] for r in comparable]))
            if comparable else None,
            "name_replacement_median": float(np.median(
                [r[f"g{g}"]["name_replacement"] for r in comparable])) if comparable else None}
            for g in range(1, N_GROUPS + 1)},
        "rows": rows,
    }


def attribute(panel: dict, dates) -> dict:
    """Split the neighbour -> H-A book change by cause: neutral tie, missing, signal.

    Computed on the union of names, so weight that disappears (a name finite on one
    side only) is charged to ``missing`` instead of silently vanishing from the sum.
    """
    subject, other = panel["gated"], panel["neighbour"]
    gate, body = panel["gate"].fillna(False), panel["body"]
    a_w, _ = _groups(subject, dates)
    b_w, _ = _groups(other, dates)
    totals = {"neutral": 0.0, "missing": 0.0, "signal": 0.0}
    per_day = []
    for t in dates:
        a, b = a_w[f"group_{1}"].loc[t], b_w[f"group_{1}"].loc[t]
        union = a.index.union(b.index)
        a, b = a.reindex(union).fillna(0.0), b.reindex(union).fillna(0.0)
        if a.abs().sum() <= 0 or b.abs().sum() <= 0:
            continue
        a, b = a / a.abs().sum(), b / b.abs().sum()
        delta = (a - b).abs()
        valid = body.loc[t].notna()
        missing = subject.loc[t].isna() ^ other.loc[t].isna()
        neutral = valid & ~gate.loc[t] & ~missing
        signal = ~missing & ~neutral
        row = {"date": str(t.date()), "total": 0.5 * float(delta.sum())}
        for key, mask in (("neutral", neutral), ("missing", missing), ("signal", signal)):
            row[key] = 0.5 * float(delta[mask.reindex(union).fillna(False)].sum())
            totals[key] += row[key]
        per_day.append(row)
    total = sum(totals.values())
    return {"shares": {k: (v / total if total else None) for k, v in totals.items()},
            "totals": totals, "days": len(per_day),
            "per_day_mean": {k: (v / len(per_day) if per_day else None) for k, v in totals.items()}}


def triggered_only(panel: dict, dates) -> dict:
    """Rank correlation inside the gate, so "the gate moved the book" is separated
    from "the gate changed which names exist"."""
    subject, other, gate = panel["gated"], panel["neighbour"], panel["gate"].fillna(False)
    rhos, counts = [], []
    for t in dates:
        subset = gate.loc[t] & subject.loc[t].notna() & other.loc[t].notna()
        n = int(subset.sum())
        counts.append(n)
        if n >= MIN_MINORITY:
            rhos.append(float(subject.loc[t][subset].corr(other.loc[t][subset], method="spearman")))
    return {"days": len(rhos), "rho_mean": float(np.mean(rhos)) if rhos else None,
            "median_names": float(np.median(counts)) if counts else None}


def gate_decision(neighbour_cmp: dict, self_cmp: dict, correlation: dict) -> dict:
    """The pre-registered label-free gate. All of it, and nothing else."""
    checks = {
        "replacement_vs_neighbour": {
            "pooled": neighbour_cmp["hit_fraction"],
            "early": neighbour_cmp["hit_fraction_early"],
            "late": neighbour_cmp["hit_fraction_late"],
            "threshold": DAY_FRACTION_THRESHOLD,
            "pass": all(v is not None and v >= DAY_FRACTION_THRESHOLD
                        for v in (neighbour_cmp["hit_fraction"],
                                  neighbour_cmp["hit_fraction_early"],
                                  neighbour_cmp["hit_fraction_late"]))},
        "replacement_vs_ungated": {
            "pooled": self_cmp["hit_fraction"],
            "early": self_cmp["hit_fraction_early"],
            "late": self_cmp["hit_fraction_late"],
            "threshold": DAY_FRACTION_THRESHOLD,
            "pass": all(v is not None and v >= DAY_FRACTION_THRESHOLD
                        for v in (self_cmp["hit_fraction"],
                                  self_cmp["hit_fraction_early"],
                                  self_cmp["hit_fraction_late"]))},
        "correlation_not_redundant": {
            "rho": correlation["rho"], "threshold": RHO_HARD,
            "pass": correlation["rho"] is not None and abs(correlation["rho"]) < RHO_HARD,
            "note": "a high rho fails regardless of how much the book moved; the holdings "
                    "test is not allowed to excuse it"},
    }
    passed = all(c["pass"] for c in checks.values())
    if passed:
        reason = "the gate changes the traded book and the factors are not redundant"
    elif not checks["replacement_vs_neighbour"]["pass"] and not checks["replacement_vs_ungated"]["pass"]:
        reason = "the amplitude gate has no observable holdings effect: both the neighbour " \
                 "and the ungated body hold the same book"
    elif not checks["correlation_not_redundant"]["pass"]:
        reason = "the complete factors are redundant at the library threshold"
    else:
        reason = "the gate moves the book against one reference but not the other, or only " \
                 "in one half of the sample"
    return {"passed": passed, "checks": checks, "reason": reason,
            "verdict": "label-free gate PASSED" if passed else "label-free gate NOT PASSED"}


# ---------------------------------------------------------------------------
# Power planning from ledgers that already exist
# ---------------------------------------------------------------------------

Z_ONE_SIDED_05 = 1.6448536269514722
Z_POWER_80 = 0.8416212335729143


def plan_power(dates, *, blocks=(5, 10, 20)) -> dict:
    """What a paired reading would have to work with, from the archived ledgers only.

    The scale comes from books the v5 round already marked to market: the daily
    difference between an arm and its baseline under the delivered estimator. That
    is a *floor* on the paired volatility of two genuinely different signals — it
    compares two closely related books, so the real MDE for H-A vs its neighbour is
    at least this large. It is a planning number, not an estimate of this pair.
    """
    root = common.RUNS / "block0" / "ledgers"
    frames = []
    for fold in range(4):
        path = root / f"fold{fold}" / "daily.csv"
        if path.is_file():
            frames.append(pd.read_csv(path, parse_dates=["date"]).set_index("date"))
    if not frames:
        raise FileNotFoundError("no archived fold ledgers to plan from")
    pooled = pd.concat(frames).sort_index()
    mad_in = [c for c in pooled.columns if c.startswith(("dfq", "random")) and c.endswith("delivered")]
    base = "base_delivered"
    gaps = {}
    for column in mad_in:
        diff = (pooled[column] - pooled[base]).dropna() * 1e4
        if len(diff) > 10:
            gaps[column] = float(diff.std(ddof=1))
    sigma = max(gaps.values()) if gaps else float("nan")
    n_days = int(pooled[base].notna().sum())
    rows = {}
    for block in blocks:
        n_blocks = max(1, n_days // block)
        se = sigma / np.sqrt(n_blocks)
        mde = (Z_ONE_SIDED_05 + Z_POWER_80) * se
        joint = {}
        for mu in (0.0, 2.0):
            cut = max(2.0, Z_ONE_SIDED_05 * se)
            joint[f"true_{mu:+.0f}"] = float(1.0 - _norm_cdf((cut - mu) / se)) if se > 0 else None
        rows[f"block_{block}"] = {"blocks": n_blocks, "se_bp": se, "mde_bp": mde,
                                  "joint_gate_probability": joint}
    return {"days_available": n_days, "sigma_proxy_bp": sigma,
            "sigma_source": f"max over {len(gaps)} archived (arm - baseline) daily series",
            "sigma_columns": gaps, "blocks": rows,
            "reading": "sigma is a floor: the archived legs are closer to each other than "
                       "two different signals, so MDE here is optimistic",
            "joint_gate": "P(point >= +2 AND 90% lower bound > 0)"}


def _random_gate_mask(panel: dict, *, seed: int) -> tuple:
    """A same-sized random trigger mask, with the same neutral tie block."""
    body, gate = panel["body"], panel["gate"].fillna(False)
    valid = body.notna()
    rng = np.random.default_rng(seed)
    target = float(gate.to_numpy()[valid.to_numpy()].mean()) if valid.to_numpy().any() else 0.0
    mask = pd.DataFrame(False, index=body.index, columns=body.columns)
    picks = []
    for t in body.index:
        names = body.loc[t].dropna().index
        if not len(names):
            continue
        k = int(round(target * len(names)))
        chosen = rng.permutation(len(names))[:k]
        mask.loc[t, names[chosen]] = True
        picks.append(k)
    return mask, target, picks


def _random_panel(panel: dict, dates, *, seed: int = 20261210) -> pd.DataFrame:
    """The gated signal rebuilt with a random half instead of the amplitude gate."""
    body = panel["body"]
    mask, _target, _picks = _random_gate_mask(panel, seed=seed)
    neutral = body.median(axis=1)
    fill = pd.DataFrame(np.repeat(neutral.to_numpy()[:, None], body.shape[1], axis=1),
                        index=body.index, columns=body.columns)
    return body.where(mask, fill).where(body.notna())


def random_gate_control(panel: dict, dates, *, seed: int = 20261210) -> dict:
    """The same book with the amplitude gate replaced by a random half.

    The neutral fill puts every non-triggered name at one identical value, so a
    large block of names is tied. Ties are spread across groups by the tie policy,
    and that reshuffles the book whether or not the gate carries information. This
    control keeps the trigger *fraction* and the tie block identical and removes
    only the amplitude information. Whatever replacement survives here is
    mechanical; only the excess over it can be attributed to the gate.
    """
    mask, target, picks = _random_gate_mask(panel, seed=seed)
    out = dict(panel)
    # ``compare`` reads ``panel["gated"]`` as the subject, so the random panel has to
    # be installed there. Putting it under a new key leaves the comparison measuring
    # the amplitude gate against itself, which is what the first version did.
    out["gated_random"] = _random_panel(panel, dates, seed=seed)
    out["gated"] = out["gated_random"]
    result = compare(out, None, dates, label="random_gate_vs_ungated")
    result["trigger_fraction"] = target
    result["median_triggered_names"] = float(np.median(picks)) if picks else None
    return result


def mechanical_share(gated_cmp: dict, random_cmp: dict) -> dict:
    """How much of the gate's book movement a random half of the same size reproduces."""
    keys = ("hit_fraction", "turnover_g1_median", "turnover_g5_median")
    rows = {}
    for key in keys:
        real, fake = gated_cmp.get(key), random_cmp.get(key)
        rows[key] = {"gated": real, "random": fake,
                     "excess": (real - fake) if (real is not None and fake is not None) else None}
    return {"rows": rows,
            "reading": "excess > 0 is the part of the movement the amplitude gate explains; "
                       "excess <= 0 means a same-sized random half does the same work"}


def power_budget(days, *, blocks=(5, 10, 20), true_effect=2.0, lower_target=2.0,
                 sigma_override=None) -> dict:
    """Three separate questions, three separate answers.

    ``q1``  power to reject mean = 0 when the truth is ``true_effect``;
    ``q2``  P(point estimate >= 2 AND lower bound > 0) — the joint gate, which is
            not the same event as q1 and is smaller;
    ``q3``  what has to be true for the lower bound itself to exceed ``lower_target``:
            the effect needed at this sample size, and the sample size needed at
            ``true_effect``.

    ``sigma`` is a *proxy*: the spread of archived (arm - baseline) daily series
    from the v5 block-0 ledgers. Those legs are closer to each other than two
    genuinely different signals, so this understates the paired volatility of
    H-A against its neighbour and every MDE here is optimistic.
    """
    import numpy as np

    root = common.RUNS / "block0" / "ledgers"
    frames = []
    for fold in range(4):
        path = root / f"fold{fold}" / "daily.csv"
        if path.is_file():
            frames.append(pd.read_csv(path, parse_dates=["date"]).set_index("date"))
    if not frames:
        raise FileNotFoundError("no archived fold ledgers to plan from")
    pooled = pd.concat(frames).sort_index()
    base = "base_delivered"
    spreads = {}
    for column in pooled.columns:
        if not column.endswith("_delivered") or column == base:
            continue
        diff = (pooled[column] - pooled[base]).dropna() * 1e4
        if len(diff) > 10:
            spreads[column] = float(diff.std(ddof=1))
    values = sorted(spreads.values())
    sigma = sigma_override if sigma_override is not None else float(np.median(values))

    n_days = int(pooled[base].notna().sum())
    rows = {}
    for block in blocks:
        n_blocks = max(1, n_days // block)
        se = sigma / np.sqrt(n_blocks)
        z = Z_ONE_SIDED_05
        q1 = float(1.0 - _norm_cdf(z - true_effect / se)) if se > 0 else None
        cut = max(2.0, z * se)
        q2 = float(1.0 - _norm_cdf((cut - true_effect) / se)) if se > 0 else None
        needed_effect = lower_target + z * se
        need_blocks = (z * sigma / (true_effect - lower_target)) ** 2 \
            if true_effect > lower_target else None
        need_days = need_blocks * block if need_blocks is not None else None
        rows[f"block_{block}"] = {
            "blocks": n_blocks, "se_bp": se, "mde_bp": (z + Z_POWER_80) * se,
            "q1_power_vs_zero_at_true": q1,
            "q2_joint_probability": q2,
            "q3_effect_needed_for_lower_bound": needed_effect,
            "q3_blocks_needed": need_blocks, "q3_days_needed": need_days,
        }

    # The two sample-size questions are different formulas, and both need the
    # assumption written down or the numbers look contradictory:
    #   (a) shrink the MDE to a target  -> blocks = ((z + z_power) * sigma / target)^2
    #   (b) get the 90% lower bound above a target *given a truth* ->
    #       blocks = (z * sigma / (truth - target))^2   (undefined at truth == target)
    # ``q3_days_needed`` above is None on purpose at true == lower_target: no sample
    # size makes a lower bound exceed the truth it is centred on.
    mde_target = {}
    for tgt in (2.0, 1.5):
        b = ((z + Z_POWER_80) * sigma / tgt) ** 2
        mde_target[f"mde_{tgt:g}"] = {
            "blocks_needed_exact": b, "blocks_needed": int(np.ceil(b)),
            "days_needed": int(np.ceil(b)) * 5,
            "days_available": n_days,
            "days_short": int(np.ceil(b)) * 5 - n_days,
        }
    lower_bound_plan = {}
    for truth in (2.5, 3.0, 4.0):
        if truth <= lower_target:
            continue
        b = (z * sigma / (truth - lower_target)) ** 2
        lower_bound_plan[f"truth_{truth:g}"] = {
            "blocks_needed_exact": b, "blocks_needed": int(np.ceil(b)),
            "days_needed": int(np.ceil(b)) * 5,
            "days_available": n_days,
            "days_short": int(np.ceil(b)) * 5 - n_days,
        }

    return {"days_available": n_days, "sigma_proxy_bp": sigma,
            "sigma_source": "median of archived (arm - baseline) daily series, bp",
            "sigma_range_bp": [values[0], values[-1]] if values else None,
            "sigma_columns": spreads, "blocks": rows,
            "mde_target": mde_target, "lower_bound_plan": lower_bound_plan,
            "true_effect_bp": true_effect, "lower_target_bp": lower_target,
            "reading": "proxy sigma: the archived legs are closer to each other than two "
                       "different signals, so these MDES are optimistic"}


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


# ---------------------------------------------------------------------------
# Look-ahead: the same panels, rebuilt from data truncated at T
# ---------------------------------------------------------------------------

COMPARE_KEYS = ("eligible", "gate", "body", "gated", "ungated", "neighbour")


def _columns_only_in_full(full: pd.DataFrame, trunc: pd.DataFrame, cutoff) -> dict:
    """Columns a truncated build never sees, and whether they were empty anyway.

    The provider only materialises a symbol from its first eligible day, so a build
    cut at ``T`` has no column at all for a listing that starts after ``T``. That is
    not a look-ahead: the question is whether those columns held anything at or
    before ``T``. For boolean panels "empty" means "all False".
    """
    extra = full.columns.difference(trunc.columns)
    back = trunc.columns.difference(full.columns)
    if not len(extra):
        return {"extra": [], "only_in_truncation": list(back), "extra_all_empty": True}
    block = full.loc[full.index <= cutoff, extra]
    if block.to_numpy().dtype == bool:
        empty = bool(not block.to_numpy().any())
    else:
        empty = bool(block.isna().to_numpy().all())
    return {"extra": list(extra), "only_in_truncation": list(back), "extra_all_empty": empty}


def _panel_diff(full: pd.DataFrame, trunc: pd.DataFrame, cutoff) -> dict:
    """Compare one panel on the dates both builds cover, up to ``cutoff``.

    Booleans are compared as masks and floats as values, because "the gate fired on
    a different name" and "the gate fired on the same name with a slightly different
    number" are different failures and only one of them is a look-ahead.
    """
    left = full.loc[full.index <= cutoff]
    right = trunc.loc[trunc.index <= cutoff]
    dates_equal = bool(left.index.equals(right.index))
    columns_equal = bool(left.columns.equals(right.columns))
    column_gap = _columns_only_in_full(full, trunc, cutoff)
    # A name that lists after the cutoff exists as an all-NaN column in the full
    # build and not at all in the truncated one. That is a listing fact, not a leak:
    # the column carries no value before the cutoff, so it cannot enter any ranking.
    index = left.index.intersection(right.index)
    columns = left.columns.intersection(right.columns)
    a = left.loc[index, columns]
    b = right.loc[index, columns]
    equivalent = bool(column_gap.get("extra_all_empty", True)
                      and not column_gap.get("only_in_truncation"))
    if str(a.to_numpy().dtype) == "bool" or str(b.to_numpy().dtype) == "bool":
        na, nb = a.to_numpy().astype(bool), b.to_numpy().astype(bool)
        return {"dates_equal": dates_equal, "columns_equal": columns_equal,
                "columns_equivalent": equivalent, "column_gap": column_gap,
                "days": int(len(index)), "mask_mismatches": int((na != nb).sum()),
                "max_abs_diff": None, "nan_mask_equal": True}
    af, bf = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    same_nan = bool(((np.isnan(af)) == (np.isnan(bf))).all())
    finite = np.isfinite(af) & np.isfinite(bf)
    delta = np.abs(af[finite] - bf[finite])
    return {"dates_equal": dates_equal, "columns_equal": columns_equal,
            "columns_equivalent": equivalent, "column_gap": column_gap,
            "days": int(len(index)),
            "mask_mismatches": int((np.isnan(af) != np.isnan(bf)).sum()),
            "max_abs_diff": float(delta.max()) if delta.size else 0.0,
            "nan_mask_equal": same_nan}


def _group_diff(full: pd.DataFrame, trunc: pd.DataFrame, cutoff) -> dict:
    """The five target books must be identical on the dates both builds cover.

    A truncated build can carry fewer *columns*: symbols whose first eligible day
    falls after the cutoff simply never appear in its panel. Those columns are all
    NaN at or before the cutoff, so the grouping is compared on the shared columns
    and the column gap is reported rather than silently intersected away.
    """
    from factor_common.grouping import group_weights
    left_dates = full.loc[full.index <= cutoff].index
    right_dates = trunc.loc[trunc.index <= cutoff].index
    dates = left_dates.intersection(right_dates)
    columns = full.columns.intersection(trunc.columns)
    a, _ = group_weights(full.loc[dates, columns], N_GROUPS, "symmetric_fractional")
    b, _ = group_weights(trunc.loc[dates, columns], N_GROUPS, "symmetric_fractional")
    per_group = {}
    for g in range(1, N_GROUPS + 1):
        av, bv = a[f"group_{g}"].to_numpy(), b[f"group_{g}"].to_numpy()
        finite = np.isfinite(av) & np.isfinite(bv)
        same_nan = bool((np.isnan(av) == np.isnan(bv)).all())
        per_group[f"group_{g}"] = {
            "max_abs_diff": float(np.abs(av[finite] - bv[finite]).max()) if finite.any() else 0.0,
            "nan_mask_equal": same_nan}
    return {"dates": int(len(dates)),
            "dates_equal": bool(left_dates.equals(right_dates)),
            "per_group": per_group,
            "max_abs_diff": max(v["max_abs_diff"] for v in per_group.values()),
            "nan_mask_equal": all(v["nan_mask_equal"] for v in per_group.values())}


def cutoff_check(variant: dict, data: Path, cutoffs, *, tol: float = 1e-12) -> dict:
    """Rebuild every fold's panels from data truncated at T and compare <= T.

    Two things have to be true for the check to have power: the panels must agree
    exactly up to T, and the full build must actually differ from the truncated one
    after T. Equality everywhere would mean the truncation did nothing.
    """
    rows = {}
    for label in cutoffs:
        cutoff = pd.Timestamp(label)
        per_fold = []
        for fold, (_fit, score) in enumerate(windows.fold_windows(variant)):
            start, end = pd.Timestamp(score[0]), pd.Timestamp(score[1])
            if cutoff <= start or cutoff >= end:
                per_fold.append({"fold": fold, "window": [str(start.date()), str(end.date())],
                                 "skipped": "cutoff at or outside this fold's score window"})
                continue
            full = build(variant, data, score)
            trunc = build(variant, data, [score[0], cutoff])
            checks = {key: _panel_diff(full[key], trunc[key], cutoff) for key in COMPARE_KEYS}
            checks["groups"] = _group_diff(full["gated"], trunc["gated"], cutoff)
            after = {key: int((full[key].index > cutoff).sum()) for key in COMPARE_KEYS}
            groups = checks["groups"]
            panels = {key: c for key, c in checks.items() if key != "groups"}
            clean = (all(
                c["dates_equal"] and (c["columns_equal"] or c["column_gap"]["extra_all_empty"])
                and c["mask_mismatches"] == 0
                and (c["max_abs_diff"] is None or c["max_abs_diff"] <= tol)
                for c in panels.values())
                and groups["dates_equal"] and groups["nan_mask_equal"]
                and groups["max_abs_diff"] <= tol)
            per_fold.append({"fold": fold, "window": [str(start.date()), str(end.date())],
                             "checks": checks, "dates_after_cutoff": after,
                             "has_power": any(v > 0 for v in after.values()), "clean": clean})
        rows[label] = per_fold
    judged = [f for folds in rows.values() for f in folds if "clean" in f]
    return {"cutoffs": rows,
            "clean": bool(judged) and all(f["clean"] for f in judged),
            "powered": bool(judged) and all(f["has_power"] for f in judged),
            "tol": tol}


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def holdings_stability(panel: dict, dates, *, seed: int = 20261210) -> dict:
    """Do consecutive days hold the same names, under the gate and under a coin flip?

    A gate that means something changes the book *stably*: the same coins keep
    landing in the same tail. A random half of the same size reshuffles the tail
    every day, so its day-to-day overlap collapses. If the amplitude gate's overlap
    is no better than the random gate's, the gate changed the book without carrying
    information, and the replacement figures only say "a subsample differs from the
    whole".
    """
    from factor_common.grouping import group_weights
    random_values = _random_panel(panel, dates, seed=seed)
    out = {}
    for label, values in (("gated", panel["gated"]), ("random", random_values),
                          ("ungated", panel["ungated"])):
        sub = values.loc[[d for d in dates if d in values.index]]
        weights, _ = group_weights(sub, N_GROUPS, "symmetric_fractional")
        per_group = {}
        for g in (1, N_GROUPS):
            frame = weights[f"group_{g}"]
            sets = [set(frame.loc[t][frame.loc[t] > 0].index) for t in frame.index]
            jac = [len(a & b) / len(a | b) if (a | b) else None
                   for a, b in zip(sets[:-1], sets[1:])]
            clean = [x for x in jac if x is not None]
            per_group[f"group_{g}"] = {
                "mean_day_to_day_jaccard": float(np.mean(clean)) if clean else None,
                "median_names": float(np.median([len(s) for s in sets])) if sets else None}
        out[label] = per_group
    return {"variants": out,
            "reading": "gated must beat random for the gate to add information; equal "
                       "overlap means both are only a subsample of the same body"}


def neutral_weight_share(panel: dict, dates) -> dict:
    """How much of each extreme group is made of the neutral tie block."""
    from factor_common.grouping import group_weights
    gate = panel["gate"].fillna(False)
    values = panel["gated"].loc[[d for d in dates if d in panel["gated"].index]]
    weights, _ = group_weights(values, N_GROUPS, "symmetric_fractional")
    rows = {}
    for g in (1, N_GROUPS):
        frame = weights[f"group_{g}"]
        neutral = frame.where(~gate.reindex_like(frame).fillna(False).astype(bool), 0.0)
        total = frame.sum(axis=1).replace(0, np.nan)
        share = (neutral.sum(axis=1) / total).dropna()
        rows[f"group_{g}"] = {"mean_neutral_share": float(share.mean()) if len(share) else None,
                              "max_neutral_share": float(share.max()) if len(share) else None,
                              "days": int(len(share))}
    return {"groups": rows,
            "reading": "high share means the extreme group is largely the tie block"}


def tie_order_invariance(panel: dict, dates, *, seed: int = 20261210) -> dict:
    """Permuting the columns must not move any target weight under this tie policy."""
    from factor_common.grouping import group_weights
    values = panel["gated"].loc[[d for d in dates if d in panel["gated"].index]]
    a, _ = group_weights(values, N_GROUPS, "symmetric_fractional")
    shuffled = values.copy()
    shuffled.columns = np.random.default_rng(seed).permutation(list(values.columns))
    b, _ = group_weights(shuffled, N_GROUPS, "symmetric_fractional")
    deltas = {}
    for g in range(1, N_GROUPS + 1):
        left = a[f"group_{g}"]
        right = b[f"group_{g}"].copy()
        right.columns = left.columns
        av, bv = left.to_numpy(), right.to_numpy()
        finite = np.isfinite(av) & np.isfinite(bv)
        deltas[f"group_{g}"] = float(np.abs(av[finite] - bv[finite]).max()) if finite.any() else 0.0
    return {"policy": "symmetric_fractional", "max_abs_diff": max(deltas.values()),
            "per_group": deltas,
            "reading": "zero means the tie order cannot manufacture the turnover"}


def listing_effect(panel: dict) -> dict:
    """Names whose first finite body falls inside the window."""
    body = panel["body"]
    late = 0
    histogram = {}
    for name in body.columns:
        series = body[name].dropna()
        if not len(series):
            continue
        first = series.index[0]
        histogram[str(first.date())] = histogram.get(str(first.date()), 0) + 1
        if first != body.index[0]:
            late += 1
    return {"names_first_finite_after_window_start": int(late),
            "first_finite_histogram": dict(sorted(histogram.items())[:5])}
