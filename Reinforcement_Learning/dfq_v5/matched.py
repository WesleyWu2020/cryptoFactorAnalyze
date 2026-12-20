"""Block 1, round 3: regroup on the common PIT pool and match the random gate.

The previous round compared H-A against a random half-gate drawn independently on
every day. That control reproduced the trigger *count* but not the trigger
*persistence*: the amplitude gate keeps about 71% of yesterday's names, while an
i.i.d. half keeps about half of them. A persistent gate and an i.i.d. gate differ in
day-to-day book stability for a reason that has nothing to do with amplitude, so the
previous "the gated book is far more stable than a random one" reading was partly a
statement about the matching, not about the signal.

This round fixes two things and changes nothing else:

1. **One common pool, then regroup.** Every signal is first projected onto the
   day's common set — PIT-eligible, quality-passing, and finite on all three
   signals — and only then handed to ``group_weights``. Grouping each signal on its
   own support and intersecting the resulting books afterwards lets a name that is
   ranked against a different cross-section end up in a different group on the same
   day, which is a comparison artefact, not a signal difference. The H-A score, the
   trigger mask and the neutral value are **not** recomputed on the smaller set:
   they are carried over from the original pool and projected.

2. **A gate that matches count *and* persistence.** For every date the random path
   keeps exactly ``k_t`` names and, from yesterday's random set, exactly ``r_t``
   names — where ``r_t`` is the real gate's own overlap with the previous day. What
   is randomised is only *which* names fire. A path that cannot satisfy both
   constraints is discarded whole and accounted for; the targets are never relaxed.

The primary statistic is fixed before any of it is computed: the median over
comparable rebalance days of H-A's group-5 weighted replacement against the ungated
body. The real value has to clear the 95th percentile of the matched-random
distribution *and* exceed its median by at least five percentage points, in the
pooled sample and in each half separately. Group 1, the full five-group table, the
Jaccard overlap and the weight turnover are diagnostics; they may not be substituted
for the primary comparison.

No label is read anywhere in this module.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import windows
from . import common, recheck

CANDIDATE = recheck.CANDIDATE
NEIGHBOUR = recheck.NEIGHBOUR
N_GROUPS = recheck.N_GROUPS

MATCHED_RUNS = (common.ROOT / "Reinforcement_Learning" / "runs"
                / "dfq_v5_matched_2026-12-10")

N_PATHS = 1000
ATTEMPT_CAP = 20000
SEED_BASE = 20261210
PRIMARY_GROUP = 5
PERCENTILE = 0.95
EXCESS_MIN = 0.05

MIN_PATHS = 200
"""Fewest *valid* matched paths before the null distribution can carry a verdict.

The task of this control is to say whether the real replacement is unusual against
a same-count, same-persistence random gate. With a handful of paths the 95th
percentile is one observation and the median is a coin flip, so a verdict would be
noise. Below this floor the round reports ``insufficient`` and makes no claim either
way; an empty distribution is ``infeasible`` and likewise makes none."""
"""Five percentage points of weighted replacement over the matched median.

The point of the margin is that the 95th percentile alone can be met by a
distribution that is merely tight; requiring an absolute gap says the effect also
has to be large.
"""

DESIGN = {
    "candidate": CANDIDATE,
    "neighbour": NEIGHBOUR,
    "window": ["2024-04-01", "2024-11-30"],
    "why_this_round": "the previous control matched the trigger count but not the "
                      "trigger persistence, so part of its difference was a matching "
                      "artefact rather than amplitude information",
    "common_pool": {
        "definition": "same-day PIT-eligible AND passes the existing quality mask AND "
                      "finite on the H-A score, the ungated body and the neighbour",
        "order": "project first, regroup second — the fix",
        "not_recomputed": ["H-A score", "trigger mask", "neutral value"],
        "reason": "recomputing the gate quantile on the smaller set would change the "
                  "candidate itself; the round is a comparison fix, not a redefinition",
    },
    "grouping": {"engine": "factor_common.grouping.group_weights",
                 "n_groups": N_GROUPS, "tie_policy": "symmetric_fractional",
                 "population": "names in that day's common pool only"},
    "replacement": {
        "metric": "0.5 * sum |w_A - w_B| on the group's own book",
        "denominator": "the group's book, each side unit gross on the common pool",
        "groups_reported": "group 1 and group 5; the five-group table is diagnostic",
    },
    "matched_gate": {
        "targets": {"k_t": "the real trigger count on that day's common pool",
                    "r_t": "|real triggers(t) & real triggers(t-1)| on the common pool"},
        "construction": "draw r_t uniformly from yesterday's random triggers that are "
                        "still in today's common pool, then k_t - r_t uniformly from "
                        "the rest; a gap or the first day matches k_t only",
        "infeasible_path": "discard the whole path and record the reason; targets are "
                           "never relaxed and no name is swapped in to rescue a path",
        "paths": N_PATHS, "attempt_cap": ATTEMPT_CAP, "seed_base": SEED_BASE,
        "seed_rule": "attempt i uses default_rng([seed_base, i]); the accepted paths' "
                     "attempt indices are recorded so the draw is reproducible",
    },
    "primary": {
        "statistic": f"median over comparable rebalance days of H-A group "
                     f"{PRIMARY_GROUP} weighted replacement against the ungated body",
        "rule": {
            "above_percentile": {"percentile": PERCENTILE,
                                 "of": "the matched-random path distribution"},
            "excess_over_median": EXCESS_MIN,
            "segments": "the real early and late values must each exceed their own "
                        "matched-random median",
        },
        "why": "the count and the persistence are held fixed by construction, so what "
               "is left is the amplitude criterion itself",
    },
    "retained_from_round_1": {
        "replacement_threshold": recheck.REPLACEMENT_THRESHOLD,
        "day_fraction_threshold": recheck.DAY_FRACTION_THRESHOLD,
        "applies_to": "H-A vs the neighbour and H-A vs the ungated body, pooled and "
                      "in each half",
        "correlation_hard_gate": recheck.RHO_HARD,
        "correlation_scope": "H-A vs the neighbour only; a local duplication check, "
                             "not a formal redundancy verdict",
    },
    "segments": recheck.DESIGN["segments"],
    "diagnostics_only": ["group 1", "the five-group table", "day-to-day Jaccard",
                         "weight turnover"],
    "labels_read": 0,
    "sample_note": "2024 is already-exposed IS; a pass here is a label-free finding, "
                   "not an out-of-sample claim",
}


def freeze_design(out=MATCHED_RUNS) -> dict:
    """Write the round-2 design before any comparison exists. Refuses to overwrite."""
    target = out if isinstance(out, Path) else Path(out)
    target.mkdir(parents=True, exist_ok=True)
    path = target / "design_round3.json"
    if path.is_file():
        raise FileExistsError(f"{path} is already frozen; a design is written once")
    return common.dump(path, common.seal({"design_round3": DESIGN}))


# ---------------------------------------------------------------------------
# 1. The common pool
# ---------------------------------------------------------------------------

def common_mask(panel: dict) -> pd.DataFrame:
    """PIT-eligible, quality-passing, and finite on all three signals.

    The quality mask is already baked into ``eligible`` by the provider, so the two
    conditions are one. "Finite on all three signals" means the H-A score, the
    ungated body and the neighbour; the gated score is finite exactly where the body
    is, because every non-triggered name receives the neutral value.
    """
    return (panel["eligible"].fillna(False).astype(bool)
            & panel["body"].notna()
            & panel["neighbour"].notna())


def project(panel: dict, mask: pd.DataFrame) -> dict:
    """Carry the original H-A score, trigger mask and neutral value onto the pool.

    Nothing is recomputed: the gate quantile and the neutral median stay the ones
    that were frozen for the full pool. Only membership changes.
    """
    gate = panel["gate"].fillna(False).astype(bool) & mask
    return {"mask": mask,
            "gated": panel["gated"].where(mask),
            "ungated": panel["ungated"].where(mask),
            "neighbour": panel["neighbour"].where(mask),
            "body": panel["body"].where(mask),
            "gate": gate}


def pool_frames(panels: list[dict]) -> tuple[dict, dict]:
    """Stack the folds, then project. Returns the raw pool and the common-pool view."""
    pooled = recheck.pool(panels)
    mask = common_mask(pooled)
    return pooled, project(pooled, mask)


# ---------------------------------------------------------------------------
# 2. Regrouping on the common pool
# ---------------------------------------------------------------------------

def grouped(values: pd.DataFrame, dates) -> tuple[dict, dict]:
    from factor_common.grouping import group_weights
    window = values.loc[[d for d in dates if d in values.index]]
    return group_weights(window, N_GROUPS, "symmetric_fractional")


def turnover(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Per-day ``0.5 * sum |w_A - w_B|`` on two unit-gross books.

    Both sides already live on the same columns and each group row sums to one, so
    the only normalisation left is defensive: a row that is all-NaN (an insufficient
    date) must produce NaN, not zero, or it would read as a perfect agreement.
    """
    columns = a.columns.union(b.columns)
    A = a.reindex(columns=columns).to_numpy(dtype=float)
    B = b.reindex(columns=columns).to_numpy(dtype=float)
    ok = np.isfinite(A).all(axis=1) & np.isfinite(B).all(axis=1)
    A = np.where(np.isfinite(A), A, 0.0)
    B = np.where(np.isfinite(B), B, 0.0)
    sa, sb = np.abs(A).sum(axis=1), np.abs(B).sum(axis=1)
    good = ok & (sa > 0) & (sb > 0)
    An = A / np.where(sa > 0, sa, 1.0)[:, None]
    Bn = B / np.where(sb > 0, sb, 1.0)[:, None]
    out = 0.5 * np.abs(An - Bn).sum(axis=1)
    out[~good] = np.nan
    return pd.Series(out, index=a.index)


def five_group_match(subject: dict, other: dict, dates) -> pd.DataFrame:
    """One row per day: the replacement for each of the five groups."""
    rows = {}
    for g in range(1, N_GROUPS + 1):
        rows[f"g{g}"] = turnover(subject[f"group_{g}"], other[f"group_{g}"])
    return pd.DataFrame(rows).loc[[d for d in dates if d in subject["group_1"].index]]


def _median(frame: pd.DataFrame, column: str, dates=None) -> float | None:
    series = frame[column] if dates is None else frame.loc[dates, column]
    series = series.dropna()
    return float(series.median()) if len(series) else None


def segment_bounds() -> tuple[pd.Timestamp, pd.Timestamp]:
    import re
    early = recheck.DESIGN["segments"]["early"]
    late = recheck.DESIGN["segments"]["late"]
    split = pd.Timestamp(re.search(r"\.\.(\d{4}-\d{2}-\d{2})", late).group(1))
    first = pd.Timestamp(re.search(r"(\d{4}-\d{2}-\d{2})\.\.", early).group(1))
    last = pd.Timestamp(late.rsplit("..", 1)[1])
    return split, first, last


def summarise_book(match: pd.DataFrame, label: str) -> dict:
    """The per-book summary. Same keys as round 1 so the two tables line up."""
    split, first, last = segment_bounds()
    early = match.loc[match.index < split]
    late = match.loc[match.index >= split]
    g1, g5 = match["g1"].dropna(), match[f"g{N_GROUPS}"].dropna()
    hits = (match[["g1", f"g{N_GROUPS}"]].max(axis=1) >= recheck.REPLACEMENT_THRESHOLD).dropna()
    det = {
        "label": label,
        "days": int(len(match)),
        "turnover_g1_median": _median(match, "g1"),
        "turnover_g5_median": _median(match, f"g{N_GROUPS}"),
        "turnover_g1_median_early": _median(match, "g1", early.index),
        "turnover_g5_median_early": _median(match, f"g{N_GROUPS}", early.index),
        "turnover_g1_median_late": _median(match, "g1", late.index),
        "turnover_g5_median_late": _median(match, f"g{N_GROUPS}", late.index),
        "hit_fraction": float(hits.mean()) if len(hits) else None,
        "hit_fraction_early": float((early[["g1", f"g{N_GROUPS}"]].max(axis=1)
                                     >= recheck.REPLACEMENT_THRESHOLD).dropna().mean()),
        "hit_fraction_late": float((late[["g1", f"g{N_GROUPS}"]].max(axis=1)
                                    >= recheck.REPLACEMENT_THRESHOLD).dropna().mean()),
        "groups": {f"g{g}": _median(match, f"g{g}") for g in range(1, N_GROUPS + 1)},
        "rows": {str(k.date()): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()}
                 for k, row in match.iterrows()},
    }
    return det


# ---------------------------------------------------------------------------
# 3. The matched-persistence random gate
# ---------------------------------------------------------------------------

def matched_targets(panel_common: dict, dates) -> dict:
    """``k_t`` and ``r_t``, the two numbers every random path has to reproduce."""
    mask = panel_common["mask"].loc[dates].to_numpy(dtype=bool)
    gate = panel_common["gate"].loc[dates].to_numpy(dtype=bool)
    k = gate.sum(axis=1)
    r = np.zeros(len(dates), dtype=int)
    for i in range(1, len(dates)):
        if (dates[i] - dates[i - 1]).days == 1:
            r[i] = int((gate[i] & gate[i - 1]).sum())
    return {"k": k, "r": r, "adjacent": np.array(
        [False] + [(dates[i] - dates[i - 1]).days == 1 for i in range(1, len(dates))])}


def draw_path(common_ar: np.ndarray, targets: dict, rng) -> tuple[np.ndarray | None, str | None]:
    """One random trigger path that reproduces ``k_t`` and ``r_t`` exactly.

    Returns the boolean selection matrix, or ``None`` and the reason the path died.
    A path is never repaired: swapping a name to make the constraint fit would
    silently reintroduce a different gate.
    """
    n_days = common_ar.shape[0]
    chosen = np.zeros_like(common_ar, dtype=bool)
    prev = None
    for i in range(n_days):
        avail = np.flatnonzero(common_ar[i])
        k = int(targets["k"][i])
        if len(avail) < k:
            return None, f"day {i}: {len(avail)} common names < k={k}"
        if prev is None or not targets["adjacent"][i]:
            chosen[i, rng.choice(avail, size=k, replace=False)] = True
        else:
            still = np.intersect1d(prev, avail, assume_unique=True)
            r = int(targets["r"][i])
            if len(still) < r:
                return None, f"day {i}: {len(still)} retained names < r={r}"
            keep = rng.choice(still, size=r, replace=False)
            # The fresh pool excludes *all* of yesterday's names, not just the ones
            # not kept: drawing from ``avail - keep`` would let a dropped name come
            # straight back on the same step and push the realised overlap above
            # r_t, so the path would no longer reproduce the retention it claims to.
            rest = np.setdiff1d(avail, prev, assume_unique=True)
            need = k - r
            if len(rest) < need:
                return None, f"day {i}: {len(rest)} fresh names < k-r={need}"
            chosen[i, keep] = True
            chosen[i, rng.choice(rest, size=need, replace=False)] = True
        prev = np.flatnonzero(chosen[i])
    return chosen, None


def verify_path(chosen: np.ndarray, targets: dict) -> dict:
    """Per-day count and per-adjacent-pair overlap must equal the targets exactly."""
    k = chosen.sum(axis=1)
    overlap = np.zeros(len(k), dtype=int)
    for i in range(1, len(k)):
        if targets["adjacent"][i]:
            overlap[i] = int((chosen[i] & chosen[i - 1]).sum())
    return {"count_ok": bool((k == targets["k"]).all()),
            "overlap_ok": bool((overlap == targets["r"]).all()),
            "count_mismatches": int((k != targets["k"]).sum()),
            "overlap_mismatches": int((overlap != targets["r"]).sum())}


def draw_paths(panel_common: dict, dates, *, n_paths=N_PATHS,
               attempt_cap=ATTEMPT_CAP, seed_base=SEED_BASE) -> dict:
    """Draw ``n_paths`` feasible paths, recording every attempt.

    The seed is a function of the attempt index alone, so the accepted set depends
    only on the pool and the targets — not on how many attempts happened to be made
    before it, and not on any earlier random draw in the process.
    """
    mask = panel_common["mask"].loc[dates].to_numpy(dtype=bool)
    targets = matched_targets(panel_common, dates)
    paths, failures, attempts = [], {}, 0
    while len(paths) < n_paths and attempts < attempt_cap:
        rng = np.random.default_rng([seed_base, attempts])
        chosen, reason = draw_path(mask, targets, rng)
        attempts += 1
        if chosen is None:
            failures[reason] = failures.get(reason, 0) + 1
            continue
        check = verify_path(chosen, targets)
        if not (check["count_ok"] and check["overlap_ok"]):
            failures["constraint check failed after the fact"] = \
                failures.get("constraint check failed after the fact", 0) + 1
            continue
        paths.append({"attempt": attempts - 1, "chosen": chosen})
    return {"paths": paths, "targets": targets, "attempts": attempts,
            "failures": failures, "requested": n_paths,
            "complete": len(paths) >= n_paths}


def random_book(panel: dict, chosen: np.ndarray, dates) -> pd.DataFrame:
    """Apply the same neutral fill to a random trigger set and project it."""
    mask = pd.DataFrame(chosen, index=panel["gated"].loc[dates].index,
                        columns=panel["gated"].columns)
    filled = recheck.apply_neutral_gate(panel["body"].loc[dates], mask)
    return filled.where(panel["eligible"].loc[dates].fillna(False).astype(bool)
                        & panel["body"].loc[dates].notna()
                        & panel["neighbour"].loc[dates].notna())


def _iid_book(panel: dict, dates, *, seed_base: int) -> pd.DataFrame:
    """Round 1's control, kept as an intermediate step: same count, no persistence."""
    body = panel["body"].loc[dates]
    rng = np.random.default_rng([seed_base, 7])
    mask = pd.DataFrame(False, index=body.index, columns=body.columns)
    gate = panel["gate"].loc[dates].fillna(False).astype(bool)
    for i, t in enumerate(body.index):
        names = np.flatnonzero(body.loc[t].notna().to_numpy())
        k = int(gate.loc[t].to_numpy()[names].sum())
        mask.iloc[i, rng.choice(names, size=k, replace=False)] = True
    filled = recheck.apply_neutral_gate(body, mask)
    return filled.where(panel["eligible"].loc[dates].fillna(False).astype(bool)
                        & body.notna() & panel["neighbour"].loc[dates].notna())


# ---------------------------------------------------------------------------
# 4. The decision
# ---------------------------------------------------------------------------

def _percentile(values, q) -> float | None:
    clean = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.quantile(clean, q)) if clean else None


def matched_decision(real: dict, paths: list[dict], retained: dict, *,
                     min_paths: int = MIN_PATHS) -> dict:
    """The pre-registered rule, and nothing else.

    ``real`` and every entry of ``paths`` are ``summarise_book`` outputs.

    Three states are kept apart on purpose:

    ``infeasible``  the real statistic is missing, or no path could be drawn at all.
                    No effect verdict is emitted: an empty null distribution is not a
                    null distribution that the real value fails to clear.
    ``insufficient`` fewer than ``min_paths`` valid paths. The rule is not evaluated;
                    the round is held, not failed.
    ``evaluated``   the registered rule ran and passed or failed on its own terms.
    """
    g5 = [p["turnover_g5_median"] for p in paths]
    g5_early = [p["turnover_g5_median_early"] for p in paths]
    g5_late = [p["turnover_g5_median_late"] for p in paths]
    real_g5, real_early, real_late = (
        real.get("turnover_g5_median"), real.get("turnover_g5_median_early"),
        real.get("turnover_g5_median_late"))
    p95 = _percentile(g5, PERCENTILE)
    med = _percentile(g5, 0.50)
    med_early = _percentile(g5_early, 0.50)
    med_late = _percentile(g5_late, 0.50)
    valid = sum(1 for value in g5 if value is not None and np.isfinite(value))

    distribution = {"g5_median_p05": _percentile(g5, 0.05),
                    "g5_median_p50": med, "g5_median_p95": p95,
                    "g5_median_min": _percentile(g5, 0.0),
                    "g5_median_max": _percentile(g5, 1.0),
                    "paths": len(g5), "valid_paths": valid,
                    "min_paths": int(min_paths),
                    "requested": min_paths if not paths else len(paths)}

    if real_g5 is None or not np.isfinite(real_g5) or \
            real_early is None or real_late is None:
        return {"outcome": "infeasible", "passed": None,
                "checks": {}, "distribution": distribution,
                "reason": ("the primary statistic is missing on the real book: no "
                           "matched comparison can be formed"),
                "verdict": "无法裁决（缺主统计量）"}
    if valid == 0:
        return {"outcome": "infeasible", "passed": None,
                "checks": {}, "distribution": distribution,
                "reason": ("no valid matched-random path was drawn: an empty null "
                           "distribution clears nothing and supports nothing"),
                "verdict": "无法裁决（空分布）"}
    if valid < min_paths:
        return {"outcome": "insufficient", "passed": None,
                "checks": {}, "distribution": distribution,
                "reason": (f"{valid} valid matched paths < {min_paths}: the percentile and "
                           "the median are not estimated well enough to decide"),
                "verdict": "证据不足"}

    checks = {
        "above_matched_p95": {
            "real": real_g5, "p95": p95, "median": med,
            "pass": bool(real_g5 is not None and p95 is not None and real_g5 > p95)},
        "excess_over_matched_median": {
            "real": real_g5, "median": med,
            "excess": (real_g5 - med) if (real_g5 is not None and med is not None) else None,
            "threshold": EXCESS_MIN,
            "pass": bool(real_g5 is not None and med is not None
                         and (real_g5 - med) >= EXCESS_MIN)},
        "early_above_matched_median": {
            "real": real_early, "median": med_early,
            "pass": bool(real_early is not None and med_early is not None
                         and real_early > med_early)},
        "late_above_matched_median": {
            "real": real_late, "median": med_late,
            "pass": bool(real_late is not None and med_late is not None
                         and real_late > med_late)},
        "retained_replacement_vs_neighbour": retained["vs_neighbour"],
        "retained_replacement_vs_ungated": retained["vs_ungated"],
        "retained_correlation_not_redundant": retained["correlation"],
    }
    passed = all(c["pass"] for c in checks.values())
    if passed:
        reason = ("the amplitude gate keeps a different group-5 book than a "
                  "same-count, same-persistence random gate")
    elif not checks["above_matched_p95"]["pass"]:
        reason = ("the real group-5 replacement does not clear the matched-random "
                  "95th percentile: the previous difference was the matching")
    else:
        reason = ("the real value clears the percentile but not every part of the "
                  "pre-registered rule")
    return {"outcome": "evaluated", "passed": passed, "checks": checks, "reason": reason,
            "distribution": distribution,
            "verdict": ("差异成立" if passed else "匹配对照下差异消失")}


# ---------------------------------------------------------------------------
# 5. Diagnostics
# ---------------------------------------------------------------------------

def book_stability(subject: pd.DataFrame, dates) -> dict:
    """Day-to-day Jaccard of each extreme group's membership."""
    from factor_common.grouping import group_weights
    sub = subject.loc[[d for d in dates if d in subject.index]]
    weights, _ = group_weights(sub, N_GROUPS, "symmetric_fractional")
    out = {}
    for g in (1, N_GROUPS):
        frame = weights[f"group_{g}"]
        sets = [set(frame.loc[t][frame.loc[t] > 0].index) for t in frame.index]
        jac = [len(a & b) / len(a | b) for a, b in zip(sets[:-1], sets[1:]) if (a | b)]
        out[f"group_{g}"] = {"mean_day_to_day_jaccard": float(np.mean(jac)) if jac else None,
                             "median_names": float(np.median([len(s) for s in sets])) if sets else None}
    return out


def tie_order_invariance(values: pd.DataFrame, dates, *, seed: int = 20261210) -> dict:
    """A true column reorder must leave every target weight on its own name intact.

    The earlier version relabelled the columns instead of reordering them, which
    tests label invariance rather than order invariance. Here the frame itself is
    permuted and the weights are compared name by name afterwards.
    """
    from factor_common.grouping import group_weights
    sub = values.loc[[d for d in dates if d in values.index]]
    perm = list(np.random.default_rng(seed).permutation(sub.columns))
    a, _ = group_weights(sub, N_GROUPS, "symmetric_fractional")
    b, _ = group_weights(sub.loc[:, perm], N_GROUPS, "symmetric_fractional")
    deltas = {}
    for g in range(1, N_GROUPS + 1):
        left = a[f"group_{g}"]
        right = b[f"group_{g}"].reindex(columns=left.columns)
        diff = np.abs(left.to_numpy() - right.to_numpy())
        deltas[f"group_{g}"] = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
    return {"policy": "symmetric_fractional", "max_abs_diff": max(deltas.values()),
            "per_group": deltas,
            "reading": "zero means column order cannot manufacture the turnover"}


def order_matters_demo() -> dict:
    """Group-then-intersect and intersect-then-group disagree when support differs.

    A synthetic two-name day is enough: name ``a`` is finite on both signals, name
    ``b`` only on the second. Grouping each signal on its own support puts ``b`` in
    the top group of the second signal; grouping on the shared support drops it. The
    two orders therefore produce different books, which is exactly why the order had
    to be fixed rather than left to whichever call site came first.
    """
    from factor_common.grouping import group_weights
    index = pd.to_datetime(["2024-04-01"])
    left = pd.DataFrame({"a": [1.0], "b": [np.nan]}, index=index)
    right = pd.DataFrame({"a": [1.0], "b": [9.0]}, index=index)
    left_w, _ = group_weights(left, 2, "symmetric_fractional")
    right_own, _ = group_weights(right, 2, "symmetric_fractional")
    common_cols = ["a"]
    right_shared, _ = group_weights(right[common_cols], 2, "symmetric_fractional")
    return {"group_then_intersect": {
                "left_top": left_w["group_2"].loc[index[0]].to_dict(),
                "right_top": right_own["group_2"].loc[index[0]].to_dict()},
            "intersect_then_group": {
                "right_top": right_shared["group_2"].loc[index[0]].to_dict()},
            "differ": bool(right_own["group_2"].loc[index[0]].get("b", 0.0) != 0.0),
            "reading": "the name that exists on one side only is ranked against a "
                       "different cross-section unless the pool is fixed first"}


def retention(panel_common: dict, dates) -> dict:
    """Realised day-to-day trigger retention, the quantity the control matches."""
    gate = panel_common["gate"].loc[dates].to_numpy(dtype=bool)
    k = gate.sum(axis=1)
    r = [0] + [int((gate[i] & gate[i - 1]).sum()) for i in range(1, len(gate))]
    return {"k_median": float(np.median(k)),
            "r_median": float(np.median(r[1:])),
            "retention_median": float(np.median(np.array(r[1:]) / np.maximum(k[1:], 1))),
            "days": int(len(k))}


def neutral_share(panel_common: dict, dates) -> dict:
    """How much of each extreme group is the neutral tie block, on the common pool."""
    gate = panel_common["gate"]
    values = panel_common["gated"].loc[[d for d in dates if d in panel_common["gated"].index]]
    weights, _ = grouped(values, list(values.index))
    out = {}
    for g in (1, N_GROUPS):
        frame = weights[f"group_{g}"]
        neutral = frame.where(~gate.reindex_like(frame).fillna(False).astype(bool), 0.0)
        total = frame.sum(axis=1).replace(0, np.nan)
        share = (neutral.sum(axis=1) / total).dropna()
        out[f"group_{g}"] = {"mean_neutral_share": float(share.mean()) if len(share) else None,
                             "max_neutral_share": float(share.max()) if len(share) else None}
    return out


# ---------------------------------------------------------------------------
# 6. Look-ahead: the common pool rebuilt from truncated data
# ---------------------------------------------------------------------------

def cutoff_check(variant: dict, data, cutoffs, *, tol: float = 1e-12) -> dict:
    """Rebuild full and truncated, then compare the *common-pool* books up to T.

    The round-1 check compared the full-support panels. The comparison this round
    rests on is the common-pool one, so that is what gets the look-ahead test:
    the pool membership, the trigger mask, the NaN mask, the three signal values and
    the five target books built from them.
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
            full = recheck.build(variant, data, score)
            trunc = recheck.build(variant, data, [score[0], cutoff])
            f_pool, t_pool = project(full, common_mask(full)), project(trunc, common_mask(trunc))
            checks = {key: recheck._panel_diff(f_pool[key], t_pool[key], cutoff)
                      for key in ("mask", "gated", "ungated", "neighbour")}
            # ``gate`` stays boolean: casting it to float turns "never fired" into
            # 0.0, and a column that is all 0.0 is no longer recognisable as the
            # pre-listing blank that makes a missing column harmless.
            checks["gate"] = recheck._panel_diff(f_pool["gate"], t_pool["gate"], cutoff)
            for name in ("gated", "ungated", "neighbour"):
                checks[f"groups_{name}"] = recheck._group_diff(
                    f_pool[name], t_pool[name], cutoff)
            after = {key: int((f_pool[key].index > cutoff).sum()) for key in ("mask", "gated")}
            clean = all(
                (c.get("dates_equal", True)
                 and (c.get("columns_equal", True) or c.get("column_gap", {}).get("extra_all_empty", True))
                 and c.get("mask_mismatches", 0) == 0
                 and (c.get("max_abs_diff") is None or c.get("max_abs_diff") <= tol)
                 and c.get("nan_mask_equal", True)
                 and (c.get("max_abs_diff") or 0.0) <= tol)
                for c in checks.values())
            per_fold.append({"fold": fold, "window": [str(start.date()), str(end.date())],
                             "checks": checks, "dates_after_cutoff": after,
                             "has_power": any(v > 0 for v in after.values()), "clean": clean})
        rows[label] = per_fold
    judged = [f for folds in rows.values() for f in folds if "clean" in f]
    return {"cutoffs": rows,
            "clean": bool(judged) and all(f["clean"] for f in judged),
            "powered": bool(judged) and all(f["has_power"] for f in judged),
            "tol": tol}


# ---------------------------------------------------------------------------
# 7. Power, only if the gate passes
# ---------------------------------------------------------------------------

Z_ONE_SIDED_05 = 1.6448536269514722
Z_POWER_80 = 0.8416212335729143


def _ledger_series() -> dict[int, pd.DataFrame]:
    root = common.RUNS / "block0" / "ledgers"
    out = {}
    for fold in range(4):
        path = root / f"fold{fold}" / "daily.csv"
        if path.is_file():
            out[fold] = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if not out:
        raise FileNotFoundError("no archived fold ledgers to plan from")
    return out


def _scenario_diffs(ledgers: dict[int, pd.DataFrame]) -> dict[str, dict[int, pd.Series]]:
    """Archived (arm - baseline) daily differences, one series per fold."""
    base = "base_delivered"
    out = {}
    for column in sorted(ledgers[next(iter(ledgers))].columns):
        if column == base or not column.endswith("_delivered"):
            continue
        per_fold = {fold: (frame[column] - frame[base]).dropna() * 1e4
                    for fold, frame in ledgers.items()}
        if all(len(s) > 10 for s in per_fold.values()):
            out[column] = per_fold
    return out


def block_bootstrap(series_by_fold: dict[int, pd.Series], block: int, *,
                    draws: int = 2000, seed: int = 20261210) -> dict:
    """SE of the pooled mean from contiguous blocks drawn inside each fold.

    Blocks are runs of consecutive *observed* days: the archived index is a trading
    calendar, so a block never bridges a gap in it, and the folds never mix. The
    fold means are combined with weights proportional to each fold's number of days,
    which is the same weighting the pooled mean uses.
    """
    rng = np.random.default_rng([seed, block])
    folds = {f: s.to_numpy(dtype=float) for f, s in series_by_fold.items() if len(s)}
    total = sum(len(v) for v in folds.values())
    means = np.empty(draws)
    for d in range(draws):
        acc = 0.0
        for fold, values in folds.items():
            n = len(values)
            m = max(1, int(round(n / block)))
            if n >= block:
                starts = rng.integers(0, n - block + 1, size=m)
                means_fold = np.array([values[i:i + block].mean() for i in starts])
            else:
                starts = rng.integers(0, n, size=m)
                means_fold = values[starts]
            acc += (n / total) * means_fold.mean()
        means[d] = acc
    return {"block_days": int(block), "draws": int(draws),
            "mean_bp": float(means.mean()), "se_bp": float(means.std(ddof=1)),
            "days": int(total),
            "fold_days": {str(f): int(len(v)) for f, v in folds.items()}}


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def power_plan(ledgers=None, *, blocks=(5, 10, 20), true_effect=2.0,
               lower_target=2.0, draws=2000) -> dict:
    """Three questions, answered against a bootstrap SE rather than sigma/sqrt(n).

    ``q1``  power to reject ``mean = 0`` when the truth is ``true_effect``;
    ``q2``  P(point estimate >= 2 AND 90% lower bound > 0);
    ``q3``  the true effect that puts the lower bound above +2 at 50% and 80%, plus
            the probability at a truth of exactly +2, which is the test's own level.

    The scale is a **proxy**: archived (arm - baseline) differences from books that
    are closer to each other than H-A is to its neighbour, so every MDE here is
    optimistic. The proxy also differs in hold and overlap: those legs are single
    five-day-block books, not a one-day-hold five-group construction.
    """
    ledgers = ledgers or _ledger_series()
    diffs = _scenario_diffs(ledgers)
    days_available = int(sum(len(s) for s in next(iter(diffs.values())).values())) if diffs else 0
    rows = {}
    for block in blocks:
        per_column = {name: block_bootstrap(series, block, draws=draws)
                      for name, series in diffs.items()}
        ses = sorted(v["se_bp"] for v in per_column.values())
        for label, se in (("low", ses[0]), ("mid", ses[len(ses) // 2]), ("high", ses[-1])):
            z = Z_ONE_SIDED_05
            q1 = float(1.0 - _norm_cdf(z - true_effect / se)) if se > 0 else None
            q2 = float(1.0 - _norm_cdf((max(2.0, z * se) - true_effect) / se)) if se > 0 else None
            # SE falls as 1/sqrt(n), so the sample needed scales with the sample already
            # in hand: n_needed = n_current * (MDE_now / target) ** 2. The bracket is a
            # dimensionless ratio and must be multiplied by the paired days on disk, not
            # by the block length -- the latter understated the answer by
            # ``n_current / block_days`` (46x on 232 days with 5-day blocks).
            days_needed = days_available * ((z + Z_POWER_80) * se / 2.0) ** 2
            rows[f"block_{block}_{label}"] = {
                "block_days": block, "scenario": label, "se_bp": se,
                "mde_bp_80": (z + Z_POWER_80) * se,
                "q1_power_vs_zero_at_true": q1,
                "q2_joint_probability": q2,
                "q3_effect_for_lower_bound_50": lower_target + z * se,
                "q3_effect_for_lower_bound_80": lower_target + (z + Z_POWER_80) * se,
                "q3_probability_at_true_equal_target": float(1.0 - _norm_cdf(z)),
                "blocks_for_mde_2": days_needed / block,
                "days_for_mde_2": days_needed,
            }
    return {"days_available": days_available,
            "scenario_source": "archived block-0 (arm - baseline) daily series, bp",
            "scenario_columns": list(diffs),
            "proxy_warning": "closer books than H-A vs its neighbour, one-day hold "
                             "difference: every MDE here is optimistic",
            "rows": rows,
            "true_effect_bp": true_effect, "lower_target_bp": lower_target,
            "q3_reading": "at a truth equal to the target the lower bound clears it "
                          "with probability equal to the test level, for any n"}


# ---------------------------------------------------------------------------
# 7b. Futility: can an SE even be estimated yet?
# ---------------------------------------------------------------------------

#: 2 bp/day / (z_0.05 + z_0.80) -- the SE at which 80% power for +2 is lost.
SE_STOP_BP = 2.0 / (Z_ONE_SIDED_05 + Z_POWER_80)

#: A 5-day block bootstrap needs this many complete blocks before its sd means
#: anything. One block resamples to itself, so the sd is exactly 0 -- a rule of the
#: form "stop if SE > 0.804" then cannot fire, which is worse than having no rule.
FUTILITY_MIN_BLOCKS = 12


def futility_gate(series_by_fold: dict[int, pd.Series], *, block: int = 5,
                  sigma_prior_bp: float | None = None,
                  min_blocks: int = FUTILITY_MIN_BLOCKS, target_bp: float = 2.0,
                  draws: int = 2000) -> dict:
    """Decide whether the design can still resolve ``target_bp``, on the days read so far.

    Three outcomes, and the middle one is the point:

    ``stop_prior``    the planning sigma alone already exceeds the stop level; do not start.
    ``insufficient``  too few complete blocks to estimate an SE at all -- **hold**, never
                      "continue". The first 5-day block reports SE = 0.0 by construction,
                      so a threshold on the realised SE would silently pass everything.
    ``evaluated``     enough blocks: compare the realised SE against ``SE_STOP_BP``.

    ``se_bp`` and ``mde_bp_80`` are ``None`` unless the outcome is ``evaluated``; a zero
    there would be read as a measurement rather than as an absence of one.
    """
    folds = {f: s.to_numpy(dtype=float) for f, s in series_by_fold.items() if len(s)}
    days = int(sum(len(v) for v in folds.values()))
    blocks = int(days // block) if block > 0 else 0
    se_stop = target_bp / (Z_ONE_SIDED_05 + Z_POWER_80)

    base = {"block_days": int(block), "days": days, "complete_blocks": blocks,
            "min_blocks": int(min_blocks), "se_stop_bp": se_stop,
            "target_bp": float(target_bp),
            "sigma_prior_bp": None if sigma_prior_bp is None else float(sigma_prior_bp)}

    if sigma_prior_bp is not None and float(sigma_prior_bp) > se_stop:
        return dict(base, outcome="stop_prior", decision="stop", se_bp=None,
                    mde_bp_80=None,
                    reason=("planning sigma exceeds the stop level on its own: the target "
                            "cannot be resolved with the days available"))
    if blocks < min_blocks:
        return dict(base, outcome="insufficient", decision="hold", se_bp=None,
                    mde_bp_80=None,
                    reason=(f"{blocks} complete {block}-day blocks < {min_blocks}: no SE is "
                            "estimated, so no early pass and no early stop"))
    boot = block_bootstrap(series_by_fold, block, draws=draws)
    se = float(boot["se_bp"])
    mde = (Z_ONE_SIDED_05 + Z_POWER_80) * se
    stop = se > se_stop
    return dict(base, outcome="evaluated", decision="stop" if stop else "continue",
                se_bp=se, mde_bp_80=mde, bootstrap_days=boot["days"],
                reason=(f"realised SE {se:.3f} bp/day {'>' if stop else '<='} "
                        f"{se_stop:.3f}; MDE@80% {mde:.3f} vs target {target_bp:.1f}"))



# ---------------------------------------------------------------------------
# 8. One entry point
# ---------------------------------------------------------------------------

def run(variant: dict, data, *, n_paths=N_PATHS, seed_base=SEED_BASE,
        cutoffs=None, with_power: bool = False) -> dict:
    """Rebuild once, reuse for every comparison."""
    panels = recheck.build_all(variant, data)
    pooled, common_pool = pool_frames(panels)
    dates = list(common_pool["gated"].index)

    # The projection must not have touched the frozen definition.
    recomputed = recheck.apply_neutral_gate(pooled["body"], pooled["gate"].fillna(False))
    frozen_ok = float(np.nanmax(np.abs(
        (recomputed - pooled["gated"]).to_numpy(dtype=float)))) if len(dates) else 0.0

    w_gated, _ = grouped(common_pool["gated"], dates)
    w_ungated, _ = grouped(common_pool["ungated"], dates)
    w_neighbour, _ = grouped(common_pool["neighbour"], dates)

    real_vs_ungated = summarise_book(five_group_match(w_gated, w_ungated, dates), "real_vs_ungated")
    real_vs_neighbour = summarise_book(five_group_match(w_gated, w_neighbour, dates), "real_vs_neighbour")

    iid = _iid_book(pooled, dates, seed_base=seed_base)
    w_iid, _ = grouped(iid, dates)
    iid_vs_ungated = summarise_book(five_group_match(w_iid, w_ungated, dates), "iid_vs_ungated")

    drawn = draw_paths(common_pool, dates, n_paths=n_paths, seed_base=seed_base)
    path_books = []
    for entry in drawn["paths"]:
        book = random_book(pooled, entry["chosen"], dates)
        w, _ = grouped(book, dates)
        stat = summarise_book(five_group_match(w, w_ungated, dates), "matched")
        stat["attempt"] = entry["attempt"]
        stat.pop("rows", None)
        path_books.append(stat)

    correlation = fixed_set_correlation(common_pool["gated"], common_pool["neighbour"], dates)

    retained = {
        "vs_neighbour": _retained(real_vs_neighbour),
        "vs_ungated": _retained(real_vs_ungated),
        "correlation": {"rho": correlation["rho"], "threshold": recheck.RHO_HARD,
                        "pass": correlation["rho"] is not None
                                and abs(correlation["rho"]) < recheck.RHO_HARD,
                        "note": "local duplication check against the neighbour only"},
    }
    decision = matched_decision(real_vs_ungated, path_books, retained)

    payload = {
        "candidate": CANDIDATE, "neighbour": NEIGHBOUR,
        "windows": [p["window"] for p in panels],
        "common_pool": {
            "days": len(dates),
            "median_names": float(np.median(common_pool["mask"].loc[dates].sum(axis=1))),
            "min_names": int(common_pool["mask"].loc[dates].sum(axis=1).min()),
            "max_names": int(common_pool["mask"].loc[dates].sum(axis=1).max()),
            "frozen_definition_intact": frozen_ok,
            "definition_intact_note": "re-applying the frozen neutral gate to the full "
                                      "pool reproduces the stored H-A panel; the "
                                      "projection changed membership only",
        },
        "retention": retention(common_pool, dates),
        "books": {"real_vs_ungated": real_vs_ungated,
                  "real_vs_neighbour": real_vs_neighbour,
                  "iid_vs_ungated": iid_vs_ungated},
        "matched": {"paths": path_books, "attempts": drawn["attempts"],
                    "failures": drawn["failures"], "complete": drawn["complete"],
                    "requested": drawn["requested"],
                    "attempts_used": [p["attempt"] for p in path_books][:50]},
        "correlation": correlation,
        "diagnostics": {"neutral_share": neutral_share(common_pool, dates),
                        "stability_real": book_stability(common_pool["gated"], dates),
                        "stability_iid": book_stability(iid, dates),
                        "stability_ungated": book_stability(common_pool["ungated"], dates),
                        "order_demo": order_matters_demo(),
                        "tie_order": tie_order_invariance(common_pool["gated"], dates)},
        "gate": decision,
        "labels_read": 0,
    }
    if cutoffs:
        payload["cutoff"] = cutoff_check(variant, data, cutoffs)
    if with_power:
        payload["power"] = power_plan()
    return payload


def _retained(summary: dict) -> dict:
    return {"pooled": summary["hit_fraction"],
            "early": summary["hit_fraction_early"],
            "late": summary["hit_fraction_late"],
            "threshold": recheck.DAY_FRACTION_THRESHOLD,
            "pass": all(v is not None and v >= recheck.DAY_FRACTION_THRESHOLD
                        for v in (summary["hit_fraction"], summary["hit_fraction_early"],
                                  summary["hit_fraction_late"]))}


def fixed_set_correlation(subject: pd.DataFrame, other: pd.DataFrame, dates) -> dict:
    import numpy as _np
    rhos, counts = [], []
    for t in dates:
        x, y = subject.loc[t], other.loc[t]
        both = x.notna() & y.notna()
        n = int(both.sum())
        counts.append(n)
        if n >= recheck.MIN_MINORITY:
            rhos.append(float(x[both].corr(y[both], method="spearman")))
    return {"rho": float(_np.mean(rhos)) if rhos else None,
            "days": len(rhos),
            "median_common_names": float(_np.median(counts)) if counts else None}
