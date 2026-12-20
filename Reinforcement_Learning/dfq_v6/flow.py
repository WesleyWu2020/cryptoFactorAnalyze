"""Improve 2: one new input, one fixed formula, and the controls it must beat.

The input is the **price location of aggressive flow**: within each UTC day, the
quote-weighted average price at which taker-*buy* flow transacted minus the same
quantity for taker-*sell* flow, divided by the day's VWAP. The formula is held fixed
across every arm — a 20-day rolling mean, direction ``-1`` — so the input is the only
experimental variable.

The economic prediction, written before any comparison:

    Conditional on the day's return, a large positive flow-price location means the
    aggressive buyers paid up relative to the sellers. That is demand that had to
    cross the spread into a rising book, and it should mean-revert; a negative value
    means buyers accumulated below the sellers' average price, which should continue.
    The sign is therefore negative, and it is falsifiable: a placebo that preserves
    every bar VWAP, the day's total buy and sell quote volume and the bar count but
    destroys the buy-price association must not show it.

Why this is not a re-skin of the tested families:

* **absorption** conditions aggressive flow on the *width* of the day (range,
  illiquidity); this conditions it on *where in the price path* the two sides traded.
  A day can be wide and have a zero flow-price location, and a quiet day can have a
  large one.
* **residual momentum** is a price-only signal; this is a flow-execution signal.
* **flow-return lead-lag** correlates flow with contemporaneous or lagged returns;
  this compares the two sides' own average execution prices and does not use the
  return series at all.

Controls, all under the identical formula, window, direction and holding period:

``close_vwap_gap``   the closest existing input: close vs the day's VWAP. Same
                     "price relative to a volume-weighted reference" arithmetic, but
                     it never separates the buyers from the sellers.
``flow_price_corr``  the nearest simple mechanism: the within-day correlation of
                     signed taker flow and returns.
``placebo``          the same arithmetic on a deterministic within-day permutation
                     of the buy quotes.

No label is read until the data, de-duplication and look-ahead gates pass.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v2 import variants, windows
from Reinforcement_Learning.dfq_v5 import fixed_set

from . import common

CANDIDATE = "flow_price_location_5m_daily_v6"
PLACEBO = "flow_price_location_placebo_5m_daily_v6"
CONTROL_SAME_FORMULA = "close_vwap_gap_5m_daily"
CONTROL_SIMPLE = "flow_price_corr_5m_daily"

WINDOW_DAYS = 20
MIN_PERIODS = 15
DIRECTION = -1

RHO_HARD = 0.85
"""``factor_common/research/runner.py:200``: the library's own redundancy threshold."""

DESIGN = {
    "round": "dfq_v6_improve2",
    "candidate": {"name": "flow_price_location_20d",
                  "input": CANDIDATE,
                  "formula": "20-day rolling mean of the daily flow-price location",
                  "window": WINDOW_DAYS, "min_periods": MIN_PERIODS,
                  "direction": DIRECTION,
                  "definition": ("(buy-VWAP - sell-VWAP) / day-VWAP, each side's VWAP "
                                 "quote-weighted across that day's 5m bars")},
    "controls": {
        "same_formula": {"input": CONTROL_SAME_FORMULA, "formula": "same", "direction": DIRECTION},
        "simple_mechanism": {"input": CONTROL_SIMPLE, "formula": "same", "direction": DIRECTION},
        "placebo": {"input": PLACEBO, "formula": "same", "direction": DIRECTION},
    },
    "window": list(common.WINDOW),
    "execution": common.EXECUTION,
    "rebalance_days": common.REBALANCE_DAYS,
    "label_days": common.LABEL_DAYS,
    "inference": {"block_days": common.BLOCK, "sensitivity": list(common.BLOCKS),
                  "target_bp": 2.0, "simultaneous_method": "bonferroni",
                  "draws": common.DRAWS, "seed": common.SEED,
                  "sided": "one", "alpha": common.ALPHA,
                  "segment_source": common.VARIANT_SOURCE,
                  "pooled_segments": [list(common.WINDOW)],
                  "segment_rule": "one continuous pooled account; separate fold-window diagnostic"},
    "primary": {
        "metric": "paired daily all-cost long/short return, candidate - strongest direct control",
        "strongest_control_rule": ("the control with the largest mean daily return on the "
                                   "common support, chosen before any candidate number is "
                                   "read; a placebo can never be the strongest control"),
        "decision": {"lower_bound": "simultaneous_low_bp", "lower_bound_gt_bp": 0.0,
                     "min_positive_folds": common.MIN_FOLDS_SAME_SIGN, "fold_count": 4},
    },
    "dedup": {"hard": ["name collision", "formula collision", "full-factor rho >= 0.85"],
              "not_hard": ["field correlation", "semantic token closure"]},
    "data_gate": {"manifest": "reported, not converted", "sample": "declared in audit5m.py"},
    "labels_read": 0,
    "sample_note": ("2024 and 2025 are both exposed development data; 2024 folds and "
                    "the pooled window share dates and are not independent evidence. "
                    "2026 is not touched."),
}


def registered_design() -> dict:
    """Resolve the exact fold windows from the same variant the stage loads."""
    variant = common.load(common.ROOT / common.VARIANT_SOURCE)
    folds = [list(fold["score"]) for fold in variant["folds"]]
    if len(folds) != DESIGN["primary"]["decision"]["fold_count"]:
        raise ValueError("registered fold count differs from the variant")
    return {**DESIGN, "variant_source": common.VARIANT_SOURCE,
            "execution": variant["execution"], "rebalance_days": variant["rebalance_days"],
            "label_days": variant["label_days"],
            "inference": {**DESIGN["inference"], "fold_segments": folds}}


def freeze_design(out: Path = common.GATE_RUNS / "improve2") -> dict:
    """Write the design once, into the current gate version's directory."""
    path = Path(out) / "design.json"
    if path.is_file():
        raise FileExistsError(f"{path} is already frozen; a design is written once")
    return common.dump(path, common.seal({"design": registered_design()}))


def stage(*, with_labels: bool, cutoff: str | None = None, cache: int = 16):
    variant = common.load(common.ROOT / common.VARIANT_SOURCE)
    scoped = variants.with_stages(variant, {common.STAGE: list(common.WINDOW)})
    if cutoff is not None:
        scoped["stages"][common.STAGE] = [common.WINDOW[0], cutoff]
    return windows.stage_for(scoped, common.DATA, common.STAGE,
                             tuple(scoped["stages"][common.STAGE]),
                             with_labels=with_labels, cache=cache)


def _axes(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    return frame.reindex(index=reference.index, columns=reference.columns)


def _smooth(frame: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    body = frame.rolling(WINDOW_DAYS, min_periods=MIN_PERIODS).mean().where(eligible)
    return body * DIRECTION


def panels(stage) -> dict:
    """Every arm on the stage's own PIT axes, before any common-support mask."""
    dp = stage.dp
    start = pd.Timestamp(stage.open.index.min()) - pd.Timedelta(days=WINDOW_DAYS * 2)
    end = min(pd.Timestamp(common.WINDOW[1]), pd.Timestamp(stage.maturity))
    raw = {}
    for name in (CANDIDATE, PLACEBO, CONTROL_SAME_FORMULA, CONTROL_SIMPLE):
        raw[name] = _axes(dp.get_single_data(name, start=start, end=end), stage.open)
    eligible = stage.eligible.reindex_like(stage.open).fillna(False).astype(bool)
    return {"eligible": eligible, "raw": raw,
            "smoothed": {name: _smooth(frame, eligible) for name, frame in raw.items()}}


def common_support(panels: dict) -> pd.DataFrame:
    """One mask: eligible and finite on every arm. Nothing is compared off it."""
    mask = panels["eligible"].copy()
    for frame in panels["smoothed"].values():
        mask &= frame.notna()
    return mask


def _z(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    from Reinforcement_Learning.pool import normalize
    values = normalize(frame.to_numpy(dtype=float), mask.to_numpy(dtype=bool), fill=False)
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _pairwise_rho(left: pd.DataFrame, right: pd.DataFrame, mask: pd.DataFrame, *,
                  min_names: int = 10) -> dict:
    a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    m = mask.to_numpy(dtype=bool)
    values = []
    for row in range(a.shape[0]):
        use = m[row] & np.isfinite(a[row]) & np.isfinite(b[row])
        if use.sum() < min_names:
            continue
        ra = pd.Series(a[row][use]).rank().to_numpy()
        rb = pd.Series(b[row][use]).rank().to_numpy()
        if ra.std() == 0 or rb.std() == 0:
            continue
        values.append(float(np.corrcoef(ra, rb)[0, 1]))
    return {"days": len(values), "mean": float(np.mean(values)) if values else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None}


def _replacement(left: pd.DataFrame, right: pd.DataFrame, mask: pd.DataFrame, *,
                 min_names: int = 10) -> dict:
    from factor_common.grouping import group_weights
    a, b = left.where(mask), right.where(mask)
    out = []
    for t in a.index:
        if not mask.loc[t].any():
            continue
        wa, _ = group_weights(a.loc[[t]], common.N_GROUPS, "symmetric_fractional")
        wb, _ = group_weights(b.loc[[t]], common.N_GROUPS, "symmetric_fractional")
        for group in (1, common.N_GROUPS):
            ga = wa[f"group_{group}"].loc[t]
            gb = wb[f"group_{group}"].loc[t]
            names = ga.index.union(gb.index)
            ga = ga.reindex(names).fillna(0.0)
            gb = gb.reindex(names).fillna(0.0)
            if ga.sum() == 0 and gb.sum() == 0:
                continue
            ga = ga / ga.sum() if ga.sum() else ga
            gb = gb / gb.sum() if gb.sum() else gb
            out.append({"date": t, "group": group,
                        "replacement": float(0.5 * np.abs(ga - gb).sum())})
    frame = pd.DataFrame(out)
    if frame.empty:
        return {"days": 0}
    return {f"g{g}": {"days": int(len(frame[frame.group == g])),
                      "median": float(frame[frame.group == g]["replacement"].median()),
                      "share_ge_020": float((frame[frame.group == g]["replacement"] >= 0.20).mean())}
            for g in (1, common.N_GROUPS)}


def _corpus_collision() -> dict:
    archives = fixed_set.corpus()
    tokens = sorted(archives.log_by_token)
    names = sorted(archives.factor_names)
    formulas = archives.member_formulas
    text = " ".join(archives.factor_names.values())
    return {
        "candidate_input": CANDIDATE,
        "name_collision": any("flow_price_location" in name.lower() for name in names),
        "formula_collision": any("flow_price_location" in str(formula) for formula in formulas),
        "input_token_seen": any("flow_price" in token or "vwap" in token for token in tokens),
        "factor_text_mentions_vwap": "vwap" in text.lower(),
        "archived_formula_count": len(formulas),
        "factor_script_count": len(names),
        "semantic_rows": len(archives.log),
        "semantic_tokens": len(tokens),
    }


def label_free(out: Path | None = None) -> dict:
    """Everything that can be decided without a forward return."""
    out = Path(out) if out is not None else common.GATE_RUNS / "improve2"
    out.mkdir(parents=True, exist_ok=True)
    scope = stage(with_labels=False)
    built = panels(scope)
    mask = common_support(built)
    smooth = {name: frame.where(mask) for name, frame in built["smoothed"].items()}
    dates = list(scope.open.index)
    eligible_days = int(mask.loc[dates].any(axis=1).sum())

    coverage = {}
    for name, frame in built["raw"].items():
        raw = frame.loc[dates]
        finite = np.isfinite(raw.to_numpy(dtype=float)) & built["eligible"].loc[dates].to_numpy(dtype=bool)
        coverage[name] = {"raw_coverage": float(finite.sum() / max(built["eligible"].loc[dates].to_numpy(dtype=bool).sum(), 1)),
                          "finite_coin_days": int(finite.sum()),
                          "median_cross_section": float(np.median(finite.sum(axis=1))) if len(finite) else None}

    rho = {name: _pairwise_rho(built["smoothed"][CANDIDATE], built["smoothed"][name], mask)
           for name in built["smoothed"] if name != CANDIDATE}
    replacement = {name: _replacement(built["smoothed"][CANDIDATE], built["smoothed"][name], mask)
                   for name in built["smoothed"] if name != CANDIDATE}
    collision = _corpus_collision()

    max_abs_rho = max((abs(v["mean"]) for v in rho.values() if v["mean"] is not None), default=None)
    gates = {
        "coverage": {"min_raw_coverage": min(v["raw_coverage"] for v in coverage.values()),
                     "threshold": 0.80,
                     "pass": bool(min(v["raw_coverage"] for v in coverage.values()) >= 0.80)},
        "cross_section": {"median": int(np.median(mask.sum(axis=1))),
                          "threshold": 10,
                          "pass": bool(np.median(mask.sum(axis=1)) >= 10)},
        "duplicate": {"max_abs_rho": max_abs_rho, "threshold": RHO_HARD,
                      "pass": bool(max_abs_rho is not None and max_abs_rho < RHO_HARD)},
        "corpus": {"name_collision": collision["name_collision"],
                   "formula_collision": collision["formula_collision"],
                   "pass": bool(not collision["name_collision"] and not collision["formula_collision"])},
    }
    passed = all(item["pass"] for item in gates.values())
    payload = common.seal({
        "kind": "improve2_label_free",
        "window": list(common.WINDOW),
        "days": int(len(dates)),
        "eligible_coin_days": int(mask.loc[dates].to_numpy().sum()),
        "common_support": {"coin_days": int(mask.loc[dates].to_numpy().sum()),
                           "days_with_any": eligible_days,
                           "median_names": int(np.median(mask.loc[dates].sum(axis=1)))},
        "coverage": coverage,
        "correlation": rho,
        "replacement": replacement,
        "corpus": collision,
        "gates": gates,
        "passed": passed,
        "labels_read": 0,
        "reading": ("all label-free gates pass; the candidate may be ledgered" if passed else
                    "at least one label-free gate fails; the round stops before a label"),
    })
    common.dump(out / "label_free.json", payload)
    return payload
