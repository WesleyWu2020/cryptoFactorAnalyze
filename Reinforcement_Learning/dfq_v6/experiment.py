"""Improve 2, step 3: the full-cost development ledger and its one verdict.

Everything here is frozen by ``flow.DESIGN`` before this module runs:

* one candidate, four arms, one formula, one direction, one holding period;
* one common support (eligible and finite on every arm) so no arm is credited for
  covering names another arm cannot see;
* the repo's delivered execution — next open, 3-day hold, 5 groups,
  ``symmetric_fractional``, 5 bp fee, 10 bp slippage, real funding;
* the strongest direct control is chosen by its own mean daily return, before the
  candidate's number is looked at; the placebo can never be that control;
* advance only if the family-adjusted lower bound is above zero and at least three of four folds
  point the same way. Report the MDE with every interval.

**The gate comes first.** ``run`` verifies the frozen design, the data audit's
actual usable range, the label-free gates and the look-ahead checks against the
current code and data fingerprints before it calls ``stage(with_labels=True)``.
A run that fails the gate writes its refusal and reads nothing.

The four 2024 folds are disjoint score windows sliced from **one continuous
account ledger**, so they are a fold-segment diagnostic, not four independent
accounts, and they share observations with the pooled window. 2026 is not
constructed anywhere in this package.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v2.acceptance import _accounts

from . import common, flow, gate, inference

#: The repaired round writes its own directory; the v6 artefacts stay where they are.
RUN_ROOT = common.GATE_RUNS / "improve2"
LEDGER_ROOT = RUN_ROOT / "ledger"
DESIGN_PATH = RUN_ROOT / "design.json"
ARTIFACT_PATHS = {
    "audit": common.GATE_AUDITS / "data5m" / "summary.json",
    "label_free": RUN_ROOT / "label_free.json",
    "lookahead": common.GATE_AUDITS / "lookahead" / "lookahead.json",
}
def _read(ledger_dir: Path, stage_name: str, arm: str) -> pd.Series:
    path = ledger_dir / f"{stage_name}_{arm}_long_short_all_costs.csv"
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date")["return"].astype(float)


def pick_strongest(means: dict, direct: list[str], placebo: str) -> str:
    """The strongest *direct* control by its own mean.

    A placebo can never be chosen even when it happens to score highest: it is the
    arm whose mechanism is supposed to be empty, so using it as the bar would make
    the comparison unfalsifiable.
    """
    candidates = [name for name in direct if name in means and name != placebo]
    if not candidates:
        raise ValueError("no direct control to compare against")
    return max(candidates, key=lambda name: means[name])


def advances(status: str, primary: dict, positive_folds: int, rule: dict | None = None) -> bool:
    rule = flow.DESIGN["primary"]["decision"] if rule is None else rule
    lower = primary.get(rule["lower_bound"])
    return bool(status == "evaluated" and lower is not None and lower > rule["lower_bound_gt_bp"]
                and positive_folds >= rule["min_positive_folds"])


def summarize(frame: pd.DataFrame, registration: dict, *, segments) -> dict:
    """Summarize daily archived or live account returns with the same decision logic."""
    controls = registration["controls"]
    direct = [controls[key]["input"] for key in ("same_formula", "simple_mechanism")]
    placebo = controls["placebo"]["input"]
    candidate = registration["candidate"]["input"]
    options = registration["inference"]
    frame = pd.concat(inference.segment_parts(inference.utc_frame(frame), sorted(segments)))
    clean = frame.replace([np.inf, -np.inf], np.nan)
    direct_keys = [candidate, *direct]
    joint = clean.reindex(columns=direct_keys).dropna()
    control_means = {name: float(joint[name].mean()) * inference.BP
                     for name in direct if not joint.empty}
    strongest = pick_strongest(control_means, direct, placebo) if control_means else None
    paired = inference.paired_controls(
        frame, candidate=candidate, direct=direct, placebos=[placebo], segments=segments,
        block=options["block_days"], draws=options["draws"], seed=options["seed"],
        alpha=options["alpha"], target_bp=options["target_bp"])
    comparisons = paired["comparisons"]
    primary = comparisons.get(strongest, {})
    fold_diagnostics = {
        name: {"folds": inference.fold_points(clean[candidate] - clean[name], options["fold_segments"])}
        for name in comparisons
    }
    folds = fold_diagnostics.get(strongest, {}).get("folds", {})
    positive = sum(value["mean_bp"] is not None and value["mean_bp"] > 0 for value in folds.values())
    status, reason = paired["status"], paired["reason"]
    if status == "evaluated" and (
        not primary or len(joint) < 2 * options["block_days"]
        or any(v["days"] == 0 for v in folds.values())
    ):
        status, reason = "insufficient", "missing common direct-control support or fold evidence"
    advanced = advances(status, primary, positive, registration["primary"]["decision"])
    return {
        "days": len(frame),
        "means_bp": {name: float(column.mean()) * inference.BP if column.count() else None
                     for name, column in clean.items()},
        "control_selection_days": len(joint),
        "control_selection_means_bp": control_means,
        "strongest_control": strongest,
        "comparisons": comparisons,
        "primary": primary,
        "placebo": paired["placebo"],
        "per_fold_vs_strongest": folds,
        "positive_folds": positive,
        "fold_diagnostics": fold_diagnostics,
        "fold_segments": options["fold_segments"],
        "inference": {**{key: value for key, value in paired.items()
                         if key not in ("comparisons", "placebo")}, "status": status, "reason": reason},
        "advanced": advanced,
        "decision": ("advance" if advanced else
                     "stop: simultaneous lower bound must exceed zero and at least three folds "
                     "must be positive" if status == "evaluated" else f"inconclusive: {reason}"),
        "verdict_kind": ("advance" if advanced else "evaluated_not_passed" if status == "evaluated"
                         else "insufficient_evidence"),
    }


def run(out: Path | None = None, *, design_path: Path | None = None,
        artifacts: dict[str, Path] | None = None) -> dict:
    out = Path(out) if out is not None else LEDGER_ROOT
    design_path = Path(design_path) if design_path is not None else DESIGN_PATH
    artifacts = dict(artifacts) if artifacts is not None else dict(ARTIFACT_PATHS)
    if (out / "ledger.json").is_file():
        raise FileExistsError(
            f"{out / 'ledger.json'} already exists: this round produces exactly one "
            "ledger; start a new directory instead of overwriting a result")
    out.mkdir(parents=True, exist_ok=True)

    # --- the gate. Nothing below this line may run if it fails. -----------------
    checked = gate.enforce(design_path, artifacts, out=out)

    # --- first label read, after the gate, once. --------------------------------
    scope = flow.stage(with_labels=True)
    label_query = {"n": 1, "source": "flow.stage(with_labels=True)",
                   "stage": scope.name, "window": list(common.WINDOW),
                   "label_days": common.LABEL_DAYS}

    built = flow.panels(scope)
    mask = flow.common_support(built)
    arms = {name: frame.where(mask) for name, frame in built["smoothed"].items()}

    series, reports = {}, {}
    for name, values in arms.items():
        reports[name] = _accounts(values, scope, out, name)
        series[name] = _read(out, scope.name, name)

    frame = pd.DataFrame(series).dropna(how="all").sort_index()
    frame.to_csv(out / "daily_all_costs.csv")
    registration = checked["registration"]
    options = registration["inference"]
    summary = summarize(frame, registration, segments=options["pooled_segments"])

    signal_end = reports[flow.CANDIDATE].get("last_backtest_signal")
    payload = common.seal({
        "kind": "improve2_ledger_fixed",
        "window": list(common.WINDOW),
        "execution": registration["execution"],
        "rebalance_days": registration["rebalance_days"],
        "gate": {"passed": checked["passed"], "checks": checked["checks"],
                 "design": checked["design"], "required_cutoffs": checked["required_cutoffs"]},
        "common_support": {"coin_days": int(mask.to_numpy().sum()),
                           "median_names": float(np.median(mask.sum(axis=1))),
                           "days": int(mask.any(axis=1).sum())},
        **summary,
        "folds": {
            "kind": "four diagnostic segments sliced from one continuous account ledger",
            "segments": options["fold_segments"],
            "shares_observations_with_pooled": True,
        },
        "diagnostics": {"signal_start": str(scope.start.date()) if scope.start is not None else None,
                        "signal_end": signal_end,
                        "booking_first": str(frame.index.min().date()),
                        "booking_last": str(frame.index.max().date()),
                        "signal_delay_days": registration["execution"]["signal_delay_days"]},
        "labels_read": int(len(frame)),
        "label_queries": [label_query],
        "sample_note": ("2024 folds and the pooled window overlap; both are exposed development "
                        "evidence. The pooled estimate is a diagnostic, not independent "
                        "confirmation. 2026 is not constructed."),
        "supersedes": ("dfq_v6_2026-12-10 improve2 ledger: its return verdict is void because "
                       "the 5-minute input broadcast one day's VWAP across the month; use "
                       "that artefact only for reconciliation"),
    })
    common.dump(out / "ledger.json", payload)
    return payload
