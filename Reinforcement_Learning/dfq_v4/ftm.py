"""FTMUSDT sensitivity on the frozen 2025 confirmation, one rule for every arm.

Why this symbol
---------------
``FTMUSDT`` stops trading in early January 2025. In ``data/crypto_quant.h5`` the
open price is then held at its last value for the rest of the year while the close
goes missing, so the eligibility mask drops the name after 2025-01-06 and the
delivered execution policy never has to quarantine a held position. That is a
narrow window — a position opened on 2025-01-06 is held into 2025-01-07/09 — but
it is the only name in the confirmation window whose price panel is synthetic, and
the four arms hold different books, so the exposure is not equal across arms.

The rule, applied identically everywhere
----------------------------------------
Set ``values[FTMUSDT] = NaN`` **before** grouping, then rebuild the groups, the
targets, the funding and the account from scratch. ``group_weights`` ranks
non-NaN values only, so the name leaves every group and the book is renormalised
inside each group — the same rule for all four arms, including the one that never
held it.

``_accounts`` does not read ``stage.eligible`` (grouping is driven by the values
panel), so nothing about the stage is mutated and the original leg reproduces the
delivered 2025 numbers exactly — which is the check that the sensitivity is a
sensitivity and not a different experiment.

The result is a retrospective attribution. The registered 2025 verdict in
``dfq_v3/.../decision.json`` stands unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..dfq_v2 import grammar2, windows
from ..dfq_v2.acceptance import _accounts, _series_from_ledger, ensembles
from ..market import validation_pearson
from . import common, power

SYMBOL = "FTMUSDT"
ARMS = ("initial", "random", "dfq", "new_only")


def _completeness(reports: dict) -> dict:
    out = {}
    for book in ("long_short", "long_only"):
        out[book] = {}
        for scenario, payload in (reports.get(book) or {}).items():
            if not isinstance(payload, dict):
                continue
            execution = payload.get("execution") or {}
            out[book][scenario] = {"status": payload.get("status"),
                                   "halt_reason": execution.get("halt_reason"),
                                   "liquidation_reached": execution.get("liquidation_reached"),
                                   "last_successful_day": execution.get("last_successful_day")}
    return out


def _forced_exits(reports: dict) -> list:
    out = []
    for book in ("long_short", "long_only"):
        for payload in (reports.get(book) or {}).values():
            if isinstance(payload, dict):
                out.extend((payload.get("execution") or {}).get("unpriceable_forced_exits") or [])
    return out


def resummarise(out: Path = common.RUNS / "ftm_sensitivity") -> dict:
    """Recompute only the paired statistics from the certified daily panel."""
    out = Path(out)
    payload = json.loads((out / "summary.json").read_text())["ftm"]
    frame = pd.read_csv(out / "paired_daily.csv", parse_dates=["date"]).set_index("date")
    window = payload["window"]
    segments = [tuple(window)]
    payload["paired"] = {}
    for left, right in (("dfq", "initial"), ("dfq", "random"), ("random", "initial")):
        for label in ("original", "ex_ftm"):
            lcol, rcol = f"{left}_{label}", f"{right}_{label}"
            payload["paired"][f"{left}-{right}/{label}"] = power.paired(
                frame[lcol], frame[rcol], segments, block=5)
    payload["sensitivity"] = {
        f"{left}-{right}/{label}": power.sensitivity(frame[f"{left}_{label}"], frame[f"{right}_{label}"],
                                                     segments)
        for left, right in (("dfq", "initial"), ("dfq", "random"))
        for label in ("original", "ex_ftm")}
    payload["delta_of_delta"] = {}
    for key in ("dfq-initial", "dfq-random", "random-initial"):
        original = payload["paired"].get(key + "/original")
        ex_ftm = payload["paired"].get(key + "/ex_ftm")
        if original and ex_ftm:
            payload["delta_of_delta"][key] = {
                "original_bp": original["mean_bp"], "ex_ftm_bp": ex_ftm["mean_bp"],
                "difference_bp": ex_ftm["mean_bp"] - original["mean_bp"],
                "original_low_bp": original["block_low_bp"], "ex_ftm_low_bp": ex_ftm["block_low_bp"],
                "verdict_unchanged": bool((original["block_low_bp"] > 0) == (ex_ftm["block_low_bp"] > 0)),
            }
    payload["reproduction_check"] = _reproduce_v3(frame, segments)
    common.dump(out / "summary.json", common.seal({"ftm": payload}))
    return payload


def _reproduce_v3(frame: pd.DataFrame, segments: list[tuple]) -> dict:
    """Recompute v3's own interval convention on the original leg.

    v3's headline interval came from ``acceptance._paired_summary``: a two-sided
    **2.5/97.5** percentile block bootstrap with seed **20261208**. This round's
    registered interval is one-sided 5% with seed 20261209, so the two are not
    expected to be identical — but if the point estimate matches and this
    convention reproduces v3's bounds, the replay is certified rather than
    merely similar.
    """
    import numpy as np
    from .power import BP, _aligned, _segment_draws

    out = {}
    for key in ("dfq-initial", "dfq-random"):
        left, right = key.split("-")
        diff = (frame[f"{left}_original"] - frame[f"{right}_original"]).dropna()
        rng = np.random.default_rng(20261208)
        parts = [_aligned(diff, *segments[0])]
        draws = _segment_draws(parts[0], 5, 10000, rng)
        draws = draws[np.isfinite(draws)]
        low, high = np.percentile(draws, [2.5, 97.5])
        out[key] = {"mean_bp": float(diff.mean()) * BP,
                    "v3_convention_low_bp": float(low) * BP,
                    "v3_convention_high_bp": float(high) * BP,
                    "v3_reported_bounds_bp": ([-0.59, 2.08] if key == "dfq-initial"
                                              else [-2.12, 1.05])}
    return out


def execute(run: Path = common.V3 / "residual_anchor", data: Path = common.DATA,
            out: Path = common.RUNS / "ftm_sensitivity") -> dict:
    variant = json.loads((run / "variant.json").read_text())
    grammar = grammar2.make_grammar(variant)
    window = variant["stages"]["validation"]
    stage = windows.stage_for(variant, data, "score", window, cache=32)
    out.mkdir(parents=True, exist_ok=True)

    bundle = ensembles(run)
    step = json.loads((run / "selection.json").read_text())["decision"]["step"]
    present = SYMBOL in stage.open.columns
    record = {"symbol": SYMBOL, "present_in_panel": bool(present), "step": step,
              "window": list(window), "arms": {}, "dropped": {}}
    if not present:
        record["dropped"] = {"reason": "symbol absent from the stage columns"}
        common.dump(out / "summary.json", common.seal({"ftm": record}))
        return record

    opens = stage.open[SYMBOL]
    closes = stage.context["close"][SYMBOL]
    start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    finite_open = np.isfinite(opens.loc[start:end])
    eligible = stage.eligible[SYMBOL]
    last_valid = opens.where(finite_open.reindex(opens.index).fillna(False)).last_valid_index()
    record["dropped"] = {
        "eligible_days_in_window": int(eligible.loc[start:end].sum()),
        "eligible_first": (eligible[eligible].index.min().date().isoformat()
                           if eligible.loc[start:end].any() else None),
        "eligible_last": (eligible.loc[start:end][eligible.loc[start:end]].index.max().date().isoformat()
                          if eligible.loc[start:end].any() else None),
        "last_finite_open": None if last_valid is None else last_valid.date().isoformat(),
        "finite_open_days": int(finite_open.sum()),
        "finite_close_days": int(np.isfinite(closes.loc[start:end]).sum()),
        "calendar_days": int(len(pd.date_range(start, end))),
        "open_constant_after_last_valid": bool(
            opens.loc[last_valid:end].nunique(dropna=True) <= 1) if last_valid is not None else None,
    }

    series = {}
    for arm in ARMS:
        values = stage.values(bundle[arm], grammar)
        for label in ("original", "ex_ftm"):
            ledger_dir = out / "ledgers" / label
            ledger_dir.mkdir(parents=True, exist_ok=True)
            panel = values if label == "original" else values.assign(**{SYMBOL: np.nan})
            reports = _accounts(panel, stage, ledger_dir, f"{arm}_{label}")
            daily = _series_from_ledger(
                ledger_dir / f"score_{arm}_{label}_long_short_all_costs.csv")
            series[(arm, label)] = daily
            record["arms"].setdefault(arm, {})[label] = {
                "ic": validation_pearson(panel, stage),
                "days": int(len(daily)),
                "total_return": float((1 + daily).prod() - 1),
                "mean_bp": float(daily.mean()) * power.BP,
                "sd_bp": float(daily.std()) * power.BP,
                "completeness": _completeness(reports),
                "forced_exits": _forced_exits(reports),
            }
            print(f"{arm:9s} {label:8s} total={record['arms'][arm][label]['total_return']:+.4f} "
                  f"IC={record['arms'][arm][label]['ic']:.6f} "
                  f"forced={len(record['arms'][arm][label]['forced_exits'])}", flush=True)

    frame = pd.DataFrame({f"{a}_{l}": s for (a, l), s in series.items()})
    frame.index.name = "date"
    frame.to_csv(out / "paired_daily.csv")

    segments = [tuple(window)]
    record["paired"] = {}
    for step_key in (step, 4096):
        for left, right in (("dfq", "initial"), ("dfq", "random")):
            for label in ("original", "ex_ftm"):
                lcol, rcol = f"{left}_{label}", f"{right}_{label}"
                if lcol in frame and rcol in frame:
                    record["paired"][f"{left}-{right}/{label}"] = power.paired(
                        frame[lcol], frame[rcol], segments, block=5)
    record["delta_of_delta"] = {}
    for key in ("dfq-initial", "dfq-random"):
        if key + "/original" in record["paired"] and key + "/ex_ftm" in record["paired"]:
            record["delta_of_delta"][key] = {
                "original_bp": record["paired"][key + "/original"]["mean_bp"],
                "ex_ftm_bp": record["paired"][key + "/ex_ftm"]["mean_bp"],
                "difference_bp": (record["paired"][key + "/ex_ftm"]["mean_bp"]
                                  - record["paired"][key + "/original"]["mean_bp"]),
            }
    common.dump(out / "summary.json", common.seal({"ftm": record}))
    return record
