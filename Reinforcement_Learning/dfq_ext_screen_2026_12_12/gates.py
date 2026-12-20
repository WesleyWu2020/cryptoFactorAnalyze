"""Label-free gates for the nine-feature screen. Nothing here reads ``stage.labels``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import verify as reused_verify
from Reinforcement_Learning.dfq_h5_preflight_2026_12_12 import preflight as pre

from . import common, panels5m


def base_integrity() -> dict:
    """The frozen base must be the archived one; reuse the preflight's check verbatim."""
    return pre.base_integrity()


def grid() -> dict:
    """The h=5 grid on the moved window, including the risk-input warmup count."""
    from factor_common.grouping import target_weights

    stage = common.stage_for(cache=8)
    members = common.pre.base_members()
    base = stage.values([members], common.pre.grammar_for())
    prof = common.profile()
    targets = target_weights(base, prof)["long_short"]
    dates = common.rebalance_dates(targets, prof)
    index = targets.index

    folds = {}
    for name, start, end in common.pre.FOLDS:
        inside = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
        folds[name] = {"rebalances": int(len(inside)),
                       "blocks": int(((index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))).sum() // common.BLOCK),
                       "events_ok": bool(len(inside) >= 10),
                       "blocks_ok": bool(((index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))).sum()
                                         // common.BLOCK >= 6)}
    segments = {name: int(((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))).sum())
                for name, start, end in common.pre.SEGMENTS}

    # Risk-input warmup: a rebalance date is unmeasurable when no active coin has
    # 60 complete jointly-eligible returns strictly before it.
    returns = pre._daily_returns(stage)
    warmup = []
    for date in dates:
        history = returns.loc[:date].iloc[:-1].tail(60)
        if len(history) < 60 or not np.isfinite(history.to_numpy(dtype=float)).any(axis=1).all():
            warmup.append(date.date().isoformat())

    report = {
        "window": list(common.WINDOW), "horizon": common.HORIZON,
        "first_rebalance": dates[0].date().isoformat(), "last_rebalance": dates[-1].date().isoformat(),
        "rebalances": int(len(dates)),
        "phase_offsets": sorted({int((d + pd.Timedelta(days=1) - pd.Timestamp("2024-01-01")).days % common.HORIZON)
                                 for d in dates}),
        "last_mature_signal": (index[index <= pd.Timestamp(common.WINDOW[1])
                                    - pd.Timedelta(days=1 + common.HORIZON)][-1].date().isoformat()),
        "folds": folds, "segments": segments,
        "risk_warmup_dates": warmup,
        "risk_scored_dates": int(len(dates) - len(warmup)),
        "power_budget_cells": {
            "rebalances": [common.POWER_BUDGET["rebalance_dates"], int(len(dates))],
            "risk_scored": [common.POWER_BUDGET["risk_scored_dates"], int(len(dates) - len(warmup))],
            "warmup": [common.POWER_BUDGET["risk_warmup_dates"], len(warmup)],
        },
    }
    report["passed"] = bool(len(dates) >= 100 and len(report["phase_offsets"]) == 1
                            and all(row["events_ok"] and row["blocks_ok"] for row in folds.values()))
    return report


def coverage(panels: dict) -> dict:
    stage = common.stage_for(cache=8)
    eligible = stage.eligible
    dates = eligible.index[(eligible.index >= pd.Timestamp(common.WINDOW[0]))
                           & (eligible.index <= pd.Timestamp(common.WINDOW[1]))]
    mask = eligible.loc[dates].to_numpy(dtype=bool)
    rows = {}
    for name, panel in panels.items():
        values = panel.reindex(index=dates, columns=eligible.columns).to_numpy(dtype=float)
        finite = np.isfinite(values) & mask
        cross = finite.sum(axis=1)
        first = panel.index[np.isfinite(panel.to_numpy(dtype=float)).any(axis=1)]
        rows[name] = {
            "raw_coverage": float(finite.sum() / max(mask.sum(), 1)),
            "finite_coin_days": int(finite.sum()),
            "first_finite_date": first[0].date().isoformat() if len(first) else None,
            "median_cross_section": float(np.median(cross)),
            "min_cross_section": int(cross.min()),
            "days_below_min": int((cross < 8).sum()),
        }
    report = {"window": list(common.WINDOW), "dates": int(len(dates)),
              "columns": int(eligible.shape[1]), "eligible_coin_days": int(mask.sum()),
              "features": rows}
    report["passed"] = all(row["raw_coverage"] >= common.REGISTRATION["thresholds"]["min_coverage"]
                           for row in rows.values())
    return report


def static() -> dict:
    packages = ("Reinforcement_Learning/dfq_ext_screen_2026_12_12",
                "Reinforcement_Learning/mining",
                "Reinforcement_Learning/dfq_h5_preflight_2026_12_12")
    scans = {package: reused_verify.static_scan(package=common.ROOT / package) for package in packages}
    return {"packages": scans, "clean": all(item["clean"] for item in scans.values()),
            "hits": [hit for item in scans.values() for hit in item["hits"]]}
