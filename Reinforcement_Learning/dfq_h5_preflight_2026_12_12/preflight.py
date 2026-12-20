"""The seven label-free checks. Nothing here touches ``stage.labels`` or any NAV."""
from __future__ import annotations

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import panels as reused_panels
from Reinforcement_Learning.candspace_2026_12_10 import verify as reused_verify
from Reinforcement_Learning.pool import normalize

from . import common

GROUPING_TOL = 0.0          # group assignment must be bit-identical, not close
VALUE_TOL = 1e-12           # value-level float slack for a re-normalisation round trip

_STAGE: dict = {}
_PANELS: dict = {}


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def stage_base(horizon: int, *, cutoff: str | None = None, cache: int = 16):
    """Stage + frozen base score + profile, without the 18 reused panels.

    Cached per ``(horizon, cutoff)``: a full build is a ~1 minute H5 read and the
    seven checks share the same assembly. The ``h=3`` side of the grid comparison
    only needs the base, so it never pays for the panel build.
    """
    key = (int(horizon), cutoff)
    if key not in _STAGE:
        stage = common.stage_for(horizon, cutoff=cutoff, cache=cache)
        members = common.base_members()
        base = stage.values([members], common.grammar_for())
        _STAGE[key] = (stage, base, common.profile_for(horizon), members)
    return _STAGE[key]


def assemble(horizon: int, *, cutoff: str | None = None, cache: int = 16):
    """``stage_base`` plus the already-frozen candspace panels, all label-free."""
    stage, base, profile, members = stage_base(horizon, cutoff=cutoff, cache=cache)
    if id(stage) not in _PANELS:
        _PANELS[id(stage)] = reused_panels.build(stage)
    return stage, base, _PANELS[id(stage)], profile, members


def overlay_algebra(base: pd.DataFrame, candidate: pd.DataFrame, eligible: pd.DataFrame,
                    weight: float) -> pd.DataFrame:
    """``normalize((1-w) * z(base) + w * z(candidate))`` with **no** zero short-circuit.

    ``ledger.overlay`` returns ``base.copy()`` when ``weight == 0``, so its own
    zero-weight check can only ever pass. This version deliberately runs the
    arithmetic so the identity is tested where it could actually break.
    """
    mask = eligible.to_numpy(dtype=bool)
    z_base = normalize(base.to_numpy(dtype=float), mask, fill=True)
    z_candidate = normalize(candidate.to_numpy(dtype=float), mask, fill=False)
    contribution = np.where(np.isfinite(z_candidate), z_candidate, 0.0)
    mixed = (1.0 - weight) * z_base + weight * contribution
    return pd.DataFrame(normalize(mixed, mask, fill=True), index=base.index, columns=base.columns)


# --------------------------------------------------------------------------- #
# C0 base integrity
# --------------------------------------------------------------------------- #
ARCHIVED_PREREG = "Reinforcement_Learning/runs/candspace_sample_2026-12-10/prereg.json"
ARCHIVED_PREREG_SHA = "207bee7b4a44b4c483cccc0588a2fc78669284d87573572a3c95722bf78722bb"
ARCHIVED_DIGEST = "839087a2cd131a2ccd7a8a9c0dc8480c31e73f811e1a5fbd369a0ba54ad2da74"


def base_integrity() -> dict:
    """The frozen base must be the archived one, bit for bit, before anything is measured."""
    from Reinforcement_Learning.candspace_sample_2026_12_10 import common as sample

    path = common.ROOT / ARCHIVED_PREREG
    archived = common.load(path)["registration"]["base"]["members"]
    live = common.base_members()
    file_sha = common.sha256_file(path)
    digest = sample.registration_digest()
    per_member = [{"name": live[index]["name"],
                   "formula_identical": archived[index]["formula"] == live[index]["formula"],
                   "ast_identical": archived[index].get("ast") == live[index].get("ast"),
                   "weight_identical": float(archived[index]["weight"]) == float(live[index]["weight"]),
                   "weight": float(live[index]["weight"])}
                  for index in range(len(live))]
    report = {
        "archived_prereg": ARCHIVED_PREREG,
        "archived_prereg_sha256": file_sha,
        "archived_prereg_sha256_expected": ARCHIVED_PREREG_SHA,
        "registration_digest": digest,
        "registration_digest_expected": ARCHIVED_DIGEST,
        "members_identical": archived == live,
        "members": per_member,
        "data": common.cand.data_fingerprint(),
    }
    report["passed"] = bool(file_sha == ARCHIVED_PREREG_SHA
                            and digest == ARCHIVED_DIGEST
                            and archived == live)
    return report


# --------------------------------------------------------------------------- #
# C1 grid
# --------------------------------------------------------------------------- #
def grid() -> dict:
    from factor_common.grouping import target_weights
    report = {"window": list(common.WINDOW), "anchor": common.EXECUTION["anchor_date"],
              "blocks_of": common.BLOCK, "horizons": {}}
    for label, horizon in (("main", common.H_MAIN), ("sensitivity", common.H_SENS)):
        stage, base, profile, _ = stage_base(horizon, cache=8)
        targets = target_weights(base, profile)["long_short"]
        dates = common.rebalance_dates(targets, profile)
        index = targets.index
        folds = {}
        for name, start, end in common.FOLDS:
            inside = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
            folds[name] = {
                "start": start, "end": end,
                "rebalances": int(len(inside)),
                "blocks": common.blocks_between(index, start, end),
                "calendar_days": int(((index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))).sum()),
                "events_ok": bool(len(inside) >= common.REGISTRATION["min_rebalances_per_fold"]),
                "blocks_ok": bool(common.blocks_between(index, start, end)
                                  >= common.REGISTRATION["min_blocks_per_fold"]),
            }
        segments = {}
        for name, start, end in common.SEGMENTS:
            inside = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
            segments[name] = {"start": start, "end": end, "rebalances": int(len(inside)),
                              "blocks": common.blocks_between(index, start, end)}
        last_mature = index[index <= pd.Timestamp(common.WINDOW[1]) - pd.Timedelta(days=1 + horizon)]
        report["horizons"][label] = {
            "horizon": horizon,
            "rebalance_days": profile.rebalance_days,
            "signal_end_rule": f"maturity - {1 + horizon} days",
            "last_mature_signal": last_mature[-1].date().isoformat() if len(last_mature) else None,
            "scorable_days": int(((index >= pd.Timestamp(common.WINDOW[0]))
                                  & (index <= pd.Timestamp(common.WINDOW[1]))).sum()),
            "rebalances": int(len(dates)),
            "first_rebalance": dates[0].date().isoformat() if len(dates) else None,
            "last_rebalance": dates[-1].date().isoformat() if len(dates) else None,
            "phase_offsets": sorted({int((d + pd.Timedelta(days=profile.signal_delay_days)
                                          - pd.Timestamp(profile.anchor_date)).days % profile.rebalance_days)
                                     for d in dates}),
            "folds": folds,
            "segments": segments,
            "uneven_phase": bool(len({int((d + pd.Timedelta(days=profile.signal_delay_days)
                                           - pd.Timestamp(profile.anchor_date)).days % profile.rebalance_days)
                                      for d in dates}) != 1),
        }
    main = report["horizons"]["main"]
    report["folds_all_ok"] = all(row["events_ok"] and row["blocks_ok"] for row in main["folds"].values())
    report["passed"] = bool(main["rebalances"] >= 100 and report["folds_all_ok"]
                            and not main["uneven_phase"])
    return report


# --------------------------------------------------------------------------- #
# C2 coverage and C3 support
# --------------------------------------------------------------------------- #
def coverage() -> dict:
    stage, base, built, _, _ = assemble(common.H_MAIN, cache=16)
    eligible = stage.eligible
    mask = eligible.to_numpy(dtype=bool)
    dates = eligible.index[(eligible.index >= pd.Timestamp(common.WINDOW[0]))
                           & (eligible.index <= pd.Timestamp(common.WINDOW[1]))]
    eligible_cells = int(eligible.loc[dates].to_numpy(dtype=bool).sum())
    rows = {}
    panels = {"base": base, **built}
    for name, panel in panels.items():
        values = panel.reindex(index=dates, columns=eligible.columns).to_numpy(dtype=float)
        finite = np.isfinite(values) & eligible.loc[dates].to_numpy(dtype=bool)
        cross = finite.sum(axis=1)
        first = panel.index[np.isfinite(panel.to_numpy(dtype=float)).any(axis=1)]
        rows[name] = {
            "raw_coverage": float(finite.sum() / max(eligible_cells, 1)),
            "finite_coin_days": int(finite.sum()),
            "first_finite_date": first[0].date().isoformat() if len(first) else None,
            "median_cross_section": float(np.median(cross)),
            "min_cross_section": int(cross.min()),
            "days_below_min": int((cross < common.REGISTRATION["min_cross_section"]).sum()),
        }
    report = {"window": list(common.WINDOW), "dates": int(len(dates)),
              "columns": int(eligible.shape[1]), "eligible_coin_days": eligible_cells,
              "panels": rows,
              "reused_family_note": "the 18 panels are the already-frozen candspace family, used "
                                    "only to exercise coverage/support/risk; no return is read"}
    report["passed"] = all(row["raw_coverage"] >= common.REGISTRATION["min_coverage"]
                           and row["days_below_min"] == 0 for row in rows.values())

    # The registered verdict above gates on all 19 panels. The amended rule (A1)
    # gates on the base only and reports the reused panels; the reason is that a
    # reused panel's warmup is invariant to the horizon and must not decide a
    # horizon question. Both verdicts are always written.
    start = pd.Timestamp(common.WINDOW[0])
    failing = [{"name": name,
                "days_below_min": row["days_below_min"],
                "first_finite_date": row["first_finite_date"],
                "leading_empty_days": (int((pd.Timestamp(row["first_finite_date"]) - start).days)
                                       if row["first_finite_date"] else None)}
               for name, row in rows.items()
               if name != "base" and (row["raw_coverage"] < common.REGISTRATION["min_coverage"]
                                      or row["days_below_min"] > 0)]
    report["gating"] = {
        "base_ok": bool(rows["base"]["raw_coverage"] >= common.REGISTRATION["min_coverage"]
                        and rows["base"]["days_below_min"] == 0),
        "reused_panels_failing": failing,
        "reused_panels_total": len(rows) - 1,
        "amended_passed": bool(rows["base"]["raw_coverage"] >= common.REGISTRATION["min_coverage"]
                               and rows["base"]["days_below_min"] == 0),
    }
    return report


def support() -> dict:
    from factor_common.grouping import target_weights
    stage, base, built, profile, _ = assemble(common.H_MAIN, cache=16)
    eligible = stage.eligible
    targets = target_weights(base, profile)["long_short"]
    dates = common.rebalance_dates(targets, profile)
    pit = eligible.sum(axis=1)
    base_finite = np.isfinite(base.to_numpy(dtype=float)) & eligible.to_numpy(dtype=bool)
    support_counts = base_finite.sum(axis=1)
    lookup = pd.Series(support_counts, index=eligible.index)
    pit_counts = pit.reindex(dates)
    joint = lookup.reindex(dates)
    share = (joint / pit_counts.replace(0, np.nan)).astype(float)
    ok = (share >= common.REGISTRATION["min_support_share_of_pit"]) & \
         (joint >= common.REGISTRATION["min_support_coins"])
    rows = {name: int(((np.isfinite(panel.reindex(index=dates, columns=eligible.columns)
                                    .to_numpy(dtype=float))).sum(axis=1)
                       < common.REGISTRATION["min_support_coins"]).sum())
            for name, panel in built.items()}
    report = {
        "window": list(common.WINDOW), "rebalance_dates": int(len(dates)),
        "pit_pool_median": float(pit_counts.median()),
        "joint_support_median": float(joint.median()),
        "share_median": float(share.median()),
        "dates_below_share": int((share < common.REGISTRATION["min_support_share_of_pit"]).sum()),
        "dates_below_coins": int((joint < common.REGISTRATION["min_support_coins"]).sum()),
        "share_ok": float(ok.mean()),
        "reused_panel_dates_below_min_coins": rows,
    }
    report["passed"] = bool(report["share_ok"] >= 0.80 and report["dates_below_coins"] == 0)
    return report


# --------------------------------------------------------------------------- #
# C4 zero-weight identity
# --------------------------------------------------------------------------- #
def identity() -> dict:
    from factor_common.grouping import group_weights, target_weights
    stage, base, built, profile, _ = assemble(common.H_MAIN, cache=16)
    eligible = stage.eligible
    dates = common.rebalance_dates(target_weights(base, profile)["long_short"], profile)
    base_target = target_weights(base, profile)["long_short"].loc[dates]

    # (a) the shipped path: weight == 0 short-circuits to a copy of the base.
    from Reinforcement_Learning.candspace_2026_12_10.ledger import overlay as shipped_overlay
    sample_name = sorted(built)[0]
    shipped = shipped_overlay(base, built[sample_name], eligible, weight=0.0)
    shipped_target = target_weights(shipped, profile)["long_short"].loc[dates]
    shipped_diff = float(np.nanmax(np.abs(shipped.to_numpy(dtype=float)
                                          - base.to_numpy(dtype=float)))) if base.size else 0.0
    shipped_identical = bool(np.array_equal(shipped_target.to_numpy(dtype=float),
                                            base_target.to_numpy(dtype=float), equal_nan=True))

    # (b) the arithmetic path: force w = 0 through normalize(), which is where a
    # rounding or mask difference would actually show up.
    rows = {}
    worst_value = 0.0
    worst_group_shift = 0
    for name, panel in built.items():
        mixed = overlay_algebra(base, panel, eligible, 0.0)
        value_diff = float(np.nanmax(np.abs(mixed.to_numpy(dtype=float)
                                            - base.to_numpy(dtype=float))))
        mixed_target = target_weights(mixed, profile)["long_short"].loc[dates]
        value_level_equal = bool(np.array_equal(mixed_target.to_numpy(dtype=float),
                                                base_target.to_numpy(dtype=float), equal_nan=True))
        left, _ = group_weights(base, profile.n_groups, profile.group_tie_policy)
        right, _ = group_weights(mixed, profile.n_groups, profile.group_tie_policy)
        shifted = 0
        for key in left:
            a, b = left[key].to_numpy(dtype=float), right[key].to_numpy(dtype=float)
            shifted += int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        rows[name] = {"max_abs_value_difference": value_diff,
                      "target_identical": value_level_equal,
                      "group_cells_shifted": shifted,
                      "mask_mismatch": int((np.isfinite(mixed.to_numpy(dtype=float))
                                            != np.isfinite(base.to_numpy(dtype=float))).sum())}
        worst_value = max(worst_value, value_diff)
        worst_group_shift += shifted
    report = {
        "rebalance_dates": int(len(dates)),
        "shipped_path": {"max_abs_value_difference": shipped_diff,
                         "target_identical": shipped_identical},
        "arithmetic_path": {"worst_max_abs_value_difference": worst_value,
                            "cells_with_shifted_group": worst_group_shift,
                            "panels": rows},
        "value_tolerance": VALUE_TOL,
        "grouping_tolerance": GROUPING_TOL,
    }
    report["passed"] = bool(shipped_diff == 0.0 and shipped_identical
                            and worst_value <= VALUE_TOL and worst_group_shift == 0
                            and all(row["mask_mismatch"] == 0 for row in rows.values()))
    return report


# --------------------------------------------------------------------------- #
# C5 active risk
# --------------------------------------------------------------------------- #
def _daily_returns(stage) -> pd.DataFrame:
    eligible = stage.eligible
    close = stage.context["close"].reindex(index=eligible.index, columns=eligible.columns)
    usable = eligible & np.isfinite(close) & (close > 0)
    previous = close.shift(1)
    good = usable & np.isfinite(previous) & (previous > 0)
    return (close / previous - 1.0).where(good)


def _sigma(history: pd.DataFrame, columns: list) -> np.ndarray:
    block = history[columns].to_numpy(dtype=float)
    cov = np.cov(block, rowvar=False, ddof=1) if block.shape[1] > 1 else np.array([[np.var(block)]])
    cov = np.atleast_2d(cov)
    return 0.5 * cov + 0.5 * np.diag(np.diag(cov))


def risk() -> dict:
    from factor_common.grouping import target_weights
    stage, base, built, profile, _ = assemble(common.H_MAIN, cache=16)
    eligible = stage.eligible
    columns = list(base.columns)
    returns = _daily_returns(stage)
    w_base = target_weights(base, profile)["long_short"]
    dates = common.rebalance_dates(w_base, profile)

    arms = {}
    for name, panel in built.items():
        overlay_target = target_weights(overlay_algebra(base, panel, eligible, common.REGISTRATION["overlay_weight"]),
                                        profile)["long_short"]
        replacement_target = target_weights(
            overlay_algebra(base, panel, eligible, 1.0), profile)["long_short"]
        arms[name] = {"overlay": overlay_target, "replacement": replacement_target}

    rows = {}
    for name, arm in arms.items():
        records = []
        excluded_coins = 0
        short_history = 0
        unmeasurable = []
        overlay_unmeasurable = []
        for date in dates:
            history = returns.loc[:date].iloc[:-1].tail(common.REGISTRATION["risk"]["return_window_days"])
            if len(history) < common.REGISTRATION["risk"]["return_window_days"]:
                short_history += 1
                records.append(None)
                continue
            row = {}
            for kind in ("overlay", "replacement"):
                target = arm[kind].loc[date]
                dw = (target - w_base.loc[date]).reindex(columns).to_numpy(dtype=float)
                dw = np.where(np.isfinite(dw), dw, 0.0)
                active = np.flatnonzero(np.abs(dw) > 0)
                if not len(active):
                    row[kind] = {"risk": 0.0, "l1": 0.0, "max_single": 0.0,
                                 "gross": float(np.nansum(np.abs(target.to_numpy(dtype=float)))),
                                 "net": float(np.nansum(target.to_numpy(dtype=float)))}
                    continue
                good = [columns[index] for index in active
                        if np.isfinite(history[columns[index]].to_numpy(dtype=float)).all()]
                excluded_coins += len(active) - len(good)
                if not good:
                    row[kind] = {"risk": None, "l1": float(np.abs(dw[active]).sum()),
                                 "max_single": 0.0,
                                 "gross": float(np.nansum(np.abs(target.to_numpy(dtype=float)))),
                                 "net": float(np.nansum(target.to_numpy(dtype=float)))}
                    continue
                sub = dw[[columns.index(coin) for coin in good]]
                sigma = _sigma(history, good)
                row[kind] = {
                    "risk": float(np.sqrt(max(sub @ sigma @ sub, 0.0))),
                    "l1": float(np.abs(dw[active]).sum()),
                    "max_single": float(np.abs(dw[active]).max()),
                    "gross": float(np.nansum(np.abs(target.to_numpy(dtype=float)))),
                    "net": float(np.nansum(target.to_numpy(dtype=float))),
                }
            if row["replacement"]["risk"] is None:
                # No active coin has a complete trailing history: the risk input does
                # not exist on this date. It is reported, never scored as a zero.
                unmeasurable.append(date.date().isoformat())
                records.append(None)
            elif row["overlay"]["risk"] is None:
                # The 10% tilt touched only coins without a complete history, so the
                # paired risk comparison is undefined here as well.
                overlay_unmeasurable.append(date.date().isoformat())
                records.append(None)
            else:
                records.append(row)

        usable = [record for record in records if record is not None]
        overlays = np.array([record["overlay"]["risk"] for record in usable])
        replacements = np.array([record["replacement"]["risk"] for record in usable])
        l1 = np.array([record["overlay"]["l1"] for record in usable])
        single = np.array([record["overlay"]["max_single"] for record in usable])
        gross = np.array([record["overlay"]["gross"] for record in usable])
        net = np.array([record["overlay"]["net"] for record in usable])
        dominated = (overlays <= replacements + 1e-15)
        rows[name] = {
            "dates_scored": int(len(usable)),
            "dates_short_history": int(short_history),
            "dates_unmeasurable_risk_input": int(len(unmeasurable)),
            "unmeasurable_dates": unmeasurable,
            "dates_unmeasurable_overlay": int(len(overlay_unmeasurable)),
            "overlay_unmeasurable_dates": overlay_unmeasurable,
            "excluded_coin_instances": int(excluded_coins),
            "overlay_risk": {"rms": float(np.sqrt(np.mean(overlays ** 2))),
                             "median": float(np.median(overlays)),
                             "p10": float(np.percentile(overlays, 10)),
                             "p90": float(np.percentile(overlays, 90))},
            "replacement_risk": {"rms": float(np.sqrt(np.mean(replacements ** 2))),
                                 "median": float(np.median(replacements))},
            "overlay_over_replacement_rms": float(np.sqrt(np.mean(overlays ** 2))
                                                  / max(np.sqrt(np.mean(replacements ** 2)), 1e-18)),
            "l1_median": float(np.median(l1)),
            "max_single_active_median": float(np.median(single)),
            "gross_median": float(np.median(gross)),
            "net_median": float(np.median(net)),
            "non_degenerate_share": float((overlays > 0).mean()),
            "replacement_non_degenerate_share": float((replacements > 0).mean()),
            "overlay_le_replacement_share": float(dominated.mean()),
        }

    report = {
        "window": list(common.WINDOW), "horizon": common.H_MAIN,
        "rebalance_dates": int(len(dates)),
        "risk_definition": common.REGISTRATION["risk"],
        "arms": rows,
        "band_note": (
            "The registered [0.80, 1.25] active-risk band is defined between two arms held at the "
            "same economic scale (overlay vs direct replacement at the same score weight). Here the "
            "overlay sits at 10% and the replacement at 100%, so the band does not apply; what is "
            "reported is the monotonicity check (overlay risk <= replacement risk) plus the "
            "per-arm dispersion needed to apply the band later."
        ),
    }
    report["passed"] = bool(all(row["non_degenerate_share"] >= 0.80
                                and row["overlay_le_replacement_share"] >= 0.80
                                and row["dates_scored"] >= 100 for row in rows.values()))

    # Amended rule (A2): the machinery is tested on the replacement arm, where an
    # active weight is non-zero by construction unless the candidate duplicates the
    # base; the overlay's reach becomes a planning quantity.
    replacement_share = min(row["replacement_non_degenerate_share"] for row in rows.values())
    overlay_share = [row["non_degenerate_share"] for row in rows.values()]
    violations = sum(1 for row in rows.values() if row["overlay_le_replacement_share"] < 1.0)
    report["machinery"] = {
        "replacement_non_degenerate_min": float(replacement_share),
        "replacement_non_degenerate_gate": 0.95,
        "monotonicity_violations": int(violations),
        "overlay_non_degenerate_min": float(min(overlay_share)),
        "overlay_non_degenerate_max": float(max(overlay_share)),
        "overlay_informative_dates_min": int(round(min(overlay_share) * min(row["dates_scored"] for row in rows.values()))),
        "overlay_informative_dates_max": int(round(max(overlay_share) * max(row["dates_scored"] for row in rows.values()))),
        "dates_scored": int(min(row["dates_scored"] for row in rows.values())),
        "dates_in_grid": int(len(dates)),
        "dates_with_unmeasurable_risk_input": int(max(row["dates_unmeasurable_risk_input"] for row in rows.values())),
        "unmeasurable_dates": max((row["unmeasurable_dates"] for row in rows.values()),
                                  key=len, default=[]),
        "warmup_note": (
            "A risk estimate needs 60 complete jointly-eligible daily returns before the signal "
            "date. Pre-2024 coin-days have no joint universe+quality eligibility, so the trailing "
            "window is only complete from 2024-03 onward: the first 8 rebalances (2024-01-25 .. "
            "2024-02-29) cannot be scored. Those dates stay in the ledger window and still trade; "
            "they are removed only from the risk denominator and reported by name."
        ),
        "dates_used_for_planning": "dates_scored (grid minus warmup)",
        "amended_passed": bool(replacement_share >= 0.95 and violations == 0
                               and all(row["dates_scored"] >= 100 for row in rows.values())),
    }
    return report


# --------------------------------------------------------------------------- #
# C6 cutoffs
# --------------------------------------------------------------------------- #
def cutoffs() -> dict:
    full_stage, full_base, full_built, _, _ = assemble(common.H_MAIN, cache=16)
    full = {"base": full_base, **full_built}
    entries = []
    for cutoff in common.CUTOFFS:
        cut_stage, cut_base, cut_built, _, _ = assemble(common.H_MAIN, cutoff=cutoff, cache=16)
        cut = {"base": cut_base, **cut_built}
        boundary = pd.Timestamp(cutoff)
        keep = full_stage.open.index <= boundary
        shared = [column for column in full_stage.open.columns if column in set(cut_stage.open.columns)]
        excluded = [column for column in full_stage.open.columns if column not in set(shared)]
        rows = {}
        for name, panel in full.items():
            left = panel.loc[keep, shared].to_numpy(dtype=float)
            right = cut[name].reindex(index=full_stage.open.index[keep], columns=shared).to_numpy(dtype=float)
            difference = np.abs(left - right)
            finite = np.isfinite(difference)
            rows[name] = {
                "max_abs_difference": float(np.nanmax(difference)) if finite.any() else 0.0,
                "mask_mismatch": int((np.isfinite(left) != np.isfinite(right)).sum()),
            }
        entries.append({"cutoff": cutoff, "dates_compared": int(keep.sum()),
                        "columns_compared": len(shared), "columns_excluded": excluded,
                        "panels": rows})
    clean = all(row["max_abs_difference"] <= common.TOLERANCE and row["mask_mismatch"] == 0
                for entry in entries for row in entry["panels"].values())
    return {"cutoffs": entries, "clean": bool(clean), "tolerance": common.TOLERANCE}


# --------------------------------------------------------------------------- #
# C7 static scan
# --------------------------------------------------------------------------- #
def static() -> dict:
    packages = (
        "Reinforcement_Learning/dfq_h5_preflight_2026_12_12",
        "Reinforcement_Learning/candspace_2026_12_10",
        "Reinforcement_Learning/candspace_sample_2026_12_10",
        "Reinforcement_Learning/dfq_v2",
    )
    scans = {package: reused_verify.static_scan(package=common.ROOT / package) for package in packages}
    return {"packages": scans, "clean": all(item["clean"] for item in scans.values()),
            "hits": [hit for item in scans.values() for hit in item["hits"]]}
