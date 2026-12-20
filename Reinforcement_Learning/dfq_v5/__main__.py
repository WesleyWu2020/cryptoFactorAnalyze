"""CLI: ``python -m Reinforcement_Learning.dfq_v5 <command>``.

Commands
--------
``prereg``  freeze the Block-0 registration (refuse to overwrite without --force)
``block0``  replay the four folds under every registered estimator
``perm``    permutation drift of the baseline weights
``verify``  static scan, cutoff rebuild and label-independence of the ledger
``gate``    read the produced summaries and decide S0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import (baseline, common, fixed_set, gate, matched, permute, prereg, recheck,
               replay, verify)

STEPS = replay.STEPS


def _variant() -> dict:
    return common.load(common.V3 / "variant.json")


def _seeds(variant: dict) -> tuple:
    return tuple(variant["seeds"])


def cmd_prereg(args) -> dict:
    body = prereg.write(common.RUNS, force=args.force)
    print(f"prereg digest {body['digest']}")
    return body


def cmd_block0(args) -> dict:
    variant = _variant()
    steps = tuple(args.steps) if args.steps else STEPS
    estimators = tuple(args.estimators) if args.estimators else baseline.ESTIMATORS
    out = common.RUNS / "block0"
    summary = replay.execute(variant, common.DATA, common.V3, out, seeds=_seeds(variant),
                             estimators=estimators, steps=steps, force=args.force)
    for key, entry in summary["comparisons"].items():
        run = entry["primary_5d"]
        print(f"{key:34s} {run['mean_bp']:+.4f} bp/day "
              f"[{run['block_low_bp']:+.4f}, {run['block_high_bp']:+.4f}] SE {run['se_bp']:.4f}")
    return summary


def cmd_perm(args) -> dict:
    variant = _variant()
    estimators = tuple(args.estimators) if args.estimators else baseline.ESTIMATORS
    out = common.RUNS / "perm_drift"
    out.mkdir(parents=True, exist_ok=True)
    records = [permute.run_fold(variant, common.DATA, common.V3, fold, out,
                                seeds=_seeds(variant), estimators=estimators, force=args.force)
               for fold in range(4)]
    summary = permute.summarise(records, estimators=estimators)
    common.dump(out / "summary.json", common.seal({"perm_drift": summary}))
    for name, entry in summary["estimators"].items():
        print(f"{name:12s} draws={entry['draws']} mean={entry['mean_bp']:+.4f} "
              f"sd={entry['sd_bp']:.4f} abs_max={entry['abs_max_bp']:.4f} bp/day")
    return summary


def cmd_verify(args) -> dict:
    out = common.AUDITS / "verify"
    out.mkdir(parents=True, exist_ok=True)
    static = verify.static_scan()
    common.dump(out / "static.json", static)
    print(f"static scan: {len(static['scanned'])} files, {len(static['findings'])} findings")

    variant = _variant()
    cutoffs = args.cutoffs or ["2024-02-29", "2024-03-15"]
    cutoff = verify.cutoff_check(variant, common.DATA, args.fold, cutoffs)
    common.dump(out / f"cutoff_fold{args.fold}.json", cutoff)
    for label, row in cutoff["cutoffs"].items():
        print(f"cutoff {label}: agreement {row['agreement']['max_abs_diff']:.3e} "
              f"movement {row['movement_vs_full_fit']['max_abs_diff']:.3e} "
              f"power={row['has_power']}")

    from ..dfq_v2 import grammar2, windows
    fit, score = windows.fold_windows(variant)[args.fold]
    stage = windows.stage_for(variant, common.DATA, "score", score, cache=16)
    grammar = grammar2.make_grammar(variant)
    members = replay.step0(common.V3, args.fold, _seeds(variant))
    labels = verify.label_check(stage, members, grammar, out)
    common.dump(out / f"labels_fold{args.fold}.json", labels)
    print(f"label independence: {labels['verdict']}")
    payload = {"static": {"clean": static["clean"], "findings": len(static["findings"])},
               "cutoff": cutoff, "labels": labels}
    common.dump(out / "verify.json", common.seal(payload))
    return payload


def cmd_gate(args) -> dict:
    """Decide S0 from what is on disk. No number is recomputed here."""
    block0 = common.load(common.RUNS / "block0" / "summary.json")["block0"]
    drift = common.load(common.RUNS / "perm_drift" / "summary.json")["perm_drift"]
    primary_arm = "dfq1024_delivered-baseline"
    reference = block0["comparisons"].get(primary_arm)
    if reference is None:
        raise SystemExit("block0 summary is missing the registered primary comparison")
    delivered = reference["primary_5d"]["mean_bp"]
    rows = {}
    for name in baseline.GATE_ORDER:
        key = f"dfq1024_{name}-baseline"
        candidate = block0["comparisons"].get(key)
        if candidate is None:
            rows[name] = {"error": f"missing comparison {key}"}
            continue
        move = abs(candidate["primary_5d"]["mean_bp"] - delivered)
        sd = (drift["estimators"].get(name) or {}).get("sd_bp")
        rows[name] = {"condition_a_sd_bp": sd, "condition_b_move_bp": move,
                      "a_pass": sd is not None and sd <= 5.0,
                      "b_pass": move <= 0.5,
                      "pass": bool(sd is not None and sd <= 5.0 and move <= 0.5),
                      "mean_bp": candidate["primary_5d"]["mean_bp"]}
    chosen = next((n for n in baseline.GATE_ORDER if rows.get(n, {}).get("pass")), None)
    payload = {"primary_arm": primary_arm, "delivered_mean_bp": delivered,
               "thresholds": {"sd_bp": 5.0, "move_bp": 0.5},
               "rows": rows, "chosen": chosen,
               "S0": "passed" if chosen else "failed"}
    common.dump(common.RUNS / "gate.json", common.seal({"gate": payload}))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def cmd_gate2(args) -> dict:
    """The v2 gate: does the paired increment survive a redraw of the anchors?"""
    block0 = common.load(common.RUNS / "block0" / "summary.json")["block0"]
    root = common.RUNS / "perm_drift"
    records = [common.load(root / f"fold{fold}.json") for fold in range(4)]
    payload = gate.evaluate(records, block0, arm=args.arm)
    common.dump(common.RUNS / "gate_v2.json", common.seal({"gate_v2": payload}))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def cmd_block1(args) -> dict:
    """Admission under the v2 rule. Reads no label, runs no backtest.

    Writes into this round's own directory: the v1 verdict at
    ``runs/dfq_v5_2026-12-10/block1_decision.json`` is history and is not touched.
    """
    pairs = [pair for cand in fixed_set.PROBED for pair in cand.redundancy_pairs]
    field = fixed_set.measure_collinearity(pairs, start=args.start, end=args.end)
    result = fixed_set.audit_all(field_measured=field)
    out = recheck.RECHECK_RUNS
    common.dump(out / "fixed_set_v2.json", common.seal({"fixed_set_v2": result}))
    decision = fixed_set.decision_block1(result)
    common.dump(out / "block1_decision_v2.json", common.seal({"block1_v2": decision}))
    print(f"corpus: {result['corpus']}")
    for key, rho in (result["measured_fields"] or {}).items():
        print(f"  field collinearity {key:60s} rho={rho:+.4f} (hint only)")
    for row in result["probed"]:
        c = row["candidate"]
        print(f"  {c['name']:44s} {row['verdict']:7s} {row['reason']}")
    print(f"K = {result['K']}  admitted={len(result['admitted'])}  "
          f"runnable={len(decision['returns_runnable'])}")
    return {"fixed_set_v2": result, "decision": decision}


def cmd_recheck(args) -> dict:
    """Rebuild H-A without labels and decide whether a return read is warranted."""
    out = recheck.RECHECK_RUNS
    if not (out / "design.json").is_file():
        recheck.freeze_design(out)

    variant = _variant()
    panels = recheck.build_all(variant, common.DATA)
    pooled = recheck.pool(panels)
    dates = list(pooled["gated"].index)

    neighbour_cmp = recheck.compare(pooled, pooled, dates, label="gated_vs_neighbour")
    self_cmp = recheck.compare(pooled, None, dates, label="gated_vs_ungated")
    correlation = fixed_set.measure_factor_collinearity(
        pooled["gated"], pooled["neighbour"],
        start=pooled["window"][0], end=pooled["window"][1])
    attribution = recheck.attribute(pooled, dates)
    inside = recheck.triggered_only(pooled, dates)
    decision = recheck.gate_decision(neighbour_cmp, self_cmp, correlation)
    power = recheck.plan_power(dates)

    payload = {
        "candidate": recheck.CANDIDATE, "neighbour": recheck.NEIGHBOUR,
        "windows": [p["window"] for p in panels],
        "neighbour_source": pooled["neighbour_source"],
        "diagnostics": [recheck.diagnostics(p) for p in panels],
        "fringe": [recheck.fringe(p, list(p["gated"].index)) for p in panels],
        "comparisons": {"neighbour": neighbour_cmp, "ungated": self_cmp},
        "correlation": correlation,
        "attribution": attribution,
        "triggered_only": inside,
        "gate": decision,
        "power": power,
        "labels_read": 0,
    }
    common.dump(out / "recheck.json", common.seal({"recheck": payload}))
    for row in (neighbour_cmp, self_cmp):
        print(f"{row['label']:22s} rho={row['rho_mean']:+.4f} "
              f"turnover g1/g5 = {row['turnover_g1_median']:.3f}/{row['turnover_g5_median']:.3f} "
              f"hits {row['hit_fraction']:.3f} "
              f"(early {row['hit_fraction_early']:.3f}, late {row['hit_fraction_late']:.3f})")
    print(f"inside the gate: rho={inside['rho_mean']:+.4f} over {inside['days']} days")
    print(f"gate: {decision['verdict']} — {decision['reason']}")
    return payload



def cmd_recheck_cutoff(args) -> dict:
    """Static scan plus a truncated rebuild of the H-A panels at two cutoffs."""
    out = recheck.RECHECK_RUNS
    static = verify.static_scan()
    common.dump(out / "static.json", static)
    cutoff = recheck.cutoff_check(_variant(), common.DATA, args.cutoffs)
    common.dump(out / "cutoff.json", common.seal({"cutoff": cutoff}))
    print(f"static: {len(static['scanned'])} files, {len(static['findings'])} findings, "
          f"clean={static['clean']}")
    for label, folds in cutoff["cutoffs"].items():
        for row in folds:
            if "clean" not in row:
                print(f"  cutoff {label} fold{row['fold']}: skipped ({row['skipped']})")
                continue
            worst = max((c["max_abs_diff"] or 0.0) for c in row["checks"].values())
            print(f"  cutoff {label} fold{row['fold']}: clean={row['clean']} "
                  f"power={row['has_power']} max_abs_diff={worst:.2e} "
                  f"days={next(iter(row['checks'].values()))['days']}")
    print(f"cutoff clean={cutoff['clean']} powered={cutoff['powered']}")
    return {"static": static, "cutoff": cutoff}


def cmd_recheck_random(args) -> dict:
    """The mechanical control: the same book with a same-sized random half-gate."""
    out = recheck.RECHECK_RUNS
    variant = _variant()
    panels = recheck.build_all(variant, common.DATA)
    pooled = recheck.pool(panels)
    dates = list(pooled["gated"].index)
    control = recheck.random_gate_control(pooled, dates, seed=args.seed)
    gated = recheck.compare(pooled, None, dates, label="gated_vs_ungated")
    neighbour = recheck.compare(pooled, pooled, dates, label="gated_vs_neighbour")
    # The decisive one: same restriction size, same tie block, only the amplitude
    # criterion differs. If this is near zero, the gate selected nothing that a
    # coin flip on the same day would not have selected.
    random_panel = dict(pooled)
    random_panel["neighbour"] = recheck._random_panel(pooled, dates, seed=args.seed)
    versus_random = recheck.compare(pooled, random_panel, dates, label="gated_vs_random")
    keep = ("label", "days_scored", "comparable_days", "rho_mean", "turnover_g1_median",
            "turnover_g5_median", "name_replacement_g1_median", "name_replacement_g5_median",
            "hit_fraction", "hit_fraction_early", "hit_fraction_late",
            "trigger_fraction", "median_triggered_names")
    payload = {
        "seed": args.seed,
        "random_gate": {k: control[k] for k in keep},
        "gated_vs_ungated": {k: gated[k] for k in keep if k in gated},
        "gated_vs_neighbour": {k: neighbour[k] for k in keep if k in neighbour},
        "gated_vs_random": {k: versus_random[k] for k in keep if k in versus_random},
        "mechanical_vs_ungated": recheck.mechanical_share(gated, control),
        "mechanical_vs_neighbour": recheck.mechanical_share(neighbour, control),
    }
    common.dump(out / "random_gate.json", common.seal({"random_gate_control": payload}))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def cmd_recheck_diagnose(args) -> dict:
    """Everything needed to say whether the holdings change is the gate or the sort."""
    out = recheck.RECHECK_RUNS
    variant = _variant()
    panels = recheck.build_all(variant, common.DATA)
    pooled = recheck.pool(panels)
    dates = list(pooled["gated"].index)
    payload = {
        "tie_order_invariance": recheck.tie_order_invariance(pooled, dates, seed=args.seed),
        "neutral_weight_share": recheck.neutral_weight_share(pooled, dates),
        "holdings_stability": recheck.holdings_stability(pooled, dates, seed=args.seed),
        "listing": [recheck.listing_effect(p) for p in panels],
        "attribution": recheck.attribute(pooled, dates),
        "power_budget": recheck.power_budget(dates),
        "power_budget_conservative": recheck.power_budget(
            dates, sigma_override=max(
                (recheck.power_budget(dates)["sigma_range_bp"] or [0.0])[1:] or [0.0])),
    }
    common.dump(out / "diagnose.json", common.seal({"diagnose": payload}))
    # Same budget on its own, so the two day-count tables in the write-ups have one
    # artefact behind them instead of being recomputed by hand.
    common.dump(out / "power_budget.json",
                common.seal({"power_budget": payload["power_budget"],
                             "labels_read": 0}))
    print(json.dumps(payload["tie_order_invariance"], ensure_ascii=False))
    print(json.dumps(payload["holdings_stability"], ensure_ascii=False, indent=1))
    print(json.dumps(payload["neutral_weight_share"], ensure_ascii=False))
    return payload


def cmd_matched(args) -> dict:
    """Round 3: regroup on the common PIT pool, then match count *and* persistence."""
    out = matched.MATCHED_RUNS
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "design_round3.json").is_file():
        matched.freeze_design(out)
    payload = matched.run(_variant(), common.DATA, n_paths=args.paths,
                          seed_base=args.seed)
    common.dump(out / "matched.json", common.seal({"matched": payload}))
    books = payload["books"]
    print(f"common pool: {payload['common_pool']['days']} days, "
          f"median {payload['common_pool']['median_names']:.0f} names, "
          f"frozen definition intact at {payload['common_pool']['frozen_definition_intact']:.2e}")
    for key in ("real_vs_ungated", "real_vs_neighbour", "iid_vs_ungated"):
        b = books[key]
        print(f"{key:20s} rho-free  g1/g5 = {b['turnover_g1_median']:.3f}/"
              f"{b['turnover_g5_median']:.3f}  "
              f"early/late g5 = {b['turnover_g5_median_early']:.3f}/"
              f"{b['turnover_g5_median_late']:.3f}  hits {b['hit_fraction']:.3f}")
    dist = payload["gate"]["distribution"]
    print(f"matched random: {dist['paths']} paths  g5 p05/p50/p95 = "
          f"{dist['g5_median_p05']:.3f}/{dist['g5_median_p50']:.3f}/{dist['g5_median_p95']:.3f}")
    print(f"attempts {payload['matched']['attempts']}  failures {payload['matched']['failures']}")
    print(f"gate: {payload['gate']['verdict']} — {payload['gate']['reason']}")
    return payload


def cmd_matched_cutoff(args) -> dict:
    """Static scan plus the common-pool look-ahead rebuild at several cutoffs."""
    out = matched.MATCHED_RUNS
    out.mkdir(parents=True, exist_ok=True)
    static = verify.static_scan()
    common.dump(out / "static.json", static)
    cutoff = matched.cutoff_check(_variant(), common.DATA, args.cutoffs)
    common.dump(out / "cutoff.json", common.seal({"cutoff_common_pool": cutoff}))
    print(f"static: {len(static['scanned'])} files, {len(static['findings'])} findings, "
          f"clean={static['clean']}")
    for label, folds in cutoff["cutoffs"].items():
        for row in folds:
            if "clean" not in row:
                print(f"  cutoff {label} fold{row['fold']}: skipped ({row['skipped']})")
                continue
            worst = max((c.get("max_abs_diff") or 0.0) for c in row["checks"].values())
            print(f"  cutoff {label} fold{row['fold']}: clean={row['clean']} "
                  f"power={row['has_power']} max_abs_diff={worst:.2e}")
    print(f"cutoff clean={cutoff['clean']} powered={cutoff['powered']}")
    return {"static": static, "cutoff": cutoff}


def cmd_matched_power(args) -> dict:
    """Only run after the label-free gate passes: block-bootstrap planning."""
    out = matched.MATCHED_RUNS
    out.mkdir(parents=True, exist_ok=True)
    payload = matched.power_plan(draws=args.draws)
    common.dump(out / "power.json", common.seal({"power": payload,
                                                 "labels_read": 0}))
    for key, row in payload["rows"].items():
        print(f"{key:20s} SE {row['se_bp']:.3f}  MDE {row['mde_bp_80']:.3f}  "
              f"q1 {row['q1_power_vs_zero_at_true']:.3f}  "
              f"days@MDE2 {row['days_for_mde_2']:.0f}")
    print(f"paired days available in the archives: {payload['days_available']}")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="Reinforcement_Learning.dfq_v5")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prereg")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prereg)

    p = sub.add_parser("block0")
    p.add_argument("--steps", type=int, nargs="*")
    p.add_argument("--estimators", nargs="*")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_block0)

    p = sub.add_parser("perm")
    p.add_argument("--estimators", nargs="*")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_perm)

    p = sub.add_parser("verify")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--cutoffs", nargs="*")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("gate")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("gate2")
    p.add_argument("--arm", default="dfq1024")
    p.set_defaults(func=cmd_gate2)

    p = sub.add_parser("block1")
    p.add_argument("--start", default="2024-04-01")
    p.add_argument("--end", default="2024-11-30")
    p.set_defaults(func=cmd_block1)

    p = sub.add_parser("recheck")
    p.set_defaults(func=cmd_recheck)

    p = sub.add_parser("recheck-cutoff")
    p.add_argument("--cutoffs", nargs="*",
                   default=["2024-06-15", "2024-09-15", "2024-11-15"])
    p.set_defaults(func=cmd_recheck_cutoff)

    p = sub.add_parser("recheck-random")
    p.add_argument("--seed", type=int, default=20261210)
    p.set_defaults(func=cmd_recheck_random)

    p = sub.add_parser("recheck-diagnose")
    p.add_argument("--seed", type=int, default=20261210)
    p.set_defaults(func=cmd_recheck_diagnose)

    p = sub.add_parser("matched")
    p.add_argument("--paths", type=int, default=matched.N_PATHS)
    p.add_argument("--seed", type=int, default=matched.SEED_BASE)
    p.set_defaults(func=cmd_matched)

    p = sub.add_parser("matched-cutoff")
    p.add_argument("--cutoffs", nargs="*",
                   default=["2024-06-15", "2024-09-15", "2024-11-15"])
    p.set_defaults(func=cmd_matched_cutoff)

    p = sub.add_parser("matched-power")
    p.add_argument("--draws", type=int, default=2000)
    p.set_defaults(func=cmd_matched_power)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
