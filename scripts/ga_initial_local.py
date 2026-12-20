"""Execution of the frozen synthetic GA versus one-step blind local proposal study."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Genetic_Algorithm.cli import _tree
from scripts import ga_generation_increment as g

ga, ev, old = g.ga, g.ev, g.old
hash_tree = ga.expression_hash
DESIGN_SHA256 = "70f2fee087fb870186ac9fc9b3a449f7646e15c042e6d9736e05c30640c1c623"
DESIGN_DIR = "ga_initial_local_mechanism_audit_20261202T020012Z"
REAL_ARMS = ("A", "L")
ROUTES = ("initial", *REAL_ARMS)


def read_design(path):
    design = ga.read_verified_manifest(path)
    if (design["sha256"] != DESIGN_SHA256 or design["plan_sha256"] != ga.file_sha256(path.parent / "PLAN.md")
            or design["authorizes_execution"]):
        raise ValueError("original frozen design or PLAN differs")
    if design["frozen_source_inventory"] != {key: ga.file_sha256(ROOT / key)
                                             for key in design["frozen_source_inventory"]}:
        raise ValueError("prior GA engine differs from the frozen design")
    for name, digest in design["audit_artifacts_sha256"].items():
        if ga.file_sha256(path.parent / name) != digest:
            raise ValueError(f"changed preregistration input: {name}")
    return design


def config_for(seed, group):
    roots = tuple(_tree(row) for row in group["initial_trees"])
    if len(roots) != 6 or [hash_tree(tree) for tree in roots] != group["initial_ids"]:
        raise ValueError("invalid frozen initial expressions")
    cfg = replace(g.train_config(seed, legacy=False), initial_trees=roots)
    if not cfg.legal_variation or cfg.parent_block_rank or cfg.behavior_diversity or cfg.feedback_batch_size:
        raise ValueError("incompatible legacy search configuration")
    return cfg


def _select_roots(cfg, generation, slot):
    if not (1 <= generation < 5 and 0 <= slot < 4):
        raise ValueError("local proposal outside its scheduled slot")
    rng = np.random.default_rng([cfg.seed, 20261202, generation, slot, 917])
    roots = tuple(cfg.initial_trees[int(rng.integers(6))] for _ in range(2))
    return roots, rng


def blind_slot(cfg, generation, slot):
    roots, rng = _select_roots(cfg, generation, slot)
    detail = {}
    tree = ev._legal_variation(*roots, rng, cfg, Counter(), detail)
    return {"generation": generation, "slot": slot, "drawn_parents": list(map(hash_tree, roots)),
            "candidate_id": hash_tree(tree), "operation": detail["operation"]}


def run_arm(folder, data, cfg, arm, shared):
    root_ids = list(map(hash_tree, cfg.initial_trees))
    if arm == "A":
        # Support the far initial order while using the byte-frozen A path.
        with patch.object(old, "initial_ids", lambda: root_ids):
            return g.run_arm(folder, data, cfg, "A", shared, paired=True)
    if arm != "L":
        raise ValueError("unknown study arm")

    run_legacy_trainer = old.train_arm
    births = []
    pending = None

    def slot_coordinates(frame):
        if frame.f_code.co_name != "_search":
            raise RuntimeError("local parent adapter called outside the legacy generational loop")
        state = frame.f_locals
        queue_position = len(state["offspring"])
        return state["generation"], queue_position - state["immigrant_slots"], queue_position

    def select(_pool, _engine_rng, config, _parent_diagnostics=None):
        nonlocal pending
        coordinates = slot_coordinates(sys._getframe(2))  # choose_parent -> _search
        if pending is None:
            roots, rng = _select_roots(config, *coordinates[:2])
            pending = (coordinates, roots, rng, 0)
        existing, roots, rng, drawn = pending
        if existing != coordinates or drawn not in (0, 1):
            raise RuntimeError("unexpected number or location of frozen parent draws")
        tree = roots[drawn]
        pending = (existing, roots, rng, drawn + 1)
        return ev.Candidate(tree, hash_tree(tree), (0., 0., 0.))

    def variation(mother, donor, _engine_rng, config, statistics, detail, *, guidance=None):
        nonlocal pending
        coordinates = slot_coordinates(sys._getframe(2))  # legacy instrumentation -> _search
        if pending is None or guidance is not None:
            raise RuntimeError("unexpected feedback or missing frozen local parents")
        existing, roots, rng, drawn = pending
        if existing != coordinates or drawn != 2 or roots != (mother, donor):
            raise RuntimeError("local edit received unexpected parents")
        child = ev._legal_variation(mother, donor, rng, config, statistics, detail)
        generation, slot, queue_position = coordinates
        births.append({"generation": generation, "slot": slot, "channel": "genetic_child",
                       "ordinal": slot + 1, "queue_position": queue_position,
                       "drawn_parents": list(map(hash_tree, roots)), "candidate_id": hash_tree(child),
                       "operation": detail["operation"]})
        pending = None
        return child

    def train_with_local_parents(*args, **kwargs):
        # Called after the old harness installs its billing / common-stream observers.
        # The old trainer still records both actual parents and the ordinary lineage.
        with patch.object(ev, "_tournament", select), patch.object(ev, "_variation", variation):
            return run_legacy_trainer(*args, **kwargs)

    with patch.object(old, "initial_ids", lambda: root_ids), patch.object(old, "train_arm", train_with_local_parents):
        result = g.run_arm(folder, data, cfg, "B", shared, paired=True)
    if pending is not None or not births:
        raise RuntimeError("no completed local variation slots")
    if len(births) != len(result["lineage"]):
        raise RuntimeError("local proposal count differs from the engine lineage")
    for b, trace in zip(births, result["lineage"]):
        if (b["candidate_id"], b["operation"], b["generation"]) != (trace["child"], trace["operation"], trace["generation"]):
            raise RuntimeError("local proposal differs from the engine lineage")
        if set(trace["parents"]) - set(b["drawn_parents"]):
            raise RuntimeError("unexpected contributing parent in local child")
    channels = {"immigrant": 0, "genetic_child": 1, "random_fill": 2}
    result["proposals"] = sorted([*result["proposals"], *births],
                                 key=lambda p: (p["generation"], channels[p["channel"]], p["ordinal"]))
    result["billing"]["proposal_counts"]["local_child"] = len(births)
    old.write_lines(folder / "proposal_channels.jsonl", [dict(p, channel="local_child")
                    if p["channel"] == "genetic_child" else p for p in result["proposals"]])
    return result


def source_attribution(rows, nominee, cutoff):
    first_full = next((r for r in rows if r["strict"]), None)
    first_common = next((r for r in rows if r["new_strict"] and r["base_complete_at"] <= cutoff), None)
    selected = next((r for r in rows if r["candidate_id"] == nominee), None)
    if nominee is not None and selected is None:
        raise ValueError("frozen nominee missing from candidate evidence")
    return {"first_strict_full": first_full, "first_strict_at_common": first_common,
            "nominated_formula": selected}


def summarize_arm(result, rows, cutoff):
    nominee = result["nominee"]
    source = source_attribution(rows, nominee.expression_id if nominee else None, cutoff)
    return {**result["billing"], **source, "common_cutoff_hit": source["first_strict_at_common"] is not None,
            "full_path_hit": g.strict_at(rows, g.TRAIN_CAP),
            "first_evaluations_by_source": dict(Counter(r["source"] for r in rows)),
            "initial_proxy_count": sum(r["initial"] and r["proxy"] for r in rows)}


def frozen_pair(folder, data, cfg, group, seed):
    shared = {}
    results = {arm: run_arm(folder / arm, replace(data, fitness_diagnostics={}, selection_evidence={},
                           baseline_evidence={}), cfg, arm, shared) for arm in REAL_ARMS}
    a, l = (results[arm] for arm in REAL_ARMS)
    pairing = g.verify_donor_draws(a["proposals"], l["proposals"])
    initial_a, initial_l = g.initial_candidates(a), g.initial_candidates(l)
    if initial_a != initial_l or a["initial_selection"] != l["initial_selection"]:
        raise RuntimeError("shared generation-zero qualification or elite pool differs")
    initial_cost, local_initial_cost = (r["billing"]["initial_standalone_T_calls"] for r in (a, l))
    if initial_cost != local_initial_cost:
        raise RuntimeError("generation-zero independent charges differ")
    nominees = {"initial": g.nominate(initial_a), "A": a["nominee"], "L": l["nominee"]}
    path = ga.write_artifact(folder / "T_frozen.json", old.clean({
        "group": group, "seed": seed, "world": data.fingerprint,
        "initial_candidates": list(map(asdict, initial_a)),
        "nominees": {arm: asdict(c) if c else None for arm, c in nominees.items()},
    }), immutable=True)
    return results, nominees, path, initial_cost, pairing


def evaluate_pair(folder, data, cfg, group, seed, design):
    results, nominees, freeze, initial_cost, pairing = frozen_pair(folder, data, cfg, group, seed)
    truth = design["truth"]
    panel = ga.truth_panel(seed + truth["benchmark_seed_offset"], data)
    cutoff = min(r["billing"]["standalone_T_calls"] for r in results.values())
    arms, evidence = {}, {}
    for arm, result in results.items():
        rows = g.behavior_rows(result, panel, _tree(truth["ast"]))
        if arm == "L":
            for row in rows:
                if row["source"] == "genetic_child":
                    row["source"] = "local_child"
        old.write_lines(folder / arm / "discovery.jsonl", rows)
        arms[arm] = summarize_arm(result, rows, cutoff)
        evidence[arm] = {r["candidate_id"]: r for r in rows}
    pv = g.phase_eval(freeze, nominees, seed, "weak", cfg)
    ga.write_artifact(folder / "PV.json", old.clean(pv), immutable=True)
    stages = {}
    for label, nominee in nominees.items():
        outcome = pv["per_arm"][label]
        row = evidence["A" if label == "initial" else label].get(nominee.expression_id, {}) if nominee else {}
        accepted = bool(outcome and outcome["accepted"])
        stages[label] = {"nominee": nominee.expression_id if nominee else None, "source": row.get("source"),
                         "strict_nomination": bool(row.get("strict")), "proxy_nomination": bool(row.get("proxy")),
                         "P_pass": bool(outcome and outcome["promotion"]["passed"]), "PV_pass": accepted,
                         "strict_PV": accepted and bool(row.get("strict")),
                         "proxy_PV": accepted and bool(row.get("proxy"))}
    return {"arms": arms, "common_call_cutoff": cutoff, "initial_standalone_T": initial_cost,
            "initial_reference_additional_T": 0, "paired_draws": pairing,
            "T_freeze_sha256": pv["freeze_sha256"], "routes": stages}


def run_world(destination, group, seed, design):
    folder = destination / f"{group['name']}_{seed}"
    folder.mkdir()
    row = {"group": group["name"], "seed": seed, "status": "incomplete"}
    try:
        cfg = config_for(seed, group)
        data = old.world(seed, "weak", ga.pilot.TRAIN, old.DEFAULT_STRENGTH)
        row.update(evaluate_pair(folder, data, cfg, group["name"], seed, design), status="complete")
    except Exception as exc:
        row.update(error=repr(exc), traceback=traceback.format_exc())
    row["T_charges"] = {}
    for arm in REAL_ARMS:
        path = folder / arm / "account_calls.jsonl"
        calls = g.lines(path) if path.exists() else []
        row["T_charges"][arm] = {"independent": len(calls), "actual": sum(not c["reused_from_A"] for c in calls)}
    path = folder / "PV_calls.jsonl"
    row["PV_charges"] = dict(Counter(c["phase"] for c in g.lines(path))) if path.exists() else {}
    ga.write_artifact(folder / "receipt.json", old.clean(row), immutable=True)
    return row


def batch(folder, design, jobs):
    items = [(group, seed) for group in design["groups"]
             for seed in range(group["inclusive_seeds"][0], group["inclusive_seeds"][1] + 1)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [pool.submit(run_world, folder, group, seed, design) for group, seed in items]
        for future in as_completed(work):
            row = future.result()
            rows.append(row)
            print(f"{len(rows)}/{len(items)} {row['group']} {row['seed']} {row['status']}", flush=True)
    rows.sort(key=lambda r: (r["group"],r["seed"]))
    aggregate = summarize_batch(folder, design, rows)
    if aggregate["complete"] != len(items):
        raise RuntimeError("incomplete pairs retained without retry")


def table_row(row):
    fields = {k: row.get(k) for k in ("group", "seed", "status", "common_call_cutoff",
                                      "initial_standalone_T", "initial_reference_additional_T", "T_freeze_sha256")}
    for arm in REAL_ARMS:
        entry = row.get("arms", {}).get(arm, {})
        bill = row["T_charges"][arm]
        first = entry.get("first_strict_at_common") or {}
        full = entry.get("first_strict_full") or {}
        fields.update({arm + "_independent_T": bill["independent"], arm + "_actual_T": bill["actual"],
                       arm + "_common_first_id": first.get("candidate_id"), arm + "_common_source": first.get("source"),
                       arm + "_full_first_id": full.get("candidate_id"), arm + "_full_source": full.get("source")})
    for route in ROUTES:
        for key in ("nominee", "source", "strict_nomination", "proxy_nomination", "P_pass", "PV_pass", "strict_PV", "proxy_PV"):
            fields[route+"_"+key] = row.get("routes", {}).get(route, {}).get(key)
    fields.update(P_actual=row["PV_charges"].get("P", 0), V_actual=row["PV_charges"].get("V", 0))
    return fields


def summarize_batch(folder, design, rows):
    valid = all(r["status"] == "complete" for r in rows) and len(rows) == design["budget"]["formal_worlds"]
    groups = {}
    for group in design["groups"]:
        name = group["name"]
        cohort = [r for r in rows if r["group"] == name]
        complete = [r for r in cohort if r["status"] == "complete"]
        old.write_lines(folder / f"{name}_worlds.jsonl", cohort)
        flat = list(map(table_row, cohort))
        with (folder / f"{name}_worlds.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        counts = {arm: {kind: sum(r["T_charges"][arm][kind] for r in cohort)
                        for kind in ("independent","actual")} for arm in REAL_ARMS}
        comparison = ga.stats.paired_summary([(r["arms"]["L"]["common_cutoff_hit"], r["arms"]["A"]["common_cutoff_hit"])
                                               for r in complete])
        stages = {f"{metric}_A_minus_L": ga.stats.paired_summary(
                      [(r["routes"]["L"][metric], r["routes"]["A"][metric]) for r in complete])
                  for metric in ("strict_PV", "PV_pass")}
        route_totals = {route: {metric: sum(r["routes"][route][metric] for r in complete)
                          for metric in ("strict_nomination", "proxy_nomination", "P_pass", "strict_PV", "proxy_PV", "PV_pass")}
                        for route in ROUTES}
        phase = {kind: sum(r["PV_charges"].get(kind, 0) for r in cohort) for kind in ("P","V")}
        groups[name] = {"complete": len(complete), "strict_generation_A_minus_L": comparison,
                        "T": counts, "PV": phase, "routes": route_totals, **stages}
    total_t = sum(r["T_charges"][arm]["actual"] for r in rows for arm in REAL_ARMS)
    total_pv = sum(sum(r["PV_charges"].values()) for r in rows)
    limits = design["budget"]
    if not (total_t <= limits["T_cap"] and total_pv <= limits["PV_cap"]
            and total_t+total_pv <= limits["total_actual_cap"]):
        raise RuntimeError("global physical cap violated")
    near = groups["near"]
    primary = near["strict_generation_A_minus_L"]
    spec = design["statistics"]
    generation = bool(valid and primary["difference"] >= spec["minimum_observed_difference"]
                      and primary["mcnemar_p"] < spec["exact_McNemar_two_sided_alpha"])
    cost = spec["further_cost_adjusted_budget_screen"]
    postcost = bool(generation and
        near["routes"]["A"]["strict_PV"] - near["routes"]["L"]["strict_PV"] >= cost["near_strict_PV_net_additional_worlds"]
        and near["PV_pass_A_minus_L"]["difference"] >= 0)
    local = spec["local_sufficiency"]
    result = {"design_sha256": design["sha256"], "groups": groups, "actual_T": total_t, "actual_PV": total_pv,
              "complete": sum(n["complete"] for n in groups.values()), "failed": [r for r in rows if r["status"] != "complete"],
              "near_generation_gate": generation, "near_cost_budget_gate": postcost,
              "near_local_sufficiency": bool(valid and primary["arms"]["old"]["events"] >= local["near_L_hits_at_least"]
                                             and primary["ci95"][1] < local["upper_delta_strictly_below"])}
    ga.write_artifact(folder / "summary.json", old.clean(result), immutable=True)
    return result


def execution_payload(folder, design_path):
    design = read_design(design_path)
    gate = json.loads((folder / "precheck.json").read_text())
    if not gate["passed"] or gate["counterexamples"] or gate["design_manifest_sha256"] != design["sha256"]:
        raise ValueError("frozen label-free behavior gate did not pass")
    used_files = ("precheck.py", "precheck.json", "far_panel_checks.csv", "syntax_catalog.json",
                  "development_checks.json", "tests.log")
    dev = ga.read_verified_manifest(folder / "development_checks.json")
    if not dev["passed"] or dev["new_account_calls"] != 0 or dev["formal_pairs_executed"] != 0:
        raise ValueError("zero-account development gate did not pass")
    sources = {**design["frozen_source_inventory"]}
    for name in ("scripts/ga_initial_local.py", "tests/genetic_algorithm/test_initial_local.py"):
        sources[name] = ga.file_sha256(ROOT / name)
    return {"protocol": "ga_initial_local_execution_v1", "original_design_manifest_sha256": design["sha256"],
            "original_design_file_sha256": ga.file_sha256(design_path), "jobs": 3,
            "attestations": {name: ga.file_sha256(folder / name) for name in used_files},
            "sources": sources, "budget": design["budget"]}


def verify_execution(path, design_path):
    sealed = ga.read_verified_manifest(path)
    expected = execution_payload(path.parent, design_path)
    if any(sealed.get(key) != value for key, value in expected.items()):
        raise ValueError("execution manifest or dependencies changed")
    return sealed, read_design(design_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "verify", "formal", "formal-worker"))
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--execution", required=True, type=Path)
    parser.add_argument("--approved-execution-sha256")
    args = parser.parse_args()
    execution, design_path = args.execution.resolve(), args.design.resolve()
    if args.mode == "seal":
        ga.write_artifact(execution, {**execution_payload(execution.parent, design_path),
                                    "sealed_utc": datetime.now(timezone.utc).isoformat()}, immutable=True)
        print(ga.read_verified_manifest(execution)["sha256"])
        return
    sealed, design = verify_execution(execution, design_path)
    if args.mode == "verify":
        print(sealed["sha256"])
        return
    if args.approved_execution_sha256 != sealed["sha256"]:
        raise ValueError("formal run requires separate approval of the execution SHA-256")
    destination = execution.parent / "formal"
    runtime = destination / "runtime"
    if args.mode == "formal":
        destination.mkdir(exist_ok=False)
        for name, digest in sealed["sources"].items():
            target = runtime / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            if ga.file_sha256(target) != digest:
                raise RuntimeError(f"source changed while copying: {name}")
            target.chmod(0o444)
        env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        subprocess.run([sys.executable, "-B", "-u", str(runtime / "scripts/ga_initial_local.py"), "formal-worker",
                        "--design", str(design_path), "--execution", str(execution),
                        "--approved-execution-sha256", sealed["sha256"]], cwd=runtime, env=env, check=True)
    else:
        if ROOT != runtime:
            raise RuntimeError("formal worker must use the private frozen runtime")
        with (destination / "worker.started").open("x") as file:
            file.write(sealed["sha256"] + "\n")
        batch(destination, design, sealed["jobs"])


if __name__ == "__main__":
    main()
