"""Synthetic GA proposal ablation. The production search and selectors are reused."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Genetic_Algorithm.cli import _tree
from Genetic_Algorithm.frozen_preparation import frame_bytes_digest
from Genetic_Algorithm.runtime_snapshot import _inventory
from Genetic_Algorithm.search_budget import current_budget
from scripts import ga_final_nomination as ga

old, ev, cf = ga.old, ga.ev, ga.cf
PORT = ROOT / "reports/portfolio"
HISTORICAL = "ga_final_nomination_20261127T054328Z"
AUDIT = "ga_elite_retention_audit_20261201T110534Z"
LEGACY_REPLAY_DIR = "ga_generation_increment_20261201T122942Z"
STREAMS = {"immigrant": 1, "random_fill": 2, "random_child_slot": 3}
TRAIN_CAP = 64
PV_CAP = 9
EFFECT = 0.10
ALPHA = 0.05
DEVELOPMENT = (("weak", 46400), ("flash", 46401), ("null", 46402))
FORMAL = (("weak", 47000, 47159), ("flash", 47200, 47223), ("null", 47300, 47323))
LEGACY_SEED = 45101
TRUTH = {"min_days": 150, "strict_rank": .97, "proxy_rank": .30, "benchmark_seed_offset": 10_000_000}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def nominate(pool):
    return min(pool, key=ev._cost_key, default=None)


def capacity_audit(port):
    cases = json.loads((port / AUDIT / "evidence.json").read_text())["cases"]
    result = []
    for case in cases:
        seed, strict = case["seed"], case["candidate_id"]
        path = port.parent.parent / case["sources"]["candidates"].split(":")[0]
        raw = {row["candidate_id"]: row for row in lines(path)}
        last = case["trajectory"][-1]
        final = {key for key, row in raw.items() if row["retained_eligible"]}
        assert final == set(last["elite_retained"]) and len(final) == 4
        eligible = set(last["qualified_pre_capacity"])
        assert last["similarity_rejections"] == 0 and final <= eligible and len(eligible) <= 8
        pool = {}
        for key in sorted(eligible):
            record = raw[key]["diagnostics"]
            assert record["training_parameter_stability"]["admission_status"] == "passed" and not record["reasons"]
            tree = _tree(raw[key]["ast"])
            assert ga.expression_hash(tree) == key
            pool[key] = ev.Candidate(tree, key, tuple(record["score"]), True, (), record["direction"])
        at4 = nominate(pool[key] for key in final).expression_id
        at8 = nominate(pool.values()).expression_id
        result.append({"seed": seed, "generation": last["generation"], "expanded_size": len(pool),
                       "strict_id": strict, "strict_at_4": strict in final, "strict_at_8": strict in pool,
                       "nominee_at_4": at4, "nominee_at_8": at8, "nominee_changed": at4 != at8})
    return result


class ProposalStreams:
    def __init__(self, seed):
        self.seed = seed
        self.streams = {}

    def rng(self, generation, channel):
        key = (generation, channel)
        if key not in self.streams:
            self.streams[key] = np.random.default_rng([self.seed, 20261201, generation, STREAMS[channel]])
        return self.streams[key]


def strict_at(rows, cutoff):
    return any(r["new_strict"] and r["base_complete_at"] <= cutoff for r in rows)


def account_key(args, kwargs):
    *frames, profile = args
    return ga.digest({"frames": [frame_bytes_digest(f) for f in frames], "profile": asdict(profile),
                      "window": {k: str(v) for k, v in sorted(kwargs.items())}})


def elite_updates(result):
    return result.research_diagnostics["quality_diversity"]["generations"]


def run_arm(folder, train, cfg, arm, shared, *, paired):
    # The old runner owns search, budget, attempts and selection. These wrappers
    # supply a proposal policy and distinguish requests from physical calls.
    proposals, draws, base, parameter = [], Counter(), {}, {}
    generation, active_id = 0, None
    searches = []
    streams = ProposalStreams(cfg.seed)
    original_search, original_draw, original_variation = ev._search, ev._random_tree, ev._variation
    original_eval, original_parameter, real_account = ev._training_evaluate, cf.training_parameter_stability, cf.run_backtest
    accounts = []

    def record_draw(tree, channel, queue_position=None):
        key = (generation, channel)
        draws[key] += 1
        proposals.append({"generation": generation, "channel": channel, "ordinal": draws[key],
                          "candidate_id": ga.expression_hash(ev.canonical_tree(tree)), "queue_position": queue_position})
        return tree

    def random_draw(rng, config, *args, **kwargs):
        # old.train_arm's own recording wrapper is between this and the engine.
        caller = sys._getframe(2).f_code.co_name
        channel = {"_search": "immigrant", "fill": "random_fill"}.get(caller)
        if channel is None:
            return original_draw(rng, config, *args, **kwargs)
        source = streams.rng(generation, channel) if paired else rng
        return record_draw(original_draw(source, config, *args, **kwargs), channel)

    def variation(parent_a, parent_b, rng, config, statistics, detail, *, guidance=None):
        caller = sys._getframe(2)
        assert caller.f_code.co_name == "_search" and guidance is None
        position = len(caller.f_locals["offspring"])
        if arm == "A":
            tree = original_variation(parent_a, parent_b, rng, config, statistics, detail)
            return record_draw(tree, "genetic_child", position)
        source = streams.rng(generation, "random_child_slot")
        tree = original_draw(source, config)
        statistics["random_child_slot"] += 1
        detail.update(operation="random_child_slot", contributing_parents=0)
        return record_draw(tree, "random_child_slot", position)

    def capture(data, config, *, progress_callback):
        def progress(log):
            nonlocal generation
            progress_callback(log)
            generation = log["generation"] + 1

        assert not searches
        result = original_search(data, config, progress_callback=progress)
        searches.append(result)
        return result

    def tracked(fn, register, tree, *args, **kwargs):
        nonlocal active_id
        assert active_id is None
        active_id = ga.expression_hash(tree)
        try:
            value = fn(tree, *args, **kwargs)
            register[active_id] = {"generation": generation, "complete_at": current_budget().used}
            return value
        finally:
            active_id = None

    def account(*args, **kwargs):
        budget = current_budget()
        assert budget is not None and active_id is not None
        key = account_key(args, kwargs) if paired and generation == 0 else None
        reused = arm == "B" and key is not None and key in shared
        row = {"standalone_call": budget.used, "candidate_id": active_id, "generation": generation,
               "category": budget.category, "reused_from_A": reused, "input_sha256": key}
        assert budget.used == len(accounts) + 1 <= TRAIN_CAP
        accounts.append(row)
        with (folder / "account_calls.jsonl").open("a") as log:
            log.write(json.dumps(row, sort_keys=True) + "\n")
        if reused:
            return deepcopy(shared[key])
        result = real_account(*args, **kwargs)
        if arm == "A" and key is not None and cf._cacheable_raw_account(result, args[0].index[-1]):
            shared[key] = deepcopy(result)
        return result

    assert not ev.context_templates(cfg) and not ev.temporal_templates(cfg)
    assert cfg.layered_elites and cfg.quality_diversity_elites and not cfg.feedback_batch_size
    folder.mkdir()
    with (patch.object(ev, "_search", capture), patch.object(ev, "_random_tree", random_draw),
          patch.object(ev, "_variation", variation),
          patch.object(ev, "_training_evaluate", lambda tree, *a: tracked(original_eval, base, tree, *a)),
          patch.object(cf, "training_parameter_stability",
                       lambda tree, *a: tracked(original_parameter, parameter, tree, *a)),
          patch.object(cf, "run_backtest", account)):
        legacy, stats = old.train_arm(train, cfg, "A", folder)
    result, = searches
    rows = lines(folder / "candidates.jsonl")
    standalone = stats.pop("actual_T_calls")
    assert standalone == len(accounts) == stats["physical_budget"]["used"]
    raw_initial = [r["candidate_id"] for r in rows if r["generation"] == 0]
    assert raw_initial == old.initial_ids() and len(raw_initial) == 6
    phase_calls = Counter((r["category"], r["reused_from_A"]) for r in accounts)
    shared_prefix = sum(r["generation"] == 0 for r in accounts)
    hits = sum(r["reused_from_A"] for r in accounts)
    physics = sum(not r["reused_from_A"] for r in accounts)
    assert standalone == physics + hits and all(r["generation"] == 0 for r in accounts if r["reused_from_A"])
    if paired and arm == "A":
        assert hits == 0
    selected = elite_updates(result)
    assert selected[0]["generation"] == 0 and max(sum(c["selected"] for c in s["candidates"].values())
                                                  for s in selected) <= 4
    assert legacy == nominate(result.candidates)
    old.write_lines(folder / "proposal_channels.jsonl", proposals)
    old.write(folder / "elite_selection.json", selected)
    last = result.generation_log[-1]
    stop = ("physical_budget" if TRAIN_CAP - standalone < 2 else
            "expression_cap" if last.get("evaluation_budget_exhausted") else
            "generation_ceiling")
    billing = {"standalone_T_calls": standalone, "actual_T_calls": physics, "reused_T_calls": hits,
               "initial_standalone_T_calls": shared_prefix, "stop": stop,
               "actual_by_category": {category: count for (category, reuse), count in phase_calls.items() if not reuse},
               "reused_by_category": {category: count for (category, reuse), count in phase_calls.items() if reuse},
               "expressions": stats["expressions"], "candidate_cache_hits": stats["candidate_cache_hits"],
               "proposal_counts": dict(Counter(r["channel"] for r in proposals)),
               "formation_rejections": stats["formation_rejections"],
               "generations": len(result.generation_log)}
    return {"nominee": legacy, "billing": billing, "raw": rows, "base": base, "parameter": parameter,
            "lineage": lines(folder / "lineage.jsonl"),
            "initial_selection": selected[0]["candidates"], "proposals": proposals}


def behavior_rows(result, panel, target):
    rows, seen_ranks, seen_positions = [], set(), set()
    source_by_proposal = {(r["generation"], r["candidate_id"]): r["channel"]
                          for r in reversed(result["proposals"]) if r["queue_position"] is not None}
    evaluated_lineage = {(r["generation"], r["child"]): r for r in result["lineage"] if r["first_evaluation"]}
    target_id = ga.expression_hash(target) if target is not None else None
    target_ranks = ga.values_for(target, panel).rank(axis=1) if target is not None else None
    for raw in result["raw"]:
        key, generation = raw["candidate_id"], raw["generation"]
        diag = raw["diagnostics"]
        tree = _tree(raw["ast"])
        direction = diag.get("direction")
        parents, operation = [], None
        if raw["source"] == "child":
            source = source_by_proposal[generation, key]
            event = evaluated_lineage[generation, key]
            operation = event["operation"]
            if source == "genetic_child":
                parents = event["parents"]
            else:
                assert source == operation == "random_child_slot" and event["contributing_parents"] == 0
        elif raw["source"] == "scheduled_immigrant":
            source = "immigrant"
        else:
            assert raw["source"] in {"initial", "random_fill"}
            source = raw["source"]

        rank_hash, rank_match, days = None, None, 0
        if direction in (-1, 1):
            ranks = (direction * ga.values_for(tree, panel)).rank(axis=1)
            rank_hash = ga._frame_fingerprint(ranks)
            if target_ranks is not None:
                correlations = ranks.corrwith(target_ranks, axis=1)
                days = int(correlations.count())
                rank_match = float(correlations.mean()) if days else None
        supported = target is not None and days >= TRUTH["min_days"]
        strict = supported and rank_match >= TRUTH["strict_rank"]
        proxy = supported and TRUTH["proxy_rank"] <= rank_match < TRUTH["strict_rank"]
        position_hash = diag.get("position_membership_id")
        timing = result["base"][key]["complete_at"]
        parameter = diag.get("training_parameter_stability", {})
        rows.append({"candidate_id": key, "source": source, "generation": generation, "direction": direction,
                     "operation": operation, "contributing_parent_ids": parents,
                     "base_complete_at": timing, "initial": generation == 0,
                     "eligible_base": not parameter and not diag.get("reasons") or bool(parameter),
                     "eligible": parameter.get("admission_status") == "passed",
                     "qualification_at": result["parameter"].get(key, {}).get("complete_at"),
                     "retained": raw["retained_eligible"],
                     "exact": key == target_id and direction == 1, "strict": strict, "proxy": proxy,
                     "rho": rank_match, "matched_days": days, "rank_id": rank_hash, "position_id": position_hash,
                     "duplicate_rank": rank_hash in seen_ranks, "duplicate_position": position_hash in seen_positions})
        if rank_hash is not None:
            seen_ranks.add(rank_hash)
        if position_hash is not None:
            seen_positions.add(position_hash)
    assert all(r["strict"] for r in rows if r["exact"])
    initial_strict = any(r["initial"] and r["strict"] for r in rows)
    for r in rows:
        r["new_strict"] = not initial_strict and not r["initial"] and r["strict"]
        r["nominated"] = result["nominee"] is not None and result["nominee"].expression_id == r["candidate_id"]
    return rows


def initial_candidates(result):
    kept = {key for key, value in result["initial_selection"].items() if value["selected"]}
    initial = []
    for row in result["raw"][:6]:
        key, d = row["candidate_id"], row["diagnostics"]
        if key in kept:
            check = d["training_parameter_stability"]
            assert check["admission_status"] == "passed"
            initial.append(ev.Candidate(_tree(row["ast"]), key, tuple(check["adjusted_score"]), True, (), d["direction"]))
    assert {c.expression_id for c in initial} == kept
    return initial


def phase_eval(path, nominees, seed, scenario, cfg):
    saved = ga.read_verified_manifest(path)
    assert saved["nominees"] == old.clean({arm: asdict(c) if c else None for arm, c in nominees.items()})

    class LoggedCounter(ga.CallCounter):
        def invoke(self, scope, category, call, *args, **kwargs):
            def logged(*a, **kw):
                with path.with_name("PV_calls.jsonl").open("a") as log:
                    log.write(json.dumps({"phase": category, "scope_call": self.totals[scope]}) + "\n")
                return call(*a, **kw)
            return super().invoke(scope, category, logged, *args, **kwargs)

    counter = LoggedCounter(pv_natural=PV_CAP)
    evaluate, ledger = ga.future_evaluator(seed, scenario, cfg, counter)
    seen, answers = {}, {}
    for arm, c in nominees.items():
        identity = (c.expression_id, c.direction) if c else None
        if identity and identity not in seen:
            seen[identity] = evaluate(c, "natural")
        answers[arm] = seen.get(identity)
    return {"per_arm": answers, **ledger, "actual_PV_calls": dict(counter.calls),
            "freeze_sha256": saved["sha256"]}


def verify_donor_draws(a, b):
    def shared_draws(rows):
        return {(r["generation"], r["channel"], r["ordinal"]): r["candidate_id"]
                for r in rows if r["channel"] != "genetic_child" and r["channel"] != "random_child_slot"}

    left, right = shared_draws(a), shared_draws(b)
    common = left.keys() & right.keys()
    assert all(left[k] == right[k] for k in common)
    return dict(Counter(k[1] for k in common))


def train_config(seed, *, legacy):
    cfg = old.config(seed, "A")
    return cfg if legacy else replace(cfg, search_evaluation_budget=None)


def run_world(destination, scenario, seed, development):
    output = destination / f"{scenario}_{seed}"
    output.mkdir()
    report = {"scenario": scenario, "seed": seed, "status": "incomplete"}
    try:
        cfg = train_config(seed, legacy=False)
        world = old.world(seed, scenario, ga.pilot.TRAIN, old.DEFAULT_STRENGTH)
        shared = {}
        fresh = lambda: replace(world, fitness_diagnostics={}, selection_evidence={}, baseline_evidence={})
        a = run_arm(output / "A", fresh(), cfg, "A", shared, paired=True)
        b = run_arm(output / "B", fresh(), cfg, "B", shared, paired=True)
        pairing = verify_donor_draws(a["proposals"], b["proposals"])
        pa, pb = initial_candidates(a), initial_candidates(b)
        assert pa == pb and a["initial_selection"] == b["initial_selection"]
        initial = nominate(pa)
        assert a["billing"]["initial_standalone_T_calls"] == b["billing"]["initial_standalone_T_calls"]
        nominees = {"initial": initial, "A": a["nominee"], "B": b["nominee"]}
        frozen_path = ga.write_artifact(output / "T_frozen.json", old.clean({
            "world": world.fingerprint, "seed": seed, "scenario": scenario,
            "nominees": {arm: asdict(c) if c else None for arm, c in nominees.items()},
            "initial_candidates": list(map(asdict, pa)),
        }), immutable=True)
        # The independent panel and the truth are created only after both nominees are frozen.
        target = {"weak": old.TRUTH, "flash": ga.PROBES[1], "null": None}[scenario]
        panel = ga.truth_panel(seed + TRUTH["benchmark_seed_offset"], world)
        cutoff = min(r["billing"]["standalone_T_calls"] for r in (a, b))
        by_arm = {}
        for name, arm in (("A", a), ("B", b)):
            rows = behavior_rows(arm, panel, target)
            old.write_lines(output / name / "discovery.jsonl", rows)
            by_arm[name] = {**arm["billing"], "common_cutoff_hit": strict_at(rows, cutoff),
                            "full_path_hit": strict_at(rows, TRAIN_CAP),
                            "initial_proxy_count": sum(r["initial"] and r["proxy"] for r in rows),
                            "nominee": arm["nominee"].expression_id if arm["nominee"] else None,
                            "strict_traces": [r for r in rows if r["strict"]],
                            "evaluated_by_source": dict(Counter(r["source"] for r in rows)),
                            "same_rank_evaluations": sum(r["duplicate_rank"] for r in rows),
                            "same_position_evaluations": sum(r["duplicate_position"] for r in rows)}
            if name == "A" and initial is not None:
                initial_evidence = next(r for r in rows if r["candidate_id"] == initial.expression_id)
        if development:
            assert by_arm["B"]["evaluated_by_source"].get("random_child_slot", 0) > 0
            assert by_arm["B"]["reused_T_calls"] > 0 and pairing.get("immigrant", 0) > 0
        report.update(arms=by_arm, initial={"nominee": initial.expression_id if initial else None,
                      "standalone_T_calls": a["billing"]["initial_standalone_T_calls"],
                      "additional_physical_T_calls": 0, "elite_count": len(pa),
                      "nominee_strict": bool(initial and initial_evidence["strict"]),
                      "nominee_proxy": bool(initial and initial_evidence["proxy"])},
                      phase_freeze_sha256=ga.read_verified_manifest(frozen_path)["sha256"],
                      paired_draws=pairing, common_call_cutoff=cutoff)
        if not development:
            pv = phase_eval(frozen_path, nominees, seed, scenario, cfg)
            ga.write_artifact(output / "PV.json", old.clean(pv), immutable=True)
            report["actual_PV_calls"] = pv["actual_PV_calls"]
            all_rows = {r["candidate_id"]: r for arm in ("A", "B") for r in lines(output / arm / "discovery.jsonl")}
            report["phase_outcomes"] = {}
            for label, outcome in pv["per_arm"].items():
                evidence = all_rows.get(nominees[label].expression_id, {}) if nominees[label] else {}
                report["phase_outcomes"][label] = {
                    "P_pass": bool(outcome and outcome["promotion"]["passed"]),
                    "V_pass": bool(outcome and outcome["v_pass_raw"]),
                    "accepted": bool(outcome and outcome["accepted"]),
                    "strict": bool(evidence.get("strict")), "proxy": bool(evidence.get("proxy")),
                }
        report["status"] = "complete"
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    for name in ("A", "B"):
        path = output / name / "account_calls.jsonl"
        report[f"{name}_charged_log"] = sum(not r["reused_from_A"] for r in lines(path)) if path.exists() else 0
    pv_log = output / "PV_calls.jsonl"
    report["PV_charged_log"] = dict(Counter(r["phase"] for r in lines(pv_log))) if pv_log.exists() else {}
    ga.write_artifact(output / "receipt.json", report, immutable=True)
    return report


def legacy_replay(destination):
    # V1 reached the last generation and wrote all seven old-runner files.
    # Reconcile the archived replay instead of charging another 40 accounts.
    path = PORT / LEGACY_REPLAY_DIR / "development/legacy_45101"
    source = PORT / HISTORICAL / "formal" / "weak_45101"
    frozen = ga.read_verified_manifest(source / "T_frozen.json")
    receipt = ga.read_verified_manifest(source / "receipt.json")
    assert frozen["sha256"] == receipt["T_freeze_sha256"]
    files = ("candidates.jsonl", "attempts.jsonl", "tournaments.jsonl", "children.jsonl",
             "lineage.jsonl", "random_proposals.jsonl", "generations.json")
    checks = {name: (path / name).read_bytes() == (source / "search" / name).read_bytes() for name in files}
    pool = [ev.Candidate(_tree(r["ast"]), r["candidate_id"], tuple(r["diagnostics"]["score"]),
                         True, (), r["diagnostics"]["direction"])
            for r in lines(path / "candidates.jsonl") if r["retained_eligible"]]
    nominate_match = nominate(pool).expression_id == frozen["legacy_entry_nominee"]
    calls = lines(path / "account_calls.jsonl")
    spend = Counter(r["category"] for r in calls)
    assert spend == receipt["search_stats"]["T_call_categories"]
    assert len(calls) == receipt["search_stats"]["actual_T_calls"] <= TRAIN_CAP
    audit = {"seed": LEGACY_SEED, "match": all(checks.values()) and nominate_match,
             "files": checks, "nominee_match": nominate_match,
             "archived_replay": str(path), "billing": {"actual_T_calls": len(calls), "actual_by_category": dict(spend)}}
    old.write(destination / "legacy_comparison.json", audit)
    assert audit["match"], audit
    return audit


def source_hashes():
    extras = [Path(__file__), *[ROOT / path for path in ga.source_hashes()],
              ROOT / "tests/genetic_algorithm/test_generation_increment.py"]
    return {**_inventory(ROOT), **{str(path.relative_to(ROOT)): ga.file_sha256(path) for path in extras}}


def design_payload(folder):
    planned = sum(hi - lo + 1 for _, lo, hi in FORMAL)
    return old.clean({"protocol": "ga_generation_increment_v1", "plan_sha256": ga.file_sha256(folder / "PLAN.md"),
                      "sources": source_hashes(), "development": DEVELOPMENT, "formal": FORMAL,
                      "legacy_replay": LEGACY_SEED, "legacy_replay_artifact": LEGACY_REPLAY_DIR,
                      "jobs": 3, "alpha": ALPHA, "min_effect": EFFECT,
                      "truth": TRUTH, "train_cap": TRAIN_CAP, "pv_cap": PV_CAP, "parent_block_rank": False,
                      "budget": {"development_T_ceiling": TRAIN_CAP * (2 * len(DEVELOPMENT) + 1),
                                 "formal_T_ceiling": 2 * TRAIN_CAP * planned,
                                 "formal_PV_ceiling": PV_CAP * planned,
                                 "formal_T_planning": 82 * planned, "formal_PV_planning": 4.5 * planned},
                      "statistical_plan": {"primary": "weak_post_initial_strict_eval_at_min_standalone_call_count",
                                           "contrast": "A_minus_B", "test": "two_sided_exact_mcnemar",
                                           "require_all_worlds_complete": True,
                                           "discordance_planning_A_only_B_only": [[.115, .015], [.18, .04], [.07, .04]]},
                      "initial_templates": [asdict(tree) for tree in old.INITIAL], "elite_capacity": 4,
                      "search_config_seed0": asdict(train_config(0, legacy=False)),
                      "strengths": old.DEFAULT_STRENGTH, "windows": {
                          key: [str(stage.start.date()), str(stage.end.date())]
                          for key, stage in (("T", ga.pilot.TRAIN), ("P", ga.pilot.PROMOTION), ("V", ga.pilot.ACCEPTANCE))}})


def verify_design(path):
    frozen = ga.read_verified_manifest(path)
    current = design_payload(path.parent)
    if any(frozen.get(key) != value for key, value in current.items()):
        raise ValueError("frozen plan/runtime disagrees with this checkout")
    return frozen


def batch(destination, design, development):
    units = DEVELOPMENT if development else tuple((s, seed) for s, lo, hi in FORMAL for seed in range(lo, hi + 1))
    previous = legacy_replay(destination) if development else None
    rows = []
    with ProcessPoolExecutor(max_workers=design["jobs"]) as pool:
        work = [pool.submit(run_world, destination, s, seed, development) for s, seed in units]
        for future in as_completed(work):
            row = future.result()
            rows.append(row)
            print(f"{len(rows)}/{len(units)} {row['scenario']} {row['seed']} {row['status']}", flush=True)
    rows.sort(key=lambda r: r["seed"])
    old.write_lines(destination / "paired.jsonl", rows)
    complete = [r for r in rows if r["status"] == "complete"]
    weak = [r for r in complete if r["scenario"] == "weak"]
    summaries = {}
    for field in ("common_cutoff_hit", "full_path_hit"):
        # Reuse paired interval with B first so its new-minus-old is A-minus-B.
        summaries[field] = ga.stats.paired_summary([(r["arms"]["B"][field], r["arms"]["A"][field]) for r in weak])
    phase = Counter()
    for row in rows:
        phase.update(row["PV_charged_log"])
    logical = {arm: sum(r["arms"][arm]["standalone_T_calls"] for r in complete) for arm in ("A", "B")}
    actual = {arm: sum(r[f"{arm}_charged_log"] for r in rows) for arm in ("A", "B")}
    legacy = previous["billing"]["actual_T_calls"] if previous else 0
    gates = summaries["common_cutoff_hit"]
    result = {"design_sha256": design["sha256"], "development": development, "planned": len(units),
              "complete": len(complete), "failed_worlds": [r["seed"] for r in rows if r["status"] != "complete"],
              "training_gate": not development and len(complete) == len(units)
              and gates["difference"] >= EFFECT and gates["mcnemar_p"] < ALPHA,
              "T_only": development, "legacy_a": previous,
              "standalone_training_completed_worlds": logical, "actual_training_logged": actual,
              "legacy_T_calls": legacy, "total_actual_T_calls": sum(actual.values()) + legacy,
              "saved_initial_calls_completed_worlds": sum(r["arms"]["B"]["reused_T_calls"] for r in complete),
              "actual_PV_calls_logged": dict(phase), "weak_A_minus_B": summaries}
    assert result["total_actual_T_calls"] <= 2 * TRAIN_CAP * len(units) + (TRAIN_CAP if development else 0)
    assert phase.total() <= (0 if development else PV_CAP * len(units))
    ga.write_artifact(destination / "summary.json", result, immutable=True)
    if len(complete) != len(units):
        raise RuntimeError("incomplete worlds are retained in receipts and block a formal conclusion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capacity", "seal", "develop", "formal", "formal-worker"))
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--approved-design-sha256")
    args = parser.parse_args()
    path = args.design.resolve()
    folder = path.parent
    if args.mode == "capacity":
        old.write(folder / "capacity_reconciliation.json", capacity_audit(PORT))
        return
    if args.mode == "seal":
        payload = design_payload(folder)
        ga.write_artifact(path, {**payload, "sealed_utc": datetime.now(timezone.utc).isoformat()}, immutable=True)
        print(ga.read_verified_manifest(path)["sha256"])
        return
    design = verify_design(path)
    if args.mode == "develop":
        destination = folder / "development"
        destination.mkdir(exist_ok=False)
        batch(destination, design, development=True)
        return
    if args.approved_design_sha256 != design["sha256"]:
        raise ValueError("formal requires separate approval tied to the exact design SHA-256")
    destination = folder / "formal"
    runtime = destination / "runtime"
    if args.mode == "formal":
        destination.mkdir(exist_ok=False)
        for relative, fingerprint in design["sources"].items():
            target = runtime / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
            assert ga.file_sha256(target) == fingerprint
            target.chmod(0o444)
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        command = [sys.executable, "-B", str(runtime / "scripts/ga_generation_increment.py"), "formal-worker",
                   "--design", str(path), "--approved-design-sha256", design["sha256"]]
        subprocess.run(command, cwd=runtime, env=environment, check=True)
    else:
        if ROOT != runtime:
            raise RuntimeError("formal worker must run inside its frozen runtime")
        with (destination / "worker.started").open("x") as gate:
            gate.write(design["sha256"] + "\n")
        batch(destination, design, development=False)


if __name__ == "__main__":
    main()
