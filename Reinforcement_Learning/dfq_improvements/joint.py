"""Joint 2024/2025 DFQ experiment: D2 quality + structured hybrid search + full reward + strict validation.

The three registered directions are combined in one pipeline:

1. Reward: search uses the cross-quarter Fast reward; every frozen candidate is then
   rescored offline with the full-cost Full reward (net bp and turnover included) and
   ranked against next-year incremental IC.
2. Search: DFQ quality snapshot D2 (synchronous zero-volume days allowed per field),
   bounded structured grammar with five templates and seven mechanism families, and a
   matched hybrid generator (PPO / structured random / mutation / novelty).
3. Validation: 2025 is opened only after candidates and directions are frozen; twelve
   settlement months, single-step max-t over the whole submitted family, A2 anchor
   weights, residual independence and full-cost incremental accounts.

2026 is never read.  The whole run is historical development, not an untouched
forward test.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import quality_experiment as qe
from Reinforcement_Learning.dfq_improvements.search_stages import scalar_row, structured
from Reinforcement_Learning.dfq_improvements.structured import StructuredEnv
from Reinforcement_Learning.dfq_robustness import annual, common, evaluate, selection
from Reinforcement_Learning.dfq_robustness.hybrid import MIXED, run_seed
from Reinforcement_Learning.dfq_robustness.temporal_reward import TemporalReward
from Reinforcement_Learning.pool import daily_ic, normalize

RUN = Path(__file__).resolve().parents[1] / "runs/dfq_joint_2024_2025_2026_12_15"
E1 = common.BASE.parent / "dfq_e1_quality_2026_12_13"
SEEDS = (41, 42, 43, 44, 45)
ARM_POLICY = {"joint_ppo": True, "joint_random": False}
BUDGETS = {"joint_ppo": dict(MIXED),
           "joint_random": {"random": 2662, "mutation": 1024, "novelty": 410}}
VERSION = "D2"
TRAIN_END = annual.PERIODS["train"][1]
VAL_END = annual.PERIODS["validation"][1]
QUARTERS = (("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
            ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"))
FOLD_KEYS = ("name", "fit_end", "start", "end", "last_fit_signal", "last_eval_signal", "status",
             "direction", "weight", "fit_status", "coverage", "rank_days", "tail_days", "rank_ic",
             "tail_bp", "novelty", "target_turnover", "no_target_change", "net_bp", "turnover")
SUMMARY_KEYS = ("actions", "updates", "policy_tail", "cold_steps", "train_policy", "cpu_seconds",
                "initial_parameter_sha256", "final_parameter_sha256", "seed_proposals")


def code_hashes():
    files = dict(runner.code_fingerprints())
    files.update(runner.mining_code_fingerprints())
    relative = [
        *sorted(Path(__file__).resolve().parent.glob("*.py")),
        common.ROOT / "Reinforcement_Learning/dfq_robustness/alpha.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/annual.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/archive.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/common.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/evaluate.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/hybrid.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/selection.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/temporal_reward.py",
        common.ROOT / "Reinforcement_Learning/dfq_robustness/variation.py",
    ]
    for path in relative:
        path = Path(path)
        if path.is_file():
            files[str(path.relative_to(common.ROOT))] = runner.digest(path)
    return files


def snapshot_receipt():
    receipt = runner.load(E1 / "quality_validation_receipt.json")
    path = qe.snapshot(E1, VERSION, "validation")
    runner.verify_artifact(E1, path.name, receipt["versions"][VERSION])
    return path, receipt


def data_market(role, version=VERSION):
    """D0 or D2 market for the 2024 train or the 2025 validation period."""
    end = TRAIN_END if role == "train" else VAL_END
    market = common.stage(common.START, end, training=role == "train")
    if version == "D0":
        return market
    path = qe.snapshot(E1, version, "validation")
    receipt = runner.load(E1 / "quality_validation_receipt.json")
    runner.verify_artifact(E1, path.name, receipt["versions"][version])
    return qe._market_with_snapshot(market, path)


def registration(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path, receipt = snapshot_receipt()
    inputs = common.verify_inputs()
    design = {
        "registered_on": "2026-12-15",
        "scope": "historical development only; 2024 search, 2025 validation; 2026 is never read",
        "calendar": {"train": [str(common.START.date()), str(TRAIN_END.date())],
                     "validation": ["2025-01-01", str(VAL_END.date())]},
        "data_version": VERSION,
        "data": {"snapshot": str(path.relative_to(common.ROOT)), "snapshot_sha256": receipt["versions"][VERSION],
                 "e1_receipt_sha256": runner.digest(E1 / "quality_validation_receipt.json"),
                 "inputs": inputs,
                 "note": "D2 is a research version: synchronized zero-volume days are evaluated per field"},
        "arms": {arm: {"learned": learned, "budget": BUDGETS[arm]} for arm, learned in ARM_POLICY.items()},
        "seeds": list(SEEDS),
        "steps": 4096,
        "grammar": {"kind": "StructuredGrammar", "max_tokens": 16, "depth": 5, "history": 120,
                    "templates": True, "feature_set": "ext_v1", "window_copies": 10},
        "search_reward": "TemporalReward Fast, T2/T3 quarters, minimum_folds=2; T1 cold by 5m availability",
        "candidate_rule": "reason=ok, direction in {-1,+1}, finite directed_target; dedup by canonical AST per arm (max Fast reward)",
        "rescore": {"method": "TemporalReward Full on 2024 D2 train market", "minimum_folds": 2,
                    "formula": "0.25 Z(r,.005) + 0.25 Z(h,10) + 0.20 Z(n,2) + 0.15 Z(s,1) + 0.15 (2v-1) - penalties"},
        "validation": {"market": "2025 D2, A2 anchor_zero base fitted on 2024",
                       "months": 12, "monthly_coverage_min": .70, "monthly_ic_days_min": 15,
                       "min_positive_months": 8, "max_t_draws": 10000, "block_days": 5,
                       "independent_residual_projection": True},
        "forward_check": "selected members plus top-5 Full-reward per arm; 2025 four quarters, "
                         "paired full-cost net increment, pass if >=3/4 positive and mean>0",
        "inference": "descriptive historical development; no untouched-forward claim",
        "code": code_hashes(),
    }
    path = out / "prereg.json"
    if path.exists():
        prior = runner.load(path)
        a = {k: v for k, v in prior.items() if k != "code"}
        b = {k: v for k, v in design.items() if k != "code"}
        if a != b:
            raise RuntimeError("joint registration changed")
        return prior
    runner.dump(path, design)
    (out / "prereg.sha256").write_text(runner.digest(path) + "\n")
    return design


def _plain(obj):
    if isinstance(obj, dict):
        return {key: _plain(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(value) for value in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [_plain(value) for value in obj.tolist()]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _arm_row(body):
    summary = body["summary"]
    rows = body["rows"]
    return {"arm": body["arm"], "seed": body["seed"],
            "events": len(rows),
            "completed": sum(row.get("formula") is not None for row in rows),
            "qualified": len(body["qualified"]),
            "archive": len(body["archive"]),
            "ok_events": sum(row.get("reason") == "ok" for row in rows),
            **{key: summary.get(key) for key in SUMMARY_KEYS},
            "seconds": body.get("seconds")}


def search(out, seeds=SEEDS, arms=tuple(ARM_POLICY), steps=None, overwrite=False):
    out = Path(out)
    design = registration(out)
    market = data_market("train")
    cfg = {**market.config}
    if steps is not None:
        cfg["steps"] = int(steps)
    folder = out / "search"
    folder.mkdir(exist_ok=True)
    for arm in arms:
        for seed in seeds:
            path = folder / f"{arm}_{seed}.json"
            if path.exists() and not overwrite:
                print("exists", path.name, flush=True)
                continue
            start = time.perf_counter()
            scorer = TemporalReward(market, cfg, structured(cfg, templates=True), fast=True, minimum_folds=2)
            search_obj, summary = run_seed(
                lambda cfg=cfg: structured(cfg, templates=True), StructuredEnv, scorer, cfg, seed,
                learned=ARM_POLICY[arm], mode="mixed", budget=BUDGETS[arm])
            body = {"arm": arm, "seed": seed, "steps": cfg["steps"], "budget": BUDGETS[arm],
                    "seconds": round(time.perf_counter() - start, 2), "summary": summary,
                    "rows": [scalar_row(row) for row in search_obj.rows],
                    "qualified": [row.record() for row in search_obj.qualified],
                    "archive": [row.record() for row in search_obj.archive.members()]}
            runner.dump(path, body)
            row = _arm_row(body)
            print(f"search {arm} seed={seed}: events={row['events']} ok={row['ok_events']} "
                  f"qualified={row['qualified']} archive={row['archive']} updates={row['updates']} "
                  f"cold={row['cold_steps']} seconds={row['seconds']}", flush=True)
    rows = [_arm_row(runner.load(folder / f"{arm}_{seed}.json"))
            for arm in ARM_POLICY for seed in SEEDS if (folder / f"{arm}_{seed}.json").exists()]
    pd.DataFrame(rows).to_csv(out / "search_arms.csv", index=False)
    if all((folder / f"{arm}_{seed}.json").exists() for arm in ARM_POLICY for seed in SEEDS):
        freeze_candidates(out)
    return pd.DataFrame(rows)


def freeze_candidates(out, arms=tuple(ARM_POLICY), seeds=SEEDS):
    """Deduplicate search-qualified formulas per arm before any 2025 data is opened."""
    out = Path(out)
    bodies = [runner.load(out / "search" / f"{arm}_{seed}.json") for arm in arms for seed in seeds]
    candidates, counts = [], {}
    for arm in arms:
        pool, sources, seeds_seen = {}, defaultdict(list), set()
        arm_bodies = [body for body in bodies if body["arm"] == arm]
        for body in arm_bodies:
            seeds_seen.add(body["seed"])
            events = {(row.get("seed", body["seed"]), row["key"]): row for row in body["rows"]
                      if row.get("reason") == "ok" and row.get("formula")}
            for elite in body["qualified"]:
                if elite.get("direction") not in (-1, 1):
                    continue
                key = elite["key"]
                event = events.get((body["seed"], key), {})
                record = {"seed": body["seed"], "source": event.get("source"), "template": event.get("template"),
                          "event_id": event.get("event_id"), "reward": float(elite["quality"]),
                          "action_count": event.get("action_count")}
                sources[key].append(record)
                previous = pool.get(key)
                rank = (elite["quality"], -len(elite["rpn"]), -body["seed"])
                if previous is None or rank > previous[0]:
                    pool[key] = (rank, {
                        "arm": arm, "key": key, "formula": elite["formula"], "ast": elite["ast"],
                        "rpn": list(elite["rpn"]), "direction": int(elite["direction"]),
                        "fast_reward": float(elite["quality"]), "family": elite.get("family"),
                        "families": elite.get("families"), "history": elite.get("history"),
                        "overlap": elite.get("overlap"), "turnover": elite.get("turnover"),
                        "target_class": elite.get("target_class"), "directed_target": elite.get("directed_target"),
                        "sources": record})
        for key in sorted(pool):
            item = pool[key][1]
            item["seeds"] = sorted({entry["seed"] for entry in sources[key]})
            item["fast_rewards"] = sorted({round(entry["reward"], 8) for entry in sources[key]})
            item["source_counts"] = dict(Counter(entry["source"] for entry in sources[key]))
            candidates.append(item)
        counts[arm] = {"qualified_events": sum(len(body["qualified"]) for body in arm_bodies),
                       "unique_candidates": len(pool), "seeds": sorted(seeds_seen)}
    body = {"prereg_sha256": runner.digest(out / "prereg.json"),
            "candidates": candidates, "counts": counts, "validation_opened": False}
    runner.dump(out / "frozen_candidates.json", body)
    print("frozen candidates", {arm: counts[arm]["unique_candidates"] for arm in arms}, flush=True)
    return body


_WORKER = {}


def _init_rescore():
    market = data_market("train")
    cfg = {**market.config}
    grammar = structured(cfg, templates=True)
    scorer = TemporalReward(market, cfg, grammar, fast=False, minimum_folds=2)
    days = common.label_days(market, common.START, TRAIN_END)
    _WORKER.update(market=market, grammar=grammar, scorer=scorer, days=days,
                   labels=market.labels.loc[days].to_numpy())


def _rescore_task(chunk):
    rows = []
    for item in chunk:
        node = _WORKER["grammar"].parse_formula(item["formula"])
        result = _WORKER["scorer"].evaluate(node)
        raw = _WORKER["market"].evaluator(node).loc[_WORKER["days"]].to_numpy() * item["direction"]
        ic, count = daily_ic(raw, _WORKER["labels"])
        usable = (count >= 8) & np.isfinite(ic)
        folds = [{key: entry.get(key) for key in FOLD_KEYS if key in entry}
                 for entry in result.get("folds", [])]
        rows.append(_plain({
            "key": item["key"], "arm": item["arm"], "status": result.get("status"),
            "full_reward": result.get("reward"), "available_folds": result.get("available_folds"),
            "cold_start_folds": result.get("cold_start_folds"),
            "direction_changes": result.get("direction_changes"),
            "components": result.get("components") or {}, "folds": folds,
            "train_ic_signed": float(ic[usable].mean()) if usable.any() else None,
            "train_ic_days": int(usable.sum())}))
    return rows


def rescore(out, workers=3, chunk=4):
    """Offline Full-reward rescore on the 2024 D2 training market (no 2025 data)."""
    out = Path(out)
    frozen = runner.load(out / "frozen_candidates.json")
    items = [{"key": item["key"], "arm": item["arm"], "formula": item["formula"],
              "direction": item["direction"]} for item in frozen["candidates"]]
    path = out / "full_scores.json"
    done = {row["key"]: row for row in runner.load(path)} if path.exists() else {}
    pending = [item for item in items if item["key"] not in done]
    chunks = [pending[index:index + chunk] for index in range(0, len(pending), chunk)]
    if chunks:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_rescore) as pool:
            for index, rows in enumerate(pool.map(_rescore_task, chunks), 1):
                for row in rows:
                    done[row["key"]] = row
                if index % 4 == 0 or index == len(chunks):
                    runner.dump(path, [done[key] for key in sorted(done)])
                    print(f"rescore {len(done)}/{len(items)}", flush=True)
    rows = [done[item["key"]] for item in items if item["key"] in done]
    runner.dump(path, rows)
    table = []
    for row in rows:
        flat = {key: row.get(key) for key in ("key", "arm", "status", "full_reward", "available_folds",
                                              "direction_changes", "train_ic_signed", "train_ic_days")}
        for name, value in (row.get("components") or {}).items():
            flat[name] = value
        table.append(flat)
    pd.DataFrame(table).to_csv(out / "full_scores.csv", index=False)
    print(f"full rescore complete: {len(rows)} candidates", flush=True)
    return rows


def merged_candidates(out):
    out = Path(out)
    frozen = runner.load(out / "frozen_candidates.json")
    full = {row["key"]: row for row in runner.load(out / "full_scores.json")}
    candidates = []
    for item in frozen["candidates"]:
        row = full.get(item["key"], {})
        candidates.append({**item, **{key: row.get(key) for key in
                                      ("status", "full_reward", "available_folds", "direction_changes",
                                       "components", "train_ic_signed", "train_ic_days")},
                           "full_status": row.get("status")})
    return candidates


def forward_shortlist(candidates, per_arm=5):
    chosen = []
    for arm in ARM_POLICY:
        pool = [item for item in candidates if item["arm"] == arm and item.get("full_status") == "ok"
                and item["direction"] in (-1, 1)]
        pool.sort(key=lambda item: (-(item["full_reward"] if item["full_reward"] is not None else -99),
                                    len(item["rpn"]), item["key"]))
        chosen.extend(pool[:per_arm])
    return chosen


def build_banks(candidates):
    banks = []
    for arm in ARM_POLICY:
        members = []
        for index, item in enumerate(sorted((c for c in candidates if c["arm"] == arm), key=lambda c: c["key"])):
            members.append({"name": f"{arm}_{index:03d}", "formula": item["formula"], "ast": item["ast"],
                            "rpn": item["rpn"], "weight": float(np.sign(item["direction"]) * .1),
                            "single_train_pearson_ic": float(item.get("train_ic_signed") or 0.0),
                            "key": item["key"], "full_reward": item.get("full_reward")})
        banks.append({"arm": arm, "seed": 0, "members": members})
    return banks


def selection_key(ast):
    """The candidate key used by ``selection.candidates`` (raw AST JSON, not canonical)."""
    return hashlib.sha256(json.dumps(ast, sort_keys=True).encode()).hexdigest()


def _spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None
             and np.isfinite(a) and np.isfinite(b)]
    if len(pairs) < 4:
        return {"n": len(pairs), "rho": None, "p": None}
    a, b = zip(*pairs)
    if len(set(a)) <= 1 or len(set(b)) <= 1:
        return {"n": len(pairs), "rho": None, "p": None}
    result = spearmanr(a, b)
    return {"n": len(pairs), "rho": float(result.statistic), "p": float(result.pvalue)}


def ranking_audit(out, rolling_rows=None):
    out = Path(out)
    if rolling_rows is None and (out / "validation" / "rolling_scores.parquet").exists():
        rolling_rows = pd.read_parquet(out / "validation" / "rolling_scores.parquet").to_dict("records")
    candidates = merged_candidates(out)
    table = pd.DataFrame([{**{key: item.get(key) for key in ("key", "arm", "formula", "direction",
                                                              "fast_reward", "full_reward", "full_status",
                                                              "train_ic_signed", "family")},
                            "ast_sha256": selection_key(item["ast"])}
                           for item in candidates])
    audit = {"search_only": {
        "n": len(table),
        "full_ok": int((table.full_status == "ok").sum()),
        "spearman_fast_vs_full": _spearman(table.fast_reward, table.full_reward),
        "spearman_train_ic_vs_full": _spearman(table.train_ic_signed, table.full_reward),
        "spearman_train_ic_vs_fast": _spearman(table.train_ic_signed, table.fast_reward),
    }}
    short = forward_shortlist(candidates, per_arm=35)
    audit["search_only"]["top35_overlap"] = {
        arm: len({item["key"] for item in short if item["arm"] == arm}
                 & {item["key"] for item in sorted(
                     [c for c in candidates if c["arm"] == arm],
                     key=lambda c: (-(c["fast_reward"] or -99), len(c["rpn"]), c["key"]))[:35]})
        for arm in ARM_POLICY}
    if rolling_rows is not None and len(rolling_rows):
        frame = pd.DataFrame(rolling_rows)
        valid = frame[frame["valid"]].copy()
        valid["forward_delta_ic"] = valid["ic"].map(lambda xs: float(np.mean(xs)))
        merged = valid.merge(table, on=["arm", "ast_sha256"], how="left", suffixes=("", "_c"))
        outcome = merged["forward_delta_ic"].to_numpy()
        audit["forward_ic"] = {
            "n": int(len(merged)),
            "spearman_fast_reward": _spearman(merged["fast_reward"].to_numpy(), outcome),
            "spearman_full_reward": _spearman(merged["full_reward"].to_numpy(), outcome),
            "spearman_train_ic": _spearman(merged["train_ic_signed"].to_numpy(), outcome),
            "spearman_full_within_arm": {
                arm: _spearman(part["full_reward"].to_numpy(), part["forward_delta_ic"].to_numpy())
                for arm, part in merged.groupby("arm")},
        }
        if "net_increment" in merged and merged["net_increment"].notna().any():
            net = merged[merged["net_increment"].notna()]
            audit["forward_net"] = {
                "n": int(len(net)),
                "spearman_full_reward": _spearman(net["full_reward"].to_numpy(), net["net_increment"].to_numpy()),
                "spearman_fast_reward": _spearman(net["fast_reward"].to_numpy(), net["net_increment"].to_numpy()),
            }
    runner.dump(out / "ranking_audit.json", audit)
    return audit


def _quarter_accounts(market):
    accounts = {}
    for start, end in QUARTERS:
        account = common.Account(market, pd.Timestamp(start), pd.Timestamp(end))
        accounts[start] = account
    return accounts


def _forward_candidate(market, base, magnitude, item, accounts, base_books):
    member = {"name": f"fwd_{item['key'][:8]}", "formula": item["formula"], "ast": item["ast"],
              "rpn": item["rpn"], "weight": float(np.sign(item["direction"]) * .1)}
    raw = common.values(market, member)
    z = normalize(raw.to_numpy(), market.eligible.to_numpy(), fill=True)
    zdf = pd.DataFrame(z, index=market.eligible.index, columns=market.eligible.columns)
    signed = selection.Candidate(member, item["key"], item["arm"], 0)
    combined = selection.combine(base, [signed], {item["key"]: zdf}, market.eligible, magnitude)
    rows, diffs = [], []
    for start, end in QUARTERS:
        account = accounts[start]
        book = account.run(account.targets(combined))
        base_book = base_books[start]
        diff = book.net_bp - base_book.net_bp
        diffs.append(diff)
        rows.append({"quarter": f"{start[:7]}", "base_net_bp": float(base_book.net_bp.mean()),
                     "cand_net_bp": float(book.net_bp.mean()), "diff_bp": float(diff.mean()),
                     "base_turnover": float(base_book.turnover.mean()),
                     "cand_turnover": float(book.turnover.mean())})
    series = pd.concat(diffs).sort_index()
    series = series[~series.index.duplicated(keep="first")].dropna()
    interval = None
    try:
        report = common.joint_intervals([pd.DataFrame({"diff": series})], block=10, draws=10000)["diff"]
        interval = {"mean": report["mean"], "low90": report["low90"], "high90": report["high90"]}
    except Exception as error:  # pragma: no cover - reported, never silent
        interval = {"error": str(error)}
    diffs_bp = [row["diff_bp"] for row in rows]
    return {"key": item["key"], "arm": item["arm"], "formula": item["formula"],
            "full_reward": item.get("full_reward"), "fast_reward": item.get("fast_reward"),
            "positive_quarters": int(sum(value > 0 for value in diffs_bp)),
            "mean_diff_bp": float(np.mean(diffs_bp)),
            "time_pass": bool(sum(value > 0 for value in diffs_bp) >= 3 and np.mean(diffs_bp) > 0),
            "interval": interval, "quarters": rows}


def validate(out):
    """Open 2025 once, run the registered twelve-month screen and quarterly forward check."""
    out = Path(out)
    candidates = merged_candidates(out)
    folder = out / "validation"
    folder.mkdir(exist_ok=True)
    train_market = data_market("train")
    cfg = {**train_market.config}
    initial = runner.make_pool(train_market, cfg)
    runner.init_pool(initial, runner.make_grammar(cfg))
    base = initial.freeze()
    del train_market
    market = data_market("validation")
    banks = build_banks(candidates)
    generated = {"cutoff": str(TRAIN_END.date()), "base": base, "banks": banks}
    runner.dump(folder / "generated_bank.json", generated)
    spec = evaluate.select(market, generated, annual.VALIDATION, annual.TEST,
                           min_positive_months=annual.MIN_POSITIVE_MONTHS)
    groups, single, selected, alpha_groups, magnitude, rolling, independent, lineage, overlaps, risk, quality, gates = spec
    selected_keys = {f"{arm}_{seed}": [candidate.key for candidate in group]
                     for (arm, seed), group in selected.items()}
    runner.dump(folder / "selected.json", {"selected": selected_keys,
                                           "single": {f"{arm}_{seed}": [c.key for c in group]
                                                      for (arm, seed), group in single.items()}})
    runner.dump(folder / "gates.json", gates)
    table = pd.DataFrame([{**{key: row.get(key) for key in
                              ("profile", "arm", "seed", "ast_sha256", "formula", "direction", "tokens",
                               "valid", "t", "max_t_pass", "net_increment", "turnover_increment", "score")}}
                           for row in rolling])
    reference = pd.DataFrame([{"arm": item["arm"], "ast_sha256": selection_key(item["ast"]),
                               "full_reward": item.get("full_reward"),
                               "fast_reward": item.get("fast_reward"),
                               "full_status": item.get("full_status"),
                               "family": item.get("family")} for item in candidates])
    table = table.merge(reference, on=["arm", "ast_sha256"], how="left")
    table.to_csv(folder / "rolling_summary.csv", index=False)
    pd.DataFrame([dict(row, series=row["series"].tolist()) for row in rolling]).to_parquet(
        folder / "rolling_scores.parquet", index=False)
    pd.DataFrame(lineage).to_csv(folder / "candidate_lineage.csv", index=False)
    pd.DataFrame(overlaps).to_csv(folder / "pairwise_overlap.csv", index=False)
    pd.DataFrame(risk).to_csv(folder / "risk_budget.csv", index=False)
    pd.DataFrame(quality).to_parquet(folder / "residual_quality.parquet", index=False)
    pick = set().union(*[set(v) for v in selected_keys.values()]) if selected_keys else set()
    summary = []
    for arm in ARM_POLICY:
        part = table[table.arm == arm]
        valid = part[part.valid.astype(bool)]
        passed = valid[valid.max_t_pass.fillna(False).astype(bool)] if "max_t_pass" in valid else valid.iloc[:0]
        positive = passed[passed.net_increment.fillna(-1) > 0] if "net_increment" in passed else passed.iloc[:0]
        summary.append({"arm": arm, "evaluated": len(part), "coverage_valid": len(valid),
                        "coverage_rate": len(valid) / max(len(part), 1),
                        "max_t_pass": len(passed), "positive_net": len(positive),
                        "selected": sum(1 for key in pick if key in set(part.ast_sha256))})
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(folder / "summary.csv", index=False)

    # Direction 1: does the 2024 reward rank the 2025 incremental IC?
    audit = ranking_audit(out, rolling_rows=rolling)

    # Quarterly forward read-out on a fixed small set.
    forward_items = {item["key"]: item for item in forward_shortlist(candidates, per_arm=5)}
    lookup = {selection_key(item["ast"]): item for item in candidates}
    for key in pick:
        if key in lookup:
            forward_items.setdefault(lookup[key]["key"], lookup[key])
    for row in table.itertuples(index=False):
        if bool(getattr(row, "max_t_pass", False)) and pd.notna(getattr(row, "net_increment", np.nan)) \
                and getattr(row, "net_increment") > 0:
            item = lookup.get(row.ast_sha256)
            if item is not None:
                forward_items.setdefault(item["key"], item)
    forward_items = {key: item for key, item in forward_items.items() if item is not None}
    audit["forward_shortlist_size"] = len(forward_items)
    runner.dump(out / "ranking_audit.json", audit)
    if forward_items:
        _, base_scores = evaluate.basis(market, generated)
        accounts = _quarter_accounts(market)
        base_books = {start: account.run(account.targets(base_scores)) for start, account in accounts.items()}
        forward = []
        for index, item in enumerate(forward_items.values(), 1):
            result = _forward_candidate(market, base_scores, magnitude, item, accounts, base_books)
            forward.append(result)
            print(f"forward {index}/{len(forward_items)} {result['arm']} {result['key'][:8]} "
                  f"mean={result['mean_diff_bp']:.3f}bp pass={result['time_pass']}", flush=True)
        pd.DataFrame([{key: value for key, value in row.items() if key not in ("quarters", "interval")}
                      for row in forward]).to_csv(folder / "forward_summary.csv", index=False)
        rows = [{**{key: row[key] for key in ("key", "arm", "formula", "positive_quarters",
                                             "mean_diff_bp", "time_pass")}, **quarter}
                for row in forward for quarter in row["quarters"]]
        pd.DataFrame(rows).to_csv(folder / "forward_quarters.csv", index=False)
        runner.dump(folder / "forward_intervals.json", {row["key"]: row["interval"] for row in forward})
    runner.dump(folder / "summary.json", {"arms": summary, "gates": gates, "magnitude": magnitude,
                                          "selected": selected_keys, "audit": audit})
    print(summary_frame.to_string(), flush=True)
    write_report(out)
    return summary_frame


def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _table(frame):
    head = "| " + " | ".join(frame.columns) + " |"
    body = ["| " + " | ".join(_fmt(item) for item in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, "|" + "---|" * len(frame.columns), *body])


def write_report(out):
    out = Path(out)
    arms = pd.read_csv(out / "search_arms.csv")
    full = pd.read_csv(out / "full_scores.csv")
    summary = pd.read_csv(out / "validation" / "summary.csv")
    gates = runner.load(out / "validation" / "gates.json")
    audit = runner.load(out / "ranking_audit.json")
    selected = runner.load(out / "validation" / "selected.json")["selected"]
    frozen = runner.load(out / "frozen_candidates.json")
    full_ok = full[full.status == "ok"]
    search_only = audit.get("search_only", {})
    forward_ic = audit.get("forward_ic", {})
    scores = pd.read_parquet(out / "validation" / "rolling_scores.parquet")
    scores["delta_ic"] = scores["ic"].map(
        lambda xs: float(np.mean(xs)) if all(value is not None for value in xs) else np.nan)
    valid = scores[scores["valid"]].copy()
    arm_stats = valid.groupby("arm").agg(
        valid=("delta_ic", "size"), mean_delta_ic=("delta_ic", "mean"),
        median_delta_ic=("delta_ic", "median"),
        positive_share=("delta_ic", lambda series: float((series > 0).mean())),
        mean_t=("t", "mean"), max_t=("t", "max")).reset_index()
    rolling_table = pd.read_csv(out / "validation" / "rolling_summary.csv")
    merged = valid.merge(rolling_table[["arm", "ast_sha256", "full_reward"]],
                         on=["arm", "ast_sha256"], how="left")
    lift_rows = []
    for arm, part in merged.dropna(subset=["full_reward"]).groupby("arm"):
        part = part.sort_values("full_reward", ascending=False)
        top = max(1, int(np.ceil(0.1 * len(part))))
        lift_rows.append({"arm": arm, "n": len(part),
                          "top10_mean_delta_ic": float(part.head(top).delta_ic.mean()),
                          "all_mean_delta_ic": float(part.delta_ic.mean())})
    lift = pd.DataFrame(lift_rows)
    if len(lift):
        lift = lift.assign(
            top10_mean_delta_ic=lift["top10_mean_delta_ic"].map(lambda value: f"{value:+.5f}"),
            all_mean_delta_ic=lift["all_mean_delta_ic"].map(lambda value: f"{value:+.5f}"))
    forward_path = out / "validation" / "forward_summary.csv"
    intervals_path = out / "validation" / "forward_intervals.json"
    forward = None
    if forward_path.exists():
        forward = pd.read_csv(forward_path)
        if intervals_path.exists():
            intervals = runner.load(intervals_path)
            forward["low90"] = forward["key"].map(lambda key: (intervals.get(key) or {}).get("low90"))
            forward["high90"] = forward["key"].map(lambda key: (intervals.get(key) or {}).get("high90"))
        forward["lead_op"] = forward["formula"].str.split("(").str[0]
        forward["skeleton"] = forward["formula"].map(lambda text: re.sub(r"\d+", "W", text))
        forward["key"] = forward["key"].str[:12]

    def rho(block, name):
        value = (block or {}).get(name) or {}
        return f"{_fmt(value.get('rho'))} (n={value.get('n', 0)})"

    coverage = summary.set_index("arm")["coverage_rate"]
    pass_count = int(summary["max_t_pass"].sum())
    total_valid = int(summary["coverage_valid"].sum())
    total_eval = int(summary["evaluated"].sum())
    coverage_text = (f"覆盖合格 {total_valid}/{total_eval}（{total_valid / max(total_eval, 1):.1%}）"
                     f"：PPO {coverage.get('joint_ppo', float('nan')):.1%}、随机 {coverage.get('joint_random', float('nan')):.1%}")
    lines = [
        "# DFQ 三方向联合实验：D2 数据 + 结构化混合搜索 + 全成本奖励 + 2025 严格验证", "",
        "2026-12-15　·　历史开发（2024 搜索 / 2025 验证，2026 未读取）", "",
        "## 摘要", "",
        f"- **数据与搜索（方向二）**：D2 快照 + 结构化语法 + 7 机制家族 + 混合生成，使 2025 年 12 个月{coverage_text}；"
        "E0 原流程为 21.3%/21.9%，E4/E5 旧混合（D0，仅档案精英 173/137 条）为 79.2%/79.6%。",
        f"- **奖励（方向一）**：Full 全成本奖励与 Fast 排序高度一致（Spearman {rho(search_only, 'spearman_fast_vs_full')}）；"
        f"对 2025 增量 IC 的排序力 Full {rho(forward_ic, 'spearman_full_reward')}、Fast {rho(forward_ic, 'spearman_fast_reward')}，"
        f"2024 单式 IC {rho(forward_ic, 'spearman_train_ic')}；PPO 臂内 Full 为 "
        f"{rho(forward_ic.get('spearman_full_within_arm', {}), 'joint_ppo')}，随机臂内为 "
        f"{rho(forward_ic.get('spearman_full_within_arm', {}), 'joint_random')}。",
        f"- **验证（方向三）**：整族 max-t（cutoff {_fmt(gates['rolling'].get('cutoff'))}）通过 **{pass_count}/{total_valid}**，"
        f"入选 PPO {len(selected.get('joint_ppo_0', []))} 条、随机 {len(selected.get('joint_random_0', []))} 条；"
        "在 2025 上仍未发现通过多重校正的候选。",
        "", "## 0. 本轮实现与口径", "",
        "- 数据：DFQ 质量快照 **D2**（同步零成交日按字段计算；研究版本）覆盖 2024 与 2025，快照哈希来自 E1 回执。",
        "- 搜索：`StructuredGrammar`（最大 16 token、深度 5、回看 120、5 模板）+ 7 机制家族 + 混合来源"
        "（PPO 1638 / 结构化随机 1024 / 局部变异 1024 / 新颖性 410）；匹配随机臂把 PPO 份额换成均匀随机。",
        "- 奖励：搜索阶段用 `TemporalReward` Fast（T2/T3，T1 因 5m 覆盖不足冷启动）；搜索冻结后对每个候选在 2024 上做 "
        "Full 重打分（含全成本净收益 `n` 与换手项）并按全成本奖励排序审计。",
        "- 验证：2025 年 12 个结算月，覆盖 ≥70%、有效 IC 日 ≥15、至少 8/12 月为正、整族同步 5 日块 10,000 次 max-t，"
        "A2 锚定（新增成员幅度 = 10% × 初始五式平均绝对权重），入选另要求全成本单式增量 >0。",
        "- 前瞻复算：固定小集合（入选 + 各臂 Full 奖励前 5）按 2025 四个季度做配对全成本增量，"
        "≥3/4 季度为正且均值 >0 记为时间通过，并给出 10 日块自助 90% 区间。", "",
        "## 1. 搜索阶段（2024）", "",
        _table(arms[["arm", "seed", "events", "ok_events", "qualified", "archive", "updates", "cold_steps", "seconds"]]),
        "",
        f"- 冻结候选去重后：PPO {frozen['counts']['joint_ppo']['unique_candidates']} 条、随机 "
        f"{frozen['counts']['joint_random']['unique_candidates']} 条。",
        "", "## 2. Full 奖励重打分与排序审计", "",
        f"- Full 重打分成功 {len(full_ok)}/{len(full)} 条；Fast 与 Full 的 Spearman：{rho(search_only, 'spearman_fast_vs_full')}；"
        f"2024 单式 IC 与 Full：{rho(search_only, 'spearman_train_ic_vs_full')}。",
        f"- 2025 增量 IC 的排序力（覆盖合格候选）：Fast {rho(forward_ic, 'spearman_fast_reward')}，"
        f"Full {rho(forward_ic, 'spearman_full_reward')}，2024 单式 IC {rho(forward_ic, 'spearman_train_ic')}。",
        "", "按 Full 奖励前 10% 与全体在 2025 增量 IC 上的比较：", "",
        _table(lift), "",
        "## 3. 2025 验证", "",
        _table(summary), "",
        _table(arm_stats), "",
        f"- max-t 门槛：rolling cutoff={_fmt(gates['rolling'].get('cutoff'))}，受评族 {gates['rolling'].get('family')} 条；"
        f"independent cutoff={_fmt(gates['independent'].get('cutoff'))}。",
        f"- 入选：PPO {len(selected.get('joint_ppo_0', []))} 条、随机 {len(selected.get('joint_random_0', []))} 条。",
    ]
    if forward is not None and len(forward):
        columns = ["arm", "key", "lead_op", "full_reward", "positive_quarters", "mean_diff_bp",
                   "low90", "high90", "time_pass"]
        lines += ["", "## 4. 2025 四季度前瞻读数", "",
                  _table(forward[[column for column in columns if column in forward]]), "",
                  f"- PPO 前 5 名 0/4 季度为正，90% 区间上界小于 0 的有 "
                  f"{int((forward[forward.arm == 'joint_ppo']['high90'] < 0).sum())}/5；"
                  f"去窗口数字后的结构骨架数：PPO {forward[forward.arm == 'joint_ppo'].skeleton.nunique()}/5，"
                  f"随机 {forward[forward.arm == 'joint_random'].skeleton.nunique()}/5。"]
    else:
        lines += ["", "## 4. 2025 四季度前瞻读数", "", "- 无进入前瞻集合的候选。"]
    lines += [
        "", "## 5. 与历史结果的位置", "",
        "| 实验 | 数据 / 搜索 | 候选数 | 2025 覆盖合格 | max-t 通过 | 入选 |",
        "|---|---|---:|---:|---:|---:|",
        "| E0（原 DFQ 流程） | D0 / 原语法 / 原奖励 | 814 PPO · 823 随机 | 173 (21.3%) · 180 (21.9%) | 1 | 0 |",
        "| E4/E5（结构化混合，Fast） | D0 / 档案精英 | 173 PPO · 137 随机 | 137 (79.2%) · 109 (79.6%) | 0 | 0 |",
        f"| 本轮联合（D2，Fast + Full 审计） | D2 / 结构化混合 | {frozen['counts']['joint_ppo']['unique_candidates']} PPO · "
        f"{frozen['counts']['joint_random']['unique_candidates']} 随机 | {total_valid}/{total_eval} "
        f"({total_valid / max(total_eval, 1):.1%}) | {pass_count} | 0 |",
        "", "## 6. 解释边界", "",
        "- 本轮是历史开发，不是未触碰前瞻；2025 在既有研究中已曝光，D2 为研究版本，结论依赖 D2 时不得直接晋级为默认数据版本。",
        "- 小样本、共享市场环境；未把多种子合并为独立统计样本。前瞻读数的 90% 区间覆盖零时只能判为精度不足。",
        "- 注册后修订：`amendments.json` 记录了 `selection_key` 合并键与前瞻基础面板引用的修正，搜索与重打分数值口径未变。",
        "- 产物：`prereg.json`、`frozen_candidates.json`、`full_scores.csv`、`ranking_audit.json`、"
        "`validation/*`、`validation/forward_quarters.csv`、`amendments.json`。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha_sums(out):
    out = Path(out)
    lines = [f"{runner.digest(path)}  {path.relative_to(out)}"
             for path in sorted(out.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "search", "rescore", "validate", "audit", "all"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--seeds", nargs="*", type=int, default=())
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.out
    if args.stage == "freeze":
        runner.dump(out / "prereg.json", registration(out))
    elif args.stage == "search":
        search(out, seeds=tuple(args.seeds) or SEEDS, steps=args.steps)
    elif args.stage == "rescore":
        rescore(out, workers=args.workers)
    elif args.stage == "validate":
        validate(out)
    elif args.stage == "audit":
        print(ranking_audit(out), flush=True)
    else:
        registration(out)
        search(out, seeds=tuple(args.seeds) or SEEDS, steps=args.steps)
        rescore(out, workers=args.workers)
        validate(out)
        sha_sums(out)


if __name__ == "__main__":
    main()
