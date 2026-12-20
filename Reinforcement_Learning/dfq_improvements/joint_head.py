"""DFQ robust-head + diversity experiment (2024 ranking / 2025 validation / 2026 test).

This run keeps the v1 search and frozen Full rescore unchanged and replaces the
candidate head treatment with two pre-registered controls:

1. robust head score: Full reward above the 80th training percentile is penalised
   for fold dispersion, sign breaks, and an extreme in-sample tail component;
2. near-duplicate diversification: structural skeleton (one per skeleton),
   sign-invariant holding-target overlap <= 0.70 on 2024 standalone targets,
   per-arm mechanism-family and leading-operator caps.

The frozen shortlist (at most 20 per arm) is then validated on 2025 (12-month
max-t family, A2 anchor, paired full-cost annual/monthly backtest for every
shortlisted member and top-5/top-10 baskets) and tested on 2026 with the D2 test
snapshot.  2026 was not read in the joint v1 line, but it was used in older
annual experiments in the repository, so it is a final check rather than a
globally untouched holdout.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import joint, quality_experiment as qe, robust_head as rh
from Reinforcement_Learning.dfq_improvements.search_stages import structured
from Reinforcement_Learning.dfq_improvements.structured import StructuredEnv
from Reinforcement_Learning.dfq_robustness import annual, common, evaluate, selection
from Reinforcement_Learning.dfq_robustness.hybrid import MIXED, run_seed
from Reinforcement_Learning.dfq_robustness.temporal_reward import TemporalReward, _base_score
from Reinforcement_Learning.pool import daily_ic, normalize

RUN = Path(__file__).resolve().parents[1] / "runs/dfq_robust_head_2026_12_15"
E1 = common.BASE.parent / "dfq_e1_quality_2026_12_13"
SEEDS = joint.SEEDS
ARM_POLICY = joint.ARM_POLICY
BUDGETS = joint.BUDGETS
VERSION = joint.VERSION
TRAIN_END = annual.PERIODS["train"][1]
VAL_END = annual.PERIODS["validation"][1]
TEST_END = annual.PERIODS["test"][1]
DIVERSITY = rh.DiversityConfig(per_arm=20, skeleton_cap=1, family_cap=4, lead_cap=5,
                               overlap_limit=0.70, base_limit=0.70)
BASKET_SIZES = (5, 10)


# --------------------------------------------------------------------------- data
def data_market(role, version=VERSION):
    """D2 market for the 2024 train, 2025 validation or 2026 test period."""
    if role == "train":
        end, training = TRAIN_END, True
        receipt_name = "quality_validation_receipt.json"
        snapshot_role = "validation"
    elif role == "validation":
        end, training = VAL_END, False
        receipt_name = "quality_validation_receipt.json"
        snapshot_role = "validation"
    elif role == "test":
        end, training = TEST_END, False
        receipt_name = "quality_test_receipt.json"
        snapshot_role = "test"
    else:
        raise ValueError(role)
    market = common.stage(common.START, end, training=training)
    if version == "D0":
        return market
    path = qe.snapshot(E1, version, snapshot_role)
    receipt = runner.load(E1 / receipt_name)
    runner.verify_artifact(E1, path.name, receipt["versions"][version])
    return qe._market_with_snapshot(market, path)


def snapshot_info():
    path = qe.snapshot(E1, VERSION, "validation")
    receipt = runner.load(E1 / "quality_validation_receipt.json")
    runner.verify_artifact(E1, path.name, receipt["versions"][VERSION])
    info = {"validation_snapshot": str(path.relative_to(common.ROOT)),
            "validation_snapshot_sha256": receipt["versions"][VERSION],
            "validation_receipt_sha256": runner.digest(E1 / "quality_validation_receipt.json")}
    test_path = qe.snapshot(E1, VERSION, "test")
    if test_path.exists() and (E1 / "quality_test_receipt.json").exists():
        test_receipt = runner.load(E1 / "quality_test_receipt.json")
        runner.verify_artifact(E1, test_path.name, test_receipt["versions"][VERSION])
        info.update({"test_snapshot": str(test_path.relative_to(common.ROOT)),
                     "test_snapshot_sha256": test_receipt["versions"][VERSION],
                     "test_receipt_sha256": runner.digest(E1 / "quality_test_receipt.json")})
    return info


# ----------------------------------------------------------------- registration
def registration(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = snapshot_info()
    inputs = common.verify_inputs()
    design = {
        "registered_on": "2026-12-15",
        "scope": "historical development: 2024 search/ranking, 2025 validation, 2026 final check",
        "calendar": {"train": [str(common.START.date()), str(TRAIN_END.date())],
                     "validation": ["2025-01-01", str(VAL_END.date())],
                     "test": ["2026-01-01", str(TEST_END.date())]},
        "data_version": VERSION,
        "data": {**info, "inputs": inputs,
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
        "robust_head": {
            "tau": "80th percentile of 2024 Full rewards (training candidates only)",
            "per_fold_score": "frozen reward_score on each usable fold with per-fold s=2*I(rank_ic>0)-1",
            "sign_break": "any usable fold rank_ic <= 0, or fold signs differ, or direction_changes > 0",
            "tail_excess": "max(0, clip(components.h / 10, -3, 3) - 1.0)",
            "fragility": "0.5 * min(1, fold_dispersion/0.5) + 0.5 * tail_excess + 0.5 * I(sign_break)",
            "penalty": "max(0, full_reward - tau) * fragility + 0.15 * I(sign_break)",
            "robust_reward": "full_reward - penalty",
        },
        "diversity": {
            **asdict(DIVERSITY),
            "order": "global greedy by (-robust_reward, len(rpn), key, arm)",
            "skeleton": "formula text with standalone integer literals replaced by W",
            "target_overlap": "sign-invariant holding-target overlap on 2024 standalone targets; "
                              "threshold 0.70 against base and every accepted candidate",
            "quota": "per-arm count <= 20; per-arm family <= 4; per-arm leading operator <= 5",
            "globality": "skeleton and target overlap checked across both arms",
        },
        "validation": {"market": "2025 D2, A2 anchor_zero base fitted on 2024",
                       "family": "frozen robust+diverse shortlist (<=20 per arm), no post-hoc additions",
                       "months": 12, "monthly_coverage_min": .70, "monthly_ic_days_min": 15,
                       "min_positive_months": 8, "max_t_draws": 10000, "block_days": 5,
                       "independent_residual_projection": True},
        "backtest": {
            "2025": "continuous 2025 Account on A2 combined targets for every shortlisted member, "
                    "plus equal-weight top-5 and top-10 baskets per arm; paired full-cost net bp vs base; "
                    "10-day block bootstrap (4000 draws) 90% intervals; monthly/quarterly means",
            "2026": "same frozen shortlist and baskets on D2 test snapshot; 11 complete monthly IC "
                    "segments (Jan-Nov 2026) with family max-t; continuous 2026 full-cost account",
        },
        "inference": "2025 and 2026 are historical checks in this repository; no untouched-forward claim",
        "code": joint.code_hashes(),
    }
    path = out / "prereg.json"
    if path.exists():
        prior = runner.load(path)
        a = {key: value for key, value in prior.items() if key != "code"}
        b = {key: value for key, value in design.items() if key != "code"}
        if a != b:
            raise RuntimeError("robust-head registration changed")
        return prior
    runner.dump(path, design)
    (out / "prereg.sha256").write_text(runner.digest(path) + "\n")
    return design


# ----------------------------------------------------------------------- search
def search(out, seeds=SEEDS, arms=tuple(ARM_POLICY), steps=None, overwrite=False):
    out = Path(out)
    registration(out)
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
                    "rows": [joint._plain(row) for row in search_obj.rows],
                    "qualified": [row.record() for row in search_obj.qualified],
                    "archive": [row.record() for row in search_obj.archive.members()]}
            runner.dump(path, body)
            row = joint._arm_row(body)
            print(f"search {arm} seed={seed}: events={row['events']} ok={row['ok_events']} "
                  f"qualified={row['qualified']} archive={row['archive']} updates={row['updates']} "
                  f"cold={row['cold_steps']} seconds={row['seconds']}", flush=True)
    rows = [joint._arm_row(runner.load(folder / f"{arm}_{seed}.json"))
            for arm in ARM_POLICY for seed in SEEDS if (folder / f"{arm}_{seed}.json").exists()]
    pd.DataFrame(rows).to_csv(out / "search_arms.csv", index=False)
    if all((folder / f"{arm}_{seed}.json").exists() for arm in ARM_POLICY for seed in SEEDS):
        joint.freeze_candidates(out)
    return pd.DataFrame(rows)


def rescore(out, workers=3):
    return joint.rescore(out, workers=workers)


# ----------------------------------------------------------------- robust rank
def _member(item):
    return {"name": f"{item['arm']}_{item['key'][:8]}", "formula": item["formula"],
            "ast": item["ast"], "rpn": item["rpn"],
            "weight": float(np.sign(item["direction"]) * 0.1)}


def train_targets(market, records):
    """Standalone 2024 holding targets for every candidate key and the base."""
    cfg = {**market.config}
    initial = runner.make_pool(market, cfg)
    runner.init_pool(initial, runner.make_grammar(cfg))
    base_scores = _base_score(market, initial)
    base_members = initial.freeze()
    account = common.Account(market, common.START, TRAIN_END)
    base_targets = account.targets(base_scores)
    eligible = market.eligible.to_numpy()
    seen, targets = {}, {}
    for record in records:
        key = record["key"]
        if key in seen:
            continue
        seen[key] = True
        raw = common.values(market, _member(record))
        z = normalize(raw.to_numpy(), eligible, fill=False) * record["direction"]
        signal = pd.DataFrame(z, index=market.eligible.index, columns=market.eligible.columns)
        targets[key] = account.targets(signal)
    return targets, base_targets, base_members, base_scores


def rank(out, overwrite=False):
    """Robust head score + skeleton/target dedup on 2024 information only."""
    out = Path(out)
    path = out / "shortlist.json"
    if path.exists() and not overwrite:
        print("shortlist exists", path, flush=True)
        return runner.load(path)
    frozen = runner.load(out / "frozen_candidates.json")
    full_rows = runner.load(out / "full_scores.json")
    full = {row["key"]: row for row in full_rows if row.get("status") == "ok"}
    ok_rewards = [float(row["full_reward"]) for row in full_rows if row.get("status") == "ok"]
    tau = float(np.quantile(ok_rewards, rh.TAU_QUANTILE))
    records = [rh.robust_record(item, full[item["key"]], tau)
               for item in frozen["candidates"] if item["key"] in full]
    print(f"rank: {len(records)} candidates, tau={tau:.6f}", flush=True)
    market = data_market("train")
    targets, base_targets, base_members, _ = train_targets(market, records)
    del market
    book = rh.OverlapBook(targets)
    accepted, audit = rh.diversify(records, book, base_targets, config=DIVERSITY)
    for row in accepted:
        row["rank_in_arm"] = 0
    for arm in ARM_POLICY:
        ordered = sorted([row for row in accepted if row["arm"] == arm],
                         key=lambda row: (-row["robust_reward"], len(row["rpn"]), row["key"]))
        for index, row in enumerate(ordered, 1):
            row["rank_in_arm"] = index
    lookup = {row["key"]: row for row in accepted}
    table = []
    for row in records:
        item = {key: value for key, value in row.items() if key not in ("ast", "rpn", "components")}
        item.update({f"component_{key}": value for key, value in (row.get("components") or {}).items()})
        item["accepted"] = row["key"] in lookup and lookup[row["key"]]["arm"] == row["arm"]
        item["rank_in_arm"] = lookup[row["key"]]["rank_in_arm"] if item["accepted"] else None
        table.append(item)
    frame = pd.DataFrame(table)
    decision = {(entry["arm"], entry["key"]): entry for entry in audit}
    frame["decision"] = [decision.get((row.arm, row.key), {}).get("reason") for row in frame.itertuples()]
    frame["nearest"] = [decision.get((row.arm, row.key), {}).get("nearest") for row in frame.itertuples()]
    frame["nearest_overlap"] = [decision.get((row.arm, row.key), {}).get("overlap")
                                for row in frame.itertuples()]
    frame.sort_values(["arm", "accepted", "robust_reward"], ascending=[True, False, False]).to_csv(
        out / "robust_scores.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "dedup_audit.csv", index=False)
    # Pairwise overlaps among accepted (for head-diversity audit).
    pairs = []
    for i, left in enumerate(accepted):
        for right in accepted[i + 1:]:
            pairs.append({"left_arm": left["arm"], "left_key": left["key"],
                          "right_arm": right["arm"], "right_key": right["key"],
                          "overlap": book.signed_overlap(left["key"], right["key"])})
    pd.DataFrame(pairs).to_csv(out / "shortlist_overlaps.csv", index=False)
    body = {"prereg_sha256": runner.digest(out / "prereg.json"), "tau": tau,
            "diversity": asdict(DIVERSITY), "counts": {
                arm: sum(1 for row in accepted if row["arm"] == arm) for arm in ARM_POLICY},
            "base": base_members, "accepted": accepted, "validation_opened": False}
    runner.dump(path, body)
    print("shortlist", body["counts"], "skeletons", len({row['skeleton'] for row in accepted}),
          "max_penalty", round(max((r['head_penalty'] for r in accepted), default=0), 3), flush=True)
    return body


# ---------------------------------------------------------------------- helpers
def build_banks(shortlist):
    banks = []
    for arm in ARM_POLICY:
        members = sorted([row for row in shortlist["accepted"] if row["arm"] == arm],
                         key=lambda row: row["rank_in_arm"])
        banks.append({"arm": arm, "seed": 0, "members": [
            {"name": f"{arm}_{index:03d}", "formula": row["formula"], "ast": row["ast"],
             "rpn": row["rpn"], "weight": float(np.sign(row["direction"]) * .1),
             "single_train_pearson_ic": float(row.get("train_ic_signed") or 0.0),
             "key": row["key"], "full_reward": row["full_reward"],
             "robust_reward": row["robust_reward"], "rank_in_arm": row["rank_in_arm"]}
            for index, row in enumerate(members, 1)]})
    return banks


def block_stats(series, *, block=10, draws=4000, seed=20261215):
    values = np.asarray(pd.Series(series).dropna(), dtype=float)
    count = len(values)
    if count < 20:
        mean = float(values.mean()) if count else None
        return {"days": count, "mean": mean, "low90": None, "high90": None, "se": None, "t": None}
    rng = np.random.default_rng(seed)
    starts = rng.integers(count, size=(draws, (count + block - 1) // block))
    ids = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :count] % count
    boot = values[ids].mean(axis=1)
    mean = float(values.mean())
    se = float(boot.std(ddof=1))
    low, high = np.quantile(boot, [.05, .95])
    return {"days": count, "mean": mean, "low90": float(low), "high90": float(high),
            "se": se, "t": mean / se if se > 0 else None}


def _series_stats(diff, start, end):
    diff = diff.loc[pd.Timestamp(start):pd.Timestamp(end)]
    monthly = diff.groupby(diff.index.to_period("M")).mean()
    quarterly = diff.groupby(diff.index.to_period("Q")).mean()
    stats = block_stats(diff)
    nav = (1 + diff.to_numpy() / 1e4).cumprod()
    drawdown = float((nav / np.maximum.accumulate(nav) - 1).min()) if len(nav) else None
    return {"mean_bp": stats["mean"], "low90": stats["low90"], "high90": stats["high90"],
            "block_t": stats["t"], "days": stats["days"],
            "positive_months": int((monthly > 0).sum()), "months": int(len(monthly)),
            "positive_quarters": int((quarterly > 0).sum()), "quarters": int(len(quarterly)),
            "sharpe": float(np.sqrt(365) * diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else None,
            "max_drawdown": drawdown,
            "turnover_mean": None}, monthly, quarterly


def backtest_period(market, generated, shortlist, magnitude, start, end, folder, profile):
    """Paired full-cost accounts for every shortlisted member and top-K baskets."""
    _, base_scores = evaluate.basis(market, generated)
    account = common.Account(market, pd.Timestamp(start), pd.Timestamp(end))
    base_targets = account.targets(base_scores)
    base_book = account.run(base_targets)
    eligible = market.eligible
    raw = {row["key"]: common.values(market, _member(row)) for row in shortlist["accepted"]}
    z = {}
    for key, panel in raw.items():
        values = normalize(panel.to_numpy(), eligible.to_numpy(), fill=True)
        z[key] = pd.DataFrame(values, index=eligible.index, columns=eligible.columns)
    rows, daily = [], {}
    for row in shortlist["accepted"]:
        member = _member(row)
        signed = selection.Candidate(member, row["key"], row["arm"], 0)
        combined = selection.combine(base_scores, [signed], z, eligible, magnitude)
        target = account.targets(combined)
        book = account.run(target)
        diff = book.net_bp - base_book.net_bp
        stats, monthly, quarterly = _series_stats(diff, start, end)
        stats.update({"profile": profile, "kind": "candidate", "arm": row["arm"], "key": row["key"],
                      "formula": row["formula"], "family": row.get("family"),
                      "lead": row["lead"], "skeleton": row["skeleton"],
                      "rank_in_arm": row["rank_in_arm"],
                      "full_reward": row["full_reward"], "robust_reward": row["robust_reward"],
                      "head_penalty": row["head_penalty"],
                      "turnover_mean": float((book.turnover - base_book.turnover).mean())})
        rows.append(stats)
        daily[f"cand:{row['arm']}:{row['key']}"] = diff
    for arm in ARM_POLICY:
        ordered = sorted([row for row in shortlist["accepted"] if row["arm"] == arm],
                         key=lambda row: row["rank_in_arm"])
        for size in BASKET_SIZES:
            members = ordered[:size]
            if len(members) < size:
                continue
            signed = [selection.Candidate(_member(row), row["key"], row["arm"], 0) for row in members]
            combined = selection.combine(base_scores, signed, z, eligible, magnitude)
            target = account.targets(combined)
            book = account.run(target)
            diff = book.net_bp - base_book.net_bp
            stats, monthly, quarterly = _series_stats(diff, start, end)
            stats.update({"profile": profile, "kind": f"top{size}_basket", "arm": arm,
                          "key": f"{arm}_top{size}", "formula": f"equal-weight top{size} {arm}",
                          "family": None, "lead": None, "skeleton": None, "rank_in_arm": None,
                          "full_reward": None, "robust_reward": float(np.mean([m["robust_reward"] for m in members])),
                          "head_penalty": None,
                          "turnover_mean": float((book.turnover - base_book.turnover).mean())})
            rows.append(stats)
            daily[f"basket:{arm}:top{size}"] = diff
    pd.DataFrame(rows).to_csv(folder / f"backtest_{profile}.csv", index=False)
    pd.DataFrame(daily).to_parquet(folder / f"daily_diffs_{profile}.parquet")
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- validate
def validate(out):
    out = Path(out)
    shortlist = runner.load(out / "shortlist.json")
    assert shortlist["prereg_sha256"] == runner.digest(out / "prereg.json")
    folder = out / "validation"
    folder.mkdir(exist_ok=True)
    runner.dump(folder / "access.json", {
        "prereg_sha256": runner.digest(out / "prereg.json"),
        "shortlist_sha256": runner.digest(out / "shortlist.json"),
        "calendar": [str(annual.VALIDATION.date()), str(VAL_END.date())]})
    generated = {"cutoff": str(TRAIN_END.date()), "base": shortlist["base"],
                 "banks": build_banks(shortlist)}
    runner.dump(folder / "generated_bank.json", generated)
    market = data_market("validation")
    spec = evaluate.select(market, generated, annual.VALIDATION, annual.TEST,
                           min_positive_months=annual.MIN_POSITIVE_MONTHS)
    groups, single, selected, alpha_groups, magnitude, rolling, independent, lineage, overlaps, risk, quality, gates = spec
    selected_keys = {f"{arm}_{seed}": [candidate.key for candidate in group]
                     for (arm, seed), group in selected.items()}
    runner.dump(folder / "selected.json", {
        "selected": selected_keys,
        "single": {f"{arm}_{seed}": [c.key for c in group] for (arm, seed), group in single.items()}})
    runner.dump(folder / "gates.json", gates)
    table = pd.DataFrame([{**{key: row.get(key) for key in
                              ("profile", "arm", "seed", "ast_sha256", "formula", "direction", "tokens",
                               "valid", "t", "max_t_pass")}}
                           for row in rolling])
    score_table = pd.DataFrame([dict(row, series=row["series"].tolist()) for row in rolling])
    score_table.to_parquet(folder / "rolling_scores.parquet", index=False)
    table.to_csv(folder / "rolling_summary.csv", index=False)
    pd.DataFrame(lineage).to_csv(folder / "candidate_lineage.csv", index=False)
    pd.DataFrame(overlaps).to_csv(folder / "pairwise_overlap.csv", index=False)
    pd.DataFrame(risk).to_csv(folder / "risk_budget.csv", index=False)
    pd.DataFrame(quality).to_parquet(folder / "residual_quality.parquet", index=False)
    print(f"2025 validation: family gates {gates}", flush=True)
    backtest = backtest_period(market, generated, shortlist, magnitude,
                               annual.VALIDATION, VAL_END, folder, "2025")
    # Merge rolling t / max_t_pass into the candidate backtest table.
    lookup = {}
    for row in rolling:
        lookup.setdefault((row["arm"], row["formula"]), row)
    scores = []
    for row in shortlist["accepted"]:
        record = lookup.get((row["arm"], row["formula"]), {})
        series = record.get("series")
        delta_ic = float(np.mean(series)) if series is not None and len(series) else None
        scores.append({"arm": row["arm"], "key": row["key"], "rank_in_arm": row["rank_in_arm"],
                       "formula": row["formula"], "family": row.get("family"), "lead": row["lead"],
                       "full_reward": row["full_reward"], "robust_reward": row["robust_reward"],
                       "head_penalty": row["head_penalty"], "valid": record.get("valid"),
                       "monthly_delta_ic": delta_ic, "t": record.get("t"),
                       "max_t_pass": record.get("max_t_pass"),
                       "rolling_fields": {k: record.get(k) for k in
                                          ("valid", "t", "max_t_pass") if k in record}})
    pd.DataFrame(scores).to_csv(folder / "rolling_candidates.csv", index=False)
    summary = []
    for arm in ARM_POLICY:
        part = table[table.arm == arm]
        passed = int((part.max_t_pass.fillna(False).astype(bool)).sum()) if len(part) else 0
        bt = backtest[(backtest.arm == arm) & (backtest.kind == "candidate")]
        summary.append({"arm": arm, "evaluated": len(part), "coverage_valid": int(part.valid.sum()),
                        "coverage_rate": float(part.valid.mean()) if len(part) else None,
                        "max_t_pass": passed,
                        "positive_net": int((bt.mean_bp > 0).sum()) if len(bt) else 0,
                        "selected": len(selected_keys.get(f"{arm}_0", []))})
    frame = pd.DataFrame(summary)
    frame.to_csv(folder / "summary.csv", index=False)
    runner.dump(folder / "summary.json", {"arms": summary, "gates": gates, "magnitude": magnitude,
                                          "selected": selected_keys})
    print(frame.to_string(), flush=True)
    return frame


# ------------------------------------------------------------------------ test
def test(out):
    out = Path(out)
    shortlist = runner.load(out / "shortlist.json")
    receipt = runner.load(E1 / "quality_test_receipt.json")
    path = qe.snapshot(E1, VERSION, "test")
    assert path.exists(), "D2 test snapshot missing"
    runner.verify_artifact(E1, path.name, receipt["versions"][VERSION])
    folder = out / "test"
    folder.mkdir(exist_ok=True)
    generated = {"cutoff": str(TRAIN_END.date()), "base": shortlist["base"],
                 "banks": build_banks(shortlist)}
    runner.dump(folder / "access.json", {
        "prereg_sha256": runner.digest(out / "prereg.json"),
        "shortlist_sha256": runner.digest(out / "shortlist.json"),
        "test_snapshot_sha256": receipt["versions"][VERSION],
        "calendar": [str(pd.Timestamp("2026-01-01").date()), str(TEST_END.date())]})
    market = data_market("test")
    _, base_scores = evaluate.basis(market, generated)
    magnitude = .1 * np.mean([abs(member["weight"]) for member in generated["base"]])
    inner = selection.Inner(market, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-01"), base_scores)
    eligible = inner.eligible
    base_values = base_scores.loc[inner.mature].to_numpy()
    rows = []
    for row in shortlist["accepted"]:
        member = _member(row)
        signed = selection.Candidate(member, row["key"], row["arm"], 0)
        raw = common.values(market, member).loc[inner.mature].to_numpy()
        z = normalize(raw, eligible, fill=True)
        joined = base_values + magnitude * signed.sign * z
        ic, levels, coverage = inner.ic(raw, base_values, joined)
        record = inner.record("test", signed, ic, levels, coverage)
        finite = np.asarray(record["series"], dtype=float)
        record.update({"rank_in_arm": row["rank_in_arm"], "family": row.get("family"),
                       "lead": row["lead"], "full_reward": row["full_reward"],
                       "robust_reward": row["robust_reward"], "head_penalty": row["head_penalty"],
                       "monthly_delta_ic": float(np.nanmean(finite)) if np.isfinite(finite).any() else None})
        rows.append(record)
    gate = selection.max_test(rows, inner.segments)
    pd.DataFrame([{key: value for key, value in row.items() if key != "series"}
                  for row in rows]).to_csv(folder / "rolling_summary.csv", index=False)
    pd.DataFrame([dict(row, series=row["series"].tolist()) for row in rows]).to_parquet(
        folder / "rolling_scores.parquet", index=False)
    runner.dump(folder / "gates.json", gate)
    print(f"2026 test: family max-t {gate}", flush=True)
    backtest = backtest_period(market, generated, shortlist, magnitude,
                               pd.Timestamp("2026-01-01"), TEST_END, folder, "2026")
    summary = []
    for arm in ARM_POLICY:
        part = [row for row in rows if row["arm"] == arm]
        bt = backtest[(backtest.arm == arm) & (backtest.kind == "candidate")]
        summary.append({"arm": arm, "evaluated": len(part),
                        "coverage_valid": int(sum(bool(row["valid"]) for row in part)),
                        "max_t_pass": int(sum(bool(row.get("max_t_pass")) for row in part)),
                        "positive_net": int((bt.mean_bp > 0).sum()) if len(bt) else 0,
                        "median_net_bp": float(bt.mean_bp.median()) if len(bt) else None})
    frame = pd.DataFrame(summary)
    frame.to_csv(folder / "summary.csv", index=False)
    runner.dump(folder / "summary.json", {"arms": summary, "gates": gate, "magnitude": magnitude})
    print(frame.to_string(), flush=True)
    return frame


# ---------------------------------------------------------------------- report
def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"
    return str(value)


def _table(frame):
    head = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    body = ["| " + " | ".join(_fmt(item) for item in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, "|" + "---|" * len(frame.columns), *body])


def _load_optional(path):
    return runner.load(path) if Path(path).exists() else None


def _head_summary(frame, accepted, arm):
    old = frame[(frame.arm == arm) & frame.full_reward.notna()].sort_values(
        "full_reward", ascending=False).head(10)
    new = frame[(frame.arm == arm) & frame.accepted].sort_values("rank_in_arm")
    old_keys = set(old.key)
    new_keys = set(new.key)
    return {
        "arm": arm,
        "old_unique_skeletons": old.skeleton.nunique(),
        "old_lead_vwap": int((old.lead == "VwapReversal").sum()),
        "old_lead_counts": dict(old.lead.value_counts()),
        "old_top10_mean_full": float(old.full_reward.mean()),
        "old_top10_head_penalty": float(old.head_penalty.mean()),
        "new_count": len(new),
        "new_unique_skeletons": new.skeleton.nunique(),
        "new_lead_vwap": int((new.lead == "VwapReversal").sum()),
        "new_lead_counts": dict(new.lead.value_counts()),
        "new_top10_mean_full": float(new.full_reward.head(10).mean()),
        "new_top10_mean_robust": float(new.robust_reward.head(10).mean()),
        "old_top10_survivors": int(len(old_keys & new_keys)),
        "old_top5_survivors": int(len(set(old.key.head(5)) & new_keys)),
    }


def _backtest_brief(frame, arm):
    part = frame[(frame.arm == arm) & (frame.kind == "candidate")]
    return {"arm": arm, "candidates": len(part),
            "positive_net": int((part.mean_bp > 0).sum()),
            "median_bp": float(part.mean_bp.median()),
            "mean_bp": float(part.mean_bp.mean()),
            "best_bp": float(part.mean_bp.max()),
            "best_formula": part.sort_values("mean_bp", ascending=False).formula.iloc[0]
            if len(part) else None}


def write_report(out):
    out = Path(out)
    arms = pd.read_csv(out / "search_arms.csv")
    shortlist = runner.load(out / "shortlist.json")
    robust = pd.read_csv(out / "robust_scores.csv")
    audit = pd.read_csv(out / "dedup_audit.csv")
    overlaps = pd.read_csv(out / "shortlist_overlaps.csv")
    rolling = pd.read_csv(out / "validation" / "rolling_summary.csv")
    gates = runner.load(out / "validation" / "gates.json")
    selected = runner.load(out / "validation" / "selected.json")["selected"]
    summary = pd.read_csv(out / "validation" / "summary.csv")
    bt = pd.read_csv(out / "validation" / "backtest_2025.csv")
    rcs = pd.read_csv(out / "validation" / "rolling_candidates.csv")
    cand = bt[bt.kind == "candidate"].merge(
        rcs[["arm", "key", "valid", "monthly_delta_ic", "t", "max_t_pass"]],
        on=["arm", "key"], how="left")
    basket = bt[bt.kind != "candidate"]
    counts = shortlist["counts"]
    head_rows = pd.DataFrame([_head_summary(robust, None, arm) for arm in ARM_POLICY])
    brief25 = pd.DataFrame([_backtest_brief(bt, arm) for arm in ARM_POLICY])
    overlaps_value = overlaps.overlap.dropna()
    style_cols = ["rank_in_arm", "robust_reward", "full_reward", "head_penalty", "lead",
                  "family", "monthly_delta_ic", "t", "max_t_pass", "mean_bp", "low90",
                  "high90", "positive_months", "positive_quarters", "turnover_mean"]
    lines = [
        "# DFQ 奖励头部鲁棒化 + 近重复公式多样化：2024 排序 / 2025 验证 / 2026 最终检查", "",
        "2026-12-15　·　历史开发（2024 搜索与重打分、2025 验证、2026 最终检查）", "",
        "## 摘要", "",
        f"- **规则**：沿用 v1 的 2024 搜索与 Full 重打分（同一 291 条候选，搜索口径未变），"
        f"在候选排序与验证族上做两项预注册改造：Full 奖励高于训练 80 分位 τ={shortlist['tau']:.4f} 的部分按折叠离散度、"
        "符号破裂、极端尾部收益施加鲁棒惩罚；按结构骨架（1 条/骨架）、持仓目标重叠（≤0.70）、"
        "机制家族（每臂 ≤4）与首算子（每臂 ≤5）做全局去重。",
        f"- **头部结构**：新短名单 PPO {counts.get('joint_ppo', 0)} 条、随机 {counts.get('joint_random', 0)} 条，"
        f"骨架唯一 {len({row['skeleton'] for row in shortlist['accepted']})}/{len(shortlist['accepted'])}，"
        f"短名单内最大持仓重叠 {overlaps_value.max():.3f}（中位 {overlaps_value.median():.3f}）。"
        f"旧 Full 奖励前 10 名在 PPO 中仅 {int(head_rows.loc[head_rows.arm == 'joint_ppo', 'old_top10_survivors'].iloc[0])} 条进入新短名单，"
        f"前 5 名仅 {int(head_rows.loc[head_rows.arm == 'joint_ppo', 'old_top5_survivors'].iloc[0])} 条进入。",
        f"- **2025 验证**：新验证族覆盖合格 {int(summary.coverage_valid.sum())}/{int(summary.evaluated.sum())} 条、"
        f"整族 max-t 阈值 {gates['rolling']['cutoff']:.3f}，通过 {int(summary.max_t_pass.sum())}/{int(summary.coverage_valid.sum())}，"
        f"入选 {sum(len(v) for v in selected.values())} 条。",
        f"- **2025 全成本回测**：PPO 短名单 {brief25.loc[brief25.arm == 'joint_ppo', 'positive_net'].iloc[0]}/"
        f"{brief25.loc[brief25.arm == 'joint_ppo', 'candidates'].iloc[0]} 条净增量为正（中位 "
        f"{brief25.loc[brief25.arm == 'joint_ppo', 'median_bp'].iloc[0]:+.3f} bp/日），随机 "
        f"{brief25.loc[brief25.arm == 'joint_random', 'positive_net'].iloc[0]}/"
        f"{brief25.loc[brief25.arm == 'joint_random', 'candidates'].iloc[0]} 条为正（中位 "
        f"{brief25.loc[brief25.arm == 'joint_random', 'median_bp'].iloc[0]:+.3f} bp/日）。",
    ]
    test_folder = out / "test"
    if (test_folder / "backtest_2026.csv").exists():
        bt26 = pd.read_csv(test_folder / "backtest_2026.csv")
        gates26 = runner.load(test_folder / "gates.json")
        summary26 = pd.read_csv(test_folder / "summary.csv")
        rcs26 = pd.read_csv(test_folder / "rolling_summary.csv")
        brief26 = pd.DataFrame([_backtest_brief(bt26, arm) for arm in ARM_POLICY])
        lines += [
            f"- **2026 最终检查**：11 个完整月增量 IC 的家族 max-t 阈值 {gates26['cutoff']:.3f}，"
            f"通过 {int(summary26.max_t_pass.sum())}/{int(summary26.coverage_valid.sum())}（覆盖合格）；"
            f"PPO 短名单 {brief26.loc[brief26.arm == 'joint_ppo', 'positive_net'].iloc[0]}"
            f"/{brief26.loc[brief26.arm == 'joint_ppo', 'candidates'].iloc[0]} 条净增量为正（中位 "
            f"{brief26.loc[brief26.arm == 'joint_ppo', 'median_bp'].iloc[0]:+.3f} bp/日），随机 "
            f"{brief26.loc[brief26.arm == 'joint_random', 'positive_net'].iloc[0]}"
            f"/{brief26.loc[brief26.arm == 'joint_random', 'candidates'].iloc[0]} 条为正（中位 "
            f"{brief26.loc[brief26.arm == 'joint_random', 'median_bp'].iloc[0]:+.3f} bp/日）。",
        ]
    else:
        bt26 = gates26 = summary26 = rcs26 = brief26 = None
        lines.append("- **2026 最终检查**：D2 test 快照未就绪，本轮未执行。")
    lines += [
        "", "## 1. 本轮规则（注册于 `prereg.json`）", "",
        "- **奖励头部鲁棒惩罚**（仅作用于 2024 Full 重打分的候选排序）：",
        "  - τ = 训练候选 Full 奖励的 80 分位；低于 τ 不施加头部惩罚。",
        "  - 每个可用折叠用同一 `reward_score` 单独打分（折叠内 `s=2·I(rank_ic>0)−1`），"
        "`dispersion = 平均折叠分 − 最差折叠分`。",
        "  - `tail_excess = max(0, clip(h/10, −3, 3) − 1)`（`h` 为平均 `tail_bp`，"
        "超过 10bp 的样本内尾部收益视为脆弱）。",
        "  - `sign_break = 任一可用折叠 rank_ic ≤ 0 或折叠符号相反 或 direction_changes > 0`。",
        "  - `penalty = max(0, Full − τ) × (0.5·min(1, dispersion/0.5) + 0.5·tail_excess + 0.5·sign_break) + 0.15·sign_break`，"
        "`robust_reward = Full − penalty`。",
        "- **近重复公式多样化**（2024 独立持仓目标，全局贪心，按 robust_reward 降序）：",
        "  - 结构骨架 = 公式中独立数字窗口替换为 `W`；每臂全局最多 1 条/骨架。",
        "  - 持仓目标重叠 = 符号不变的 2024 独立目标权重重合度；与初始五式、已入选候选均须 ≤ 0.70。",
        "  - 每臂上限：20 条、同一机制家族 ≤4 条、同一首算子 ≤5 条（VwapReversal 在原始候选池中占 ~70%）。",
        "- **2025 验证**：只对冻结短名单做 12 个月覆盖/IC 检验、整族 5 日块 10,000 次 max-t、"
        "A2 锚定、残差独立性与全成本单式增量；短名单不再增补。",
        "- **补充**：2025 统计门通过 0 条，但新 PPO 前 5 等权组合在 2025 连续年度账户上为 "
        "+1.428 bp/日（10 日块 90% 区间 −0.516～3.442，7/12 月为正、3/4 季度为正）；"
        "与 v1 PPO Full 前 5（独立季度账户，均值 −1.26～−1.57 bp/日、0/4 季度为正）相比头部形态明显不同，"
        "但区间跨零只能记为方向性信号。",
        "- **2025/2026 回测口径**：每个候选按 A2 组合目标（新增成员幅度 = 10% × 初始五式平均绝对权重）"
        "构建连续年度全成本账户，与 A2 基础账户配对；日净增量做 10 日块 4,000 次自助 90% 区间；"
        "另测每臂 robust 排名前 5、前 10 的等权组合。2026 用 D2 test 快照，月度 IC 只取 1–11 月 11 个完整月。", "",
        "## 2. 搜索与重打分", "",
        _table(arms[["arm", "seed", "events", "ok_events", "qualified", "archive", "updates", "cold_steps", "seconds"]]),
        "",
        f"- 冻结候选与 v1 相同：PPO {int((robust.arm == 'joint_ppo').sum())} 条、随机 "
        f"{int((robust.arm == 'joint_random').sum())} 条（含跨臂重复公式）；"
        f"Full 重打分成功 {int(robust.full_status.eq('ok').sum())}/{len(robust)} 条，τ={shortlist['tau']:.6f}。",
        "",
        "## 3. 头部结构与去重审计", "",
        _table(head_rows[["arm", "old_unique_skeletons", "old_lead_vwap", "old_top10_mean_full",
                          "old_top10_head_penalty", "new_count", "new_unique_skeletons",
                          "new_lead_vwap", "new_top10_mean_robust", "old_top10_survivors",
                          "old_top5_survivors"]]),
        "",
        "旧 Full 奖励前 10 名（PPO）在新规则下的去向：", "",
    ]
    old_head = robust[(robust.arm == "joint_ppo")].sort_values("full_reward", ascending=False).head(10)
    lines.append(_table(old_head[["formula", "full_reward", "head_penalty", "robust_reward",
                                  "accepted", "decision", "nearest_overlap"]].assign(
        formula=lambda frame: frame.formula.str.slice(0, 60))))
    reasons = audit.groupby(["arm", "reason"]).size().unstack(fill_value=0).reset_index()
    lines += ["", "去重决策计数：", "", _table(reasons), "",
              "按臂的新短名单头部（前 10 条 robust 排名）：", ""]
    for arm in ARM_POLICY:
        part = cand[(cand.arm == arm) & cand.rank_in_arm.notna()].sort_values("rank_in_arm").head(10)
        shown = part[[column for column in style_cols if column in part.columns]].copy()
        shown["rank_in_arm"] = shown["rank_in_arm"].astype(int)
        shown["formula"] = part.formula.str.slice(0, 56).to_numpy()
        lines += [f"**{arm}**", "", _table(shown[["rank_in_arm", "robust_reward", "full_reward",
                                                  "head_penalty", "lead", "family", "monthly_delta_ic",
                                                  "t", "max_t_pass", "mean_bp", "low90", "high90",
                                                  "positive_months", "formula"]]), ""]
    lines += [
        "## 4. 2025 验证与全成本回测", "",
        _table(summary), "",
        f"- max-t 家族 {gates['rolling']['family']} 条、阈值 {gates['rolling']['cutoff']:.3f}；"
        f"independent cutoff={gates['independent'].get('cutoff')}。",
        f"- 入选：{ {arm: len(selected.get(f'{arm}_0', [])) for arm in ARM_POLICY} }。",
        "", "短名单汇总：", "", _table(brief25), "",
        "前 5 / 前 10 等权组合（2025 连续年度账户，全成本）：", "",
    ]
    if len(basket):
        lines.append(_table(basket[["arm", "kind", "mean_bp", "low90", "high90", "positive_months",
                                    "positive_quarters", "sharpe", "max_drawdown", "turnover_mean"]]))
    lines += ["", "## 5. 2026 最终检查（D2 test 快照，未在 v1 联合线中读取）", ""]
    if bt26 is not None:
        cand26 = bt26[bt26.kind == "candidate"].merge(
            rcs26[["arm", "formula", "valid", "monthly_delta_ic", "t", "max_t_pass"]],
            on=["arm", "formula"], how="left")
        passes26 = cand26[cand26.max_t_pass.fillna(False).astype(bool)]
        pass_text = "；".join(
            f"{row.arm} {row.formula[:48]} t={row.t:.2f}、全成本 {row.mean_bp:+.2f} bp/日"
            for row in passes26.itertuples()) if len(passes26) else "无"
        lines += [
            _table(summary26), "",
            f"- max-t 家族 {int(gates26.get('family'))} 条、阈值 {_fmt(gates26.get('cutoff'))}；"
            f"通过者：{pass_text}。",
            "- 通过 IC 多重校正的 3 条候选全成本净增量均为负，经济门槛仍未通过；"
            "短名单整体与 top5/top10 组合在 2026 也为负，未复现 2025 的头部正增量。",
            "", "短名单汇总：", "", _table(brief26), "",
        ]
        basket26 = bt26[bt26.kind != "candidate"]
        if len(basket26):
            lines += ["前 5 / 前 10 等权组合（2026 连续年度账户，全成本）：", "",
                      _table(basket26[["arm", "kind", "mean_bp", "low90", "high90", "positive_months",
                                       "positive_quarters", "sharpe", "max_drawdown", "turnover_mean"]]), ""]
        for arm in ARM_POLICY:
            part = cand26[(cand26.arm == arm) & cand26.rank_in_arm.notna()].sort_values("rank_in_arm").head(10)
            if not len(part):
                continue
            shown = part[["rank_in_arm", "robust_reward", "full_reward", "monthly_delta_ic", "t",
                          "max_t_pass", "mean_bp", "low90", "high90", "positive_months",
                          "turnover_mean", "formula"]].copy()
            shown["rank_in_arm"] = shown["rank_in_arm"].astype(int)
            shown["formula"] = part.formula.str.slice(0, 56).to_numpy()
            lines += [f"**{arm}** 2026 头部：", "", _table(shown), ""]
    else:
        lines += ["- 未执行（D2 test 快照缺失）。", ""]
    lines += [
        "## 6. 与 v1 的位置与解释边界", "",
        "| 项目 | v1（Full 排序，291 条全族） | v2（robust 头部 + 多样化短名单） |",
        "|---|---|---|",
        "| 2025 验证族 | 291 条（有效 274），cutoff 3.248 | "
        f"{len(shortlist['accepted'])} 条（有效 {int(rolling.valid.sum())}），cutoff {gates['rolling']['cutoff']:.3f} |",
        f"| 2025 max-t 通过 / 入选 | 0 / 0 | {int(summary.max_t_pass.sum())} / {sum(len(v) for v in selected.values())} |",
        "| 旧 PPO Full 前 5 的四季度前瞻 | 全部 0/4 季度为正，均值 −1.26 ～ −1.57 bp/日 | "
        f"见上表 2025 全成本回测（新短名单前 5 已换血） |",
        "", "- 本轮没有改搜索与 Full 重打分本身，只改了候选头部排序与验证族构造；"
        "因此差异完全来自“怎么排序、怎么去重”，不是新公式。",
        "- D2 是研究版本；2025/2026 都是仓库内历史数据（2026 在本联合线首次使用，但旧年度实验用过），"
        "不是未触碰前瞻；结论只能作历史开发证据。",
        "- 短名单规则与阈值在 2025 运行前已写入 `prereg.json`；注册后仅补写报告与 2026 读取辅助代码，"
        "数值口径未变，记录在 `amendments.json`。D2 test 快照在注册后由 E1 质量流程补建"
        "（对两个仅尾部有数据的币种做了数值类型清洗），validation 快照与 E1 原回执未改。",
        "- 多种子来自共享市场环境，不能当作独立样本；小样本下区间跨零一律记为精度不足。",
        "- 产物：`prereg.json`、`search/`、`frozen_candidates.json`、`full_scores.csv`、"
        "`robust_scores.csv`、`dedup_audit.csv`、`shortlist.json`、`shortlist_overlaps.csv`、"
        "`validation/*`、`test/*`、`REPORT.md`、`SHA256SUMS`。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "search", "rescore", "rank", "validate", "test", "all", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--seeds", nargs="*", type=int, default=())
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.out
    if args.stage == "freeze":
        registration(out)
    elif args.stage == "search":
        search(out, seeds=tuple(args.seeds) or SEEDS, steps=args.steps)
    elif args.stage == "rescore":
        rescore(out, workers=args.workers)
    elif args.stage == "rank":
        rank(out, overwrite=True)
    elif args.stage == "validate":
        validate(out)
    elif args.stage == "test":
        test(out)
    elif args.stage == "report":
        write_report(out)
    else:
        registration(out)
        search(out, seeds=tuple(args.seeds) or SEEDS, steps=args.steps)
        rescore(out, workers=args.workers)
        rank(out, overwrite=True)
        validate(out)
        if qe.snapshot(E1, VERSION, "test").exists():
            test(out)


if __name__ == "__main__":
    main()
