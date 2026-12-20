"""DFQ v4: expanded information sources (ext_v2) + cost-aware target layer.

Stages
------
``prereg``  freeze the design on disk before any 2025/2026 outcome is read.
``search``  structured hybrid search on the 2024 ext_v2 market (PPO + random arms).
``rescore`` Full temporal reward for every frozen candidate on 2024 ext_v2.
``rank``    robust-head score + skeleton/target dedup + 2024 standalone net gate.
``validate`` 2025 family: IC coverage screen, daily full-cost net max-t, and the
            holding-period / turnover-control variants compared against the
            paired base account under the same target rule.
``test``    the same frozen family and variants on the 2026 ext_v2 snapshot.
``ceiling`` walk-forward Ridge/GBDT information ceiling on base-23 vs ext-32
            features (2025 and 2026).

Only the target path changes in the cost layer; the signal and A2 weights are
the same as the v3 convention.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import (
    cost_eval,
    head_v3,
    joint,
    joint_head,
    net_eval,
    robust_head as rh,
    source_gate,
    source_panels,
)
from Reinforcement_Learning.dfq_improvements.search_stages import structured
from Reinforcement_Learning.dfq_improvements.structured import StructuredEnv
from Reinforcement_Learning.dfq_robustness import annual, common, selection
from Reinforcement_Learning.dfq_robustness.hybrid import MIXED, run_seed
from Reinforcement_Learning.dfq_robustness.temporal_reward import TemporalReward
from Reinforcement_Learning.grammar import (
    EXT_FEATURES,
    EXT_V2_FEATURES,
    FEATURE_SETS,
    FEATURES,
)
from Reinforcement_Learning.pool import daily_ic, normalize

ROOT = common.ROOT
RUN = ROOT / "Reinforcement_Learning/runs/dfq_source_cost_2026_12_15"
INPUTS = RUN / "inputs"
VERSION = "ext_v2"
SEEDS = (41, 42, 43, 44, 45)
ARM_POLICY = {"joint_ppo": True, "joint_random": False}
BUDGETS = {"joint_ppo": dict(MIXED),
           "joint_random": {"random": 2662, "mutation": 1024, "novelty": 410}}
START = common.START
TRAIN_END = annual.PERIODS["train"][1]
VAL_START = annual.VALIDATION
VAL_END = annual.PERIODS["validation"][1]
TEST_START = annual.TEST
TEST_END = pd.Timestamp("2026-12-06")  # last day in the ext_v2 test snapshot
DIVERSITY = rh.DiversityConfig(per_arm=20, skeleton_cap=1, family_cap=4, lead_cap=5,
                               overlap_limit=0.70, base_limit=0.70)
BASKET_SIZES = (5, 10)
COST_VARIANTS = cost_eval.VARIANTS
NET_BLOCK = 5
NET_DRAWS = 10000
NET_ECONOMIC_FLOOR = 2.0
GATE_RULE = {"coverage_2024_min": 0.80, "max_abs_corr_max": 0.85, "abs_ic_2024_min": 0.01}


# ----------------------------------------------------------------------- helpers
def _code_hashes():
    files = joint.code_hashes()
    for name in ("source_panels.py", "source_gate.py", "cost_eval.py", "source_v4.py",
                 "report_v4.py"):
        path = Path(__file__).resolve().parent / name
        if path.is_file():
            files[str(path.relative_to(ROOT))] = runner.digest(path)
    return files


def _snapshot_info():
    manifest = runner.load(INPUTS / "ext_v2_manifest.json")
    for role, entry in manifest["roles"].items():
        runner.verify_artifact(ROOT, entry["path"], entry["sha256"])
    return {**manifest,
            "manifest_sha256": runner.digest(INPUTS / "ext_v2_manifest.json"),
            "gate_table_sha256": runner.digest(INPUTS / "ext_v2_gate.csv"),
            "base_receipt_validation_sha256": runner.digest(joint_head.E1 / "quality_validation_receipt.json"),
            "base_receipt_test_sha256": runner.digest(joint_head.E1 / "quality_test_receipt.json")}


GATE_EXCLUDE = {
    "flow_price_location_placebo_5m_daily_v6": "negative-control placebo",
    "market_cap_rank": "monotone duplicate of log_market_cap_rank (identical rank IC)",
}


def gate_pass(frame):
    """Pre-registered 2024-only rule for admitting a new field into ext_v2.

    Placebo and monotone-duplicate panels are excluded, and a ``_v3`` mirror is
    dropped whenever its base ``v2`` field already passed (they differ only in
    the zero-activity-bar convention and are near-identical).
    """
    coverage = frame["coverage_2024"]
    corr = frame["max_abs_corr"].fillna(1.0)
    ic = frame["ic_2024"].fillna(0.0)
    passed = (coverage >= GATE_RULE["coverage_2024_min"]) & (corr < GATE_RULE["max_abs_corr_max"]) \
        & (ic.abs() >= GATE_RULE["abs_ic_2024_min"])
    fields = [field for field in frame.loc[passed, "field"].tolist()
              if field not in GATE_EXCLUDE]
    keep = []
    for field in fields:
        # When a v2 field and its activity-consistent v3 mirror both pass,
        # keep the v3 definition: identical signal, but it stays defined on
        # idle zero-activity bars and avoids a one-day synchronous-zero gap.
        if field.endswith("_v3") is False and f"{field}_v3" in fields:
            continue
        keep.append(field)
    return keep


def _gate_check():
    frame = pd.read_csv(INPUTS / "ext_v2_gate.csv")
    selected = gate_pass(frame)
    if set(selected) != set(EXT_V2_FEATURES):
        raise RuntimeError(f"ext_v2 gate mismatch: {sorted(selected)} vs {sorted(EXT_V2_FEATURES)}")
    return frame, selected


def _member(row):
    return {"name": f"{row['arm']}_{row['key'][:8]}", "formula": row["formula"],
            "ast": row["ast"], "rpn": row["rpn"],
            "weight": float(np.sign(row["direction"]) * 0.1)}


def _basket_member(row):
    return {**_member(row), "key": row["key"], "arm": row["arm"]}


def _minimal_row(row):
    keys = ("key", "arm", "formula", "ast", "rpn", "direction", "family", "lead", "skeleton")
    return {key: row.get(key) for key in keys}


def _public_base(base):
    return [{key: member.get(key) for key in ("name", "formula", "ast", "rpn", "weight")}
            for member in base]


def base_scores(market, base_members):
    eligible = market.eligible.to_numpy()
    total = None
    for member in base_members:
        panel = normalize(source_panels.values(market, member).to_numpy(), eligible, fill=True)
        total = member["weight"] * panel if total is None else total + member["weight"] * panel
    return pd.DataFrame(total, index=market.eligible.index, columns=market.eligible.columns)


# ----------------------------------------------------------------- registration
def registration(out=RUN):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = _snapshot_info()
    frame, selected = _gate_check()
    design = {
        "registered_on": "2026-12-15",
        "scope": "historical development: 2024 search/rank/gate, 2025 validation, 2026 check",
        "calendar": {"train": [str(START.date()), str(TRAIN_END.date())],
                     "validation": [str(VAL_START.date()), str(VAL_END.date())],
                     "test": [str(TEST_START.date()), str(TEST_END.date())]},
        "data_version": VERSION,
        "data": info,
        "information_sources": {
            "gate_rule": {**GATE_RULE,
                          "note": "selection uses only 2024 training information (coverage, "
                                  "redundancy vs existing 23 features/base score, |rank IC|)"},
            "gate_table": str((INPUTS / "ext_v2_gate.csv").relative_to(ROOT)),
            "selected": list(EXT_V2_FEATURES),
            "source_families": {
                "cross_asset": "BTC beta (20d/60d), BTC correlation (20d/60d), relative strength 20d",
                "size": "log CMC market-cap rank (dated, no forward fill)",
                "intraday_flow": "volume_concentration_5m_daily, volume_return_corr_5m_daily",
            },
            "excluded_examples": "when both a v2 path field and its v3 mirror pass, the v3 "
                                 "(activity-consistent) definition is kept; market-cap level rank and "
                                 "the flow-location placebo are excluded (monotone duplicate / negative control)",
            "mask": "new panels are NaN wherever the validated D2 rv_5m panel is NaN",
        },
        "grammar": {"kind": "StructuredGrammar", "max_tokens": 16, "depth": 5, "history": 120,
                    "templates": True, "feature_set": VERSION, "window_copies": 10,
                    "features": len(FEATURE_SETS[VERSION])},
        "arms": {arm: {"learned": learned, "budget": BUDGETS[arm]} for arm, learned in ARM_POLICY.items()},
        "seeds": list(SEEDS),
        "steps": 4096,
        "search_reward": "TemporalReward Fast, T2/T3 quarters, minimum_folds=2",
        "candidate_rule": "reason=ok, direction in {-1,+1}, finite directed_target; dedup by "
                          "canonical AST per arm (max Fast reward)",
        "rescore": {"method": "TemporalReward Full on 2024 ext_v2 train market", "minimum_folds": 2,
                    "formula": "0.25 Z(r,.005) + 0.25 Z(h,10) + 0.20 Z(n,2) + 0.15 Z(s,1) + 0.15(2v-1) - penalties"},
        "robust_head": {"tau": "80th percentile of 2024 Full rewards (training candidates only)",
                        "rule": "unchanged from v2/v3 (dispersion, sign_break, tail_excess penalty)"},
        "diversity": {**asdict(DIVERSITY),
                      "order": "global greedy by (-robust_reward, len(rpn), key, arm), before gate"},
        "standalone_gate": "2024 standalone long-short full-cost mean net bp/day > 0, applied "
                          "to the deduplicated shortlist (<=20 per arm) before 2025 is opened",
        "a2_weight": "magnitude = 0.1 * sum(abs(base weights)) (v3 convention)",
        "cost_layer": {
            "variants": list(COST_VARIANTS),
            "hold10": "refresh targets every 2 grid dates (10-day holding)",
            "hold20": "refresh targets every 4 grid dates (20-day holding)",
            "partial50": "w_t = 0.5 w_{t-1} + 0.5 target_t",
            "band02": "per-name no-trade band 2% NAV, gross rescaled if >1",
            "smooth5_hold10": "causal 5-day trailing mean of raw signal, then 10-day holding",
            "comparison": "each variant is paired with the base A2 account under the same target rule",
        },
        "validation": {"market": "2025 ext_v2", "months": 12, "monthly_coverage_min": 0.70,
                       "monthly_ic_days_min": 15, "max_t_draws": NET_DRAWS, "block_days": NET_BLOCK,
                       "primary_endpoint": "paired daily full-cost net bp/day of the A2 overlay vs base "
                                           "on the base (5-day) target rule; monthly-block bootstrap "
                                           "one-sided 90% family max-t; economic floor >= +2 bp/day "
                                           "with 90% family lower bound > 0",
                       "secondary_endpoints": "the same net max-t and economic floor for every cost "
                                              "variant (multiplicity acknowledged as exploratory)",
                       "ic_gate": "rolling monthly delta-IC max-t retained as auxiliary"},
        "test": {"market": "2026 ext_v2 (Jan 1 - Dec 6 2026), 11 complete monthly IC segments",
                 "rule": "same frozen shortlist, variants and thresholds as validation"},
        "inference": "2025 and 2026 are historical checks in this repository; no untouched-forward claim",
        "code": _code_hashes(),
    }
    path = out / "prereg.json"
    if path.exists():
        prior = runner.load(path)
        a = {key: value for key, value in prior.items() if key != "code"}
        b = {key: value for key, value in design.items() if key != "code"}
        if a != b:
            raise RuntimeError("v4 registration changed")
        return prior
    runner.dump(path, design)
    (out / "prereg.sha256").write_text(runner.digest(path) + "\n")
    return design


# ----------------------------------------------------------------------- search
def search(out=RUN, seeds=SEEDS, arms=tuple(ARM_POLICY), overwrite=False):
    out = Path(out)
    registration(out)
    market = source_panels.data_market("train")
    cfg = {**market.config}
    folder = out / "search"
    folder.mkdir(exist_ok=True)
    for arm in arms:
        for seed in seeds:
            path = folder / f"{arm}_{seed}.json"
            if path.exists() and not overwrite:
                print("exists", path.name, flush=True)
                continue
            started = time.perf_counter()
            grammar = structured(cfg, templates=True, feature_set=VERSION)
            scorer = TemporalReward(market, cfg, grammar, fast=True, minimum_folds=2)
            search_obj, summary = run_seed(
                lambda: structured(cfg, templates=True, feature_set=VERSION), StructuredEnv,
                scorer, cfg, seed, learned=ARM_POLICY[arm], mode="mixed", budget=BUDGETS[arm])
            body = {"arm": arm, "seed": seed, "steps": cfg["steps"], "budget": BUDGETS[arm],
                    "seconds": round(time.perf_counter() - started, 2), "summary": summary,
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


# ---------------------------------------------------------------------- rescore
_WORKER: dict = {}


def _init_rescore():
    market = source_panels.data_market("train")
    cfg = {**market.config}
    grammar = structured(cfg, templates=True, feature_set=VERSION)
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
        folds = [{key: entry.get(key) for key in joint.FOLD_KEYS if key in entry}
                 for entry in result.get("folds", [])]
        rows.append(joint._plain({
            "key": item["key"], "arm": item["arm"], "status": result.get("status"),
            "full_reward": result.get("reward"), "available_folds": result.get("available_folds"),
            "cold_start_folds": result.get("cold_start_folds"),
            "direction_changes": result.get("direction_changes"),
            "components": result.get("components") or {}, "folds": folds,
            "train_ic_signed": float(ic[usable].mean()) if usable.any() else None,
            "train_ic_days": int(usable.sum())}))
    return rows


def rescore(out=RUN, workers=3, chunk=4):
    out = Path(out)
    if not (out / "prereg.json").exists():
        registration(out)
    frozen = runner.load(out / "frozen_candidates.json")
    items = [{"key": item["key"], "arm": item["arm"], "formula": item["formula"],
              "direction": item["direction"]} for item in frozen["candidates"]]
    path = out / "full_scores.json"
    done = {row["key"]: row for row in runner.load(path)} if path.exists() else {}
    pending = [item for item in items if item["key"] not in done]
    chunks = [pending[index:index + chunk] for index in range(0, len(pending), chunk)]
    if chunks:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                 initializer=_init_rescore) as pool:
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
        flat = {key: row.get(key) for key in ("key", "arm", "status", "full_reward",
                                              "available_folds", "direction_changes",
                                              "train_ic_signed", "train_ic_days")}
        for name, value in (row.get("components") or {}).items():
            flat[name] = value
        table.append(flat)
    pd.DataFrame(table).to_csv(out / "full_scores.csv", index=False)
    print(f"full rescore complete: {len(rows)} candidates", flush=True)
    return rows


# ------------------------------------------------------------------------ rank
def train_targets(market, records):
    cfg = {**market.config}
    initial = runner.make_pool(market, cfg)
    runner.init_pool(initial, source_panels.parser_for(market))
    base_members = initial.freeze()
    scores = base_scores(market, base_members)
    account = common.Account(market, START, TRAIN_END)
    base_targets = account.targets(scores)
    eligible = market.eligible.to_numpy()
    seen, targets = {}, {}
    for record in records:
        key = record["key"]
        if key in seen:
            continue
        seen[key] = True
        raw = source_panels.values(market, _member(record))
        z = normalize(raw.to_numpy(), eligible, fill=False) * record["direction"]
        signal = pd.DataFrame(z, index=market.eligible.index, columns=market.eligible.columns)
        targets[key] = account.targets(signal)
    return targets, base_targets, base_members, scores


def rank(out=RUN, workers=2, overwrite=False):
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
    market = source_panels.data_market("train")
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
    pairs = []
    for index, left in enumerate(accepted):
        for right in accepted[index + 1:]:
            pairs.append({"left_arm": left["arm"], "left_key": left["key"],
                          "right_arm": right["arm"], "right_key": right["key"],
                          "overlap": book.signed_overlap(left["key"], right["key"])})
    pd.DataFrame(pairs).to_csv(out / "shortlist_overlaps.csv", index=False)
    # ---- 2024 standalone full-cost gate -----------------------------------
    public_base = _public_base(base_members)
    magnitudes = net_eval.magnitude_stats(public_base)
    print(f"standalone gate: {len(accepted)} dedup candidates, magnitude={magnitudes['new']:.6f}", flush=True)
    standalone_rows = [_minimal_row(row) for row in accepted]
    srecords, _, _ = cost_eval.run_candidates(
        "train", START, TRAIN_END, standalone_rows, public_base, magnitudes["new"],
        variants=("standalone",), workers=workers, save_daily=False, label="standalone_2024")
    audit_rows = []
    for row in accepted:
        record = srecords.get(row["key"], {})
        block = record.get("standalone") or {}
        value = block.get("net_bp")
        keep = record.get("status") == "ok" and value is not None and value > 0
        audit_rows.append({"key": row["key"], "arm": row["arm"], "formula": row["formula"],
                           "rank_in_arm": row["rank_in_arm"],
                           "robust_reward": row["robust_reward"],
                           "standalone_net_2024": value,
                           "standalone_turnover_2024": block.get("turnover"),
                           "standalone_fee_2024": block.get("fee_bp"),
                           "standalone_slip_2024": block.get("slip_bp"),
                           "status": record.get("status"),
                           "reason": "accepted" if keep else "standalone_net<=0"})
        row["standalone_net_2024"] = value
        row["standalone_turnover_2024"] = block.get("turnover")
        row["gate"] = "accepted" if keep else "standalone_net<=0"
    pd.DataFrame(audit_rows).to_csv(out / "gate_audit.csv", index=False)
    accepted = [row for row in accepted if row["gate"] == "accepted"]
    for arm in ARM_POLICY:
        ordered = sorted([row for row in accepted if row["arm"] == arm],
                         key=lambda row: (-row["robust_reward"], len(row["rpn"]), row["key"]))
        for index, row in enumerate(ordered, 1):
            row["rank_in_arm"] = index
    body = {"prereg_sha256": runner.digest(out / "prereg.json"), "tau": tau,
            "magnitude": magnitudes, "diversity": asdict(DIVERSITY),
            "counts": {arm: sum(1 for row in accepted if row["arm"] == arm) for arm in ARM_POLICY},
            "base": public_base, "accepted": accepted, "validation_opened": False,
            "standalone_gate": {"rule": "2024 standalone full-cost mean net bp/day > 0",
                                "pre_gate": len(audit_rows), "passed": len(accepted)}}
    runner.dump(path, body)
    print("shortlist", body["counts"], "skeletons", len({row["skeleton"] for row in accepted}),
          "gate passed", len(accepted), "of", len(audit_rows), flush=True)
    return body


# -------------------------------------------------------------------- period runs
def _variant_reports(series, gate_row):
    stats = joint_head.block_stats(series, block=10, draws=4000) if series is not None else {}
    monthly = series.groupby(series.index.to_period("M")).mean() if series is not None else pd.Series(dtype=float)
    quarterly = series.groupby(series.index.to_period("Q")).mean() if series is not None else pd.Series(dtype=float)
    mean = stats.get("mean")
    low = stats.get("low90")
    return {
        "mean_bp": mean, "low90": low, "high90": stats.get("high90"),
        "block_t": stats.get("t"), "days": stats.get("days"),
        "positive_months": int((monthly > 0).sum()), "months": int(len(monthly)),
        "positive_quarters": int((quarterly > 0).sum()), "quarters": int(len(quarterly)),
        "net_t": gate_row.get("t"), "net_mde_bp": gate_row.get("mde_bp"),
        "net_power_2bp": gate_row.get("power_2bp"),
        "net_low90_boot": gate_row.get("low90"), "net_high90_boot": gate_row.get("high90"),
        "net_max_t_pass": bool(gate_row.get("max_t_pass")),
        "economic_pass": bool(mean is not None and mean >= NET_ECONOMIC_FLOOR
                              and low is not None and low > 0),
    }


def run_period(out, *, folder_name, role, start, end, inner_start, inner_outer,
               profile, workers=4):
    out = Path(out)
    shortlist = runner.load(out / "shortlist.json")
    assert shortlist["prereg_sha256"] == runner.digest(out / "prereg.json")
    folder = out / folder_name
    folder.mkdir(exist_ok=True)
    runner.dump(folder / "access.json", {
        "prereg_sha256": runner.digest(out / "prereg.json"),
        "shortlist_sha256": runner.digest(out / "shortlist.json"),
        "calendar": [str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())]})
    base = shortlist["base"]
    magnitudes = shortlist.get("magnitude") or net_eval.magnitude_stats(base)
    rows = shortlist["accepted"]
    if not rows:
        raise RuntimeError("empty shortlist")
    task_rows = [_minimal_row(row) for row in rows]
    basket_specs = []
    for arm in ARM_POLICY:
        ordered = sorted([row for row in rows if row["arm"] == arm],
                         key=lambda row: row["rank_in_arm"])
        for size in BASKET_SIZES:
            members = ordered[:size]
            if len(members) == size:
                key = f"{arm}_top{size}"
                task_rows.append({"key": key, "arm": arm,
                                  "formula": f"equal-weight top{size} {arm}",
                                  "basket": [_basket_member(row) for row in members]})
                basket_specs.append({"key": key, "arm": arm, "kind": f"top{size}_basket"})
    print(f"{profile}: {len(rows)} candidates, magnitude new={magnitudes['new']:.6f}, "
          f"variants={COST_VARIANTS}", flush=True)
    records, daily, calendar = cost_eval.run_candidates(
        role, start, end, task_rows, base, magnitudes["new"], variants=COST_VARIANTS,
        workers=workers, save_daily=True, chunk=1, label=f"{profile} cost")
    calendar_index = pd.to_datetime(calendar)
    window = calendar_index[(calendar_index >= pd.Timestamp(start))
                            & (calendar_index <= pd.Timestamp(end))]
    # ---- rolling monthly delta IC (auxiliary gate) -------------------------
    market = source_panels.data_market(role)
    scores_base = base_scores(market, base)
    inner = selection.Inner(market, pd.Timestamp(inner_start), pd.Timestamp(inner_outer), scores_base)
    eligible = inner.eligible
    base_values = scores_base.loc[inner.mature].to_numpy()
    rolling_rows = []
    for row in rows:
        member = _member(row)
        signed = selection.Candidate(member, row["key"], row["arm"], 0)
        raw = source_panels.values(market, member).loc[inner.mature].to_numpy()
        z = normalize(raw, eligible, fill=True)
        joined = base_values + magnitudes["new"] * row["direction"] * z
        ic, levels, coverage = inner.ic(raw, base_values, joined)
        record = inner.record(profile, signed, ic, levels, coverage)
        record.update({"rank_in_arm": row["rank_in_arm"], "family": row.get("family"),
                       "lead": row.get("lead"), "skeleton": row.get("skeleton"),
                       "full_reward": row.get("full_reward"),
                       "robust_reward": row.get("robust_reward"),
                       "standalone_net_2024": row.get("standalone_net_2024")})
        rolling_rows.append(record)
    ic_gate = selection.max_test(rolling_rows, inner.segments, draws=10000)
    ic_lookup = {(row["arm"], row["formula"]): row for row in rolling_rows}
    # ---- daily net series per variant -------------------------------------
    series_map = {}
    for row in rows:
        key = row["key"]
        block = daily.get(key, {})
        series_map[key] = {}
        for variant in COST_VARIANTS:
            if variant in block:
                series_map[key][variant] = pd.Series(block[variant], index=calendar_index).loc[window]
    valid_keys = [row["key"] for row in rows
                  if bool(ic_lookup.get((row["arm"], row["formula"]), {}).get("valid"))]
    net_gates = {}
    for variant in COST_VARIANTS:
        mapping = {key: series_map[key][variant] for key in valid_keys
                   if key in series_map and variant in series_map[key]}
        net_gates[variant] = head_v3.max_test_net(mapping, draws=NET_DRAWS, block=NET_BLOCK)
    # ---- candidate table ---------------------------------------------------
    backtest_rows, long_rows = [], []
    for row in rows:
        key = row["key"]
        record = records.get(key, {})
        ic_record = ic_lookup.get((row["arm"], row["formula"]), {})
        base_series = series_map.get(key, {}).get("base")
        base_stats = _variant_reports(base_series, net_gates["base"]["rows"].get(key, {}))
        overlay = (record.get("variants") or {}).get("base") or {}
        standalone = record.get("standalone") or {}
        flat = {
            "profile": profile, "key": key, "arm": row["arm"],
            "rank_in_arm": row["rank_in_arm"], "formula": row["formula"],
            "family": row.get("family"), "lead": row.get("lead"),
            "skeleton": row.get("skeleton"), "full_reward": row.get("full_reward"),
            "robust_reward": row.get("robust_reward"),
            "head_penalty": row.get("head_penalty"),
            "standalone_net_2024": row.get("standalone_net_2024"),
            "standalone_net_bp": standalone.get("net_bp"),
            "standalone_turnover": standalone.get("turnover"),
            "coverage_valid": bool(ic_record.get("valid")),
            "monthly_delta_ic": (float(np.nanmean(ic_record.get("series", [np.nan])))
                                 if ic_record.get("series") is not None else None),
            "ic_t": ic_record.get("t"), "ic_max_t_pass": ic_record.get("max_t_pass"),
            "price_pnl_bp": overlay.get("price_pnl_bp"), "funding_bp": overlay.get("funding_bp"),
            "fee_bp": overlay.get("fee_bp"), "slip_bp": overlay.get("slip_bp"),
            "turnover_mean": overlay.get("turnover"),
            **base_stats,
        }
        for variant in COST_VARIANTS:
            stats = _variant_reports(series_map.get(key, {}).get(variant),
                                     net_gates[variant]["rows"].get(key, {}))
            block = (record.get("variants") or {}).get(variant) or {}
            for name, value in stats.items():
                flat[f"{variant}_{name}"] = value
            long_rows.append({
                "profile": profile, "key": key, "arm": row["arm"], "rank_in_arm": row["rank_in_arm"],
                "formula": row["formula"], "family": row.get("family"), "lead": row.get("lead"),
                "variant": variant, "mean_bp": stats["mean_bp"], "low90": stats["low90"],
                "high90": stats["high90"], "block_t": stats["block_t"], "net_t": stats["net_t"],
                "net_max_t_pass": stats["net_max_t_pass"], "economic_pass": stats["economic_pass"],
                "positive_months": stats["positive_months"], "months": stats["months"],
                "positive_quarters": stats["positive_quarters"], "quarters": stats["quarters"],
                "fee_bp": block.get("fee_bp"), "slip_bp": block.get("slip_bp"),
                "funding_bp": block.get("funding_bp"), "price_pnl_bp": block.get("price_pnl_bp"),
                "turnover": block.get("turnover"), "valid": flat["coverage_valid"]})
        backtest_rows.append(flat)
    frame = pd.DataFrame(backtest_rows)
    frame.to_csv(folder / f"backtest_{profile}.csv", index=False)
    pd.DataFrame(long_rows).to_csv(folder / f"variants_{profile}.csv", index=False)
    # ---- basket table ------------------------------------------------------
    basket_rows, basket_long = [], []
    for spec in basket_specs:
        key = spec["key"]
        record = records.get(key, {})
        flat = {"profile": profile, "kind": spec["kind"], "arm": spec["arm"], "key": key,
                "formula": record.get("formula"), "status": record.get("status")}
        for variant in COST_VARIANTS:
            series = None
            block = daily.get(key, {})
            if variant in block:
                series = pd.Series(block[variant], index=calendar_index).loc[window]
            stats = _variant_reports(series, {})
            bucket = net_gates.setdefault("basket", {})
            bucket_series = pd.Series(block[variant], index=calendar_index).loc[window] if variant in block else None
            for name in ("mean_bp", "low90", "high90", "block_t", "positive_months", "months",
                         "positive_quarters", "quarters"):
                flat[f"{variant}_{name}"] = stats[name]
            metrics = (record.get("variants") or {}).get(variant) or {}
            flat[f"{variant}_fee_bp"] = metrics.get("fee_bp")
            flat[f"{variant}_slip_bp"] = metrics.get("slip_bp")
            flat[f"{variant}_turnover"] = metrics.get("turnover")
            flat[f"{variant}_price_pnl_bp"] = metrics.get("price_pnl_bp")
            flat[f"{variant}_funding_bp"] = metrics.get("funding_bp")
            basket_long.append({"profile": profile, "kind": spec["kind"], "arm": spec["arm"],
                                "key": key, "variant": variant, **stats,
                                "fee_bp": metrics.get("fee_bp"), "slip_bp": metrics.get("slip_bp"),
                                "turnover": metrics.get("turnover")})
        basket_rows.append(flat)
    pd.DataFrame(basket_rows).to_csv(folder / f"baskets_{profile}.csv", index=False)
    pd.DataFrame(basket_long).to_csv(folder / f"baskets_long_{profile}.csv", index=False)
    # ---- persist series / rolling / gates ---------------------------------
    series_frame = {}
    for key, block in daily.items():
        for variant, values in block.items():
            series_frame[f"{key}|{variant}"] = values
    pd.DataFrame(series_frame, index=calendar_index).to_parquet(folder / f"daily_diffs_{profile}.parquet")
    rolling_table = pd.DataFrame([{key: value for key, value in row.items() if key != "series"}
                                  for row in rolling_rows])
    rolling_table.to_csv(folder / "rolling_summary.csv", index=False)
    pd.DataFrame([dict(row, series=np.asarray(row["series"], dtype=float).tolist())
                  for row in rolling_rows]).to_parquet(folder / "rolling_scores.parquet", index=False)
    runner.dump(folder / "gates.json", {"net": net_gates, "ic": ic_gate, "magnitude": magnitudes,
                                        "variants": list(COST_VARIANTS)})
    selected = {arm: [row.key for row in frame.itertuples()
                      if row.arm == arm and bool(row.net_max_t_pass) and row.mean_bp > 0]
                for arm in ARM_POLICY}
    runner.dump(folder / "selected.json", {"selected": selected})
    # ---- summary -----------------------------------------------------------
    summary_rows = []
    for arm in ARM_POLICY:
        part = frame[frame.arm == arm]
        item = {"arm": arm, "evaluated": len(part),
                "coverage_valid": int(part.coverage_valid.fillna(False).astype(bool).sum()),
                "ic_max_t_pass": int(part.ic_max_t_pass.fillna(False).astype(bool).sum()),
                "selected": len(selected.get(arm, []))}
        for variant in COST_VARIANTS:
            column = f"{variant}_mean_bp"
            item[f"{variant}_positive"] = int((part[column] > 0).sum())
            item[f"{variant}_median_bp"] = float(part[column].median()) if len(part) else None
            item[f"{variant}_net_max_t_pass"] = int(
                part[f"{variant}_net_max_t_pass"].fillna(False).astype(bool).sum())
            item[f"{variant}_economic_pass"] = int(
                part[f"{variant}_economic_pass"].fillna(False).astype(bool).sum())
        summary_rows.append(item)
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(folder / "summary.csv", index=False)
    variant_summary = {}
    for variant in COST_VARIANTS:
        gate = net_gates[variant]
        variant_summary[variant] = {
            "family": gate.get("family"), "cutoff": gate.get("cutoff"),
            "pass": int(sum(1 for row in gate.get("rows", {}).values() if row.get("max_t_pass"))),
            "rows": gate.get("rows", {})}
    runner.dump(folder / "summary.json", {
        "arms": summary_rows, "gates": {"ic": ic_gate}, "net_gates": variant_summary,
        "magnitude": magnitudes, "selected": selected, "cost_variants": list(COST_VARIANTS)})
    print(f"{profile} base net gate: family={net_gates['base'].get('family')} "
          f"cutoff={net_gates['base'].get('cutoff')} "
          f"pass={variant_summary['base']['pass']}", flush=True)
    for variant in COST_VARIANTS:
        print(f"  {variant}: family={variant_summary[variant]['family']} "
              f"cutoff={variant_summary[variant]['cutoff']} pass={variant_summary[variant]['pass']}",
              flush=True)
    print(summary_frame.to_string(), flush=True)
    del market
    return summary_frame, frame


def validate(out=RUN, workers=4):
    return run_period(out, folder_name="validation", role="validation", start=VAL_START,
                      end=VAL_END, inner_start=VAL_START, inner_outer=TEST_START,
                      profile="2025", workers=workers)


def test(out=RUN, workers=4):
    return run_period(out, folder_name="test", role="test", start=TEST_START,
                      end=TEST_END, inner_start=TEST_START,
                      inner_outer=pd.Timestamp("2026-12-01"), profile="2026", workers=workers)


# -------------------------------------------------------------------- ceiling
def _rows_for(panel, X, date_mask, require_label=True):
    Xs, ys, codes = [], [], []
    index = np.where(date_mask)[0]
    for code, t in enumerate(index):
        mask = panel.eligible[t].copy()
        if require_label:
            mask &= np.isfinite(panel.y[t])
        if int(mask.sum()) < 2:
            continue
        Xs.append(X[t, mask])
        ys.append(panel.y[t, mask] if require_label else np.zeros(int(mask.sum()), dtype=np.float32))
        codes.append(np.full(int(mask.sum()), code, dtype=np.int32))
    if not Xs:
        return (np.zeros((0, X.shape[-1]), dtype=np.float32), np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.int32))
    return (np.concatenate(Xs).astype(np.float32), np.concatenate(ys).astype(np.float32),
            np.concatenate(codes))


def _predict(panel, model, sign, X, date_mask):
    out = np.full((panel.T, panel.N), np.nan, dtype=float)
    for t in np.where(date_mask)[0]:
        mask = panel.eligible[t]
        if not mask.any():
            continue
        out[t, mask] = sign * model.predict(X[t, mask])
    return out


def ceiling_stage(out=RUN):
    from Reinforcement_Learning.dfq_improvements import ceiling
    out = Path(out)
    folder = out / "diagnostics"
    folder.mkdir(exist_ok=True)
    shortlist = runner.load(out / "shortlist.json")
    base = shortlist["base"]
    magnitudes = shortlist.get("magnitude") or net_eval.magnitude_stats(base)
    base_features = list(FEATURES + EXT_FEATURES)
    ext_features = list(FEATURE_SETS[VERSION])
    rows = []
    periods = (
        ("2025", "validation", "2024-01-01", "2024-12-31", "2025-01-01", str(VAL_END.date())),
        ("2026", "test", "2024-01-01", "2025-12-31", "2026-01-01", str(TEST_END.date())),
    )
    for label, role, train_start, train_end, test_start, test_end in periods:
        market = source_panels.data_market(role)
        panel = ceiling.PanelData(market)
        dates = panel.dates
        train_mask = ((dates >= pd.Timestamp(train_start)) & (dates <= pd.Timestamp(train_end))
                      & (dates <= pd.Timestamp(test_start) - pd.Timedelta(days=6)))
        test_mask = (dates >= pd.Timestamp(test_start)) & (dates <= pd.Timestamp(test_end))
        scores_base = base_scores(market, base)
        account = common.Account(market, pd.Timestamp(test_start), pd.Timestamp(test_end))
        base_targets = account.targets(scores_base)
        base_book = account.run(base_targets)
        for features, tag in ((base_features, "base23"), (ext_features, "ext32")):
            columns = [panel.names.index(name) for name in features]
            X = panel.X[..., columns]
            X_train, y_train, codes = _rows_for(panel, X, train_mask)
            print(f"{label} {tag}: train rows {len(y_train)}, cols {len(columns)}", flush=True)
            for name, fitter in (("ridge", ceiling._fit_ridge), ("gbdt", ceiling._fit_gbdt)):
                started = time.perf_counter()
                model, train_ic, info = fitter(X_train, y_train, codes)
                print(f"  {label} {tag} {name} fit {time.perf_counter() - started:.1f}s", flush=True)
                sign = 1.0 if (train_ic or 0.0) >= 0 else -1.0
                prediction = _predict(panel, model, sign, X, test_mask)
                result = ceiling.evaluate_prediction(
                    market, prediction, scores_base, base_book, base_targets,
                    test_start, test_end, magnitudes, f"{tag}_{name}")
                result.update({"period": label, "feature_set": tag, "train_ic": train_ic,
                               "sign": int(sign), **info})
                rows.append(result)
        del market, panel
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "information_ceiling_ext_v2.csv", index=False)
    runner.dump(folder / "information_ceiling_ext_v2.json", {"rows": rows})
    print(frame[["period", "feature_set", "model", "rank_ic", "base_rank_ic",
                 "standalone_net_bp", "overlay_new_mean_bp"]].round(4).to_string(), flush=True)
    return frame


# ----------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prereg", "search", "rescore", "rank", "validate",
                                         "test", "ceiling", "report"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "prereg":
        registration(args.out)
        print("prereg written", runner.digest(args.out / "prereg.json"), flush=True)
    elif args.stage == "search":
        search(args.out)
    elif args.stage == "rescore":
        rescore(args.out, workers=args.workers)
    elif args.stage == "rank":
        rank(args.out, workers=args.workers)
    elif args.stage == "validate":
        validate(args.out, workers=args.workers)
    elif args.stage == "test":
        test(args.out, workers=args.workers)
    elif args.stage == "ceiling":
        ceiling_stage(args.out)
    elif args.stage == "report":
        from Reinforcement_Learning.dfq_improvements import report_v4
        report_v4.write_report(args.out)


if __name__ == "__main__":
    main()
