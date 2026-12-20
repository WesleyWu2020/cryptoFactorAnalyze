"""Preregistered expansion of the fixed-candidate R2/R6 forward-ranking audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import protocol as p, ranking, syntax
from Reinforcement_Learning.grammar import Grammar, Node, VERSION
from Reinforcement_Learning.market import INITIAL_FORMULAS

from .audit import _phase_account, _regimes, _reward_summary, _segments
from .family import aggregate_family, evaluation_plan
from .rewards import METHODS, SCALES, audit_fold, score_candidate

BASE_OUT = p.OUT.parent / "dfq_generalization_2026_12_13"
TOTAL_RANDOM = 75
NEW_RANDOM = TOTAL_RANDOM - p.RANDOM_CANDIDATES
PRIMARY = ("R2_time_median_ic", "R6_robust_composite")


def bank(out):
    """Extend the exact original market-independent sequence without changing old names."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base_body = json.loads((BASE_OUT / "candidate_bank.json").read_text())
    base = base_body["bank"]
    grammar = Grammar(completion_mask=True)
    nodes, _, _, _ = syntax.sample(grammar, p.SEED, p.STEPS)
    initial = {syntax.canonical(grammar.parse_formula(formula)) for formula in INITIAL_FORMULAS.values()}
    known = set(initial)
    result = {name: Node("Neg", (Node("mechanism_" + name),)) for name in p.MECHANISM}
    record = {name: dict(base[name]) for name in p.MECHANISM}
    count = 0
    for node in nodes:
        key = syntax.canonical(node)
        if not node.args or node.repeats_unary() or key in known:
            continue
        known.add(key)
        count += 1
        name = f"random_{count:02d}"
        result[name] = node
        record[name] = {"formula": node.formula(), "rpn": node.rpn(), "ast": node.record(), "direction": 1}
        if count == TOTAL_RANDOM:
            break
    if count != TOTAL_RANDOM:
        raise RuntimeError(f"fixed syntax sequence yielded only {count} candidates")
    for name, old in base.items():
        if json.loads(json.dumps(record[name])) != old:
            raise RuntimeError(f"original candidate changed: {name}")
    body = {"seed": p.SEED, "steps": p.STEPS, "operator_version": VERSION,
            "features": grammar.feature_names, "random_candidates": TOTAL_RANDOM,
            "new_random_candidates": NEW_RANDOM, "parent_bank": str(BASE_OUT / "candidate_bank.json"),
            "parent_bank_sha256": runner.digest(BASE_OUT / "candidate_bank.json"), "bank": record}
    path = out / "candidate_bank.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(body)):
            raise RuntimeError("expanded candidate registration changed")
    else:
        runner.dump(path, body)
    return result, body


def freeze(out):
    """Freeze semantics, candidates and code before any new forward account is opened."""
    out = Path(out)
    _, body = bank(out)
    design = {
        "registered_on": "2026-12-14",
        "scope": "historical development; old cohort exposed, new cohort formula generation is market-independent",
        "folds": p.FOLDS,
        "random_candidates_total": TOTAL_RANDOM,
        "new_random_candidates": NEW_RANDOM,
        "new_names": [f"random_{index:02d}" for index in range(p.RANDOM_CANDIDATES + 1, TOTAL_RANDOM + 1)],
        "candidate_bank_sha256": runner.digest(out / "candidate_bank.json"),
        "primary_population": "new_only",
        "secondary_population": "combined_with_existing_results",
        "primary_methods": list(PRIMARY),
        "all_methods": list(METHODS),
        "reward_scales": SCALES,
        "selection_protocol": "unchanged coverage/core gates; top Fast 10 plus random audit 5 when eligible >15",
        "training_holdings_dedup": "old signatures plus new-cohort replay, equivalent to all 80 before extracting the new cohort",
        "efficient_replay": "reuse old training rows; recompute only 50 new candidates; replay all-candidate RNG and Fast/audit selection",
        "pre_forward_amendments": [
            "include old candidates in training-holdings dedup; no new forward results had been opened",
            "reuse old training rows to avoid timeout; no new frozen training or forward results had been written",
            "add resumable per-candidate checkpoints and progress logs; no scoring or selection changes; second-fold forward not opened"
        ],
        "family_protocol": "unchanged adjacent registered windows and -1/0/+1 phases; complete-family Q25",
        "forward_rule": "freeze candidate bank, training rows and family scores before opening the next-fold stage",
        "success_descriptive_rule": "positive mean Spearman, positive top-decile uplift, and positive Spearman in at least 3 of 4 folds",
        "inference_rule": "no significance claim; report candidate counts and one-candidate top-decile limitation",
        "no_ppo_expansion": True,
        "code": {str(path): runner.digest(path) for path in [
            *sorted(Path(__file__).parent.glob("*.py")),
            Path(ranking.__file__),
        ]},
    }
    path = out / "prereg.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(design)):
            raise RuntimeError("expanded experiment registration changed")
    else:
        runner.dump(path, design)
        (out / "prereg.sha256").write_text(runner.digest(path) + "\n")
    return design


def _audit_scores(frame):
    scores = {row.candidate: {method: getattr(row, method) for method in METHODS}
              for row in frame.itertuples()}
    forward = {row.candidate: row.forward_net_bp for row in frame.itertuples()}
    return audit_fold(scores, forward)


def _save_frames(out, scores, families, folds):
    pd.DataFrame(scores).to_csv(out / "reward_scores.csv", index=False)
    pd.DataFrame(families).to_csv(out / "family_members.csv", index=False)
    summary = {"folds": folds,
               "new_only": _reward_summary({fold: rows["new_only"] for fold, rows in folds.items()}),
               "combined": _reward_summary({fold: rows["combined"] for fold, rows in folds.items()}),
               "primary_population": "new_only", "primary_methods": list(PRIMARY),
               "scope": "historical development, small candidate cross-sections; no untouched-forward claim"}
    runner.dump(out / "reward_audit.json", summary)
    (out / "REPORT.md").write_text(_report(out), encoding="utf-8")
    return summary


def _merge_training_rows(candidates, old_rows, new_rows, seed):
    """Reproduce all-candidate dedup and random audit without recomputing old residual fits."""
    rows = {**old_rows, **new_rows}
    representatives = {}
    for name in candidates:
        if name in old_rows:
            signature = old_rows[name].get("train_holdings_sha256")
            if signature and signature not in representatives:
                representatives[signature] = name
    for name in candidates:
        if name not in new_rows:
            continue
        row = new_rows[name]
        signature = row.get("train_holdings_sha256")
        if row.get("status") == "eligible" and signature in representatives:
            row.update(status="training_holdings_duplicate", representative=representatives[signature])
        elif signature and signature not in representatives:
            representatives[signature] = name
    rng = np.random.default_rng(seed)
    for name in candidates:
        if rows[name].get("status") == "eligible":
            rows[name]["random"] = rng.random()
    broad = sorted(name for name in rows if rows[name].get("status") == "eligible"
                   and all(rows[name].get(method) is not None for method in ranking.CORE))
    fast = ranking.top(rows, "fast", broad, min(len(broad), p.FULL_FAST))
    remainder = sorted(set(broad) - set(fast))
    audit = sorted(rng.choice(remainder, size=min(p.RANDOM_AUDIT, len(remainder)), replace=False).tolist())
    return rows, broad, fast, audit


def _training_fold(out, train_end, test_start, candidates, fold_number):
    """Compute and freeze training-only rows and family accounts for the new cohort."""
    out = Path(out)
    path = out / f"new_frozen_{train_end}.json"
    if path.exists():
        return json.loads(path.read_text())
    progress_path = out / f"new_training_progress_{train_end}.json"
    prereg_sha256 = runner.digest(out / "prereg.json")
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if (progress.get("prereg_sha256") != prereg_sha256
                or progress.get("train_end") != train_end
                or progress.get("test_start") != test_start):
            raise RuntimeError(f"stale training checkpoint: {progress_path}")
        market = None
    else:
        new_names = [f"random_{index:02d}" for index in range(p.RANDOM_CANDIDATES + 1, TOTAL_RANDOM + 1)]
        new_candidates = {name: candidates[name] for name in new_names}
        market = p.stage(train_end, with_labels=True, extended=p.OUT / "ext_train_development.h5")
        new_rows, _, _, _, _, _ = ranking.training_scores(
            market, new_candidates, p.SEED + fold_number, run_accounts=False)
        original = json.loads((p.OUT / f"ranking_frozen_{train_end}.json").read_text())
        rows, broad, fast, audit = _merge_training_rows(
            candidates, original["candidate_rows"], new_rows, p.SEED + fold_number)
        selected_all = list(broad) if len(broad) <= p.FULL_FAST + p.RANDOM_AUDIT else [*fast, *audit]
        selected = [name for name in selected_all if name in new_names]
        new_broad = [name for name in broad if name in new_names]
        progress = {"train_end": train_end, "test_start": test_start, "new_broad": new_broad,
                    "broad_all": broad, "selected_all": selected_all,
                    "selected": selected, "fast": fast, "random_audit": audit,
                    "candidate_rows": rows, "scores": [], "family_members": [],
                    "completed": [], "prereg_sha256": prereg_sha256}
        runner.dump(progress_path, progress)
    pending = [name for name in progress["selected"] if name not in progress["completed"]]
    if pending and market is None:
        market = p.stage(train_end, with_labels=True, extended=p.OUT / "ext_train_development.h5")
    value = ranking.candidate_evaluator(market, candidates) if pending else None
    for name in pending:
        started = pd.Timestamp.now(tz="UTC")
        print(f"expanded training {test_start} {name} begin {started.isoformat()}", flush=True)
        plan = evaluation_plan(candidates[name])
        measured = {}
        parent_book = None
        family_rows = []
        for item in plan:
            key = (item["variant_id"], item["phase"])
            if item["parent"]:
                if parent_book is None:
                    account = _phase_account(market, p.START, train_end, 0)
                    raw = value(candidates[name])
                    parent_book = account.run(account.targets(raw))
                book = parent_book
            else:
                raw = value(item["node"])
                account = _phase_account(market, p.START, train_end, item["phase"])
                book = account.run(account.targets(raw))
            net = float(book.net_bp.mean())
            measured[key] = net
            family_rows.append({"fold": test_start, "candidate": name, "cohort": "new",
                                "family_id": item["family_id"], "variant_id": item["variant_id"],
                                "phase": item["phase"], "formula": item["node"].formula(),
                                "parent": item["parent"], "net_bp": net, "days": len(book)})
        if parent_book is None:
            raise RuntimeError(f"missing parent account: {name}")
        family = aggregate_family(plan, measured)
        scores = score_candidate(progress["candidate_rows"][name], segment_net=_segments(parent_book.net_bp),
                                 family_net=list(measured.values()),
                                 regime_net=_regimes(parent_book.net_bp, market))
        progress["scores"].append({"fold": test_start, "candidate": name, "cohort": "new",
                                   "family_status": family["status"], "family_members": family["measured"],
                                   "forward_net_bp": None, **scores})
        progress["family_members"].extend(family_rows)
        progress["completed"].append(name)
        runner.dump(progress_path, progress)
        print(f"expanded training {test_start} {name} done members={len(plan)}", flush=True)
    body = {key: value for key, value in progress.items()
            if key not in {"completed", "prereg_sha256"}}
    body["forward_opened"] = False
    runner.dump(path, body)
    return body


def _forward_fold(out, frozen, test_end, candidates):
    path = out / f"new_forward_{frozen['train_end']}.json"
    if path.exists():
        return json.loads(path.read_text())["forward_net_bp"]
    test_start = frozen["test_start"]
    market = p.stage(test_end, start=test_start, extended=p.OUT / "ext_train_development.h5")
    if market.labels is not None:
        raise RuntimeError("forward stage unexpectedly exposes labels")
    value = ranking.candidate_evaluator(market, candidates)
    forward = {}
    for name in frozen["selected"]:
        raw = value(candidates[name])
        account = _phase_account(market, test_start, test_end, 0)
        book = account.run(account.targets(raw))
        net = float(book.net_bp.mean())
        forward[name] = net if np.isfinite(net) else None
    runner.dump(path, {"train_end": frozen["train_end"], "forward_net_bp": forward})
    return forward


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    freeze(out)
    candidates, _ = bank(out)
    old_scores = pd.read_csv(BASE_OUT / "reward_scores.csv")
    old_families = pd.read_csv(BASE_OUT / "family_members.csv")
    all_scores, all_families, folds = [], [], {}
    for number, (train_end, test_start, test_end) in enumerate(p.FOLDS):
        frozen = _training_fold(out, train_end, test_start, candidates, number)
        forward = _forward_fold(out, frozen, test_end, candidates)
        new = pd.DataFrame(frozen["scores"])
        if new.empty:
            raise RuntimeError(f"no new candidates survived {test_start}")
        new["forward_net_bp"] = new.candidate.map(forward)
        old = old_scores[old_scores.fold == test_start].copy()
        old["cohort"] = "existing"
        combined = pd.concat([old, new], ignore_index=True)
        folds[test_start] = {"new_only": _audit_scores(new), "combined": _audit_scores(combined),
                             "new_candidates": len(new), "existing_candidates": len(old),
                             "combined_candidates": len(combined)}
        all_scores.extend(combined.to_dict("records"))
        old_family = old_families[old_families.fold == test_start].copy()
        old_family["cohort"] = "existing"
        all_families.extend(pd.concat([old_family, pd.DataFrame(frozen["family_members"])]).to_dict("records"))
        summary = _save_frames(out, all_scores, all_families, folds)
        print(f"expanded {test_start}: {len(new)} new, {len(combined)} combined; "
              f"R2 rho {folds[test_start]['new_only']['R2_time_median_ic']['spearman']}, "
              f"R6 rho {folds[test_start]['new_only']['R6_robust_composite']['spearman']}", flush=True)
    return summary


def _report(out):
    out = Path(out)
    audit = json.loads((out / "reward_audit.json").read_text())
    lines = ["# DFQ 扩展固定候选 R2／R6 复验", "",
             "随机候选由 25 个扩展至 75 个，新增 50 个。旧候选复用已曝光结果；主要口径仅使用新增候选，合并口径为辅助诊断。", "",
             "公式、方向、奖励尺度、候选准入、家族计划和数值评分代码已在读取新增候选下一折收益前冻结；后续仅加入断点续跑与进度日志，详见非数值修订记录。本实验仍是历史开发，不是未触碰前瞻。", "",
             "| 折 | 新增候选 | 旧候选 | 合并候选 |", "|---|---:|---:|---:|"]
    for fold, row in audit["folds"].items():
        lines.append(f"| {fold} | {row['new_candidates']} | {row['existing_candidates']} | {row['combined_candidates']} |")
    for cohort, title in (("new_only", "仅新增候选（主要）"), ("combined", "合并候选库（辅助）")):
        lines += ["", f"## {title}", "",
                  "| 方法 | Spearman 均值 | 正相关折 | Top 10% 提升 bp/日 | Top 10% 正收益比例 |",
                  "|---|---:|---:|---:|---:|"]
        for method in METHODS:
            row = audit[cohort][method]
            lines.append(f"| {method} | {row['spearman_mean']:.4f} | {row['spearman_positive_folds']}/{row['folds']} | "
                         f"{row['top_uplift_bp_mean']:.3f} | {row['top_positive_share_mean']:.3f} |")
    lines += ["", "## 解释边界", "",
              "候选截面仍然很小，Top 10% 可能只有 1–2 个候选；不提供显著性或独立前瞻结论。", "",
              "本次没有扩大 PPO，也没有重新调参。完整逐折明细见 `reward_audit.json`、`reward_scores.csv` 和 `family_members.csv`。"]
    return "\n".join(lines) + "\n"
