"""Fixed-candidate R0-R6, family, five-account and negative-control experiment."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import protocol as p, ranking
from Reinforcement_Learning.dfq_robustness.common import Account
from Reinforcement_Learning.pool import normalize

from . import accounts
from .consensus import DIMENSIONS, negative_control_blocks
from .family import aggregate_family, evaluation_plan
from .mechanisms import MECHANISMS, SHARES
from .rewards import SCALES, audit_fold, score_candidate
from .tasks import causal_states

SOURCE = p.OUT
SEARCH_ARTIFACTS = ("search_smoke.json", "cross_time_ppo_events.json", "matched_random_events.json",
                    "mechanism_events.json", "mechanism_rejections.json")


def _design(folds=None):
    return {
        "scope": "historical development only; no untouched forward claim",
        "source_run": str(SOURCE), "folds": folds or p.FOLDS,
        "family": {"windows": "one adjacent registered-window mutation", "phases": [-1, 0, 1],
                   "aggregation": "Q25; complete plan required; no best-member selection"},
        "reward_methods": ["R0", "R1", "R2", "R3", "R4", "R5", "R6"],
        "reward_scales": SCALES,
        "accounts": {"names": list(accounts.ACCOUNT_NAMES), "risk_share": .10,
                     "risk_match": "D volatility / A volatility on trailing 60 training days, minimum 40"},
        "cross_time_ppo": {"task_registration": "causal complete quarters with matured labels",
                           "batch_size": 1, "resample": "before every PPO rollout", "smoke_steps": 64},
        "mechanisms": {"names": list(MECHANISMS), "budget_shares": SHARES,
                       "smoke_random_actions": 512,
                       "scope": "constraint and random wiring executed; full four-source allocation not yet run"},
        "consensus": {"dimensions": list(DIMENSIONS), "seed_role": "diagnostic_only",
                      "behavior": "signed holdings plus net-return correlation; exact target identity in smoke"},
        "negative_control": {"block_days": 20, "shift_blocks": 1, "no_new_label_observations": True,
                             "scope": "fixed-candidate training pipeline, not full-PPO false-discovery rate"},
        "code": {str(path): runner.digest(path) for path in Path(__file__).parent.glob("*.py")}}


def _old_ledgers():
    frame = pd.read_parquet(SOURCE / "ranking_ledgers.parquet")
    frame["fold"] = frame.fold.astype(str)
    return frame


def _one_ledger(frame, fold, split, name):
    rows = frame[(frame.fold == fold) & (frame.split == split) & (frame.index.get_level_values(0) == name)]
    if rows.empty:
        return None
    return rows.droplevel(0)


def _segments(series, count=3):
    series = series.sort_index()
    return [float(series.iloc[index].mean()) for index in np.array_split(np.arange(len(series)), count)
            if len(index)]


def _regimes(series, market):
    states = causal_states(market.open, market.context.get("quote_volume"))
    joined = states.join(series.rename("net"), how="inner").dropna(subset=["net"])
    result = []
    for column in states.columns:
        for state, group in joined.groupby(column):
            if state != "unknown" and len(group) >= 20:
                result.append(float(group.net.mean()))
    return result


def _phase_grid(index, start, end, phase):
    base = p.grid(index, start, end)
    dates = base + pd.Timedelta(days=phase)
    delay = pd.Timedelta(days=p.profile().signal_delay_days)
    return dates[(dates >= pd.Timestamp(start))
                 & (dates + delay + pd.Timedelta(days=p.HOLD) <= pd.Timestamp(end))]


def _phase_account(market, start, end, phase):
    """Explicit-target account on a shifted grid, rather than fixed-grid run_backtest."""
    account = Account(market, start, end)
    if phase:
        account.days = _phase_grid(market.open.index, start, end, phase)
        account.profile = replace(account.profile,
                                  anchor_date=str(pd.Timestamp(account.profile.anchor_date)
                                                  + pd.Timedelta(days=phase)))
        if not len(account.days):
            raise RuntimeError("empty phase grid")
        account.last = account.days[-1] + pd.Timedelta(days=p.HOLD)
        account.calendar = pd.date_range(account.days[0] + pd.Timedelta(days=1),
                                         account.last + pd.Timedelta(days=1))
    return account


def _base(market, members, evaluator):
    eligible = market.eligible.to_numpy()
    panels, normalized = [], []
    for member in members:
        node = ranking.Grammar(completion_mask=True).parse_rpn(("BEG", *member["rpn"], "SEP"))
        raw = evaluator(node)
        panels.append(raw)
        normalized.append(member["weight"] * normalize(raw.to_numpy(), eligible, fill=True))
    score = pd.DataFrame(sum(normalized), index=market.open.index, columns=market.open.columns)
    return panels, score


def _account_rows(books, fold, split, candidate):
    rows = []
    for name, book in books.items():
        rows.append({"fold": fold, "split": split, "candidate": candidate, "account": name,
                     **book.mean().to_dict(), "days": len(book),
                     "forced_exits": book.attrs.get("forced_exits")})
    return rows


def _five_accounts(market, start, end, base, anchors, raw, eligible, direction, risk_scale=None):
    account = Account(market, start, end)
    target, metadata = accounts.targets(account, base, raw, anchors, eligible, direction=direction)
    books = {name: account.run(weights) for name, weights in target.items()}
    if risk_scale is None:
        coefficient, risk = accounts.risk_match_scale(books["A_base"].net_bp, books["D_combined"].net_bp)
    else:
        coefficient, risk = risk_scale, {"status": "frozen_from_training", "coefficient": risk_scale}
    target["E_risk_matched_base"] = coefficient * target["A_base"]
    books["E_risk_matched_base"] = account.run(target["E_risk_matched_base"])
    return books, coefficient, risk, metadata


def run_fixed(out, *, folds=None, latest_accounts=True, negative_control=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runner.dump(out / "design.json", _design(folds))
    candidates = ranking.bank(out)
    candidate_bank = json.loads((out / "candidate_bank.json").read_text())["bank"]
    ledgers = _old_ledgers()
    selected_folds = tuple(folds or p.FOLDS)
    family_rows, score_rows, reward_folds, account_rows, account_summaries = [], [], {}, [], []
    for train_end, test_start, test_end in selected_folds:
        frozen = json.loads((SOURCE / f"ranking_frozen_{train_end}.json").read_text())
        broad = frozen["broad_population"]
        market = p.stage(train_end, with_labels=True, extended=SOURCE / "ext_train_development.h5")
        value = ranking.candidate_evaluator(market, candidates)
        forward = {}
        for name in broad:
            book = _one_ledger(ledgers, test_start, "next", name)
            if book is not None:
                forward[name] = float(book.net_bp.mean())
        candidate_scores = {}
        for name in broad:
            parent_book = _one_ledger(ledgers, test_start, "train", name)
            if parent_book is None:
                continue
            plan = evaluation_plan(candidates[name])
            measured = {}
            for item in plan:
                key = (item["variant_id"], item["phase"])
                if item["parent"]:
                    book = parent_book
                else:
                    raw = value(item["node"])
                    account = _phase_account(market, p.START, train_end, item["phase"])
                    weights = account.targets(raw)
                    book = account.run(weights)
                net = float(book.net_bp.mean())
                measured[key] = net
                family_rows.append({"fold": test_start, "candidate": name, "family_id": item["family_id"],
                                    "variant_id": item["variant_id"], "phase": item["phase"],
                                    "formula": item["node"].formula(), "parent": item["parent"],
                                    "net_bp": net, "days": len(book)})
            family = aggregate_family(plan, measured)
            scores = score_candidate(frozen["candidate_rows"][name],
                                     segment_net=_segments(parent_book.net_bp),
                                     family_net=list(measured.values()),
                                     regime_net=_regimes(parent_book.net_bp, market))
            candidate_scores[name] = scores
            score_rows.append({"fold": test_start, "candidate": name,
                               "family_status": family["status"], "family_members": family["measured"],
                               "forward_net_bp": forward.get(name), **scores})
        reward_folds[test_start] = audit_fold(candidate_scores, forward)
        runner.dump(out / "reward_progress.json", reward_folds)
        pd.DataFrame(family_rows).to_csv(out / "family_members.csv", index=False)
        pd.DataFrame(score_rows).to_csv(out / "reward_scores.csv", index=False)
        print(f"fixed {test_start}: {len(candidate_scores)} candidates, "
              f"{sum(row['fold'] == test_start for row in family_rows)} family accounts", flush=True)

        if latest_accounts and (train_end, test_start, test_end) == selected_folds[-1]:
            next_market = p.stage(test_end, start=test_start, extended=SOURCE / "ext_train_development.h5")
            next_value = ranking.candidate_evaluator(next_market, candidates)
            _, base = _base(market, frozen["reference"], value)
            _, next_base = _base(next_market, frozen["reference"], next_value)
            for name in broad:
                raw = value(candidates[name])
                next_raw = next_value(candidates[name])
                train_books, coefficient, risk, _ = _five_accounts(
                    market, p.START, train_end, base,
                    _base(market, frozen["reference"], value)[0], raw, market.eligible,
                    candidate_bank[name]["direction"])
                next_books, _, _, _ = _five_accounts(
                    next_market, test_start, test_end, next_base,
                    _base(next_market, frozen["reference"], next_value)[0], next_raw, next_market.eligible,
                    candidate_bank[name]["direction"], risk_scale=coefficient)
                account_rows.extend(_account_rows(train_books, test_start, "train", name))
                account_rows.extend(_account_rows(next_books, test_start, "next", name))
                independent = float(next_books["B_independent"].net_bp.mean())
                residual = float(next_books["C_residual"].net_bp.mean())
                combined = float((next_books["D_combined"].net_bp - next_books["A_base"].net_bp).mean())
                risk_adjusted = float((next_books["D_combined"].net_bp
                                       - next_books["E_risk_matched_base"].net_bp).mean())
                verdict = accounts.classify({"mean": independent}, {"mean": residual}, {"mean": combined})
                account_summaries.append({"fold": test_start, "candidate": name,
                                          "independent_net_bp": independent, "residual_net_bp": residual,
                                          "combined_increment_bp": combined,
                                          "risk_matched_increment_bp": risk_adjusted,
                                          "risk_coefficient": coefficient, "risk_fit": risk,
                                          "classification_without_interval": verdict})
                runner.dump(out / "account_progress.json", account_summaries)
            pd.DataFrame(account_rows).to_csv(out / "account_metrics.csv", index=False)
            runner.dump(out / "accounts.json", account_summaries)

    summary = _reward_summary(reward_folds)
    runner.dump(out / "reward_audit.json", {"folds": reward_folds, "methods": summary,
                "note": "Exploratory four-fold fixed-candidate audit; small cross-sections are not independent confirmations."})
    if negative_control:
        run_negative(out, train_end=selected_folds[-1][0], seed_offset=len(selected_folds))
    (out / "REPORT.md").write_text(_report(out), encoding="utf-8")
    return reward_folds


def run_negative(out, *, train_end="2025-06-30", seed_offset=4):
    """Run only the masked fixed-candidate negative-control pipeline."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = ranking.bank(out)
    market = p.stage(train_end, with_labels=True, extended=SOURCE / "ext_train_development.h5")
    original = market.labels.copy()
    market.labels = negative_control_blocks(market.labels, block=20, shift_blocks=1)
    assert not (market.labels.notna() & original.isna()).any(axis=None)
    rows, broad, fast, audit, books, _ = ranking.training_scores(
        market, candidates, p.SEED + seed_offset)
    summary = {"block_days": 20, "shift_blocks": 1, "fold": train_end,
               "no_new_label_observations": True, "eligible": len(broad), "full_evaluated": len(books),
               "positive_residual": sum(row.get("residual") is not None and row["residual"] > 0
                                        for row in rows.values()),
               "positive_full": sum(row.get("full") is not None and row["full"] > 0 for row in rows.values()),
               "status_counts": dict(pd.Series([row["status"] for row in rows.values()]).value_counts()),
               "scope": "Fixed-candidate training pipeline negative control; not a full-PPO false-discovery estimate."}
    runner.dump(out / "negative_control.json", summary)
    (out / "REPORT.md").write_text(_report(out), encoding="utf-8")
    return summary


def _search_behavior(out):
    """Exact directed-holding deduplication on the real small-budget search events."""
    result = {"method": "exact signed target-class identity; overlap/correlation implementation is unit-tested separately",
              "metric_scope": "behavior-deduplicated candidate output, not robust-passed effective-alpha discovery",
              "seed_role": "diagnostic_only",
              "consensus": {"status": "not_established_by_small_budget_smoke",
                            "required_axes": ["time", "parameter", "asset"],
                            "reason": "one-task PPO batches and no complete parameter/asset family ledger"}}
    smoke = json.loads((out / "search_smoke.json").read_text()) if (out / "search_smoke.json").exists() else {}
    for arm, filename in (("cross_time_ppo", "cross_time_ppo_events.json"),
                          ("matched_random", "matched_random_events.json"),
                          ("mechanism_random", "mechanism_events.json")):
        path = out / filename
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        evaluated = [row for row in rows if row.get("target_class")]
        families = {row["target_class"] for row in evaluated}
        action_summary = smoke.get(arm) or {}
        actions = sum((action_summary.get("actions") or {}).values()) or None
        cpu_seconds = action_summary.get("cpu_seconds")
        result[arm] = {"completed_candidates": len(rows), "behavior_evaluated": len(evaluated),
                       "independent_exact_target_families": len(families),
                       "duplicate_candidates": len(evaluated) - len(families),
                       "search_actions": actions, "cpu_seconds": cpu_seconds,
                       "discoveries_per_10000_behavior_evaluations": (
                           10000 * len(families) / len(evaluated) if evaluated else None),
                       "candidates_per_10000_search_actions": (
                           10000 * len(families) / actions if actions else None),
                       "candidates_per_cpu_hour": (
                           3600 * len(families) / cpu_seconds if cpu_seconds else None)}
    return result


def finalize(out, search_out=None):
    """Collect final artifacts and freeze, but do not execute, a forward protocol."""
    out = Path(out)
    if not (out / "design.json").exists():
        runner.dump(out / "design.json", _design())
    if search_out is not None:
        search_out = Path(search_out)
        if search_out.resolve() != out.resolve():
            for name in SEARCH_ARTIFACTS:
                source = search_out / name
                if source.exists():
                    shutil.copy2(source, out / name)
    runner.dump(out / "search_behavior.json", _search_behavior(out))
    protocol = {
        "status": "registered_only_not_executed",
        "registered_on": "2026-12-13",
        "historical_development_calendar": {"start": p.START, "end": p.END},
        "independence_rule": "Use only observations never accessed during development; a later calendar date alone is insufficient.",
        "frozen_before_forward": ["candidate bank and directions", "R0-R6 formulas and scales",
                                  "family windows and phases", "execution and cost assumptions",
                                  "account risk share and risk-matching rule", "source and output fingerprints"],
        "primary_diagnostics": ["R6 forward Spearman and top-decile net uplift",
                                "D-A and D-E paired net increments with calendar-block intervals",
                                "independent behavior families per 10000 full evaluations"],
        "consensus_rule": "Time, parameter and asset axes must each pass; seed repetition is diagnostic only.",
        "negative_control_rule": "Time-block label permutation must not create previously unavailable labels.",
        "no_retuning_rule": "Any formula, scale, candidate, direction or execution change starts a new experiment.",
        "design_sha256": runner.digest(out / "design.json"),
        "candidate_bank_sha256": runner.digest(out / "candidate_bank.json"),
        "search_smoke_sha256": runner.digest(out / "search_smoke.json") if (out / "search_smoke.json").exists() else None,
    }
    runner.dump(out / "forward_protocol.json", protocol)
    (out / "REPORT.md").write_text(_report(out), encoding="utf-8")


def _reward_summary(folds):
    methods = {}
    for method in next(iter(folds.values())):
        rows = [fold[method] for fold in folds.values()]
        rho = [row["spearman"] for row in rows if row["spearman"] is not None]
        uplift = [row["top_minus_all_bp"] for row in rows if row["top_minus_all_bp"] is not None]
        positive = [row["top_positive_share"] for row in rows if row["top_positive_share"] is not None]
        methods[method] = {"folds": len(rows), "spearman_mean": float(np.mean(rho)) if rho else None,
                           "spearman_positive_folds": sum(value > 0 for value in rho),
                           "top_uplift_bp_mean": float(np.mean(uplift)) if uplift else None,
                           "top_positive_share_mean": float(np.mean(positive)) if positive else None,
                           "status": "exploratory_small_candidate_cross_section"}
    return methods


def _report(out):
    scores = pd.read_csv(out / "reward_scores.csv")
    lines = ["# DFQ 泛化优先六阶段固定候选实验", "",
             "本报告使用历史开发样本，不是未触碰的前瞻验证。R4 为预登记窗口与相位家族 Q25，R5 为因果市场状态分组 Q25。", "",
             "| 折 | 候选 | R4 家族成员完整数 | 下一折净收益候选数 |", "|---|---:|---:|---:|"]
    for fold, group in scores.groupby("fold"):
        lines.append(f"| {fold} | {len(group)} | {int(group.family_members.sum())} | {group.forward_net_bp.notna().sum()} |")
    audit = json.loads((out / "reward_audit.json").read_text())
    methods = audit.get("methods") or _reward_summary(audit["folds"])
    lines += ["", "## R0–R6 未来排序审计（探索性）", "",
              "| 方法 | Spearman 均值 | 正相关折 | 十分位提升 bp/日 | 十分位正收益比例 |",
              "|---|---:|---:|---:|---:|"]
    for name, row in methods.items():
        lines.append(f"| {name} | {row['spearman_mean']:.4f} | {row['spearman_positive_folds']}/{row['folds']} | "
                     f"{row['top_uplift_bp_mean']:.3f} | {row['top_positive_share_mean']:.3f} |")
    if (out / "accounts.json").exists():
        account = pd.read_json(out / "accounts.json")
        lines += ["", "## 最新折五账户", "",
                  f"完成 {len(account)} 个候选的 A/B/C/D/E 训练与下一折账户；分类尚未使用时间块置信区间，均标记为诊断。", "",
                  "| 候选 | B 独立 bp/日 | C 残差 bp/日 | D-A 增量 bp/日 | D-E 风险匹配增量 bp/日 | 无区间分类 |",
                  "|---|---:|---:|---:|---:|---|"]
        for _, row in account.iterrows():
            lines.append(f"| {row.candidate} | {row.independent_net_bp:.3f} | {row.residual_net_bp:.3f} | "
                         f"{row.combined_increment_bp:.3f} | {row.risk_matched_increment_bp:.3f} | "
                         f"{row.classification_without_interval} |")
    if (out / "search_smoke.json").exists():
        search = json.loads((out / "search_smoke.json").read_text())
        behavior = json.loads((out / "search_behavior.json").read_text()) if (out / "search_behavior.json").exists() else {}
        ppo = search["cross_time_ppo"]
        lines += ["", "## 跨时间 PPO、随机臂与机制搜索（真实数据小预算接线）", "",
                  f"PPO 更新 {ppo['updates']} 次，参数哈希变化：{ppo['initial_parameter_sha256'] != ppo['final_parameter_sha256']}；"
                  f"PPO／匹配随机／机制随机分别完成 {search['ppo_completed_candidates']}／"
                  f"{search['random_completed_candidates']}／{search['mechanism_completed_candidates']} 条候选；"
                  f"机制约束拒绝 {search['mechanism_constraint_rejections']} 条。", "",
                  "该预算只验证训练、任务重抽、随机对照和机制拒绝链路，不能估计 PPO 相对随机的有效率。", "",
                  "| 搜索臂 | 完整候选 | 精确持仓家族 | 每万动作候选产出 | 每 CPU 小时候选产出 |",
                  "|---|---:|---:|---:|---:|"]
        for arm in ("cross_time_ppo", "matched_random", "mechanism_random"):
            if arm not in behavior:
                continue
            row = behavior[arm]
            action_rate = row.get("candidates_per_10000_search_actions")
            cpu_rate = row.get("candidates_per_cpu_hour")
            lines.append(f"| {arm} | {row['completed_candidates']} | {row['independent_exact_target_families']} | "
                         f"{'NA' if action_rate is None else f'{action_rate:.1f}'} | "
                         f"{'NA' if cpu_rate is None else f'{cpu_rate:.1f}'} |")
        lines += ["", "这里只统计持仓去重后的候选产出，均未因此获得“稳健有效 Alpha”资格。"
                      "新共识状态：小预算冒烟未建立；时间、参数、标的三个轴仍须完整测量，seed 只作诊断。"]
    if (out / "negative_control.json").exists():
        negative = json.loads((out / "negative_control.json").read_text())
        lines += ["", "## 负对照", "", json.dumps(negative, ensure_ascii=False, indent=2)]
    if (out / "forward_protocol.json").exists():
        lines += ["", "## 前瞻状态", "", "`forward_protocol.json` 仅冻结未来验证规则；本次没有执行独立未触碰前瞻验证。"]
    return "\n".join(lines) + "\n"
