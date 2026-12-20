"""Preregistered equal-action comparison of cross-time PPO and structured search."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_generalization.mechanisms import MechanismGrammar, MechanismScheduler
from Reinforcement_Learning.dfq_generalization.search_smoke import MechanismEnv
from Reinforcement_Learning.dfq_generalization.tasks import CrossTimeReward, TaskSampler, registered_quarters
from Reinforcement_Learning.dfq_improvements.search_stages import scalar_row
from Reinforcement_Learning.dfq_robustness import annual, common
from Reinforcement_Learning.dfq_robustness.hybrid import run_seed
from Reinforcement_Learning.dfq_robustness.temporal_reward import TemporalReward
from Reinforcement_Learning.ppo import FormulaEnv


ARMS = ("cross_time_ppo", "matched_random", "mechanism_random")
SEEDS = (41, 42, 43)
ACTIONS_PER_SEED = 512
TASK_BLOCK = 32
TASK_SEED = 41
MIN_FAMILIES = 30
FOLDS = (("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"),
         ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"))


def _code():
    files = dict(runner.code_fingerprints())
    files.update(runner.mining_code_fingerprints())
    relative = [
        *(Path("Reinforcement_Learning/dfq_search_compare").glob("*.py")),
        Path("Reinforcement_Learning/dfq_generalization/mechanisms.py"),
        Path("Reinforcement_Learning/dfq_generalization/search_smoke.py"),
        Path("Reinforcement_Learning/dfq_generalization/tasks.py"),
        Path("Reinforcement_Learning/dfq_improvements/ranking.py"),
        Path("Reinforcement_Learning/dfq_improvements/search_stages.py"),
        Path("Reinforcement_Learning/dfq_improvements/structured.py"),
        Path("Reinforcement_Learning/dfq_improvements/syntax.py"),
        Path("Reinforcement_Learning/dfq_robustness/alpha.py"),
        Path("Reinforcement_Learning/dfq_robustness/annual.py"),
        Path("Reinforcement_Learning/dfq_robustness/archive.py"),
        Path("Reinforcement_Learning/dfq_robustness/common.py"),
        Path("Reinforcement_Learning/dfq_robustness/hybrid.py"),
        Path("Reinforcement_Learning/dfq_robustness/temporal_reward.py"),
        Path("Reinforcement_Learning/dfq_robustness/variation.py"),
    ]
    for path in relative:
        files[str(path)] = runner.digest(runner.ROOT / path)
    return files


def freeze(out):
    """Freeze actions, task replay, candidate selection and forward rules."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "registered_on": "2026-12-15",
        "scope": "historical development only; 2025 is exposed research data, not untouched forward",
        "search_data": ["2024-01-01", "2024-12-31"],
        "registered_tasks": ["T2", "T3"],
        "task_reward": "cross-time TemporalReward Fast; no full net ledger during search",
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "actions_per_seed": ACTIONS_PER_SEED,
        "actions_per_arm": ACTIONS_PER_SEED * len(SEEDS),
        "action_source": "policy for all three arms; mechanism arm is untrained policy-source rollout",
        "task_block_actions": TASK_BLOCK,
        "task_sampler_seed": TASK_SEED,
        "task_replay": "independent scorer per arm/seed, identical seeded task sequence before every 32-action block",
        "ppo": {"n_steps": TASK_BLOCK, "batch_size": 16, "updates_per_seed": ACTIONS_PER_SEED // TASK_BLOCK},
        "mechanism_grammar": {"max_tokens": 16, "depth": 4, "history": 120, "feature_set": "ext_v1"},
        "candidate_rule": "reason=ok, finite directed_target, direction in {-1,+1}",
        "dedup_rule": "within each arm group by directed training-target identity; one highest-reward representative, ties by seed/event/key",
        "forward_rule": "freeze all arm events and representatives before opening any 2025 account",
        "forward_folds": list(FOLDS),
        "forward_direction": "frozen training direction; raw formula multiplied by direction; full-cost Account",
        "time_pass_rule": "positive net in at least 3 of 4 quarters and positive four-quarter arithmetic mean",
        "primary_metrics": ["independent_behavior_families", "time_pass_families", "discovery_rate",
                            "time_pass_per_10000_actions", "median_candidate_mean_net_bp"],
        "minimum_families_for_descriptive_comparison": MIN_FAMILIES,
        "inference": "descriptive only; no candidate-level independence or significance claim; no adaptive budget extension",
        "consensus_scope": "time axis and exact behavior dedup only; parameter/asset consensus remain unverified",
        "code": _code(),
    }
    path = out / "prereg.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(design)):
            raise RuntimeError("search-comparison registration changed")
    else:
        runner.dump(path, design)
        (out / "prereg.sha256").write_text(runner.digest(path) + "\n")
    return design


def _registration_hashes(out):
    """Current and explicitly registered ancestor hashes for non-numeric amendments."""
    hashes = {runner.digest(Path(out) / "prereg.json")}
    for path in Path(out).glob("*_amendment.json"):
        body = json.loads(path.read_text())
        if body.get("previous_prereg_sha256"):
            hashes.add(body["previous_prereg_sha256"])
    return hashes


def _evaluators(config):
    tasks = registered_quarters(common.START, annual.PERIODS["train"][1])[1:]
    if [task.name for task in tasks] != ["T2", "T3"]:
        raise RuntimeError("registered task set changed")
    evaluators = {}
    for task in tasks:
        market = common.stage(common.START, task.eval_end, training=True)
        evaluators[task.name] = TemporalReward(market, config, runner.make_grammar(config),
                                               fast=True, minimum_folds=1)
    return evaluators, tasks


def _scorer(evaluators, tasks):
    return CrossTimeReward(evaluators, TaskSampler(tasks, seed=TASK_SEED, batch_size=1), fast=True)


def _run_arm(out, arm, seed, config, evaluators, tasks):
    path = out / f"{arm}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    scorer = _scorer(evaluators, tasks)
    scheduler = MechanismScheduler("structured", seed=seed) if arm == "mechanism_random" else None
    environments = []

    def base_grammar():
        return runner.make_grammar(config)

    def mechanism_grammar():
        return MechanismGrammar(max_tokens=16, window_copies=config["window_copies"],
                                feature_set="ext_v1", depth=4, history=120)

    def mechanism_env(grammar, pool, emit=None, schedule=None):
        env = MechanismEnv(grammar, pool, emit, schedule, scheduler)
        environments.append(env)
        return env

    search, summary = run_seed(
        mechanism_grammar if arm == "mechanism_random" else base_grammar,
        mechanism_env if arm == "mechanism_random" else FormulaEnv,
        scorer, config, seed, learned=arm == "cross_time_ppo", mode="global",
        budget={"policy": ACTIONS_PER_SEED}, rollout_callback=scorer.begin_batch,
        random_rollout_callback=scorer.begin_batch)
    rows = [{"arm": arm, "seed": seed, **scalar_row(row)} for row in search.rows]
    body = {"arm": arm, "seed": seed, "actions": ACTIONS_PER_SEED,
            "task_batches": scorer.sampler.batch - 1, "rows": rows, "summary": summary,
            "mechanism_constraint_rejections": sum(len(env.rejections) for env in environments)}
    if body["task_batches"] != ACTIONS_PER_SEED // TASK_BLOCK:
        raise RuntimeError(f"task replay count mismatch: {arm} {seed} {body['task_batches']}")
    runner.dump(path, body)
    qualified = sum(row.get("reason") == "ok" and row.get("directed_target") is not None for row in rows)
    print(f"search {arm} seed={seed}: events={len(rows)} qualified={qualified}", flush=True)
    return body


def _representatives(bodies):
    candidates, counts = [], {}
    for arm in ARMS:
        rows = [row for body in bodies if body["arm"] == arm for row in body["rows"]]
        eligible = [row for row in rows if row.get("reason") == "ok"
                    and row.get("directed_target") is not None and row.get("direction") in (-1, 1)]
        groups = {}
        for row in eligible:
            groups.setdefault(row["directed_target"], []).append(row)
        arm_rows = []
        for target, group in sorted(groups.items()):
            chosen = sorted(group, key=lambda row: (-row["reward"], row["seed"], row["event_id"], row["key"]))[0]
            arm_rows.append({"candidate_id": f"{arm}:{target[:16]}", "arm": arm,
                             "directed_target": target, "formula": chosen["formula"], "key": chosen["key"],
                             "direction": chosen["direction"], "training_reward": chosen["reward"],
                             "representative_seed": chosen["seed"], "representative_event": chosen["event_id"],
                             "family": chosen.get("family"), "families": chosen.get("families"),
                             "duplicate_members": len(group)})
        candidates.extend(arm_rows)
        counts[arm] = {"events": len(rows), "completed_formulas": sum(row.get("formula") is not None for row in rows),
                       "behavior_candidates": len(eligible), "independent_behavior_families": len(groups),
                       "duplicate_candidates": len(eligible) - len(groups)}
    return candidates, counts


def _freeze_search(out, bodies):
    path = out / "search_frozen.json"
    if path.exists():
        return json.loads(path.read_text())
    candidates, counts = _representatives(bodies)
    body = {"prereg_sha256": runner.digest(out / "prereg.json"), "candidates": candidates,
            "counts": counts, "event_sha256": {f"{body['arm']}_{body['seed']}": runner.digest(
                out / "search" / f"{body['arm']}_{body['seed']}.json") for body in bodies},
            "forward_opened": False}
    runner.dump(path, body)
    return body


def _forward_fold(out, frozen, start, end):
    path = out / f"forward_{start}.json"
    if path.exists():
        return json.loads(path.read_text())["results"]
    progress_path = out / f"forward_progress_{start}.json"
    search_sha256 = runner.digest(out / "search_frozen.json")
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress.get("search_sha256") != search_sha256:
            raise RuntimeError(f"stale forward checkpoint: {progress_path}")
        market = None
    else:
        progress = {"start": start, "end": end, "search_sha256": search_sha256,
                    "results": {}, "completed": []}
        market = common.stage(common.START, end, training=False)
    pending = [row for row in frozen["candidates"] if row["candidate_id"] not in progress["completed"]]
    if pending and market is None:
        market = common.stage(common.START, end, training=False)
    grammar = runner.make_grammar(market.config) if pending else None
    for index, row in enumerate(pending, 1):
        node = grammar.parse_formula(row["formula"])
        raw = market.evaluator(node) * row["direction"]
        account = common.Account(market, start, end)
        book = account.run(account.targets(raw))
        net = float(book.net_bp.mean())
        if not np.isfinite(net):
            raise RuntimeError(f"non-finite forward account: {row['candidate_id']} {start}")
        progress["results"][row["candidate_id"]] = net
        progress["completed"].append(row["candidate_id"])
        runner.dump(progress_path, progress)
        if index % 20 == 0 or index == len(pending):
            print(f"forward {start}: {len(progress['completed'])}/{len(frozen['candidates'])}", flush=True)
    body = {"start": start, "end": end, "search_sha256": search_sha256,
            "results": progress["results"], "status": "complete"}
    runner.dump(path, body)
    return body["results"]


def _summarize(frozen, forward, bodies):
    rows = []
    for candidate in frozen["candidates"]:
        values = [forward[start][candidate["candidate_id"]] for start, _ in FOLDS]
        rows.append({**candidate, **{f"net_{start}": value for (start, _), value in zip(FOLDS, values)},
                     "positive_folds": sum(value > 0 for value in values),
                     "forward_mean_net_bp": float(np.mean(values)),
                     "forward_median_net_bp": float(np.median(values)),
                     "time_pass": bool(sum(value > 0 for value in values) >= 3 and np.mean(values) > 0)})
    frame = pd.DataFrame(rows)
    arms = {}
    for arm in ARMS:
        part = frame[frame.arm == arm]
        families = len(part)
        passed = int(part.time_pass.sum())
        actions = ACTIONS_PER_SEED * len(SEEDS)
        cpu_seconds = sum(body["summary"]["cpu_seconds"] for body in bodies if body["arm"] == arm)
        arms[arm] = {**frozen["counts"][arm], "actions": actions,
                     "time_pass_families": passed,
                     "discovery_rate": passed / families if families else None,
                     "time_pass_per_10000_actions": 10000 * passed / actions,
                     "families_per_10000_actions": 10000 * families / actions,
                     "median_candidate_mean_net_bp": float(part.forward_mean_net_bp.median()) if families else None,
                     "mean_candidate_mean_net_bp": float(part.forward_mean_net_bp.mean()) if families else None,
                     "cpu_seconds": cpu_seconds,
                     "families_per_cpu_hour": families / (cpu_seconds / 3600) if cpu_seconds else None,
                     "evidence_status": "descriptive" if families >= MIN_FAMILIES else "insufficient_families"}
    return frame, arms


def _report(summary):
    lines = ["# 跨时间 PPO、匹配随机与机制随机同预算对照", "",
             "每臂 3 个种子、每种子 512 动作，共 1,536 动作；每 32 动作按相同种子序列重抽 T2/T3 训练任务。搜索仅使用 2024 年数据，2025 年四季度收益在候选与方向冻结后评价。", "",
             "本实验属于历史开发，不是未触碰前瞻。时间通过标准为至少 3/4 季度净收益为正且四季度均值为正；只作描述性比较，不提供显著性结论。", "",
             "| 搜索臂 | 完整公式 | 行为候选 | 去重家族 | 时间通过 | 发现率 | 每万动作通过 | 每万动作家族 | 候选均值净收益中位数 bp/日 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"cross_time_ppo": "跨时间 PPO", "matched_random": "匹配随机", "mechanism_random": "机制随机"}
    for arm in ARMS:
        row = summary["arms"][arm]
        rate = "NA" if row["discovery_rate"] is None else f"{row['discovery_rate']:.3f}"
        median = "NA" if row["median_candidate_mean_net_bp"] is None else f"{row['median_candidate_mean_net_bp']:.3f}"
        lines.append(f"| {labels[arm]} | {row['completed_formulas']} | {row['behavior_candidates']} | "
                     f"{row['independent_behavior_families']} | {row['time_pass_families']} | {rate} | "
                     f"{row['time_pass_per_10000_actions']:.2f} | {row['families_per_10000_actions']:.2f} | {median} |")
    lines += ["", "## 证据状态", ""]
    for arm in ARMS:
        row = summary["arms"][arm]
        lines.append(f"- {labels[arm]}：{row['evidence_status']}；搜索 CPU {row['cpu_seconds']:.2f} 秒，"
                     f"每 CPU 小时去重家族 {row['families_per_cpu_hour']:.2f}。")
    lines += ["", "## 解释边界", "",
              "每臂至少 30 个去重家族才进行描述性强弱比较；不足时只报告产出，不追加预算。", "",
              "候选共享历史任务与市场环境，不能当作独立统计样本。本次只覆盖时间轴和精确持仓去重，参数与标的共识仍未完成，也未重新检验 R2。", "",
              "逐候选结果见 `candidate_scores.csv`，逐臂搜索事件和四季度账户均保留在同一目录。"]
    return "\n".join(lines) + "\n"


def run(out):
    out = Path(out)
    design = freeze(out)
    config = deepcopy(common.config())
    config.update(steps=ACTIONS_PER_SEED)
    config["ppo"] = {**config["ppo"], "n_steps": TASK_BLOCK, "batch_size": 16}
    evaluators, tasks = _evaluators(config)
    search_dir = out / "search"
    search_dir.mkdir(exist_ok=True)
    bodies = []
    for seed in SEEDS:
        for arm in ARMS:
            bodies.append(_run_arm(search_dir, arm, seed, config, evaluators, tasks))
    frozen = _freeze_search(out, bodies)
    if frozen["prereg_sha256"] not in _registration_hashes(out):
        raise RuntimeError("search freeze belongs to another registration")
    forward = {}
    for start, end in FOLDS:
        forward[start] = _forward_fold(out, frozen, start, end)
    frame, arms = _summarize(frozen, forward, bodies)
    frame.to_csv(out / "candidate_scores.csv", index=False)
    summary = {"design_sha256": runner.digest(out / "prereg.json"),
               "search_sha256": runner.digest(out / "search_frozen.json"), "arms": arms,
               "folds": list(FOLDS), "minimum_families": MIN_FAMILIES,
               "scope": design["scope"]}
    runner.dump(out / "summary.json", summary)
    (out / "REPORT.md").write_text(_report(summary), encoding="utf-8")
    return summary
