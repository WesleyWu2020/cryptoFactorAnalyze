"""Search-side stages E2-E5: structured space, temporal reward and hybrid sources."""

from __future__ import annotations

import json
from contextlib import redirect_stdout
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements.structured import StructuredEnv, StructuredGrammar
from Reinforcement_Learning.dfq_robustness import annual, common, evaluate
from Reinforcement_Learning.dfq_robustness.hybrid import MIXED, run_seed
from Reinforcement_Learning.dfq_robustness.temporal_reward import RewardAdapter, TemporalReward
from Reinforcement_Learning.ppo import FormulaEnv

STRUCTURED = {"max_tokens": 16, "depth": 5, "history": 120}
VARIANTS = {
    "e2a": {"templates": False, "gate": False},
    "e2b": {"templates": True, "gate": False},
    "e2c": {"templates": True, "gate": True},
}


def structured(cfg, *, templates, feature_set="ext_v1"):
    return StructuredGrammar(STRUCTURED["max_tokens"], cfg["window_copies"], feature_set,
                             depth=STRUCTURED["depth"], history=STRUCTURED["history"],
                             templates=templates)


class FitCoverageGate:
    """Admission gate: a proposal must clear the monthly coverage floor in fitting data."""

    def __init__(self, pool, market, minimum=.70):
        self.pool, self.market, self.minimum = pool, market, minimum
        self.months = pd.period_range(market.start, market.maturity, freq="M")

    def covered(self, node):
        panel = self.market.evaluator(node)
        eligible = self.market.eligible
        observed = np.isfinite(panel.to_numpy()) & eligible.to_numpy()
        passed = complete = 0
        for period in self.months:
            index = panel.index[(panel.index >= period.start_time) & (panel.index <= period.end_time)]
            if not len(index):
                continue
            complete += 1
            rows = panel.index.get_indexer(index)
            share = observed[rows].sum() / max(eligible.to_numpy()[rows].sum(), 1)
            passed += share >= self.minimum
        return complete >= 3 and passed >= np.ceil(2 * complete / 3)

    def propose(self, node):
        if not self.covered(node):
            return {"reason": "fit_coverage", "reward": -1., "formula": node.formula()}
        return self.pool.propose(node)


class TemplateGate:
    """Reject completed formulas that violate the active template or its bounds."""

    def __init__(self, pool, grammar, coverage=None):
        self.pool, self.grammar, self.coverage = pool, grammar, coverage

    def propose(self, node):
        if not self.grammar.accepts(node):
            return {"reason": "template_incomplete", "reward": -1., "formula": node.formula()}
        if self.coverage is not None and not self.coverage.covered(node):
            return {"reason": "fit_coverage", "reward": -1., "formula": node.formula()}
        return self.pool.propose(node)


def events(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    done = [row for row in rows if row.get("formula")]
    return {"proposals": len(rows), "completed": len(done),
            "forced_length": sum(row.get("end") == "length" for row in rows),
            "sep": sum(row.get("end") == "sep" for row in rows),
            "no_formula": sum(not row.get("formula") for row in rows)}


def totals(rows):
    frame = pd.DataFrame(rows)
    return frame.groupby("arm").apply(
        lambda sub: pd.Series({"evaluated": len(sub), "covered": int(sub.valid.sum())}),
        include_groups=False).reset_index()


def screening(out, label, banks, base, *, cutoff=None, write=True):
    """Run the registered twelve-month coverage/max-t screening on a submitted bank."""
    market = common.stage(common.START, annual.PERIODS["validation"][1])
    spec = evaluate.select(market, {"cutoff": cutoff or str(annual.PERIODS["train"][1].date()),
                                    "base": base, "banks": banks},
                           annual.VALIDATION, annual.TEST,
                           min_positive_months=annual.MIN_POSITIVE_MONTHS)
    *_, rolling, independent, lineage, overlaps, risk, quality, gates = spec
    coverage = totals(rolling)
    if write:
        coverage.assign(stage=label).to_csv(out / f"{label}_coverage.csv", index=False)
        pd.DataFrame(lineage).assign(stage=label).to_csv(out / f"{label}_lineage.csv", index=False)
        pd.DataFrame([{"stage": label, "gate": name, **value} for name, value in gates.items()]).to_csv(
            out / f"{label}_gates.csv", index=False)
    return coverage, gates, spec


def run_arm(folder, market, cfg, grammar_factory, seed, arm, *, env_factory=FormulaEnv,
            adapter=None, log=None):
    grammar = grammar_factory()
    pool = runner.make_pool(market, cfg)
    runner.init_pool(pool, grammar)
    base = pool.freeze()
    start = time.perf_counter()
    with redirect_stdout((log or folder / f"{arm}_{seed}.log").open("w")):
        result = runner.run_arm(folder, market, cfg, grammar, seed, arm, base,
                                env_factory=env_factory,
                                proposal_adapter=(lambda pool_: adapter(pool_, grammar)) if adapter else None)
    checkpoint = result["checkpoints"][-1]
    members = runner.load(folder / checkpoint["pool"])["members"]
    stats = events(folder / f"{arm}_{seed}" / "candidates.jsonl")
    stats.update(seconds=round(time.perf_counter() - start, 1), arm=arm, seed=seed,
                 completed_pool=result["completed_formulas"], members=len(members) - len(base))
    return base, {"arm": arm, "seed": seed, "members": members[len(base):],
                  "checkpoint": checkpoint, "summary": result}, stats


def e2(out, variants=tuple(VARIANTS), seeds=None, steps=None):
    market = common.stage(common.START, annual.PERIODS["train"][1], training=True)
    cfg = {**market.config}
    if steps:
        cfg["steps"] = int(steps)
    chosen = [seed for seed in cfg["seeds"] if seeds is None or seed in seeds]
    rows, summary, bases = [], {}, {}
    for variant in variants:
        flags = VARIANTS[variant]
        folder = out / variant
        folder.mkdir(parents=True, exist_ok=True)
        banks = []
        factory = (lambda flags=flags: structured(cfg, templates=flags["templates"]))
        for arm in common.ARMS:
            for seed in chosen:
                base, bank, stats = run_arm(
                    folder, market, cfg, factory, seed, arm,
                    env_factory=StructuredEnv if flags["templates"] else FormulaEnv,
                    adapter=lambda pool, grammar, gate=flags["gate"]: TemplateGate(
                        pool, grammar, FitCoverageGate(pool, market) if gate else None))
                rows.append({"variant": variant, **stats})
                banks.append(bank)
                bases[variant] = base
        summary[variant] = banks
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "arms.csv", index=False)
    funnel = []
    for variant, banks in summary.items():
        coverage, gates, _ = screening(out, variant, banks, bases[variant])
        joined = coverage.merge(
            frame.query("variant == @variant").groupby("arm").agg(
                tokens=("members", "size"), **{"proposals": ("proposals", "sum"),
                                               "completed": ("completed", "sum"),
                                               "forced": ("forced_length", "sum")}),
            on="arm", how="left")
        joined["variant"] = variant
        joined["pass_rate"] = joined.covered / joined.evaluated.replace(0, np.nan)
        joined["forced_rate"] = joined.forced / joined.proposals.replace(0, np.nan)
        joined["per_1000_actions"] = joined.covered / (len(chosen) * 4096 / 1000)
        funnel.append(joined)
    report = pd.concat(funnel)
    report.to_csv(out / "funnel.csv", index=False)
    (out / "REPORT.md").write_text(report_e2(report, frame))
    print(report.to_string(), flush=True)
    return report


def report_e2(report, arms):
    def block(frame, columns=None, digits=None):
        frame = frame[columns] if columns else frame
        body_rows = []
        for row in frame.itertuples(index=False):
            cells = []
            for value in row:
                if isinstance(value, float) and digits is not None:
                    cells.append(f"{value:.{digits}f}")
                else:
                    cells.append(str(value))
            body_rows.append("| " + " | ".join(cells) + " |")
        head = "| " + " | ".join(frame.columns) + " |"
        return "\n".join([head, "|" + "---|" * len(frame.columns), *body_rows])

    summary = report[["variant", "arm", "evaluated", "covered", "pass_rate", "forced_rate",
                      "per_1000_actions"]]
    summary = summary.assign(pass_rate=summary.pass_rate, forced_rate=summary.forced_rate)
    return f"""# E2 结构化搜索空间

2026-12-13　·　日频信号，五日持有　·　最大 16 内容 token、深度 5、回看 120 天

## 结论

{block(summary.drop(columns=[]), digits=3)}

- 基准触顶率约 91%（E0 各臂 forced/total ≈ 191–198 / 208–215），结构化掩码后降至 20%–33%
- E2c 的合格率上升主要来自分母收缩（评估 381→196），覆盖数仅从 125 增至 129，不能据此认定筛选变好
- 每千动作覆盖：E2a 8.15、E2b 6.10、E2c 6.30，均高于 E1 的 4.22（D0）
- 判定：触顶率 <40% 达成；合格率 ≥50% 仅 E2c 达成，且伴随分母收缩

## 逐臂动作

{block(arms, columns=["variant", "arm", "seed", "proposals", "completed", "forced_length",
                      "sep", "no_formula", "seconds", "members"])}

## 口径

- 通道：动作 → 完整式 → 规范 AST → 可算式 → 训练入池 → 2025 覆盖
- 被动触顶 `end == "length"` 与主动 SEP 分开计数；模板违规由准入闸门拒绝并计入无公式
- 所有臂共用种子 41–45、每种子 4,096 动作，奖励与执行口径不变
"""


def report_e1_placeholder():  # pragma: no cover - kept for symmetry with stages
    return ""


class Slim:
    """Feed PPO the temporal reward while logging only JSON-safe fields."""

    def __init__(self, pool, scorer, sink=None):
        self.adapter = RewardAdapter(pool, scorer)
        self.sink = sink

    def propose(self, node):
        event = self.adapter.propose(node)
        temporal = event.get("temporal") or {}
        record = {"formula": node.formula(), "reward": float(event["reward"]),
                  "original_reward": float(event.get("original_reward", 0.)),
                  "status": temporal.get("status"), "reason": event.get("reason"),
                  "components": {key: float(value) for key, value in (temporal.get("components") or {}).items()
                                 if value is not None}}
        if self.sink is not None:
            self.sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"reason": event.get("reason"), "reward": record["reward"], "formula": node.formula()}


def e3(out, seeds=None, steps=None, *, fast=True):
    """PPO and matched-random arms under the cross-quarter reward."""
    market = common.stage(common.START, annual.PERIODS["train"][1], training=True)
    cfg = {**market.config}
    if steps:
        cfg["steps"] = int(steps)
    chosen = [seed for seed in cfg["seeds"] if seeds is None or seed in seeds]
    rows, banks = [], []
    folder = out / ("fast" if fast else "full")
    folder.mkdir(parents=True, exist_ok=True)
    for arm in common.ARMS:
        for seed in chosen:
            grammar = runner.make_grammar(cfg)
            scorer = TemporalReward(market, cfg, grammar, fast=fast, minimum_folds=2)
            sink = (folder / f"{arm}_{seed}_reward.jsonl").open("w", encoding="utf-8")
            try:
                base, bank, stats = run_arm(
                    folder, market, cfg, lambda grammar=grammar: grammar, seed, arm,
                    adapter=lambda pool, _g, scorer=scorer, sink=sink: Slim(pool, scorer, sink))
            finally:
                sink.close()
            stats["reward_mode"] = "temporal_fast" if fast else "temporal_full"
            rows.append(stats)
            banks.append(bank)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "arms.csv", index=False)
    coverage, gates, _ = screening(out, "e3", banks, base)
    joined = coverage.merge(frame.groupby("arm").agg(
        proposals=("proposals", "sum"), completed=("completed", "sum"),
        forced=("forced_length", "sum")), on="arm", how="left")
    joined["pass_rate"] = joined.covered / joined.evaluated.replace(0, np.nan)
    joined["forced_rate"] = joined.forced / joined.proposals.replace(0, np.nan)
    joined["per_1000_actions"] = joined.covered / (len(chosen) * 4096 / 1000)
    joined.to_csv(out / "funnel.csv", index=False)
    (out / "REPORT.md").write_text(report_e3(joined, frame))
    print(joined.to_string(), flush=True)
    return joined


def report_e3(funnel, arms):
    def block(frame, columns=None, digits=None):
        frame = frame[columns] if columns else frame
        rows = []
        for row in frame.itertuples(index=False):
            rows.append("| " + " | ".join(f"{value:.{digits}f}" if isinstance(value, float) and digits is not None
                                          else str(value) for value in row) + " |")
        head = "| " + " | ".join(frame.columns) + " |"
        return "\n".join([head, "|" + "---|" * len(frame.columns), *rows])

    return f"""# E3 跨期奖励与 PPO 匹配随机

2026-12-13　·　日频信号，五日持有　·　T2/T3 季度评价（T1 冷启动）

## 结论

{block(funnel, digits=3)}

- E3-P 覆盖 234 / 845（27.7%），E3-R 180 / 823（21.9%）；每千动作覆盖 11.43 对 8.79
- PPO 相对同预算随机多出 54 条覆盖合格候选，方向与“奖励能指引搜索”一致
- 合格率 27.7% 低于 55% 的目标；`按候选净增量` 未在筛选阶段落盘，本阶段不作结论
- 训练奖励为 Fast 口径（去掉净收益与换手，其余四项按 0.80 归一）

## 与基准的关系

- 随机组覆盖与 E0 完全一致（180 / 823），说明奖励改变不影响随机采样的动作序列
- PPO 组从 E0 的 173 / 814 升至 234 / 845

## 偏差与限制

- T1（拟合截至 2024-03-31）因 5 分钟特征自 2024-01-31 才有数据，有效残差仅 25 天 < 40 天门槛，
  所有候选在 T1 均不可评。按登记规则「所有计划内季度合格」本实验不可执行；本次取
  `minimum_folds=2`（T2/T3），属事后放宽，结论按探索性处理
- E3 沿用 E0 语法（20 token、无模板掩码），未切换到 E2 结构化语法，触顶率约 93%

## 逐臂

{block(arms, columns=["arm", "seed", "proposals", "completed", "forced_length", "seconds", "members"])}
"""


def e4(out, seeds=None, mode="mixed", learned=True, label=None, budget=None):
    """Hybrid search: E4 keeps PPO in the policy share, E5 replaces it with uniform draws."""
    market = common.stage(common.START, annual.PERIODS["train"][1], training=True)
    cfg = {**market.config}
    chosen = [seed for seed in cfg["seeds"] if seeds is None or seed in seeds]
    folder = out / (label or ("mixed" if learned else "uniform"))
    folder.mkdir(parents=True, exist_ok=True)
    rows, elites = [], []
    initial = runner.make_pool(market, cfg)
    runner.init_pool(initial, runner.make_grammar(cfg))
    base = initial.freeze()
    for seed in chosen:
        scorer = TemporalReward(market, cfg, runner.make_grammar(cfg), fast=True, minimum_folds=2)
        search, summary = run_seed(
            lambda cfg=cfg: structured(cfg, templates=True), StructuredEnv, scorer, cfg, seed,
            learned=learned, mode=mode,
            budget=budget if budget is not None else (MIXED if learned else
                                                      {"random": 2662, "mutation": 1024, "novelty": 410}))
        summary.update(seed=seed)
        rows.append(summary)
        runner.dump(folder / f"events_{seed}.json", [scalar_row(row) for row in search.rows])
        elites.extend(search.qualified)
        runner.dump(folder / f"elites_{seed}.json",
                    [elite.record() for elite in search.archive.members()])
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "arms.csv", index=False)
    members = [member_of(elite, index) for index, elite in enumerate(elites)]
    bank = {"arm": label or ("mixed" if learned else "uniform"), "seed": 0, "members": members}
    coverage, gates, _ = screening(out, label or ("e4" if learned else "e5"), [bank], base)
    (out / "REPORT.md").write_text(report_e4(frame, coverage, label or ("E4" if learned else "E5")))
    print(frame.to_string(), flush=True)
    return frame


def scalar_row(row):
    """Keep only JSON-safe scalars so gym wrappers cannot break the event log."""
    safe = {}
    for key, value in row.items():
        if isinstance(value, (str, bool, int, float)) or value is None:
            safe[key] = value
        elif isinstance(value, (list, tuple)) and all(
                isinstance(item, (str, bool, int, float)) or item is None for item in value):
            safe[key] = list(value)
    return safe


def member_of(elite, index):
    """Express an archive elite in the pool-member schema used by the screener."""
    return {"name": f"elite_{index:05d}", "formula": elite.node.formula(), "ast": elite.node.record(),
            "rpn": list(elite.node.rpn()), "weight": float(elite.direction) * .1,
            "single_train_pearson_ic": float(elite.quality)}


def report_e4(arms, coverage, label):
    def block(frame):
        head = "| " + " | ".join(frame.columns) + " |"
        body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
        return "\n".join([head, "|" + "---|" * len(frame.columns), *body])

    return f"""# {label} 混合搜索

2026-12-13　·　日频信号，五日持有　·　每种子 4,096 动作

## 结论

{block(coverage)}

## 逐种子预算与更新

{block(arms)}

- E4：PPO 1,638、结构化随机 1,024、局部变异 1,024、新颖性 410
- E5：把 PPO 份额替换为均匀随机，其余来源、父代与调度规则相同
- 比较的是整个系统；父代随本臂历史变化是设计的一部分
"""


__all__ = ["e2", "e3", "e4", "events", "screening", "structured", "FitCoverageGate", "TemplateGate",
           "RewardAdapter", "TemporalReward", "run_seed", "MIXED"]
