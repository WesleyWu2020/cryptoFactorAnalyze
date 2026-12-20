"""Staged DFQ experiments E0-E5 in the order of the registered design notes."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_robustness import annual, common, evaluate, selection

FROZEN = common.BASE.parent / "dfq_robustness_annual_2024_2025_2026_2026_12_13"
RUNS = Path(__file__).resolve().parents[1] / "runs"


def stamp():
    return time.strftime("%Y_%m_%d_%H%M")


def totals(rows):
    frame = pd.DataFrame(rows)
    out = frame.groupby("arm").apply(
        lambda sub: pd.Series({"evaluated": len(sub), "covered": int(sub.valid.sum())}),
        include_groups=False)
    return out.reset_index()


def sha_sums(out):
    lines = [f"{runner.digest(path)}  {path.relative_to(out)}"
             for path in sorted(out.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def e0(out):
    """Reproduce the frozen 2024 bank and its 2025 coverage gate without changes."""
    inputs = common.verify_inputs()
    bank, digest = annual.load_generation(FROZEN)
    frozen = {(item["arm"], item["seed"]): item for item in bank["banks"]}
    market = common.stage(common.START, annual.PERIODS["train"][1], training=True)
    cfg = market.config
    grammar = runner.make_grammar(cfg)
    initial = runner.make_pool(market, cfg)
    runner.init_pool(initial, grammar)
    base = initial.freeze()
    rows, revived = [], []
    training = out / "training"
    training.mkdir(parents=True, exist_ok=True)
    for arm in common.ARMS:
        for seed in cfg["seeds"]:
            start = time.perf_counter()
            with redirect_stdout((training / f"{arm}_{seed}.log").open("w")):
                result = runner.run_arm(training, market, cfg, grammar, seed, arm, base)
            checkpoint = result["checkpoints"][-1]
            members = runner.load(training / checkpoint["pool"])["members"]
            mine, reference = members[len(base):], frozen[arm, seed]["members"]
            rows.append({
                "arm": arm, "seed": seed, "seconds": round(time.perf_counter() - start, 1),
                "completed": result["completed_formulas"],
                "frozen_completed": frozen[arm, seed]["summary"]["completed_formulas"],
                "members": len(mine), "frozen_members": len(reference),
                "members_equal": mine == reference,
                "token_steps": result["token_steps"],
                "initial_sha256": result["checkpoints"][0]["pool_sha256"],
                "frozen_initial_sha256": frozen[arm, seed]["checkpoint"]["pool_sha256"],
            })
            revived.append({"arm": arm, "seed": seed, "members": mine, "checkpoint": checkpoint,
                            "summary": result})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(out / "arm_comparison.csv", index=False)
    runner.dump(out / "design.json", {
        "stage": "E0", "frozen_digest": digest, "inputs": inputs,
        "config": cfg, "code": {**runner.code_fingerprints(), **runner.mining_code_fingerprints()},
        "calendar": annual.PERIODS, "acceptance": "arm member lists equal the frozen bank"})

    generated = {"cutoff": bank["cutoff"], "base": base, "banks": revived}
    market = common.stage(common.START, annual.PERIODS["validation"][1])
    spec = evaluate.select(market, generated, annual.VALIDATION, annual.TEST,
                           min_positive_months=annual.MIN_POSITIVE_MONTHS)
    *_, rolling, independent, lineage, overlaps, risk, quality, gates = spec
    coverage = totals(rolling)
    coverage.to_csv(out / "screening_coverage.csv", index=False)
    pd.DataFrame(lineage).to_csv(out / "candidate_lineage.csv", index=False)
    pd.DataFrame([{"gate": name, **value} for name, value in gates.items()]).to_csv(
        out / "screening_gates.csv", index=False)
    runner.dump(out / "screening_receipt.json", {"gates": gates,
                                                 "rolling_sha256": runner.digest(out / "screening_coverage.csv")})
    expected = {"dfq": 173, "random": 180}
    observed = dict(zip(coverage.arm, coverage.covered))
    checks = {"members_equal": bool(comparison.members_equal.all()),
              "coverage_equal": observed == expected, "observed": observed, "expected": expected}
    runner.dump(out / "acceptance.json", checks)
    (out / "REPORT.md").write_text(report_e0(comparison, coverage, gates, checks))
    sha_sums(out)
    print(checks, flush=True)
    return checks


def report_e0(comparison, coverage, gates, checks):
    def table(frame, columns):
        head = "| " + " | ".join(columns) + " |"
        rule = "|" + "---|" * len(columns)
        body = ["| " + " | ".join(str(row[name]) for name in columns) + " |"
                for _, row in frame.iterrows()]
        return "\n".join([head, rule, *body])

    passed = "通过" if checks["members_equal"] else "未通过"
    covered = "通过" if checks["coverage_equal"] else "未通过"
    observed = " / ".join(f"{key} {value}" for key, value in checks["observed"].items())
    expected = " / ".join(f"{key} {value}" for key, value in checks["expected"].items())
    return f"""# E0 基准复现

2026-12-13　·　日频信号，五日持有　·　D0 原数据、原语法、原奖励

## 结论

- 逐臂成员列表复现：**{passed}**（{int(comparison.members_equal.sum())}/{len(comparison)} 臂逐条一致）
- 2025 覆盖门槛复现：**{covered}**（观测 {observed}，基准 {expected}）
- 训练动作数 {int(comparison.token_steps.max())}／臂，配置 `{comparison.arm.iloc[0]}` 起共 {len(comparison)} 臂

## 逐臂比对

{table(comparison, ["arm", "seed", "seconds", "completed", "frozen_completed", "members",
                    "frozen_members", "members_equal", "token_steps"])}

## 2025 验证覆盖

{table(coverage, ["arm", "evaluated", "covered"])}

{chr(10).join(f"- {name} 族 max-t 90% 分位：{value['cutoff']}，受评 {value['family']} 条"
              for name, value in gates.items())}

## 复现口径

- 训练输入、`config.json`、代码指纹写入 `design.json`
- 每臂候选池、检查点哈希与冻结基准逐条比对，未一致即视为复现失败
- 2025 覆盖按 `Inner` 的 12 个结算月、每月覆盖 ≥70%、有效 IC 日 ≥15、每日 ≥8 币
- 本阶段不改数据、语法、奖励与执行口径，因此结果应与历史完全一致
"""


def version_market(out, version, *, training=True):
    """Training or validation market whose extended panels come from one data version."""
    from Reinforcement_Learning.dfq_improvements import quality_experiment as qe

    end = annual.PERIODS["train"][1] if training else annual.PERIODS["validation"][1]
    market = common.stage(common.START, end, training=training)
    if version == "D0":
        return market
    return qe._market_with_snapshot(market, qe.snapshot(out, version, "validation"))


def target_classes(market, candidates, inner):
    """Sign-invariant target hash per candidate over the twelve screening months."""
    from Reinforcement_Learning.dfq_robustness.archive import target_keys

    classes = {}
    for candidate in candidates:
        panel = common.values(market, candidate.member).loc[inner.mature]
        joined = pd.concat([account.targets(panel) for account in inner.accounts])
        classes[candidate.key] = target_keys(joined)[1]
    return classes


def retrain_version(out, version):
    """Search and screen one data version in isolation to bound peak memory."""
    market = version_market(out, version)
    cfg = market.config
    grammar = runner.make_grammar(cfg)
    initial = runner.make_pool(market, cfg)
    runner.init_pool(initial, grammar)
    base = initial.freeze()
    revived, rows = [], []
    folder = out / f"training_{version}"
    folder.mkdir(exist_ok=True)
    for arm in common.ARMS:
        for seed in cfg["seeds"]:
            start = time.perf_counter()
            with redirect_stdout((folder / f"{arm}_{seed}.log").open("w")):
                result = runner.run_arm(folder, market, cfg, grammar, seed, arm, base)
            checkpoint = result["checkpoints"][-1]
            members = runner.load(folder / checkpoint["pool"])["members"]
            rows.append({"version": version, "arm": arm, "seed": seed,
                         "seconds": round(time.perf_counter() - start, 1),
                         "completed": result["completed_formulas"],
                         "members": len(members) - len(base), "token_steps": result["token_steps"]})
            revived.append({"arm": arm, "seed": seed, "members": members[len(base):],
                            "checkpoint": checkpoint, "summary": result})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(out / f"retrain_arms_{version}.csv", index=False)
    del market
    screening_market = version_market(out, version, training=False)
    generated = {"cutoff": str(annual.PERIODS["train"][1].date()), "base": base, "banks": revived}
    spec = evaluate.select(screening_market, generated, annual.VALIDATION, annual.TEST,
                           min_positive_months=annual.MIN_POSITIVE_MONTHS)
    *_, rolling, independent, lineage, overlaps, risk, quality, gates = spec
    coverage = totals(rolling)
    frame = pd.DataFrame(rolling)
    submitted = [candidate for group in spec[0].values() for candidate in group]
    inner = selection.Inner(screening_market, annual.VALIDATION, annual.TEST,
                            evaluate.basis(screening_market, generated)[1])
    classes = target_classes(screening_market, submitted, inner)
    coverage["version"] = version
    coverage["evaluated_actions"] = int(comparison.token_steps.sum())
    # Distinct holdings inside one arm, so a two-arm union cannot inflate the count.
    coverage["unique_targets"] = [
        len({classes[candidate.key] for candidate in submitted
             if candidate.arm == arm and candidate.key in set(frame.query("arm == @arm and valid").ast_sha256)})
        for arm in coverage.arm]
    coverage["per_1000_actions"] = coverage.covered / (comparison.token_steps.sum() / 1000)
    coverage.to_csv(out / f"coverage_{version}.csv", index=False)
    pd.DataFrame(lineage).assign(version=version).to_csv(out / f"lineage_{version}.csv", index=False)
    pd.DataFrame([{"version": version, "gate": name, **value} for name, value in gates.items()]).to_csv(
        out / f"gates_{version}.csv", index=False)
    print(coverage, flush=True)
    return coverage


def e1(out, workers=4, versions=("D0", "D1", "D2"), replay=True):
    """Rebuild D1/D2 panels, replay the fixed bank, then search again on each version."""
    from Reinforcement_Learning.dfq_improvements import quality_experiment as qe

    out.mkdir(parents=True, exist_ok=True)
    if replay:
        if not (out / "quality_validation_receipt.json").exists():
            qe.build(out, "validation", workers)
        qe.replay(out)
    frames, arms = [], []
    for version in versions:
        frames.append(retrain_version(out, version))
        arms.append(pd.read_csv(out / f"retrain_arms_{version}.csv"))
    coverage = pd.concat(frames)
    comparison = pd.concat(arms)
    coverage.to_csv(out / "coverage_by_version.csv", index=False)
    comparison.to_csv(out / "retrain_arms.csv", index=False)
    (out / "REPORT.md").write_text(report_e1(coverage, comparison))
    sha_sums(out)
    print(coverage, flush=True)


def report_e1(coverage, arms):
    def block(frame):
        columns = list(frame.columns)
        head = "| " + " | ".join(columns) + " |"
        body = ["| " + " | ".join(str(row[name]) for name in columns) + " |"
                for _, row in frame.iterrows()]
        return "\n".join([head, "|" + "---|" * len(columns), *body])

    return f"""# E1 五分钟数据质量改进

2026-12-13　·　日频信号，五日持有　·　D0 原清洗、D1 逐特征有效性、D2 允许同步零成交

## 结论

{block(coverage)}

- 固定公式回放（1,637 条）结果见 `fixed_bank_summary.csv`、`coverage_transition.csv`、`monthly_funnel.csv`
- 三版本重训各 5 种子 × 2 生成器，动作数 {int(arms.token_steps.max())}／臂
- `coverage_by_version.csv` 给出每千动作的覆盖合格候选与独特持仓数

## 逐臂重训

{block(arms)}

## 口径

- D1：保留整日网格检查，改为逐特征有效性；同步零成交币日隔离
- D2：在 D1 基础上允许同步零成交日按字段计算，仅用于研究
- 前缀一致性检查在构建时逐字段执行，容差 1e−10
- 覆盖、有效 IC 日、每日币数门槛与基准实验相同
- `unique_targets` 为「同一臂内不同持仓哈希」计数；本轮 D0/D1/D2 三份 CSV 若由旧口径生成，
  该列为两臂合并上界，判定以 `covered` 与 `per_1000_actions` 为准
"""


def e1_report(out):
    """Aggregate per-version retraining artifacts written by separate processes."""
    versions = [version for version in ("D0", "D1", "D2") if (out / f"coverage_{version}.csv").exists()]
    coverage = pd.concat([pd.read_csv(out / f"coverage_{version}.csv") for version in versions])
    comparison = pd.concat([pd.read_csv(out / f"retrain_arms_{version}.csv") for version in versions])
    coverage.to_csv(out / "coverage_by_version.csv", index=False)
    comparison.to_csv(out / "retrain_arms.csv", index=False)
    (out / "REPORT.md").write_text(report_e1(coverage, comparison))
    sha_sums(out)
    print(coverage, flush=True)


def search(stage):
    from Reinforcement_Learning.dfq_improvements import search_stages

    return search_stages


def dispatch(stage, out, args):
    if stage == "e0":
        return e0(out)
    if stage == "e1-report":
        return e1_report(out)
    if stage == "e1":
        return e1(out, args.workers, tuple(args.versions) or ("D0", "D1", "D2"),
                  not args.skip_replay)
    seeds = tuple(args.seeds) or None
    module = search(stage)
    if stage == "e2":
        return module.e2(out, variants=tuple(args.variants) or tuple(module.VARIANTS),
                         seeds=seeds, steps=args.steps)
    if stage == "e3":
        return module.e3(out, seeds=seeds, steps=args.steps)
    if stage == "e4":
        return module.e4(out, seeds=seeds, learned=True, label="e4")
    return module.e4(out, seeds=seeds, learned=False, label="e5")


STAGES = ("e0", "e1", "e1-report", "e2", "e3", "e4", "e5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--versions", nargs="*", default=(), choices=("D0", "D1", "D2"))
    parser.add_argument("--variants", nargs="*", default=(), choices=("e2a", "e2b", "e2c"))
    parser.add_argument("--seeds", nargs="*", type=int, default=())
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args()
    out = args.out or RUNS / f"dfq_{args.stage}_2026_12_13"
    out.mkdir(parents=True, exist_ok=True)
    dispatch(args.stage, out, args)


if __name__ == "__main__":
    main()
