"""Report the registered annual comparison from fully reconciled ledgers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from Reinforcement_Learning import runner
from .annual import PAIRS, PERIODS

NAMES = {
    "initial": "固定五式", "dfq_previous": "原 PPO 末步池", "random_previous": "原随机末步池",
    "dynamic_B": "动态 B（连续缩权）", "dynamic_C": "动态 C（含停用及恢复）",
    "dfq_screened": "PPO 滚动筛选", "random_screened": "随机滚动筛选",
    "dfq_independent": "PPO 独立池＋固定五式", "random_independent": "随机独立池＋固定五式",
    "dfq_all": "PPO 三项联合", "random_all": "随机三项联合",
}
LABELS = {
    "initial": "Fixed five", "dfq_previous": "Previous PPO", "random_previous": "Previous random",
    "dynamic_C": "Dynamic C", "dfq_all": "Combined PPO", "random_all": "Combined random",
}
COLORS = ["#6b7280", "#2563eb", "#d97706", "#059669", "#7c3aed", "#e11d48"]
STYLES = ["--", "-", ":", "-", "-", "--"]


def figure(out, ledger, monthly):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained",
                             gridspec_kw={"height_ratios": [1.6, 1.]})
    fig.suptitle("DFQ annual replay | 2026 through December 12", x=.022, ha="left", weight="bold")
    paths = []
    for (name, label), color, style in zip(LABELS.items(), COLORS, STYLES, strict=True):
        value = (1 + ledger.loc[name].net_bp / 1e4).cumprod().sub(1) * 100
        match = next((line for prior, line in paths if value.equals(prior)), None)
        if match is not None:
            match.set_label(match.get_label() + " / " + label)
        else:
            line, = axes[0].plot(value, label=label, color=color, linestyle=style, linewidth=1.5)
            paths.append((value, line))
    axes[0].set_ylabel("Cumulative net %")
    axes[0].legend(ncol=3, frameon=False, fontsize=9)
    x = range(len(monthly))
    for offset, key, label, color in [(-.17, "ppo_all - ppo_previous", "Combined PPO - previous PPO", "#7c3aed"),
                                      (.17, "ppo_all - dynamic_C", "Combined PPO - dynamic C", "#059669")]:
        axes[1].bar([i + offset for i in x], monthly[key], width=.32, label=label, color=color)
    axes[1].set_xticks(list(x), [text[5:] for text in monthly.index])
    axes[1].set_ylabel("Net difference (bp/day)")
    axes[1].legend(ncol=2, frameon=False, fontsize=9)
    for ax in axes:
        ax.axhline(0, color="#94a3b8", linewidth=.75)
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "test_overview.png", dpi=155)
    plt.close(fig)


def format_ic(value):
    return "—" if value is None else f"{value:+.5f}"


def report(out):
    phases = {role: runner.load(out / role / "results.json") for role in PERIODS}
    bank = runner.load(out / "training/generated.json")
    frozen = runner.load(out / "validation/frozen.json")
    annual = phases["test"]
    intervals = annual["contrasts"]["10"]
    monthly = pd.read_csv(out / "test/monthly_contrasts.csv", index_col=0)
    ledger = pd.read_parquet(out / "test/ledgers.parquet")
    figure(out, ledger, monthly)
    lines = [
        "# DFQ 年度训练、验证与测试", "",
        "2024 拟合搜索与初始五式，2025 冻结候选选择和风险预算，2026 顺序测试。",
        "各年从净值 1 起算。五日调仓和持有、次日开盘、五组多空、每边 5 bp 手续费和 10 bp 滑点、实际资金费。"
        "原先已使用 2025 和 2026 历史，结果属于已曝光期间的冻结回放。", "",
        "## 各期账户", "",
        "| 阶段 | 方案 | Pearson IC | RankIC | 持仓 IC | 净 bp/日 | 累计净收益 | Sharpe | 最大回撤 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, year in (("train", "2024 训练"), ("validation", "2025 验证"), ("test", "2026 测试")):
        for name, item in phases[role]["stats"].items():
            lines.append(f"| {year} | {NAMES[name]} | {format_ic(item['pearson'])} | {format_ic(item['rank_ic'])} | "
                         f"{format_ic(item['target_ic'])} | {item['net_bp']:+.2f} | {item['cumulative']:+.2%} | "
                         f"{item['sharpe']:+.2f} | {item['max_drawdown']:.2%} |")
    lines += ["", "持仓 IC 只在共同调仓网格用连续仓位计算，与逐日因子分数 IC 的频率不同。"
              "独立池和联合方案直接混合两个仓位，表内使用持仓 IC。"
              "2025 表仅报告当时可执行的基准和动态组，入选组合用 2026 统一检验。", "",
              "![2026 年净值和联合方案月度收益差](test_overview.png)", "",
              "## 验证期筛选结果", "",
              "| 生成器 | 训练动作 | 完整公式 | 滚动入选条目（按种子） | 独立入选 | 独立池名义仓位系数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, label in (("dfq", "PPO"), ("random", "随机")):
        runs = [b for b in bank["banks"] if b["arm"] == arm]
        sleeve = annual["sleeves"][arm]
        lines.append(f"| {label} | {sum(b['summary']['token_steps'] for b in runs):,} | "
                     f"{sum(b['summary']['completed_formulas'] for b in runs):,} | {sleeve['screened_seed_entries']} | "
                     f"{sleeve['independent_members']} | {sleeve['risk_coefficient']:.2%} |")
    lines += ["", "2025 十二个月各自裁切退出日。年内校正沿用同步五日分块最大统计量，候选需在至少 8 个月为正，"
              "通过覆盖、净收益及原有稳定性门槛。独立池预算目标为两项加权独立波动率之和的 20%，名义仓位上限 30%，"
              "用验证期最后 60 个共同记账日定标。若无合格候选，自动回退到基础仓位。"
              "联合组使用动态 C，将重叠 AST 仅留在正交后的独立池，并按验证期系数混合仓位。"]
    candidates = pd.read_parquet(out / "validation/inner_scores.parquet")
    lines += ["", "| 验证方式 | 生成器 | 受评条目 | 满足覆盖 | 通过多重校正 | 成本后单式增量为正 |",
              "|---|---|---:|---:|---:|---:|"]
    for (profile, arm), rows in candidates.groupby(["profile", "arm"], sort=False):
        label = {"rolling": "滚动", "independent": "独立"}[profile]
        gen = {"dfq": "PPO", "random": "随机"}[arm]
        passes = int(rows.max_t_pass.eq(True).sum()) if "max_t_pass" in rows else 0
        profitable = int(rows.net_increment.gt(0).sum()) if "net_increment" in rows else 0
        lines.append(f"| {label} | {gen} | {len(rows)} | {int(rows.valid.sum())} | {passes} | {profitable} |")
    if "max_t_pass" in candidates:
        for row in candidates.loc[candidates.max_t_pass.eq(True)].itertuples():
            name = "PPO" if row.arm == "dfq" else "随机"
            profile = "滚动" if row.profile == "rolling" else "独立"
            net = f"，扣费后单式增量 {row.net_increment:+.2f} bp/日" if pd.notna(row.net_increment) else ""
            composite = f"，最终综合得分 {row.score:+.4f}" if pd.notna(row.score) else ""
            lines += ["", f"{name} {profile}候选 `{row.formula}` 的校正统计量为 {row.t:.2f}，"
                      f"{sum(x > 0 for x in row.ic)}/12 月 IC 为正{net}{composite}。"]
    for arm, label in (("dfq", "PPO"), ("random", "随机")):
        s = annual["sleeves"][arm]
        lines += ["", f"{label} 相对固定五式，筛选组有 {s['screened_changed_grid_days_from_initial']} 次目标更新发生差异。"
                  f"独立池残差信号可建仓 {s['residual_active_grid_days']} 次，"
                  f"联合组相对动态 C 在 {s['joint_changed_grid_days_from_dynamic']} 次更新上持仓不同。"]
    lines += ["", "## 2026 测试差异", "",
              "| 对照 | 净收益差 bp/日 | 90% 联合区间 | 价格盈亏差 | 资金费差 | 手续费与滑点增量 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, (a, b) in PAIRS.items():
        result = intervals[name]
        x, y = (annual["stats"][key] for key in (a, b))
        trading = (x["fee_bp"] + x["slip_bp"]) - (y["fee_bp"] + y["slip_bp"])
        lines.append(f"| {NAMES[a]} − {NAMES[b]} | {result['mean']:+.2f} | "
                     f"[{result['low90']:+.2f}, {result['high90']:+.2f}] | "
                     f"{x['price_pnl_bp'] - y['price_pnl_bp']:+.2f} | {x['funding_bp'] - y['funding_bp']:+.2f} | "
                     f"{trading:+.2f} |")
    if all(annual["sleeves"][arm]["joint_changed_grid_days_from_dynamic"] == 0 for arm in ("dfq", "random")):
        initial, dynamic = (annual["stats"][name] for name in ("initial", "dynamic_C"))
        lines += ["", "PPO 与随机联合组的仓位路径均与动态 C 一致。"
                  f"动态 C 的 Pearson IC 较固定五式提高 {dynamic['pearson']-initial['pearson']:+.5f}，"
                  f"然而价格盈亏差为 {dynamic['price_pnl_bp']-initial['price_pnl_bp']:+.2f} bp/日，"
                  f"解释了同期净收益差 {dynamic['net_bp']-initial['net_bp']:+.2f} bp/日的主要部分。"
                  "本次验证没有新增持仓获准进入 2026 年，筛选效果体现为拦截。"]
    lines += ["", "8 个配对对照同步重采样 10 日块 10,000 次，采用 Bonferroni 90% 联合区间。"
              "5 日和 20 日块敏感性另存。最后成熟信号为 2026-12-06，账本结算至 12 月 12 日。", "",
              "## 核验与复跑", "",
              "- 2024 年训练产物、2025 年冻结名单和 2026 年测试访问记录分别保存哈希。",
              "- 在 2026-03-31 和 2026-09-30 重新求值。动态权重仅使用更新前已结算的回报，"
              "其余成员、方向及预算沿用 2025 年锁定值。",
              "- [训练产物](training/generated.json) · [验证年筛选](validation/frozen.json)"
              " · [2026 完整指标](test/results.json) · [逐月差异](test/monthly_contrasts.csv)"
              " · [输入与文件哈希](SHA256SUMS)", "",
              "从仓库根目录将 $RUN 设为新的实验目录。", "", "```sh",
              "export PYTHONPATH=. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
              *[f'./.venv/bin/python -m Reinforcement_Learning.dfq_robustness.annual {step} "$RUN"'
                for step in ("train", "validate", "train-replay", "validation-replay", "test")],
              './.venv/bin/python -m Reinforcement_Learning.dfq_robustness.annual_report "$RUN"', "```", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    with (out / "SHA256SUMS").open("w") as manifest:
        for file in sorted(out.rglob("*")):
            if file.is_file() and file.name != "SHA256SUMS":
                manifest.write(f"{runner.digest(file)}  {file.relative_to(out)}\n")


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
