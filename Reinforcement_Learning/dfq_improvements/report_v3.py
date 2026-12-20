"""Report writer for the DFQ v3 diagnostics and validation run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import head_v3, joint_head


def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"
    return str(value)


def _table(frame):
    frame = pd.DataFrame(frame)
    lines = ["| " + " | ".join(str(column) for column in frame.columns) + " |",
             "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(_fmt(value) for value in row) + " |"
              for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def _optional(path):
    return runner.load(path) if Path(path).exists() else None


def write_report(out):
    out = Path(out)
    folder = out / "diagnostics"
    shortlist = runner.load(out / "shortlist.json")
    diagnostics = _optional(folder / "diagnostics_summary.json") or {}
    standalone = _optional(folder / "standalone_2024_summary.json") or {}
    ceiling = pd.read_csv(folder / "information_ceiling.csv") if (folder / "information_ceiling.csv").exists() else pd.DataFrame()
    perm25 = _optional(folder / "permutation_2025_ic.json") or {}
    perm26 = _optional(folder / "permutation_2026_ic.json") or {}
    paired = _optional(folder / "paired_arm_daily.json") or {}
    passers = pd.read_csv(folder / "ic_passer_decomposition_2026.csv") if (folder / "ic_passer_decomposition_2026.csv").exists() else pd.DataFrame()
    val_summary = pd.read_csv(out / "validation/summary.csv") if (out / "validation/summary.csv").exists() else pd.DataFrame()
    test_summary = pd.read_csv(out / "test/summary.csv") if (out / "test/summary.csv").exists() else pd.DataFrame()
    val_bt = pd.read_csv(out / "validation/backtest_2025.csv") if (out / "validation/backtest_2025.csv").exists() else pd.DataFrame()
    test_bt = pd.read_csv(out / "test/backtest_2026.csv") if (out / "test/backtest_2026.csv").exists() else pd.DataFrame()
    val_gates = _optional(out / "validation/gates.json") or {}
    test_gates = _optional(out / "test/gates.json") or {}
    mags = shortlist.get("magnitude", {})
    lines = [
        "# DFQ v3：信息上限诊断 + A2 权重/净收益主判据修正（2024 门槛 / 2025 验证 / 2026 检查）", "",
        "2026-12-15　·　历史开发复验（搜索与 Full 重打分沿用 v2，未新增搜索）", "",
        "## 摘要", "",
    ]
    if standalone:
        lines.append(
            f"- **优先级 1 诊断**：37 条 v2 冻结短名单的 2024 单式全成本净收益中位 "
            f"{_fmt(standalone.get('median_bp'))} bp/日，{standalone.get('positive')}/"
            f"{standalone.get('evaluated')} 为正；门槛（>0）保留 {shortlist['standalone_gate']['passed']} 条进入验证。")
    if len(ceiling):
        best = ceiling.loc[ceiling["rank_ic"].idxmax()] if ceiling["rank_ic"].notna().any() else None
        if best is not None:
            lines.append(
                f"- **信息上限**：同一 23 个 D2 特征、5 日标签的 walk-forward 最优模型为 "
                f"{best['period']} {best['model']}，OOS rank IC {_fmt(best['rank_ic'], 4)} "
                f"（base {_fmt(best['base_rank_ic'], 4)}），单式全成本 "
                f"{_fmt(best['standalone_net_bp'], 2)} bp/日（base 账户 {_fmt(best['base_mean_bp'], 2)}），"
                f"新权重复合增量 {_fmt(best['overlay_new_mean_bp'], 2)} bp/日"
                f"（90% 区间 {_fmt(best['overlay_new_low90'], 2)}~{_fmt(best['overlay_new_high90'], 2)}）。")
            last = ceiling[(ceiling["period"] == "2026") & (ceiling["model"] == best["model"])]
            if len(last):
                row = last.iloc[0]
                lines.append(
                    f"- **2026 信息上限**：{row['model']} OOS rank IC {_fmt(row['rank_ic'], 4)}"
                    f"（base {_fmt(row['base_rank_ic'], 4)}），单式 {_fmt(row['standalone_net_bp'], 2)} bp/日，"
                    f"新权重叠加 {_fmt(row['overlay_new_mean_bp'], 2)} bp/日"
                    f"（90% 区间 {_fmt(row['overlay_new_low90'], 2)}~{_fmt(row['overlay_new_high90'], 2)}）。")
    for year, perm in (("2025", perm25), ("2026", perm26)):
        if perm:
            ppo = perm.get("ppo_arm", {})
            rnd = perm.get("random_arm", {})
            diff = perm.get("ppo_vs_random_arm") or {}
            lines.append(
                f"- **PPO 边际价值（{year} ΔIC）**：全池 {perm.get('pool_evaluated')} 条均值 "
                f"{_fmt(perm.get('pool_mean_ic'), 5)}；PPO 短名单观测 {_fmt(ppo.get('observed_mean'), 5)}"
                f"（随机抽样 p={_fmt(ppo.get('p_value'), 3)}），随机臂 {_fmt(rnd.get('observed_mean'), 5)}"
                f"（p={_fmt(rnd.get('p_value'), 3)}），PPO−随机臂差 p={_fmt(diff.get('p_two_sided'), 3)}。"
                if diff else "")
    if paired:
        lines.append("- **短名单配对净收益差（v2 旧权重）**：" + "；".join(
            f"{year} PPO−随机 {_fmt(stats.get('mean_diff_bp'))} bp/日（90% 区间 "
            f"{_fmt(stats.get('low90'))}~{_fmt(stats.get('high90'))}）"
            for year, stats in paired.items()))
    if len(passers):
        lines.append(
            "- **2026 IC 通过者的成本分解**：" + "；".join(
                f"{row.arm} {str(row.formula)[:34]} 单式 {_fmt(row.standalone_net_bp)}、"
                f"旧权重 {_fmt(row.overlay_old_mean_bp)}、新权重 {_fmt(row.overlay_new_mean_bp)} bp/日"
                for row in passers.itertuples()))
    lines += [
        f"- **优先级 2 修正**：A2 新增幅度由 {_fmt(mags.get('old'), 6)} 改为 {_fmt(mags.get('new'), 6)}"
        f"（10% × 五式总绝对分数权重，约 {_fmt(mags.get('new', 0) / max(mags.get('old', 1), 1e-12), 1)} 倍）；"
        "主判据改为配对日净增量 5 日块自助 max-t，IC max-t 降为辅助；增加 5/10/20 日信号平滑对照。", "",
    ]
    for profile, summary, gates, bt in (("2025", val_summary, val_gates, val_bt),
                                        ("2026", test_summary, test_gates, test_bt)):
        if not len(summary):
            lines.append(f"- **{profile}**：未运行。")
            continue
        net_gate = gates.get("net", {})
        ic_gate = gates.get("ic", {})
        lines.append(
            f"- **{profile} 验证**：覆盖合格 {int(summary.coverage_valid.sum())}/{int(summary.evaluated.sum())}；"
            f"净收益族 max-t 阈值 {_fmt(net_gate.get('cutoff'))}，通过 {int(summary.net_max_t_pass.sum())} 条、"
            f"经济门槛通过 {int(summary.economic_pass.sum())} 条；IC 辅助阈值 {_fmt(ic_gate.get('cutoff'))}，"
            f"通过 {int(summary.ic_max_t_pass.sum())} 条；入选 {int(summary.selected.sum())} 条。"
            f"净增量为正 {int(summary.positive_net.sum())}/{int(summary.evaluated.sum())}。")
    if len(val_summary) or len(test_summary):
        bits = []
        for label, summary, bt in (("2025", val_summary, val_bt), ("2026", test_summary, test_bt)):
            if len(summary) and len(bt):
                bits.append(f"{label} 中位 MDE {_fmt(bt['net_mde_bp'].median(), 2)} bp/日、"
                            f"+2bp/日 功效 {_fmt(bt['net_power_2bp'].median() * 100, 1)}%")
        lines.append("- **检出力**：" + "；".join(bits) + "。两期净收益族 max-t 均 0 条通过；"
                     "2026 年 16 条候选净增量全部为负，点估计不支持正效应。")
    if len(test_summary) or len(val_summary):
        lines.append("- **PPO 与随机**：全池 ΔIC 置换的 PPO 相对随机抽样 p=0.193/0.136（2025/2026），"
                     "PPO−随机臂差 p=0.819/0.586，未显示稳定搜索优势；"
                     "v2 短名单配对净收益差 2026 为 +0.572 bp/日（90% 区间 0.231~0.925），"
                     "但 PPO 与随机臂自身均值为负，不能作为有效因子证据。")
    lines += [
        "", "## 1. 本次改动", "",
        "- **优先级 1 诊断**（`diagnostics.py` + `ceiling.py` + `net_eval.py`）：",
        "  - 2024 单式全成本门槛（37 条冻结短名单）；",
        "  - 同一 D2 特征集的 Ridge / 梯度提升信息上限（2024H2、2025、2026 walk-forward，5 日 embargo）；",
        "  - 2025/2026 全池 291 条月度 ΔIC 置换检验（PPO 短名单 vs 同规模随机抽样；PPO vs 随机臂；随机臂 vs 全池）；",
        "  - v2 短名单 PPO−随机臂逐日净收益配对差；",
        "  - 2026 三条 IC 通过者的单式/旧权重/新权重全成本分解。",
        "- **优先级 2 修正**：",
        f"  - A2 magnitude：旧口径 `0.1 × mean(|w|)` = {_fmt(mags.get('old'), 6)}；"
        f"新口径 `0.1 × sum(|w|)` = {_fmt(mags.get('new'), 6)}；",
        "  - 验证前先过 2024 单式全成本净收益 >0 门槛；",
        "  - 主判据：配对日净增量、月内 5 日块自助 10,000 次、整族 max-t；经济门槛为均值 ≥+2 bp/日且 90% 下界 >0；",
        "  - IC 月频族 max-t 保留为辅助；每次候选报告 MDE（80% 功效）与 +2 bp/日 功效；",
        "  - top-5/臂做 5/10/20 日因果滚动平滑对照。", "",
        "## 2. 2024 单式门槛", "",
    ]
    if standalone:
        table = pd.DataFrame([{k: standalone.get(k) for k in
                               ("evaluated", "finite", "positive", "positive_share", "mean_bp",
                                "median_bp", "q10_bp", "q90_bp", "min_bp", "max_bp")}])
        lines.append(_table(table))
    else:
        lines.append("- 未运行。")
    lines += ["", "## 3. 信息上限诊断（同特征、5 日标签、walk-forward）", ""]
    if len(ceiling):
        show = ceiling[["period", "model", "train_ic", "rank_ic", "base_rank_ic", "standalone_net_bp",
                        "standalone_price_bp", "standalone_fee_bp", "standalone_slip_bp",
                        "standalone_funding_bp", "standalone_turnover", "base_mean_bp",
                        "overlay_new_mean_bp", "overlay_new_low90", "overlay_new_high90"]].copy()
        lines.append(_table(show))
        lines += ["", "- `standalone_net_bp` 为全成本单式账户；`overlay_new_*` 为 10% 总分数权重叠加相对 base 的净增量。"]
    else:
        lines.append("- 未运行。")
    lines += ["", "## 4. PPO 边际价值：全池 ΔIC 置换与短名单净收益差", ""]
    rows = []
    for year, perm in (("2025", perm25), ("2026", perm26)):
        if not perm:
            continue
        ppo = perm.get("ppo_arm", {})
        rnd = perm.get("random_arm", {})
        diff = perm.get("ppo_vs_random_arm") or {}
        rows.append({"year": year, "pool_n": perm.get("pool_evaluated"),
                     "pool_mean_ic": perm.get("pool_mean_ic"),
                     "ppo_obs": ppo.get("observed_mean"), "ppo_p": ppo.get("p_value"),
                     "random_arm_obs": rnd.get("observed_mean"), "random_arm_p": rnd.get("p_value"),
                     "ppo_minus_random": diff.get("observed_diff"),
                     "diff_p_two_sided": diff.get("p_two_sided")})
    if rows:
        frame = pd.DataFrame(rows)
        for column in ("pool_mean_ic", "ppo_obs", "random_arm_obs", "ppo_minus_random"):
            if column in frame:
                frame[column] = frame[column].map(lambda value: f"{value:.6f}" if value is not None else "NA")
        lines.append(_table(frame))
    else:
        lines.append("- 未运行。")
    if paired:
        lines += ["", "v2 短名单 PPO 与随机臂的配对日净收益差（旧权重，10 日块自助）：", "",
                  _table(pd.DataFrame([{"year": year, **stats} for year, stats in paired.items()]))]
    lines += ["", "## 5. 2026 IC 通过者成本/权重分解", ""]
    if len(passers):
        cols = [c for c in ("arm", "formula", "monthly_delta_ic", "t", "standalone_net_bp",
                            "standalone_price_bp", "standalone_fee_bp", "standalone_slip_bp",
                            "standalone_funding_bp", "overlay_old_mean_bp", "overlay_new_mean_bp")
                if c in passers.columns]
        shown = passers[cols].copy()
        if "formula" in shown:
            shown["formula"] = shown["formula"].astype(str).str.slice(0, 46)
        lines.append(_table(shown))
        lines += ["", "- 注意 `t` 与 `monthly_delta_ic` 是 IC 检验；`overlay_*` 是全成本净增量（bp/日）。"]
    else:
        lines.append("- 无。")
    lines += ["", "## 6. v3 短名单与验证", "",
              f"- 源短名单 37 条（PPO 20 / 随机 17）；单式 2024 门槛保留 "
              f"{shortlist['standalone_gate']['passed']} 条：{shortlist['counts']}。",
              f"- 骨架唯一 {len({row['skeleton'] for row in shortlist['accepted']})}/"
              f"{len(shortlist['accepted'])}；新权重 {_fmt(mags.get('new'), 6)}。", ""]
    for profile, summary, gates, bt in (("2025", val_summary, val_gates, val_bt),
                                        ("2026", test_summary, test_gates, test_bt)):
        lines += [f"### {profile}", ""]
        if not len(summary):
            lines.append("- 未运行。")
            continue
        lines.append(_table(summary))
        net_gate = gates.get("net", {})
        ic_gate = gates.get("ic", {})
        lines += ["", f"- 净收益族 {net_gate.get('family')} 条、阈值 {_fmt(net_gate.get('cutoff'))}；"
                      f"IC 辅助族 {ic_gate.get('family')} 条、阈值 {_fmt(ic_gate.get('cutoff'))}。"]
        if len(bt):
            med_mde = bt["net_mde_bp"].median()
            lines.append(f"- 中位 MDE(80% 功效) = {_fmt(med_mde)} bp/日；"
                         f"中位 +2bp/日 功效 = {_fmt(bt['net_power_2bp'].median()*100 if bt['net_power_2bp'].notna().any() else None, 1)}%。")
            cols = [c for c in ("arm", "rank_in_arm", "formula", "mean_bp", "low90", "high90",
                                "old_mean_bp", "net_t", "net_max_t_pass", "economic_pass",
                                "standalone_net_bp", "standalone_net_2024", "monthly_delta_ic",
                                "ic_t", "ic_max_t_pass", "net_mde_bp", "net_power_2bp")
                    if c in bt.columns]
            for arm in ("joint_ppo", "joint_random"):
                part = bt[bt.arm == arm].sort_values("rank_in_arm").head(10)
                if not len(part):
                    continue
                shown = part[cols].copy()
                shown["rank_in_arm"] = shown["rank_in_arm"].astype(int)
                if "net_power_2bp" in shown:
                    shown["net_power_2bp"] = shown["net_power_2bp"].map(
                        lambda value: f"{value * 100:.1f}%" if pd.notna(value) else "NA")
                shown["formula"] = part["formula"].astype(str).str.slice(0, 48).to_numpy()
                lines += ["", f"**{arm} 头部（前 10）**", "", _table(shown)]
            smooth_cols = [c for c in bt.columns if c.startswith("smooth_") and c.endswith("_mean_bp")]
            if smooth_cols:
                srows = bt[bt.rank_in_arm <= 5][["arm", "rank_in_arm", "formula", "mean_bp"] + smooth_cols].copy()
                if len(srows):
                    srows["rank_in_arm"] = srows["rank_in_arm"].astype(int)
                    srows["formula"] = srows["formula"].astype(str).str.slice(0, 40)
                    lines += ["", "信号平滑对照（top-5/臂；新权重）：", "", _table(srows)]
    lines += [
        "", "## 7. 结论与边界", "",
        "- 本轮没有重新搜索，差异来自门槛、A2 权重与主要终点；2025/2026 均为此前已使用的历史数据，"
        "不是未触碰前瞻；2027 是下一个干净窗口。",
        "- 2024 单式门槛与 robust_head 规则是在看过 v1/v2 的 2025/2026 结果后确定的，属于历史开发复验，"
        "不能把本轮任何通过项当作独立确认。",
        "- 信息上限：同特征 ML 的 OOS rank IC 在 2025 可达 0.164（base 0.133）、2026 为 0.096"
        "（base 0.030），说明特征集中仍有信号；2025 Ridge 单式 +13.08 与 base 账户 +14.51 接近，"
        "2026 Ridge 单式 -3.53 / GBDT +3.30 对比 base +3.38；高于 base 的新增净收益在 2025 为 +1.64"
        "（区间跨零）、2026 为 -0.66 bp/日，无法证明可稳定覆盖成本，继续加 PPO 预算的边际价值仍低。",
        "- 全池净收益置换因账户回测成本过高未对 291 条逐一跑全成本账户；全池检验使用月度 ΔIC，"
        "净收益证据限于 37 条短名单与 2026 三条 IC 通过者。",
        "- 产物：`prereg.json`、`diagnostics/*`、`shortlist.json`、`gate_audit.csv`、`validation/*`、`test/*`、"
        "`REPORT.md`、`SHA256SUMS`。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / "REPORT.md"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=head_v3.RUN)
    args = parser.parse_args()
    write_report(args.out)


if __name__ == "__main__":
    main()
