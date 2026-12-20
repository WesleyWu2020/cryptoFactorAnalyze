"""Report writer for the DFQ v4 information-source and cost-layer run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.grammar import EXT_V2_FEATURES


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


def _variant_aggregate(long, arm=None):
    part = long if arm is None else long[long.arm == arm]
    if not len(part):
        return pd.DataFrame()
    rows = []
    for variant in ("base", "hold10", "hold20", "partial50", "band02", "smooth5_hold10"):
        chunk = part[part.variant == variant]
        if not len(chunk):
            continue
        rows.append({
            "variant": variant, "n": len(chunk),
            "positive": int((chunk.mean_bp > 0).sum()),
            "median_bp": float(chunk.mean_bp.median()),
            "mean_bp": float(chunk.mean_bp.mean()),
            "best_net_t": float(chunk.net_t.max()) if chunk.net_t.notna().any() else None,
            "net_pass": int(chunk.net_max_t_pass.fillna(False).astype(bool).sum()),
            "econ_pass": int(chunk.economic_pass.fillna(False).astype(bool).sum()),
            "median_fee_bp": float(chunk.fee_bp.median()),
            "median_slip_bp": float(chunk.slip_bp.median()),
            "median_turnover": float(chunk.turnover.median()),
            "median_pos_months": float(chunk.positive_months.median()),
        })
    return pd.DataFrame(rows)


def write_report(out):
    out = Path(out)
    shortlist = runner.load(out / "shortlist.json")
    prereg = runner.load(out / "prereg.json")
    gate = pd.read_csv(out / "inputs/ext_v2_gate.csv")
    arms = pd.read_csv(out / "search_arms.csv")
    full = pd.read_csv(out / "full_scores.csv")
    frozen = runner.load(out / "frozen_candidates.json")
    formula_map = {item["key"]: item["formula"] for item in frozen["candidates"]}
    full["formula"] = full["key"].map(formula_map)
    gate_audit = pd.read_csv(out / "gate_audit.csv")
    val_summary = pd.read_csv(out / "validation/summary.csv") if (out / "validation/summary.csv").exists() else pd.DataFrame()
    test_summary = pd.read_csv(out / "test/summary.csv") if (out / "test/summary.csv").exists() else pd.DataFrame()
    val_bt = pd.read_csv(out / "validation/backtest_2025.csv") if (out / "validation/backtest_2025.csv").exists() else pd.DataFrame()
    test_bt = pd.read_csv(out / "test/backtest_2026.csv") if (out / "test/backtest_2026.csv").exists() else pd.DataFrame()
    val_long = pd.read_csv(out / "validation/variants_2025.csv") if (out / "validation/variants_2025.csv").exists() else pd.DataFrame()
    test_long = pd.read_csv(out / "test/variants_2026.csv") if (out / "test/variants_2026.csv").exists() else pd.DataFrame()
    val_baskets = pd.read_csv(out / "validation/baskets_long_2025.csv") if (out / "validation/baskets_long_2025.csv").exists() else pd.DataFrame()
    test_baskets = pd.read_csv(out / "test/baskets_long_2026.csv") if (out / "test/baskets_long_2026.csv").exists() else pd.DataFrame()
    val_gates = _optional(out / "validation/gates.json") or {}
    test_gates = _optional(out / "test/gates.json") or {}
    ceiling = pd.read_csv(out / "diagnostics/information_ceiling_ext_v2.csv") \
        if (out / "diagnostics/information_ceiling_ext_v2.csv").exists() else pd.DataFrame()
    mags = shortlist.get("magnitude", {})
    gate["selected"] = gate["field"].isin(EXT_V2_FEATURES)
    counts = shortlist["counts"]
    accepted = shortlist["accepted"]
    ext_hits = sum(any(feature in row["formula"] for feature in EXT_V2_FEATURES) for row in accepted)

    def period_line(label, summary, bt, gates):
        if not len(summary):
            return f"- **{label}**：未运行。"
        net = gates.get("net", {}).get("base", {})
        ic = gates.get("ic", {})
        valid = int(summary.coverage_valid.sum())
        total = int(summary.evaluated.sum())
        base_pass = int(bt.net_max_t_pass.fillna(False).astype(bool).sum()) if len(bt) else 0
        econ = int(bt.economic_pass.fillna(False).astype(bool).sum()) if len(bt) else 0
        ic_pass = int(summary.ic_max_t_pass.sum())
        pos = int((bt.mean_bp > 0).sum()) if len(bt) else 0
        stage = "验证" if label == "2025" else "检查"
        return (f"- **{label} {stage}**：覆盖合格 {valid}/{total}；基准目标规则（5 日调仓）整族净收益 max-t "
                f"阈值 {_fmt(net.get('cutoff'))}，通过 {base_pass}/{valid}、经济门槛 {econ} 条；"
                f"IC 辅助阈值 {_fmt(ic.get('cutoff'))}，通过 {ic_pass} 条；"
                f"净增量为正 {pos}/{total}。")

    lines = [
        "# DFQ v4：扩信息源（ext_v2）+ 持有期与换手成本层（2024 搜索 / 2025 验证 / 2026 检查）", "",
        "2026-12-15　·　历史开发全流程（搜索→重打分→排序→2024 门槛→2025 验证→2026 检查）", "",
        "## 摘要", "",
    ]
    selected_names = [row.field for row in gate.itertuples() if row.selected]
    lines.append(
        f"- **扩信息源（方向三-1）**：把 38 个未进入 DFQ 语法的面板（5m 路径/事件/矩/成交位置场、"
        f"BTC beta/corr/相对强弱、市值排名）按 2024 训练期单期门控（覆盖率 ≥ "
        f"{prereg['information_sources']['gate_rule']['coverage_2024_min']}、与已有 23 个特征最大相关 < "
        f"{prereg['information_sources']['gate_rule']['max_abs_corr_max']}、|2024 rank IC| ≥ "
        f"{prereg['information_sources']['gate_rule']['abs_ic_2024_min']}）筛出 "
        f"**{len(selected_names)} 个**进入 `ext_v2` 语法：{', '.join(selected_names)}。")
    frozen_counts = frozen["counts"]
    lines.append(
        f"- **搜索与候选**：ext_v2 结构化混合搜索 10 个臂-种子共产出 {len(full)} 条冻结候选"
        f"（PPO {frozen_counts['joint_ppo']['unique_candidates']} / "
        f"随机 {frozen_counts['joint_random']['unique_candidates']}）；"
        f"其中 {int(full.formula.map(lambda text: any(f in text for f in EXT_V2_FEATURES)).sum())} 条公式"
        f"直接使用了新信息源；Full 重打分 {int((full.status == 'ok').sum())}/{len(full)} 成功。")
    lines.append(
        f"- **2024 排序与门槛**：robust 头部 + 骨架/目标去重后剩 {len(gate_audit)} 条，"
        f"2024 单式全成本净收益 > 0 的门槛保留 **{len(accepted)} 条**"
        f"（PPO {counts.get('joint_ppo', 0)} / 随机 {counts.get('joint_random', 0)}，"
        f"其中 {ext_hits} 条使用 ext_v2 特征）。")
    lines.append(period_line("2025", val_summary, val_bt, val_gates))
    if len(val_long):
        agg = _variant_aggregate(val_long)
        best = agg.sort_values("median_bp", ascending=False).iloc[0]
        base = agg[agg.variant == "base"].iloc[0]
        lines.append(
            f"- **成本层（2025）**：6 种目标规则下，候选净增量中位数最高的是 **{best['variant']}**"
            f"（{_fmt(best['median_bp'])} bp/日，基准规则 {_fmt(base['median_bp'])}），"
            f"正增量 {int(best['positive'])}/{int(best['n'])}；"
            f"换手中位数 {_fmt(best['median_turnover'], 4)} vs 基准 {_fmt(base['median_turnover'], 4)}。"
            "详见下表；所有成本规则都是在同一 A2 信号上只改目标路径。")
    lines.append(period_line("2026", test_summary, test_bt, test_gates))
    if len(test_long):
        agg = _variant_aggregate(test_long)
        best = agg.sort_values("median_bp", ascending=False).iloc[0]
        base = agg[agg.variant == "base"].iloc[0]
        lines.append(
            f"- **成本层（2026）**：候选净增量中位数最高的是 **{best['variant']}**"
            f"（{_fmt(best['median_bp'])} bp/日，基准规则 {_fmt(base['median_bp'])}），"
            f"正增量 {int(best['positive'])}/{int(best['n'])}；"
            f"换手中位数 {_fmt(best['median_turnover'], 4)} vs 基准 {_fmt(base['median_turnover'], 4)}。")
    if len(ceiling):
        def pick(period, tag, model):
            row = ceiling[(ceiling.period == period) & (ceiling.feature_set == tag)
                          & (ceiling.model == model)]
            return row.iloc[0] if len(row) else None
        p25_base = pick("2025", "base23", "ridge") or pick("2025", "base23", "gbdt")
        p25_ext = pick("2025", "ext32", "ridge") or pick("2025", "ext32", "gbdt")
        p26_base = pick("2026", "base23", "ridge") or pick("2026", "base23", "gbdt")
        p26_ext = pick("2026", "ext32", "ridge") or pick("2026", "ext32", "gbdt")
        if p25_ext is not None and p26_ext is not None:
            lines.append(
                f"- **信息上限（ML 对照）**：2025 年 base23 Ridge OOS rank IC {_fmt(p25_base['rank_ic'], 4)}、"
                f"ext32 {_fmt(p25_ext['rank_ic'], 4)}；2026 年 base23 {_fmt(p26_base['rank_ic'], 4)}、"
                f"ext32 {_fmt(p26_ext['rank_ic'], 4)}。新信息源是否提高 OOS 信息以该表为准。")
    lines += [
        "", "## 0. 本轮实现与口径", "",
        "- **新信息源**（`source_panels.py`）：",
        "  - 5m 路径/成交/事件/矩/成交位置场来自仓库既有的 `DataProvider` 5 分钟管线（31 个字段；"
        "测试窗尾部 2026-10-04..2026-12-06 用私有 `intraday_combined` 目录合并，不改源归档）；",
        "  - 跨资产与规模特征：BTC 20/60 日滚动 beta 与相关系数、20 日相对 BTC 强弱、"
        "`research_panel_daily` 的日期化 CMC 市值排名（取对数，不做前向填充）；",
        "  - 新面板保留各自的源校验口径（DataProvider 5m 路径校验 / 观测收盘价 / 日期化排名），"
        "不再用 D2 `rv_5m` 掩码二次覆盖：否则会把 2024-10-28 同步零成交的单日缺口复制到跨资产特征、"
        "并让之后 20 日滚动窗口大面积失效；评估器仍统一按 eligible 掩码。D2 基准快照与回执未改。",
        "- **门控**（`source_gate.py`）：只用 2024 训练信息；同时保留 `v2`/`v3` 近似镜像、市值排名原值与"
        "对数、以及负对照 placebo 字段的事后记录，但门控显式排除安慰剂与单调重复字段。"
        "2025/2026 的 IC 仅作门控表的事后列示，不参与入选。",
        "- **搜索**：`StructuredGrammar`（最多 16 token、深度 5、回看 120、5 模板、7+2 机制家族）"
        "在 `ext_v2`（31 个特征）上；混合来源预算与 v2 相同"
        "（PPO 1638 / 结构化随机 1024 / 局部变异 1024 / 新颖性 410；随机臂把 PPO 份额换为均匀随机）。",
        "- **重打分**：搜索冻结后对全部候选在 2024 ext_v2 市场做 `TemporalReward` Full 重打分。",
        "- **排序与门槛**：沿用 v2 的 robust 头部惩罚 + 全局去重（骨架 1 条、持仓重叠 ≤0.70、"
        "每臂家族 ≤4、首算子 ≤5、每臂 ≤20）；随后 2024 单式全成本日均净收益 > 0 才进入验证。",
        "- **成本层**（`cost_eval.py`）：只改目标路径，A2 信号与权重不变：",
        "  - `base`：每个 5 日网格日更新目标；",
        "  - `hold10`/`hold20`：每 2/4 个网格日更新一次目标，其余日子持有（10/20 日持有期）；",
        "  - `partial50`：`w_t = 0.5 w_{t-1} + 0.5 target_t` 的部分调仓；",
        "  - `band02`：单标的 2% NAV 无交易带，越带才调；",
        "  - `smooth5_hold10`：原始信号 5 日因果滚动均值后再 A2 合成并持有 10 日。",
        "  - 每个变体都与同一目标规则下的 A2 基准账户配对，报告增量全成本净 bp/日。",
        "- **验证协议**：2025 年 12 个结算月、2026 年 11 个完整月；覆盖率 ≥70%、IC 日 ≥15 才合格；"
        "主判据为基准规则下的配对日净增量月块自助（10,000 次）max-t；经济门槛 ≥ +2 bp/日 且 90% 下界 > 0；"
        "各成本变体同法报告（多重性按探索性处理）；IC max-t 保留为辅助。", "",
        "## 1. 信息源门控（2024 单期规则）", "",
        _table(gate.assign(
            ic_2024=gate.ic_2024.map(lambda v: _fmt(v, 4)),
            ic_2025=gate.ic_2025.map(lambda v: _fmt(v, 4)),
            ic_2026=gate.ic_2026.map(lambda v: _fmt(v, 4)),
            coverage_2024=gate.coverage_2024.map(lambda v: _fmt(v, 3)),
            max_abs_corr=gate.max_abs_corr.map(lambda v: _fmt(v, 3)),
        )[["field", "coverage_2024", "ic_2024", "ic_2025", "ic_2026", "max_abs_corr",
           "max_corr_with", "selected"]].sort_values(["selected", "ic_2024"],
                                                     ascending=[False, False])),
        "",
        "- 说明：`ic_2025`/`ic_2026` 仅供审计；入选只由 2024 覆盖率、相关性与 |IC| 决定。",
        "- 被排除的高相关字段包括 `realized_vol_5m_daily`（与 `rv_5m` 相关 1.00）、"
        "`bipower_variation_5m_daily_v5`（0.99）、`realized_quarticity_5m_daily_v5`（0.95）、"
        "`jump_variation_share_5m_daily_v5`（0.94）、`downside_share_5m_daily`（0.91）；"
        "`flow_price_location_placebo_5m_daily_v6` 作为安慰剂排除。",
        "- 2025/2026 列显示入选字段在两期方向与 2024 一致（beta 负、corr 正、量能集中度正、"
        "相对强弱负、市值排名负），但这是事后观察，不算验证证据。", "",
        "## 2. 搜索与 Full 重打分（2024）", "",
        _table(arms[["arm", "seed", "events", "ok_events", "qualified", "archive", "updates",
                     "cold_steps", "seconds"]]),
        "",
        f"- 冻结候选 PPO {counts.get('joint_ppo', 0)} 条、随机 {counts.get('joint_random', 0)} 条；"
        f"Full 重打分成功 {int((full.status == 'ok').sum())}/{len(full)}；"
        f"Full 奖励中位 {_fmt(full.full_reward.median())}、最大 {_fmt(full.full_reward.max())}；"
        f"训练 IC 中位 {_fmt(full.train_ic_signed.median(), 4)}、最大 {_fmt(full.train_ic_signed.max(), 4)}；"
        f"可用折全部为 {int(full.available_folds.mode().iloc[0])} 个（T2/T3）。", "",
        "## 3. 2024 排序与单式门槛", "",
        f"- τ（80 分位）= {_fmt(shortlist['tau'], 6)}；去重后候选 {len(gate_audit)} 条；"
        f"2024 单式门槛通过 {len(accepted)} 条。",
        _table(gate_audit[["arm", "rank_in_arm", "formula", "robust_reward",
                           "standalone_net_2024", "standalone_turnover_2024", "reason"]].assign(
            formula=lambda frame: frame.formula.astype(str).str.slice(0, 72)).round(3)),
        "", "短名单头部（按臂内 robust 排名）：", "",
    ]
    table_rows = []
    for row in sorted(accepted, key=lambda item: (item["arm"], item["rank_in_arm"])):
        table_rows.append({"arm": row["arm"], "rank": row["rank_in_arm"],
                           "formula": row["formula"][:96],
                           "robust_reward": row["robust_reward"],
                           "standalone_net_2024": row["standalone_net_2024"],
                           "family": row.get("family"), "lead": row.get("lead")})
    lines.append(_table(pd.DataFrame(table_rows)))

    def period_section(title, profile, summary, bt, long, baskets, gates, folder):
        lines_out = ["", f"## {title}", ""]
        if not len(summary):
            lines_out.append("- 未运行。")
            return lines_out
        base_gate = gates.get("net", {}).get("base", {})
        ic_gate = gates.get("ic", {})
        lines_out += [
            f"- 基准规则净收益族：{base_gate.get('family')} 条，cutoff {_fmt(base_gate.get('cutoff'))}；"
            f"IC 辅助族 cutoff {_fmt(ic_gate.get('cutoff'))}。", "",
            "**按臂汇总（基准规则）**", "",
            _table(summary[[c for c in summary.columns if c.endswith(("arm", "evaluated", "coverage_valid",
                                                                     "ic_max_t_pass", "selected",
                                                                     "base_positive", "base_median_bp",
                                                                     "base_net_max_t_pass",
                                                                     "base_economic_pass"))]]),
            "", "**成本层：逐候选按变体聚合**", "",
            _table(_variant_aggregate(long)),
            "", "**成本层：按臂 x 变体**", "",
            _table(pd.concat([_variant_aggregate(long, arm).assign(arm=arm)
                              for arm in ("joint_ppo", "joint_random")], ignore_index=True)),
            "", "**候选明细（基准规则，按净增量排序）**", "",
        ]
        cols = ["arm", "rank_in_arm", "formula", "robust_reward", "standalone_net_2024",
                "mean_bp", "net_t", "net_max_t_pass", "economic_pass", "monthly_delta_ic",
                "ic_t", "ic_max_t_pass", "positive_months", "turnover_mean",
                "hold10_mean_bp", "hold20_mean_bp", "partial50_mean_bp", "band02_mean_bp",
                "smooth5_hold10_mean_bp"]
        cols = [c for c in cols if c in bt.columns]
        show = bt[cols].copy()
        show["formula"] = show.formula.astype(str).str.slice(0, 84)
        lines_out.append(_table(show.sort_values("mean_bp", ascending=False).round(3)))
        if len(baskets):
            lines_out += ["", "**Top5 / Top10 等权组合（各成本变体）**", ""]
            pivot = baskets.pivot_table(index=["kind", "arm"], columns="variant",
                                        values="mean_bp", aggfunc="first").reset_index()
            lines_out.append(_table(pivot.round(3)))
            wide = baskets[["kind", "arm", "variant", "mean_bp", "low90", "high90",
                            "economic_pass", "turnover"]]
            lines_out.append("")
            lines_out.append(_table(wide.round(3)))
        lines_out.append("")
        return lines_out

    lines += period_section("4. 2025 验证与成本层", "2025", val_summary, val_bt, val_long,
                            val_baskets, val_gates, out / "validation")
    lines += period_section("5. 2026 检查与成本层", "2026", test_summary, test_bt, test_long,
                            test_baskets, test_gates, out / "test")
    lines += ["", "## 6. 成本层绝对水平与归因（基准账户与 top5 等权组合）", ""]
    audit = pd.read_csv(out / "diagnostics/cost_layer_absolute.csv") \
        if (out / "diagnostics/cost_layer_absolute.csv").exists() else pd.DataFrame()
    if len(audit):
        show = audit[["profile", "subject", "variant", "net_bp", "price_pnl_bp", "funding_bp",
                      "fee_bp", "slip_bp", "turnover", "positive_months"]].copy()
        lines.append(_table(show.round(3)))
        lines.append("- 说明：这是绝对账户水平（不是与基准的差）。基准 A2 账户的日均换手约 0.10 NAV、"
                     "费用+滑点约 1.5 bp/日；hold20 把换手降到约 0.066、节省约 0.5 bp/日，"
                     "但价格 PnL 也随之变化，所以净效果取决于持有期暴露而非单纯降本。")
    else:
        lines.append("- 尚未运行（`cost_audit`）。")
    lines += ["", "## 7. 信息上限诊断（base23 vs ext32，walk-forward）", ""]
    if len(ceiling):
        show = ceiling[["period", "feature_set", "model", "rank_ic", "base_rank_ic",
                        "standalone_net_bp", "standalone_fee_bp", "standalone_slip_bp",
                        "standalone_turnover", "base_mean_bp", "overlay_new_mean_bp",
                        "overlay_new_low90", "overlay_new_high90"]].copy()
        lines.append(_table(show.round(3)))
        lines.append("- 说明：`base23` 为 ext_v1 的 23 个特征，`ext32` 加上了本轮 8 个新信息源；"
                     "5 日标签、2024 拟合、2025/2026 样本外；复合叠加用 v3 的 A2 权重。")
    else:
        lines.append("- 尚未运行（`source_v4 ceiling`）。")
    lines += [
        "", "## 8. 与历史轮次的位置", "",
        "| 轮次 | 信息源 / 语法 | 候选与短名单 | 2025 结果 | 2026 结果 |",
        "|---|---|---|---|---|",
        "| v1 联合 | ext_v1 / 结构化混合 | 291 条全族 | 覆盖 274/291，max-t cutoff 3.248，0 通过 | 未读 |",
        "| v2 头部鲁棒 | ext_v1 / 同 v1 | 37 条（骨架唯一） | 0/36 通过；PPO top5 组合 +1.428 bp/日（区间跨零） | 3/36 过 IC，但净收益均为负；PPO 短名单 3/20 为正 |",
        "| v3 权重大小 | ext_v1 / 同 v1 | 16 条（2024 单式门槛后） | 净收益 max-t 0/15；中位 MDE 3.95、功效 29.5% | IC 通过 2 条；净增量为正 0/16；中位 MDE 5.95、功效 15.6% |",
        f"| v4 本轮 | ext_v1 + {len(selected_names)} 个新源 / 混合 | {len(full)} 条冻结；{len(gate_audit)} 条去重；"
        f"{len(accepted)} 条过门槛 | 见上（基准规则与 6 种成本规则） | 见上 |",
        "", "## 9. 解释边界", "",
        "- 全部为历史开发（2024/2025/2026 在仓库内均已曝光），不构成未触碰前瞻；"
        "D2 为研究版本，结论依赖 D2 时不能直接晋级为默认数据版本。",
        "- 注册修订：初始注册保留在 `archive/prereg_v1.json`；在报告定稿前发现新面板被 D2 `rv_5m` "
        "单日缺口（2024-10-28）二次掩码导致 20 日滚动窗口在 2024-11 大面积失效，随即在 `prereg.json` "
        "重注册（改用各面板自身掩码、v2/v3 镜像取 v3），并全流程重跑；验证期又修正了持有变体对"
        "已退出 universe 标的的残留权重（按合格域掩码）与测试窗截止日（2026-12-06，对齐快照）。"
        "详情见 `amendments.json`。",
        "- 新信息源的门控只用 2024，但 2025/2026 的门控表列示是事后审计；"
        "新面板沿用仓库既有 DataProvider 5 分钟管线的日级校验、观测收盘价与日期化 CMC 排名，"
        "没有再对 2024 之后的时点做逐日独立审计。",
        "- 成本层只改目标路径，不改变信号、标签和成本模型；20 日持有与 5 日标签的期限错配是"
        "它的一部分代价，结果是描述性的。",
        "- 候选数与验证样本仍小；多个成本变体属于探索性比较，family max-t 未对 6 个变体做联合校正。",
        "- 产物：`prereg.json`、`search/`、`frozen_candidates.json`、`full_scores.csv`、"
        "`robust_scores.csv`、`dedup_audit.csv`、`gate_audit.csv`、`shortlist.json`、"
        "`validation/*`、`test/*`、`diagnostics/*`、`REPORT.md`、`amendments.json`、`SHA256SUMS`。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)
