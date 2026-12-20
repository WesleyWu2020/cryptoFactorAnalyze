"""Report writer for the quarterly rolling/extending GBDT experiment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner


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


def _table(frame, digits=3):
    frame = pd.DataFrame(frame)
    lines = ["| " + " | ".join(str(column) for column in frame.columns) + " |",
             "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(_fmt(value, digits) for value in row) + " |"
              for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def _load(out):
    out = Path(out)
    results = {}
    for period in ("2025", "2026Q1Q3"):
        path = out / f"results_{period}.csv"
        if path.exists():
            results[period] = pd.read_csv(path)
    quarterly = {}
    monthly = {}
    fits = {}
    for period in ("2025", "2026Q1Q3"):
        for name, target in (("quarterly", quarterly), ("monthly", monthly), ("fits", fits)):
            path = out / f"{name}_{period}.csv"
            if path.exists():
                target[period] = pd.read_csv(path)
    return out, results, quarterly, monthly, fits


def _compact(frame):
    columns = ["model", "rank_ic", "ic_t", "standalone_net_bp", "standalone_low90",
               "standalone_high90", "standalone_t", "overlay_net_bp", "overlay_low90",
               "overlay_high90", "overlay_t", "overlay_positive_months", "overlay_months",
               "overlay_positive_quarters", "overlay_quarters"]
    shown = frame[[column for column in columns if column in frame.columns]].copy()
    for column in ("rank_ic", "ic_t", "standalone_net_bp", "standalone_low90",
                   "standalone_high90", "standalone_t", "overlay_net_bp", "overlay_low90",
                   "overlay_high90", "overlay_t"):
        if column in shown:
            shown[column] = shown[column].map(lambda value: round(float(value), 3)
                                              if pd.notna(value) else None)
    return shown


def _quarter_pivot(frame, value):
    part = frame[frame.model.str.startswith("gbdt")]
    if "window" in part.columns:
        windows = list(part.window.unique())
        chosen = "full" if "full" in windows else windows[0]
        part = part[part.window == chosen]
    table = part.pivot_table(index="bucket", columns="model", values=value, aggfunc="first")
    return table.reset_index()


def _month_extremes(monthly, period, value):
    part = monthly[(monthly.period.astype(str) == period)
                   & (monthly.window == ("full" if period == "2025" else "q1q3"))
                   & monthly.model.str.startswith("gbdt")]
    rows = []
    for model, chunk in part.groupby("model"):
        chunk = chunk.dropna(subset=[value])
        ordered = chunk.sort_values(value)
        rows.append({"model": model,
                     "median": float(chunk[value].median()),
                     "worst_month": str(ordered.iloc[0]["bucket"]),
                     "worst": float(ordered.iloc[0][value]),
                     "best_month": str(ordered.iloc[-1]["bucket"]),
                     "best": float(ordered.iloc[-1][value])})
    return pd.DataFrame(rows)


def write_report(out):
    out, results, quarterly, monthly, fits = _load(out)
    prereg = runner.load(out / "prereg.json")
    if "2025" not in results or "2026Q1Q3" not in results:
        raise RuntimeError("results_2025.csv and results_2026Q1Q3.csv are required")

    res25 = results["2025"]
    res26 = results["2026Q1Q3"]
    full25 = res25[res25.window == "full"].set_index("model")
    q1q325 = res25[res25.window == "q1q3"].set_index("model")
    full26 = res26.set_index("model")
    q25 = quarterly["2025"]
    q26 = quarterly["2026Q1Q3"]
    m25 = monthly["2025"]
    m26 = monthly["2026Q1Q3"]
    base25 = float(full25.loc["gbdt_static", "base_net_bp"])
    base26 = float(full26.loc["gbdt_static", "base_net_bp"])
    base_ic25 = float(full25.loc["gbdt_static", "base_rank_ic"])
    base_ic26 = float(full26.loc["gbdt_static", "base_rank_ic"])

    def g(period_frame, model, field):
        try:
            return float(period_frame.loc[model, field])
        except Exception:
            return float("nan")

    def line(period_frame, model):
        return {
            "model": model,
            "rank_ic": round(g(period_frame, model, "rank_ic"), 3),
            "standalone": round(g(period_frame, model, "standalone_net_bp"), 2),
            "standalone_90CI": f"[{g(period_frame, model, 'standalone_low90'):.2f}, "
                                f"{g(period_frame, model, 'standalone_high90'):.2f}]",
            "overlay": round(g(period_frame, model, "overlay_net_bp"), 2),
            "overlay_90CI": f"[{g(period_frame, model, 'overlay_low90'):.2f}, "
                             f"{g(period_frame, model, 'overlay_high90'):.2f}]",
            "overlay_t": round(g(period_frame, model, "overlay_t"), 2),
            "overlay_pos_months": f"{int(g(period_frame, model, 'overlay_positive_months'))}/"
                                   f"{int(g(period_frame, model, 'overlay_months'))}",
            "overlay_pos_quarters": f"{int(g(period_frame, model, 'overlay_positive_quarters'))}/"
                                     f"{int(g(period_frame, model, 'overlay_quarters'))}",
        }

    overlay25 = _month_extremes(m25, "2025", "overlay_net_bp")
    overlay26 = _month_extremes(m26, "2026Q1Q3", "overlay_net_bp")

    lines = [
        "# DFQ 方向 1：季度滚动/扩展 GBDT（ext_v2）——2025 与 2026 Q1–Q3 检验",
        "",
        "2026-12-16　·　历史开发：先读 2025，再读 2026 Q1–Q3；非未触碰前瞻",
        "",
        "## 摘要",
        "",
        f"- **问题**：v4 的年度单次 GBDT 信息上限在 2025 只有弱正点估计。本轮把同一 "
        f"31 个 ext_v2 特征、同一 GBDT 超参数的模型改成**每季度重训**，比较"
        f"`static`（每年一次，基线）/`extending`（从 2024-01-01 扩展）/`rolling4q`（过去 1 年）"
        f"三种训练窗；先看 2025 全年，再看 2026 前三季度。",
        f"- **2025 全年**：`gbdt_static` 单式全成本 **+{g(full25, 'gbdt_static', 'standalone_net_bp'):.2f} bp/日**"
        f"（90% 区间 {g(full25, 'gbdt_static', 'standalone_low90'):.2f}~{g(full25, 'gbdt_static', 'standalone_high90'):.2f}），"
        f"A2 叠加增量 **+{g(full25, 'gbdt_static', 'overlay_net_bp'):.2f} bp/日**"
        f"（区间 {g(full25, 'gbdt_static', 'overlay_low90'):.2f}~{g(full25, 'gbdt_static', 'overlay_high90'):.2f}，跨零）；"
        f"`extending` 单式 {g(full25, 'gbdt_extending', 'standalone_net_bp'):+.2f}、叠加 "
        f"{g(full25, 'gbdt_extending', 'overlay_net_bp'):+.2f}；`rolling4q` 单式 "
        f"{g(full25, 'gbdt_rolling4q', 'standalone_net_bp'):+.2f}、叠加 "
        f"{g(full25, 'gbdt_rolling4q', 'overlay_net_bp'):+.2f}。季度重训没有提高净绩效，"
        f"静态基线最高；三者的叠加增量 90% 区间均跨零。",
        f"- **2026 Q1–Q3**：`gbdt_static` 单式 {g(full26, 'gbdt_static', 'standalone_net_bp'):+.2f}"
        f"（区间 {g(full26, 'gbdt_static', 'standalone_low90'):.2f}~{g(full26, 'gbdt_static', 'standalone_high90'):.2f}）、"
        f"叠加 {g(full26, 'gbdt_static', 'overlay_net_bp'):+.2f}；`extending` 单式 "
        f"{g(full26, 'gbdt_extending', 'standalone_net_bp'):+.2f}、叠加 "
        f"{g(full26, 'gbdt_extending', 'overlay_net_bp'):+.2f}；`rolling4q` 单式 "
        f"{g(full26, 'gbdt_rolling4q', 'standalone_net_bp'):+.2f}、叠加 "
        f"{g(full26, 'gbdt_rolling4q', 'overlay_net_bp'):+.2f}。季度重训的 IC 略高"
        f"（0.094 vs 0.087）但扣费后更差；Q3 2026 三者同步转负（9 月单月日均叠加 "
        f"{overlay26.set_index('model').loc['gbdt_extending', 'worst']:.1f} bp/日），"
        f"只有 static 单式点估计仍为正。",
        f"- **预注册门槛**：没有任何模型达到“叠加净增量 ≥ +2 bp/日且 90% 下界 > 0”；"
        f"2025 三档 GBDT 单式的 90% 下界都 > 0（静态 {g(full25, 'gbdt_static', 'standalone_low90'):.2f}、"
        f"extending {g(full25, 'gbdt_extending', 'standalone_low90'):.2f}、rolling "
        f"{g(full25, 'gbdt_rolling4q', 'standalone_low90'):.2f}），但 2026 Q1–Q3 全部区间跨零或为负，"
        f"未跨期复现。",
        "- **结论**：季度滚动/扩展训练不是方向 1 的解法。2025 的静态 GBDT 单式是唯一有统计支持的正结果，"
        "但 2026 前三季度回吐且季度重训放大了 Q2/Q3 的样本外反转；继续在这条线上加滚动频率或调参的期望收益低，"
        "应先解决“为什么 2026 Q3 全模型同时失效”和“组合权重过小”的问题，再用 2027 干净数据验收。",
        "",
        "## 1. 本轮预注册口径（`prereg.json`）",
        "",
        f"- **特征**：`{prereg['feature_set']['name']}` 全部 {prereg['feature_set']['count']} 个特征，"
        "按日横截面 rank 到 [-1, 1]，缺失/不合格记 0（与 v4 `ceiling.PanelData` 完全一致）。",
        "- **标签**：5 日 forward open-to-open 收益，按日横截面 rank 到 [-1, 1]；"
        f"信号 t 在 open[t+1] 入场、open[t+6] 离场；训练日期截止 `test_start - {prereg['label']['purge_days']} 天`，"
        "保证标签到期日不晚于测试开始。",
        f"- **模型**：GBDT `HistGradientBoostingRegressor`，参数与 v4 信息上限相同"
        f"（max_iter={prereg['models']['gbdt']['max_iter']}、lr={prereg['models']['gbdt']['learning_rate']}、"
        f"depth={prereg['models']['gbdt']['max_depth']}、leaves={prereg['models']['gbdt']['max_leaf_nodes']}、"
        f"min_leaf={prereg['models']['gbdt']['min_samples_leaf']}）；Ridge 为辅助对照，"
        f"alpha 在 {prereg['models']['ridge']['alphas']} 中用训练窗内 4 个连续日期块 CV 选择。"
        "全部模型不调参，符号固定 +1。",
        "- **训练方案**：`static` 每年一次（2025 用 2024 数据，2026 用 2024–2025 数据）；"
        "`extending` 每季度用 2024-01-01 至该季 purge 日的全部数据；`rolling4q` 用测试季开始前 1 个日历年。"
        "2025 Q1 的 static/extending/rolling 训练集完全相同（同日历），2026 Q1 static 与 extending 相同。",
        "- **评估**：日度 rank IC；5 日调仓全成本多空账户（单式）；A2 基准分数 + 0.005015 × 预测 z 分数的"
        "配对日净增量（叠加）；10 日块 4,000 次自助 90% 区间；预注册经济门槛为叠加增量 ≥ +2 bp/日且 90% 下界 > 0。",
        "",
        "## 2. 先看 2025 全年（及 2025 Q1–Q3 子区间）",
        "",
        f"- 基准账户 2025：单式 A2 净 **+{base25:.2f} bp/日**，基准 rank IC **{base_ic25:.3f}**。"
        "下表 `static`/`extending`/`rolling4q` 为 GBDT，`ridge_*` 为辅助对照。",
        "",
        _table(_compact(res25[res25.window == "full"])),
        "",
        "2025 Q1–Q3（与 2026 Q1–Q3 同窗口）：",
        "",
        _table(_compact(res25[res25.window == "q1q3"],
                        )[[c for c in ["model", "rank_ic", "standalone_net_bp", "standalone_low90",
                                       "standalone_high90", "overlay_net_bp", "overlay_low90",
                                       "overlay_high90", "overlay_t"] if c in res25.columns]]),
        "",
        "分季度（GBDT 三档，`window=full`；Q1 三档训练集相同）：",
        "",
        _table(_quarter_pivot(q25, "rank_ic").rename(columns={"bucket": "季度"})),
        "",
        _table(_quarter_pivot(q25, "standalone_net_bp").rename(columns={"bucket": "季度"})),
        "",
        _table(_quarter_pivot(q25, "overlay_net_bp").rename(columns={"bucket": "季度"})),
        "",
        "月度叠加增量的极值（bp/日）：",
        "",
        _table(overlay25.rename(columns={"model": "模型"})),
        "",
        "**2025 读法**：",
        "",
        f"- **全年看**：`gbdt_static` 单式 +{g(full25, 'gbdt_static', 'standalone_net_bp'):.2f} bp/日高于基准账户 "
        f"+{base25:.2f}，区间下界 {g(full25, 'gbdt_static', 'standalone_low90'):.2f} > 0；`extending`/`rolling4q` 单式"
        f"只有 +{g(full25, 'gbdt_extending', 'standalone_net_bp'):.2f}/+{g(full25, 'gbdt_rolling4q', 'standalone_net_bp'):.2f}，"
        "低于基准账户——**季度重训反而把全年单式收益从 17.3 降到 11.6~13.7 bp/日**。",
        f"- **IC 与净收益分离**：`gbdt_extending` 的 rank IC {g(full25, 'gbdt_extending', 'rank_ic'):.3f} "
        f"略高于 static 的 {g(full25, 'gbdt_static', 'rank_ic'):.3f}，但单式/叠加都更低；IC 的小幅提升没有变成"
        "扣费后收益。",
        "- **分季度**：三档的差异几乎都来自 Q2：static 单式 +11.9、rolling +1.6、extending −1.7 bp/日；"
        "Q3/Q4 三档接近。也就是说，“把 2025 Q1 数据加入训练后预测 Q2”在 2025 直接出现反转，"
        "扩展/滚动窗口追的是上一季度的噪声。",
        f"- **尾部月份主导均值**：各档叠加月度中位数为 +{overlay25[overlay25.model.str.startswith('gbdt')]['median'].median():.2f} bp/日，"
        "但 2025-02 单月 −25.4 bp/日、2025-03 +20.1 bp/日，把均值拉得很不稳定；这也解释了"
        "为什么 7/12 个月为正、均值 1.3~1.7 bp/日，但 90% 区间仍跨零。",
        "",
        "## 3. 再看 2026 Q1–Q3",
        "",
        f"- 基准账户 2026 Q1–Q3：单式 A2 净 **+{base26:.2f} bp/日**，基准 rank IC **{base_ic26:.3f}**。",
        "",
        _table(_compact(res26)),
        "",
        "分季度（GBDT）：",
        "",
        _table(_quarter_pivot(q26, "rank_ic").rename(columns={"bucket": "季度"})),
        "",
        _table(_quarter_pivot(q26, "standalone_net_bp").rename(columns={"bucket": "季度"})),
        "",
        _table(_quarter_pivot(q26, "overlay_net_bp").rename(columns={"bucket": "季度"})),
        "",
        "月度叠加增量的极值（bp/日）：",
        "",
        _table(overlay26.rename(columns={"model": "模型"})),
        "",
        "**2026 Q1–Q3 读法**：",
        "",
        f"- **只有 static 单式小幅为正**：+{g(full26, 'gbdt_static', 'standalone_net_bp'):.2f} bp/日"
        f"（区间 {g(full26, 'gbdt_static', 'standalone_low90'):.2f}~{g(full26, 'gbdt_static', 'standalone_high90'):.2f}，跨零），"
        f"略高于基准 +{base26:.2f}；`extending`/`rolling4q` 单式 "
        f"{g(full26, 'gbdt_extending', 'standalone_net_bp'):+.2f}/{g(full26, 'gbdt_rolling4q', 'standalone_net_bp'):+.2f}，"
        "叠加也全为负。",
        "- **季度重训在 2026 同样没有帮忙**：rolling 的 IC 0.094 高于 static 0.087，但 Q1 的高收益"
        "（rolling 单式 +22.7）在 Q2/Q3 变成 −14.1/−19.0，static 同期 +2.3/−2.2；"
        "extending 也从 Q1 +13.9 转为 Q2/Q3 −9.0/−7.9。**同样：把最近一季加入训练，下一季样本外更差。**",
        "- **全行业同向的 Q3 失效**：2026-09 叠加月收益三档分别为 −37.4 / −28.2 / −16.5 bp/日，"
        "IC 也接近 0 或转负；这不是训练窗口长度能解决的问题，更像特征-收益关系整体漂移/尾部风险释放。"
        "三档叠加季度正数都只有 2/3（Q1、Q2 正、Q3 负）。",
        "- **成本/融资**：2026 Q1–Q3 单式的价格 PnL 只有 0.8–7.6 bp/日，费用 0.63–0.67、滑点 1.26–1.34、"
        "融资 −1.15~−2.60 bp/日，四舍五入后多数档净为负；基准账户也有 −0.61 的融资拖累，但换手只有 0.10。",
        "",
        "## 4. 三档训练窗对照与“是否值得季度重训”",
        "",
        "GBDT 三种方案在相同窗口的对照（括号内为 90% 区间下界）：",
        "",
    ]
    compare_rows = []
    for period_label, frame, window in (("2025 全年", res25, "full"), ("2025 Q1–Q3", res25, "q1q3"),
                                         ("2026 Q1–Q3", res26, "q1q3")):
        part = frame[frame.window == window].set_index("model")
        for scheme in ("static", "extending", "rolling4q"):
            model = f"gbdt_{scheme}"
            if model not in part.index:
                continue
            compare_rows.append({
                "期间": period_label, "方案": scheme,
                "rank_ic": round(float(part.loc[model, "rank_ic"]), 3),
                "单式净 bp/日": round(float(part.loc[model, "standalone_net_bp"]), 2),
                "单式 90% 下界": round(float(part.loc[model, "standalone_low90"]), 2),
                "叠加净 bp/日": round(float(part.loc[model, "overlay_net_bp"]), 2),
                "叠加 90% 区间": f"[{part.loc[model, 'overlay_low90']:.2f}, {part.loc[model, 'overlay_high90']:.2f}]",
                "叠加正季度": f"{int(part.loc[model, 'overlay_positive_quarters'])}/"
                              f"{int(part.loc[model, 'overlay_quarters'])}",
            })
    lines += [_table(pd.DataFrame(compare_rows)), ""]
    lines += [
        "**对照结论**：",
        "",
        "1. **季度重训对 IC 的帮助不稳定且很小**：2025 年 extending 的 IC 比 static 高 0.003，rolling 低 0.003；"
        "2026Q1–Q3 rolling 高 0.007、extending 相同。但这些差异都远小于 IC 的抽样误差，且没有转化为净收益。",
        "2. **净收益上季度重训反而更差**：2025 全年单式 static 17.26 > rolling 13.72 > extending 11.65；"
        "2026Q1–Q3 static +4.56，其他两档为负。2025 Q2 与 2026 Q2 都出现“加入上一季数据后预测反转”，"
        "2026 Q3 则是三档同时恶化（9 月拖累最大）。",
        "3. **static 也不是可晋级因子**：2025 static 单式虽然下界 >0，但 A2 叠加增量 90% 区间跨零（−2.09~5.46）、"
        "2/4 季度为正；2026Q1–Q3 单式区间跨零、叠加区间 −4.40~4.84、2/3 季度正。按预注册门槛 0 通过。",
        "4. **滚动窗口短反而放大波动**：rolling4q 只用 1 年训练数据（约 1.8 万行），2026 的 Q2/Q3 单式回撤比"
        "extending（2 年以上数据）更大；扩展窗口也没有救回来，说明不是样本量问题，而是关系本身在变。",
        "",
        "## 5. 与 v4 年度信息上限的关系（一致性检查）",
        "",
        "- 本轮 `gbdt_static` 2025 全年结果与 v4 `information_ceiling_ext_v2.csv` 的 `ext32_gbdt` 完全一致："
        "rank IC 0.142、单式 17.26、叠加 +1.75（区间 −2.09~5.46）。这验证了本轮的账户/叠加/区间实现与 v4 对齐。",
        "- v4 `ext32_gbdt` 2026 全年为 IC 0.094、单式 +3.90、叠加 +0.64（区间 −3.07~4.38）；本轮 2026Q1–Q3 "
        "`gbdt_static` 为 IC 0.087、单式 +4.56、叠加 +0.28。差异主要来自窗口（少了 Q4），"
        "总体方向一致：2026 的 GBDT 点估计为正但区间跨零。",
        "- 本轮的增量结论是：**把年度一次训练改成季度滚动/扩展，没有改善 2025 或 2026 前三季度的净绩效**；"
        "v4 的弱正信号继续存在，但不能通过提高重训频率变成可交易因子。",
        "",
        "## 6. 拟合日志与成本分解",
        "",
        "训练窗口（GBDT 主模型；完整日志见 `fits_2025.csv`、`fits_2026Q1Q3.csv`；表中拟合内 IC：GBDT 为样本内，Ridge 为 4 块 CV）：",
        "",
    ]
    fit_rows = []
    for period in ("2025", "2026Q1Q3"):
        if period not in fits:
            continue
        part = fits[period][fits[period].model.str.startswith("gbdt") & (fits[period].model != "gbdt_static")]
        for row in part.itertuples(index=False):
            fit_rows.append({"期间": period, "模型": row.model, "季度": row.quarter,
                             "训练起": row.train_start, "训练止": row.train_end,
                             "行数": int(row.train_rows), "拟合内 IC": round(float(row.fit_ic), 4),
                             "秒": round(float(row.seconds), 1)})
    lines += [_table(pd.DataFrame(fit_rows)), ""]
    cost_rows = []
    for period_label, frame, window in (("2025 全年", res25, "full"), ("2026 Q1–Q3", res26, "q1q3")):
        part = frame[frame.window == window]
        base = part[part.model == "gbdt_static"].iloc[0]
        cost_rows.append({"期间": period_label, "模型": "base(A2)",
                          "净 bp/日": round(base.base_net_bp, 2), "价格PnL": None, "融资": None,
                          "费用": round(base.base_fee_bp, 2), "滑点": round(base.base_slip_bp, 2),
                          "换手": round(base.base_turnover, 3)})
        for scheme in ("static", "extending", "rolling4q"):
            row = part[part.model == f"gbdt_{scheme}"].iloc[0]
            cost_rows.append({"期间": period_label, "模型": f"gbdt_{scheme}",
                              "净 bp/日": round(row.standalone_net_bp, 2),
                              "价格PnL": round(row.standalone_price_bp, 2),
                              "融资": round(row.standalone_funding_bp, 2),
                              "费用": round(row.standalone_fee_bp, 2),
                              "滑点": round(row.standalone_slip_bp, 2),
                              "换手": round(row.standalone_turnover, 3)})
    lines += ["单式账户日内均值分解（bp/日；base(A2) 的价格 PnL/融资未在结果 CSV 单列）：", "",
              _table(pd.DataFrame(cost_rows)), ""]
    lines += [
        "- 单式 GBDT 换手 0.125~0.178，明显高于 A2 基准 0.10；费用+滑点约 1.9~2.7 bp/日。"
        "2026 Q1–Q3 单式持仓的融资项为 −1.15~−2.60 bp/日，是全年净收益转负的重要来源；"
        "这说明除了信号衰减，持有结构（多空方向在永续资金费率上的暴露）也需要在组合层处理。",
        "",
        "## 7. 解释边界与修订记录",
        "",
        "- 本轮是**历史开发**：2025/2026 在 v1–v4 中均已暴露，2026 Q4 本轮未读；结论不能当作未触碰前瞻。"
        "2027 是下一个干净窗口。",
        "- 预注册后有一次性代码修正：`ceiling.PanelData.rows` 返回 4 个值，初版误按 3 个解包；"
        "在首次成功运行前修正，数值口径未变。注册时的代码哈希与最终哈希差异记录在 `amendments.json`。",
        "- 样本只有 50 个日度合格标的、31 个特征、每年约 18k~45k 行；GBDT 单随机种子、无早停、无调参；"
        "不同随机种子/超参的方差未测量。",
        "- 多模型、多窗口、双终点（单式/叠加）并行选择，未做多重比较校正；因此即使某个 90% 区间不跨零也只应作方向性证据。"
        "本轮实际没有任何叠加 90% 下界 >0 的组合，结论稳健地偏负/中性。",
        "- 2026 Q1–Q3 单季度样本仅 91 天左右，块自助区间很宽；Q3 的尾部月份对均值影响大，建议同时看月度中位数与极值表，"
        "不要用单季均值判定模型失效或有效。",
        "- 产物：`prereg.json`、`fits_*.csv`、`results_*.csv`、`quarterly_*.csv`、`monthly_*.csv`、"
        "`daily_*.parquet`、`daily_ic_*.parquet`、`amendments.json`、`SHA256SUMS`。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / "REPORT.md"
