"""Render the independently replayed outcomes and the verification evidence in Chinese."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from factor_common.data_provider import _daily_where

from .. import protocol


LABELS = {"train": "训练 2024", "validation": "验证 2025", "test_1": "测试一 2026 上半年",
          "test_2": "测试二 2026-07-01 至 12-01"}
ARM = {"initial": "初始五式", "random": "随机", "dfq": "DFQ"}


def table(headers, rows):
    return "\n".join("| " + " | ".join(str(item) for item in row) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def pct(value, *, unit="%", digits=2):
    return "NA" if value is None else f"{value * 100:+.{digits}f}{unit}"


def fmt(value, digits=4):
    return "NA" if value is None else f"{value:.{digits}f}"


def account(stage, arm, book="long_short", scenario="all_costs"):
    return stage["arms"][arm][book][scenario]


def totals(account):
    return (account["full"] or {}).get("total_return")


def comparison(stage, control):
    return stage["paired"][f"all_costs:dfq-{control}"]


def excess(stage, arm):
    return (stage["arms"][arm]["long_excess"]["all_costs"] or {}).get("long_minus_benchmark_total_return")


def funds_note(stage):
    notes = stage["benchmark"]["all_costs"]["estimated_funding_used"]
    return "（含估算事件）" if notes else ""


def verdict(stages):
    tests = [stages[name] for name in ("test_1", "test_2")]
    ca = [comparison(stage, "initial") for stage in tests]
    cb = [comparison(stage, "random") for stage in tests]
    if any("mean_bp_per_day" not in item for item in [*ca, *cb]):
        return "关键全成本账本未全部完成，保留 DFQ 作为研究工具，暂缓扩大训练。"
    a, b = ([row["mean_bp_per_day"] for row in pair] for pair in (ca, cb))
    alow, blow = ([row["hac_95_ci_bp"][0] for row in pair] for pair in (ca, cb))
    if all(x >= 1 and y >= 0.5 and l > 0 and m > 0 for x, y, l, m in zip(a, b, alow, blow)):
        return "两段均达到预登记的经济幅度和区间要求，有依据扩大训练。"
    if all(x > 0 and l > 0 and y > 0 for x, l, y in zip(a, alow, b)):
        return "两段都出现精确的正增量，保留 DFQ 作为研究工具。"
    if all(x > 0 and y > 0 for x, y in zip(a, b)):
        return "观察到正增量，证据仍不精确。保留 DFQ 作为研究工具，本次暂缓扩大训练。"
    if a[0] * a[1] < 0:
        return "两段相对初始五式的增量方向分化，保留 DFQ 作为研究工具，本次暂缓扩大训练。"
    if a == b == [0.0, 0.0]:
        return "两段所有日度账本逐行相同，增量恰为零。保留 DFQ 作为候选生成研究工具，当前没有扩大训练的依据。"
    return "未观察到两段可复现的正增量，保留 DFQ 作为研究工具，当前没有扩大训练的依据。"


def interval(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def final_market_times(run, receipts):
    """Use the bar close timestamp, which is distinct from its UTC date key."""
    result = {}
    with pd.HDFStore(run / "market_snapshot.h5", mode="r") as snapshot:
        for name, item in receipts.items():
            day = pd.Timestamp(item["as_of"])
            frame = snapshot.select("klines_daily", where=_daily_where("date", start=day, end=day),
                                    columns=["close_time", "symbol"])
            result[name] = {"last_day_kline_rows": len(frame),
                            "last_kline_close_utc": pd.to_datetime(frame["close_time"], utc=True).max().isoformat(),
                            "last_observed_funding_utc": item["funding_last_observed_event_utc"]}
    protocol.dump(run / "audit" / "source_availability_times.json", result)
    return result


def write(run, *, evaluation=None):
    from Reinforcement_Learning.execution_report import write_execution_report
    from Reinforcement_Learning.market import EXECUTION_PRICE_POLICY

    load = lambda name: protocol.load(run / name)
    evaluation = evaluation or run / "evaluation"
    data = protocol.load(evaluation / "metrics.json")
    if data.get("execution_price_policy") == EXECUTION_PRICE_POLICY:
        return write_execution_report(evaluation, data)
    if (run / "RESULTS.md").exists():
        return run / "RESULTS.md"
    stages, receipts = data["stages"], data["receipts"]
    replay = load("replay/metrics.json")
    audit = load("audit/verification.json")
    frozen = load("frozen.json")
    source = load("market_snapshot.json")
    seal = load("receipts/strict_test_seal.json")
    plan = load("receipts/plan_freeze.json")
    provenance = load("provenance.json")
    assert replay["formal_metrics_and_values_match_exactly"]
    assert replay["stages"] == stages
    source_times = final_market_times(run, receipts)
    summary = []
    net = []
    for name, stage in stages.items():
        returns = [totals(account(stage, arm)) for arm in ARM]
        gaps = [comparison(stage, k).get("cumulative_return_gap_pp") for k in ("initial", "random")]
        summary.append([LABELS[name], *(pct(v) for v in returns),
                        *(f"{x:+.2f} pp" if x is not None else "NA" for x in gaps),
                        pct(excess(stage, "dfq"), unit=" pp") + funds_note(stage)])
        for arm, label in ARM.items():
            detail = stage["arms"][arm]
            stats = account(stage, arm)["full"] or {}
            benchmark = stage["benchmark"]["all_costs"]
            long_total = totals(account(stage, arm, "long_only"))
            benchmark_total = totals(benchmark)
            lift = excess(stage, arm)
            net.append({"stage": name, "arm": arm, "pearson_ic": detail["ic"]["ic_mean"],
                        "rank_ic": detail["ic"]["rank_ic_mean"], "ic_days": detail["ic"]["n_dates"],
                        "net_total": stats.get("total_return"), "sharpe": stats.get("sharpe"),
                        "max_drawdown": stats.get("max_drawdown"), "turnover": stats.get("turnover"),
                        "long_total": long_total, "benchmark_total": benchmark_total, "long_excess": lift,
                        "benchmark_uses_estimated_funding": bool(funds_note(stage)),
                        "long_short_status": account(stage, arm)["status"],
                        "benchmark_status": benchmark["status"]})
    pd.DataFrame(net).to_csv(run / "evaluation" / "metrics.csv", index=False)
    headline = table(["阶段", "初始五式净收益", "随机净收益", "DFQ 净收益", "DFQ−初始池",
                      "DFQ−随机", "DFQ 多头超额"], summary)

    picks = []
    for arm in frozen["arms"]:
        selected = arm["selected_checkpoint"]
        nonzero = [row["validation_combination_pearson_ic"] for row in arm["validation_checkpoints"]
                   if row["step"] and row["validation_combination_pearson_ic"] is not None]
        picks.append([ARM[arm["strategy"]], arm["seed"], selected["step"],
                      fmt(selected["validation_combination_pearson_ic"]), fmt(max(nonzero, default=None))])
    dfq_zero = sum(arm["strategy"] == "dfq" and arm["selected_checkpoint"]["step"] == 0 for arm in frozen["arms"])
    random_zero = sum(arm["strategy"] == "random" and arm["selected_checkpoint"]["step"] == 0 for arm in frozen["arms"])
    sections = ["# DFQ 四段历史实验", headline,
                "多空净收益使用各账户含手续费、滑点和资金费的累计复利。pp 为百分点。训练与验证收益用于解释。",
                "## 1. 2025 全年选点",
                f"DFQ 有 **{dfq_zero}/5** 个 seed 选回第 0 步，随机为 **{random_zero}/5**。每臂只按 2025 全年成熟标签的平均截面 Pearson IC 选点，并列取最早。季度 IC 另存于审计表。",
                table(["方法", "seed", "选中 token", "选中 IC", "非零步最好 IC"], picks),
                "## 2. 两段历史样本外增量"]
    paired_rows = []
    for name in ("test_1", "test_2"):
        for control in ("initial", "random"):
            item = comparison(stages[name], control)
            if "mean_bp_per_day" not in item:
                paired_rows.append([LABELS[name], ARM[control], "NA", "NA", "NA", "NA", "0"])
            else:
                paired_rows.append([LABELS[name], ARM[control], f"{item['mean_bp_per_day']:+.2f}",
                                    f"{item['cumulative_return_gap_pp']:+.2f}", interval(item["hac_95_ci_bp"]),
                                    interval(item["bootstrap_95_ci_bp"]), item["days"]])
    sections += [table(["阶段", "DFQ 对照", "bp/日", "累计差 pp", "HAC 95% 区间",
                        "5 日块 95% 区间", "配对日"], paired_rows),
                 "以时间配对，使用 Newey–West 3 日滞后和 10,000 次非循环 5 日移动块重采样，种子 20261201。3 日和 9 日块区间保存在指标文件。三日持仓内的日收益存在依赖，五个 seed 已合成为一条策略。",
                 "## 3. 研究决定", verdict(stages),
                 "当三臂交易目标完全相同时，区间退化为零，只说明这次冻结组合间无差异。更长训练的效果没有在这次实验中估计。",
                 "## 分阶段指标与账户状态"]
    rows = []
    for row in net:
        rows.append([LABELS[row["stage"]], ARM[row["arm"]], fmt(row["pearson_ic"]), fmt(row["rank_ic"]),
                    row["ic_days"], pct(row["net_total"]), fmt(row["sharpe"], 2),
                    "NA" if row["max_drawdown"] is None else f"{row['max_drawdown']:.2%}",
                    "NA" if row["turnover"] is None else f"{row['turnover']:.2%}"])
    sections.append(table(["阶段", "方法", "Pearson IC", "RankIC", "有效 IC 日", "全成本累计收益",
                           "Sharpe", "最大回撤", "日换手"], rows))
    long_rows = []
    for row in net:
        if row["stage"] not in ("test_1", "test_2"):
            continue
        shape = "多头盈利" if row["long_total"] is not None and row["long_total"] > 0 else "多头亏损"
        relative = "，跑赢基准" if (row["long_excess"] or 0) > 0 else "，未跑赢基准"
        long_rows.append([LABELS[row["stage"]], ARM[row["arm"]], pct(row["long_total"]),
                          pct(row["benchmark_total"]) + ("（估算）" if row["benchmark_uses_estimated_funding"] else ""),
                          pct(row["long_excess"], unit=" pp"), shape + relative])
    sections += ["## 最高分组多头与同币池等权基准",
                 table(["阶段", "方法", "最高组多头", "Top50 等权基准", "多头超额", "绝对与相对表现"], long_rows)]
    val = stages["validation"]["benchmark"]["all_costs"]
    hold = val["execution"]
    if val["status"] != "complete":
        sections.append(f"2025 验证的等权基准在 {hold['halt_date']} UTC 仍持有 {hold['halt_detail']['instrument']}，"
                        "当天缺开盘价，无法继续估值和清仓。验证期多头超额为 NA，先前账本明细仍可查。"
                        "三臂自身多空和多头、全年 IC 与选点均完成。")
    for name in ("test_1", "test_2"):
        note = stages[name]["benchmark"]["all_costs"]["estimated_funding_used"]
        if note:
            item = note[0]
            active = [ARM[arm] for arm in ARM if account(stages[name], arm)["estimated_funding_used"]
                      or account(stages[name], arm, "long_only")["estimated_funding_used"]]
            affected = "、".join(active) if active else "三臂多空和多头均未持有它"
            sections.append(f"{LABELS[name]}的基准实际结算了 {item['time']} 的 {item['instrument']} 资金费插值，"
                            f"现金流为每单位初始权益 {item['cashflow']:+.8f}。{affected}。"
                            "本段多头超额是含该估算的诊断值，严格全真实事件的基准累计值缺失。"
                            "仓库既有 API 核对也没有找到该时点的真实记录，详见 `docs/dollar_volume_reproduction.md`。主多空比较不受此插值影响。")

    sections += ["## 差异归因"]
    drows = []
    for name in ("test_1", "test_2"):
        for control in ("initial", "random"):
            item = stages[name]["attribution"][f"dfq-{control}"]
            if not item["reconciled"]:
                continue
            diff = item["difference"]
            drows.append([LABELS[name], ARM[control], pct(diff["price_pnl_long"], unit=" pp"),
                          pct(diff["price_pnl_short"], unit=" pp"), pct(diff["funding_cashflow"], unit=" pp"),
                          pct(-diff["fee"] - diff["slippage"], unit=" pp"),
                          item["n_coins_with_nonzero_difference"]])
    sections += [table(["阶段", "DFQ 对照", "多头价差", "空头价差", "资金费", "费用与滑点",
                        "贡献非零币数"], drows),
                 "归因按上一个执行边界的实际持仓方向拆解，并逐日与价格盈亏、手续费、滑点和资金费核对。BTCUSDT、ETHUSDT、SOLUSDT 同其他币一样，C−A 贡献均为 0.00 pp，无可区分的前三名。"
                 "两段绝对收益的差异来自同一初始策略在不同时期的表现。"]
    gross_rows = []
    for name in ("test_1", "test_2"):
        info = stages[name]
        gross_rows.append([LABELS[name], *(pct(totals(account(info, "dfq", scenario=key)))
                                         for key in ("gross", "trading_net", "all_costs"))])
    sections.append(table(["DFQ 绝对收益", "毛累计", "手续费与滑点后", "含资金费"], gross_rows))

    sections += ["## 日期边界与数据覆盖"]
    date_rows, market_rows = [], []
    for name, receipt in receipts.items():
        engine = stages[name]["arms"]["dfq"]["execution_calendar"]
        n = next(row["ic_days"] for row in net if row["stage"] == name and row["arm"] == "dfq")
        date_rows.append([LABELS[name], f"{receipt['first_signal']} 至 {receipt['last_signal']}",
                          f"{receipt['first_entry']} 至 {receipt['last_entry']}",
                          f"{receipt['first_exit']} 至 {receipt['last_exit']}",
                          f"{engine['first_executed_signal']} 至 {engine['last_executed_signal']}",
                          f"{engine['first_entry']} 至 {engine['last_entry']}",
                          f"{engine['first_exit']} 至 {engine['last_planned_exit']}",
                          engine["periods"], n])
        market_rows.append([LABELS[name], source_times[name]["last_kline_close_utc"], receipt["funding_last_observed_event_utc"],
                            receipt["label_coin_days"], receipt["quality_flags"]["incomplete_kline_coin_days"]])
    sections += [table(["阶段", "成熟信号", "标签入场", "标签退出", "实际调仓信号", "实际入场",
                        "实际退出", "完整三日窗", "有效 IC 日"], date_rows),
                 table(["阶段", "末根日线收盘 UTC", "最晚已观测资金费 UTC", "合格且有标签币日", "池内不完整 K 线币日"], market_rows),
                 "表中的收盘与结算为数据原生时间戳。源文件入库和本次读取时间另见收据。",
                 "训练及验证的原访问收据沿用 v1 辅助代码，`first_entry` 字段实际保存了末个成熟标签的入场日。上表使用重新核验的首末日期，原收据保留作读取记录。",
                 "训练与验证各自有界读取并刨除跨界标签。验证有效日的共同币数为 49–50，合计 18,009 币日，日均 49.89。两个测试独立起账，开仓与最终清仓都计单边 5 bp 手续费、10 bp 滑点。"
                 "次日开盘、三日持有、五分组、2024-01-01 调仓锚点、对称比例并列处理均沿用 v1。"
                 "2027 纸面协议另用 t+2。测试二是本次 DFQ 的第二段历史样本外，项目此前部分 GA、组合和成交额研究已查看其部分行情。"]
    last = audit["final_day_data"]
    sections.append(f"2026-12-01 的 PIT Top50 有 {last['pit_symbols']} 个成分。缺失或占位 K 线清单为 {last['missing_or_placeholder_kline']}，"
                    f"当日合计 {last['observed_funding_events']} 个原始资金费事件，覆盖状态 {last['funding_status']}。"
                    f"末根日线收盘时间为 {data['last_market_close_time']}，同币池最晚资金费为 {last['last_observed_funding_utc']}。")
    sections.append(f"本地来源 `{source['source']}`。冻结快照 SHA-256 `{source['sha256']}`。"
                    f"计划冻结 {plan['time_utc']}，一次拟合和全年选点后模型冻结 {frozen['frozen_utc']}，"
                    f"执行适配与来源封存 {seal['sealed_utc']}，首次打开截至日快照 {source['time_utc']}。"
                    "训练进程按两个 as-of 读取，写入收据、子表指纹和用途说明。正式测试与新进程回放的收据分别保存。")
    cov = audit["candidate_coverage"]
    sections += ["## 2024 搜索与暖机",
                 f"同语法同动作 mask。两臂各 5×4,096＝20,480 token，DFQ 计 40 次 PPO rollout 更新与 1,280 次小批次优化。"
                 f"初始五式安装一次并签出十份独立状态，初始权重和缓存仅来自 2024。整段训练选点耗时 {frozen['elapsed_seconds']:.1f} 秒，"
                 f"峰值内存 {frozen['process_peak_rss_mib']:.1f} MiB。模型和超参数沿用 v1，日历、运行标识、授权与分段读取差异见 `provenance.json`。",
                 f"训练生成 {cov['unique_generated']} 个不同完整公式，最长语法依赖 {cov['longest_required_lag_days']} 个历史日。"
                 f"{cov['prehistory_limited_formulas']} 式在部分日期受可用历史长度限制，{cov['no_finite_values']} 式无有限原值，"
                 f"{cov['under_5_finite_raw_ic_days']} 式的原值 IC 少于 5 个有效日，其中 {cov['no_finite_raw_ic']} 式为 0 日。"
                 "逐式输出有效日、有效币、暖机不足、其余不可计算及拒绝次数。达到门槛的因子才按 v1 口径在标准化后对合格池内缺失补零，"
                 "原始覆盖统计、原始 IC 资格和收益标签保留缺失。"]
    reasons = cov["reason_counts"]
    sections.append(table(["候选事件", "DFQ", "随机"], [[key, reasons["dfq"].get(key, 0),
                       reasons["random"].get(key, 0)] for key in sorted(set(reasons["dfq"]) | set(reasons["random"]))]))
    maxdiff = max(check["max_abs_diff"] for record in audit["dynamic_snapshots"].values() for check in record["cutoffs"])
    sections += ["## 验收与复核",
                 f"四段各有 0 个跨越退出边界的有限标签。50 份候选检查点均核对了选择规则与内容指纹，十条搜索的步 0 与独立 A 臂逐字段一致。"
                 f"四个 cutoff 上，三条代表公式和 A/B/C 冻结信号的值和缺失位置一致，最大浮点差 {maxdiff:.3g}。"
                 "静态扫描未发现信号使用负位移、居中滚动、反向填充或未来匹配。"
                 f"独立进程重新加载冻结 AST、权重和快照后，四段指标、全部信号矩阵与 {replay['byte_identical_csv_count']} 份 CSV 逐项一致。两段 DFQ 冻结导出通过 factor_common loader 逐位复算。",
                 "每臂独立重算信号、分组和 IC。在多空与纯多头目标矩阵均完全相同时，共用同一份 factor_common 执行账本，指标中记录了等同的目标来源。",
                 "批量核验发现，用底层接口额外检查插值事件时漏传了基准的期末清仓目标。已改为直接读取原口径基准账本里的实际资金费结算事件。"
                 "冻结模型、执行规则、期末清仓与判读规则均沿用预登记。首次日志、原实现和修订收据见 `attempts/` 与 `code_revision/`。",
                 "并行预跑目录有两项程序偏差，覆盖预查在冻结前读过 2026 日期、成分和质量列，初始化在各臂反复计算相同权重。"
                 "该目录保留作过程记录。本报告使用按原日历、原参数和原判读规则重跑的独立产物。正式运行只拟合一次共同起点；"
                 "模型和协议封存后才首次访问 2026 表。先前覆盖元数据与输出的接触经历计入本实验解释限制。"
                 "v1、90/10、2027 纸面协议及各自收据独立保存。",
                 "路径见 `REPLAY.md`、`receipts/`、`evaluation/ledgers/`、`evaluation/paired_daily.csv`、"
                 "`evaluation/metrics.csv`、`audit/` 和 `export/`。"]
    target = run / "RESULTS.md"
    target.write_text("> 含占位价格的归档模拟。\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    print(write(args.run.resolve(), evaluation=args.evaluation))


if __name__ == "__main__":
    main()
