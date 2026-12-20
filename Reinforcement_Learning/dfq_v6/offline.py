"""Reconcile the archived v6 ledger without accessing a market data store."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import arms, common, experiment, flow, planning


def reconcile(ledger_dir: Path) -> dict:
    ledger_path = ledger_dir / "ledger.json"
    daily_path = ledger_dir / "daily_all_costs.csv"
    old = common.load(ledger_path)
    if old.get("test_window_constructed") is not False:
        raise ValueError("expected a development-only DFQ v6 archive")
    daily = planning.read_daily(daily_path)
    if (len(daily) != old["days"] or str(daily.index.min().date()) != old["diagnostics"]["booking_first"]
            or str(daily.index.max().date()) != old["diagnostics"]["booking_last"]):
        raise ValueError("daily CSV does not match the registered archive booking dates")

    # Fold date bounds come from the archived account, not today's v3 variant.
    options = {**flow.DESIGN["inference"], "fold_segments": old["folds"]["segments"],
               "pooled_segments": [old["window"]], "segment_source": "archived ledger.json / folds"}
    registration = {**flow.DESIGN, "inference": options}
    windows = {
        "fold_window": experiment.summarize(daily, registration, segments=options["fold_segments"]),
        "full_development_window": experiment.summarize(
            daily, registration, segments=options["pooled_segments"]),
    }
    legacy_delta = {name: {key: row[key] - old["comparisons"][name][key]
                           for key in ("low_bp", "high_bp", "se_block_bp", "se_boot_bp")}
                    for name, row in windows["fold_window"]["comparisons"].items()
                    if row["status"] == "evaluated"}
    current = common.code_digest()
    historical = old.get("code", {})
    return {
        "kind": "offline_dfq_v6_correction", "sources": [common.file_receipt(ledger_path),
                                                       common.file_receipt(daily_path)],
        "execution_as_archived": old["execution"], "archived_common_support": old["common_support"],
        "historical_data_fingerprint": old["data"], "registration": registration,
        "legacy_fold_inference_delta_bp": legacy_delta, "windows": windows,
        "seal_comparison": {
            "historical_schema": old.get("fingerprint_schema", 1),
            "current_schema": common.FINGERPRINT_SCHEMA, "current_digest": current,
            "historical_code_digest": historical,
            "missing_in_historical": sorted(current.keys() - historical.keys()),
            "changed_since_historical": sorted(
                key for key in current.keys() & historical.keys() if current[key] != historical[key]),
        },
        "new_label_queries": 0, "new_return_ledgers": 0, "new_ppo_training_runs": 0,
        "test_window_constructed": False,
    }


def _f(value, *, signed=False, digits=2):
    return "—" if value is None else format(value, f"{'+' if signed else ''}.{digits}f")


def _window(title: str, sample: dict) -> str:
    lines = [
        f"## {title} · {sample['days']} 个账本日", "",
        "| 候选减对照 | 配对日 | 点估计 | 普通 90% 块区间 | 同时下界 | 日差 SD | 块 SE | Bootstrap SE | 单比较 MDE | 同时门 MDE |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in sample["comparisons"].items():
        lo, hi = (_f(row[key], signed=True) for key in ("low_bp", "high_bp"))
        cells = [name, row["valid_days"], _f(row["point_bp"], signed=True), f"[{lo}, {hi}]",
                 _f(row.get("simultaneous_low_bp"), signed=True)]
        cells.extend(_f(row[key]) for key in ("sigma_daily_bp", "se_block_bp", "se_boot_bp", "mde_bp"))
        cells.append(_f(row["mde_gate_endpoint_bp"]) if name in sample["inference"]["direct"] else "—")
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    verdict = {"advance": "通过", "evaluated_not_passed": "未通过",
               "insufficient_evidence": "证据不足"}[sample["verdict_kind"]]
    lines.extend(["", f"**推进门槛{verdict}。** 最强直接对照为 "
                  f"`{sample['strongest_control'] or '缺失'}`，按 {sample['control_selection_days']} 个共同日"
                  f"上的对照自身均值选出。正向段 {sample['positive_folds']}/4，要求至少 3 段，"
                  "且主比较同时下界必须大于零。", "",
                  "| 2024 分段 | 配对日及方向（均值，bp/日） |", "|---|---|"])
    names = list(sample["comparisons"])
    for position, segment in enumerate(sample["fold_segments"]):
        key = f"fold{position}"
        cells = [f"`{name}` {row['folds'][key]['days']} 日 {_f(row['folds'][key]['mean_bp'], signed=True)}"
                 for name, row in ((name, sample["fold_diagnostics"][name]) for name in names)]
        lines.append(f"| {segment[0]} 至 {segment[1]} | {'；'.join(cells)} |")
    primary = sample["primary"]
    power = primary.get("power")
    if power:
        n = primary["valid_days"]
        gate_days = n * (primary["mde_gate_endpoint_bp"] / power["target_bp"]) ** 2
        lines.extend(["", f"**分辨率。** 对主比较，{n} 个配对日的样本均值块 SE "
                      f"为 {_f(primary['se_pilot_bp'], digits=3)} bp/日，规划终点同为 "
                      f"{primary['planned_days']} 日，终点 SE 为 {_f(primary['se_endpoint_bp'], digits=3)}。"
                      f"真实效应为 +2 bp/日时，对零的单比较功效约 {power['detect_zero_at_target']:.1%}，"
                      f"仅过同时收益门约 {power['advance_probability_return_gate_only']:.1%}。"
                      f"若要求同时下界高于 +2，真实效应为 +2 时把握约 {power['prove_floor_at_target']:.1%}，"
                      f"80% 把握需真实效应约 {_f(power['effect_for_80pct_above_floor_bp'])} bp/日。"
                      f"按本窗口的波动和依赖结构外推，MDE 降到 2 约需 "
                      f"{primary['n_needed']:,.0f} 个配对日，按同时门约需 {gate_days:,.0f} 日。"
                      "这些正态近似未计入选对照和三段同向条件，也未承诺未来可取得这么多同分布日期。"])
    return "\n".join(lines)


def _ppo_report(ppo: dict) -> str:
    categories = ("completed", "finite_train_ic", "inserted")
    lines = [
        "## PPO 归档补录", "",
        "按每个 seed、每条臂的候选日志，在 `token_step <= 1024` 内解析并规范化公式。"
        "完成式要求有完整公式，有效式要求训练 IC 有限，入池式要求记录实际接受的优化事件。"
        "各 seed 先去重，再合计逐 seed 行。", "",
        "| Seed | 完成 PPO/随机（比率） | 有效 PPO/随机（比率） | 入池 PPO/随机（比率） | 各 seed 最大共同 N |",
        "|---|---:|---:|---:|---:|",
    ]

    def row(label, counts, ratios, end):
        cells = [f"{counts['ppo'][key]}/{counts['random'][key]} ({_f(ratios[key], digits=3)})"
                 for key in categories]
        return "| " + " | ".join([label, *cells, end]) + " |"

    for seed, counts in ppo["per_seed"].items():
        lines.append(row(seed, counts, counts["ppo_random_ratio"],
                         str(counts["max_common_optimization_events"])))
    lines.append(row("逐 seed 合计", ppo["totals_across_seed_rows"], ppo["ppo_random_ratio_of_totals"], "—"))
    ratios = " / ".join(_f(ppo["mean_of_seed_ratios"][key], digits=3) for key in categories)
    train, val = (ppo["matched_archived_ic"][key] for key in ("train", "validation"))
    lines.extend(["", f"三个逐 seed 比率的简单均值（按上表列序）为 {ratios}。合计未加 `seed=all`。"
                  f"`N={ppo['common_n']}` 是五个 seed 的统一共同终点，N 的单位是初始池之外的入池优化事件数。"
                  f"统一 N 的 PPO−随机平均 Pearson IC 差为训练 {train['at_common_mean_dfq_minus_random']:+.7f}、"
                  f"验证 {val['at_common_mean_dfq_minus_random']:+.7f}。各 seed 分别取自身最大共同 N 时，"
                  f"训练差 {train['mean_dfq_minus_random']:+.7f}、验证差 {val['mean_dfq_minus_random']:+.7f}。"
                  "这些归档 IC 给出的 PPO 优势证据不足，原默认配置、生成器、奖励和选点保留。"
                  "逐 seed 原始数据和指纹见 `ppo_archive.json`。"])
    return "\n".join(lines)


def _planning_report(plan: dict, correction: dict) -> str:
    primary = correction["windows"]["full_development_window"]["primary"]
    overlay = plan["candspace"]
    five = overlay["comparisons_by_block"]["5"]
    counts = sorted({row["days"] for row in five.values()})
    same_days = sum(row["same_dates_as_v6_primary"] for row in five.values())
    lines = [
        "## 下一轮测量与预算", "",
        "档案中找到了 v6 的直接替换、v4/v5 搜索组合的配对账本，以及 candspace 在冻结基础组合上"
        "以 10% 分数权重叠加后重新排序和结算的账本。v4 mech5m 也保存了另一种分钟信号的 10% 分数叠加。"
        "v4/v5 归档使用各段独立账户和另一批公式，仅用于规划。", "",
        f"candspace 与 v6 使用同一开发窗口，{same_days}/{len(five)} 支叠加臂和 v6 主比较的真实配对日期一致"
        f"（各臂 {', '.join(map(str, counts))} 日）。名义均为 PIT Top50、次日开盘、持有 3 日、5 分组、"
        "每边 5 bp 手续费和 10 bp 滑点、含实际资金费。candspace 冻结的是 v3 fold0 五成员及其权重，"
        f"档案记载 {overlay['eligible_coin_days']:,} 合格币日；v6 四臂共同支持为 "
        f"{correction['archived_common_support']['coin_days']:,} 币日。两者记录的支持口径和候选构造不同。"
        "candspace +2 bp/日是相对基准的净收益门槛，v6 的 +2 用于检出规划。"
        "缺少 v6 同一构造的 10% 叠加账本，以及可核对两种设计的逐日逐币实际持仓和风险暴露。", "",
        "| 已归档比较（5 日块） | 配对日 | 日差 SD | 配对块 SE | Bootstrap SE | 单比较 MDE |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def stats(row):
        return " | ".join([str(row["days"]), *(_f(row[key]) for key in
                            ("sigma_daily_bp", "se_block_bp", "se_boot_bp", "mde_bp"))])

    lines.append(f"| v6 候选 − 最强对照 | {stats(primary)} |")
    for key, row in plan["other_search_account_references"].items():
        title = "v4 PPO1024 − 初始池" if key.startswith("v4") else "v5 PPO1024 − delivered 基准"
        lines.append(f"| {title} | {stats(row)} |")
    ranges = overlay["ranges_min_median_max"]
    fields = ("sigma_daily_bp", "se_block_bp", "se_boot_bp", "mde_bp")
    cells = [" / ".join(_f(value) for value in ranges["5"][key]) for key in fields]
    lines.append("| candspace 10% 叠加 − 冻结基础，最小 / 中位 / 最大 | "
                 + ", ".join(map(str, counts)) + " | " + " | ".join(cells) + " |")
    lines.extend(["", "| 全成本账户 | 平均日换手 | 费用+滑点（bp/日） | 资金费现金流（bp/日） |",
                  "|---|---:|---:|---:|"])

    def cost_line(title, account):
        return (f"| {title} | {account['turnover']:.3f} | "
                f"{account['trading_cost_bp_day']:.3f} | {account['funding_cashflow_bp_day']:+.3f} |")

    for name, account in plan["v6_direct_account_costs"].items():
        lines.append(cost_line(name, account))
    lines.append(cost_line("candspace 冻结基础", next(iter(five.values()))["accounts"]["base"]))
    for name in ("flip_e1_rel_cont", "ctrl_mom_e1"):
        lines.append(cost_line(f"candspace {name}", five[name]["accounts"][name]))

    ceiling = plan["se_ceiling_bp_day"]
    se = primary["se_block_bp"]
    req = ceiling["1"]
    family_req = ceiling[str(len(correction["windows"]["full_development_window"]["inference"]["direct"]))]
    v6_mdes = " / ".join(_f(plan["v6_direct_sensitivity"][str(b)]["mde_bp"]) for b in (5, 10, 20))
    overlay_mdes = "；".join(f"{b} 日块 " + " / ".join(_f(v) for v in ranges[str(b)]["mde_bp"])
                            for b in (5, 10, 20))
    protocol = overlay["protocol"]
    weight = protocol["weight"]
    correlations = [row["daily_return_corr_with_base"] for row in five.values()]
    lines.extend([
        "", "日差、SE 与 MDE 单位均为 bp/日。换手为交易名义额除以账本的交易前权益代理值，"
        "成本和资金费以当日收益分母计。上表列出冻结基础和两支历史样例，逐臂全表见 `measurement.json`。", "",
        f"5/10/20 日块下，v6 主比较的单比较 MDE 为 {v6_mdes}。candspace 叠加的最小 / 中位 / 最大 MDE 为"
        f" {overlay_mdes}。零权重叠加逐日复现基准，最大绝对差 {overlay['zero_weight_max_abs_diff']:.1g}。"
        f"按冻结的 {weight:.0%} 分数权重重新排序后，各臂和基础账户的日收益相关为 "
        f"{min(correlations):.3f} 至 {max(correlations):.3f}，共享基准可以抵消共同收益波动。"
        "叠加也可能同时缩小新信号风险和经济贡献。10/20 日块的低端触及目标，只能供规划参照。"
        "档案没有同构造、同支持、同信号风险的配对持仓，无法分解两部分。"
        "把收益差和 SE 同乘小权重会保持效应/SE，本轮没有据此估算叠加收益或宣称实现降噪。", "",
        f"**预算继续冻结。** 若希望 80% 把握辨别 +2 bp/日相对于零，配对 SE 须 ≤{req:.3f} bp/日"
        f"（一个事前比较，单侧 5%）；两个直接对照的同时门须 ≤{family_req:.3f}。"
        f"现有 {primary['valid_days']} 日的 v6 主比较块 SE 为 {se:.3f}，单比较所需 SE 约为它的 "
        f"{req/se:.0%}。若保持相同的依赖强度，配对日差 SD 须降到约 "
        f"{primary['sigma_daily_bp']*req/se:.1f} bp/日。瓶颈是有限样本上的配对波动；"
        "叠加后的信号风险、净经济规模和边际成本尚未在同构造上核实。重启前至少要取得同一机制、"
        "同币日和同执行成本下，固定风险预算的基础与叠加两臂的已结算配对日差及逐币持仓证明，"
        "并在事前选定的块口径下验证 SE 达标、+2 bp/日仍对应有经济意义的净增量。"
        "若将直接替换一起比较，使用同一对照基准、支持和风险约束。此次不登记或启动新机制。",
    ])
    return "\n".join(lines)


def render(correction: dict, ppo: dict | None, plan: dict | None) -> str:
    samples = correction["windows"]
    delta = max((abs(v) for row in correction["legacy_fold_inference_delta_bp"].values()
                 for v in row.values()), default=None)
    seals = correction["seal_comparison"]
    source_rows = "\n".join(f"- `{row['path']}` · SHA-256 `{row['sha256']}`"
                            for row in correction["sources"])
    main = [
        "# DFQ v6 离线勘误与收尾", "",
        "收益、区间、波动和 MDE 统一以 bp/日表示。比较只使用已存的全成本多空账户日收益。", "",
        _window("2024 四段", samples["fold_window"]), "",
        _window("完整开发窗口", samples["full_development_window"]), "",
        "## 撤回旧口径与候选归档", "",
        f"旧报告把 706 日点估计和计数与 244 日区间、块 SE 混用。244 日内旧普通区间与两种 SE "
        f"的最大复现差为 {_f(delta, digits=12)} bp/日。706 日用连续账户的完整日期重采样，"
        "所以区间与 SE 随样本改变。四段是同一连续账户的切片，按段抽块；完整窗口作为一个连续段"
        "抽块，保留日历缺口，并用相同四段检查方向。两个窗口日期重叠，证据只计一次。"
        "普通区间取同步移动块抽样的第 5/95 百分位；直接对照的同时下界按两臂 Bonferroni "
        "取第 2.5 百分位，控制同时单侧误差至 5%。最强对照使用这个同时下界。"
        "主 MDE 用非重叠块均值 SE（末尾短块沿用旧估计法）；Bootstrap SE 单列。", "",
        "撤回把 244 日 MDE 套到 706 日所得的「约需 90 倍天数」，以及混用两种 SE 得出的 "
        "0.092 功效和 17.72 bp/日。完整窗口中较弱的 `close_vwap_gap` 普通下界已高于零，"
        "同时下界仍低于零。四段与完整窗口的安慰剂点估计方向相反，两个普通区间均跨零。", "",
        "**归档并停止推进 `flow_price_location_5m_daily_v6`。** 主比较的同时下界小于零，"
        "四段只有两段为正，且本次开发数据对约 +2 bp/日的效应功效不足。结论限于这条 20 日构造"
        "和本次已曝光开发数据。前视修复后的连续账户可留作离线证据，修正后的推断和门禁可供后续复用。", "",
        "## 账本门禁与来源", "",
        f"历史封存为指纹 schema {seals['historical_schema']}（旧文件未显式标版本），只列了 "
        f"{len(seals['historical_code_digest'])} 个包内文件。schema {seals['current_schema']} "
        f"列出 {len(seals['current_digest'])} 个文件，涵盖 provider、日期标签、账户与真实资金费、"
        "分组、冻结分段来源、功效、v6 推断及汇总。冻结设计逐项核对主比较、最强控制选择、"
        "同时下界规则及实际分段来源。历史封存已不满足新版真实收益入口，保留原指纹供离线核对。"
        "新版本默认工件目录为 `dfq_v6_gate_v2`，历史目录未重新封存。"
        "临时合成工件验证了同一批封存可通过；包外依赖或登记参数变更在进入读标签阶段前被拒绝。", "",
        source_rows, "",
        "原修复档案的 cutoff 检查覆盖原始候选、安慰剂、平滑、掩码与目标持仓。历史记录的四个 "
        "cutoff 最大重叠差均为 0。本轮改动仅涉及账户日期推断、门禁和离线归档统计，合成分钟"
        "截断回归覆盖 VWAP 修复路径。机器可读口径和来源见 `correction.json`。",
    ]
    if ppo is not None:
        main.extend(["", _ppo_report(ppo)])
    if plan is not None:
        main.extend(["", _planning_report(plan, correction)])
    main.extend(["", "**预算核对。** 新收益标签查询 0，新收益账本 0，新 PPO 训练 0。"
                 "2026 收益窗口未打开。", ""])
    return "\n".join(main)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new output directory")
    parser.add_argument("--ppo-run", type=Path)
    parser.add_argument("--archived-replay", type=Path)
    parser.add_argument("--planning-runs", type=Path, help="root of the historical reference runs")
    args = parser.parse_args(argv)
    if bool(args.ppo_run) != bool(args.archived_replay):
        parser.error("--ppo-run and --archived-replay must be supplied together")
    if args.out.exists():
        parser.error("--out must be a new directory")

    correction = reconcile(args.ledger_dir)
    ppo = (arms.archive_supplement(args.ppo_run, args.archived_replay)
           if args.ppo_run else None)
    plan = (planning.reference_accounts(
        args.planning_runs, args.ledger_dir, correction["windows"]["full_development_window"],
        correction["registration"]["inference"]["fold_segments"],
        correction["registration"]["inference"])
        if args.planning_runs else None)
    report = render(correction, ppo, plan)
    args.out.mkdir(parents=True, exist_ok=False)
    common.dump(args.out / "correction.json", correction)
    if ppo is not None:
        common.dump(args.out / "ppo_archive.json", ppo)
    if plan is not None:
        common.dump(args.out / "measurement.json", plan)
    (args.out / "REPORT.md").write_text(report, encoding="utf-8")
    print(args.out / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
