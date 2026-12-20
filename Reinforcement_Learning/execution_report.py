"""Render the settlement status before returns in each DFQ evaluation."""
from pathlib import Path


def _number(value):
    return "NA" if value is None else f"{value * 100:+.2f}%"


def _status(block):
    execution = block["execution"]
    if block["status"] == "insufficient_data":
        return "无可用信号"
    if block["status"] != "complete" or not execution["liquidation_reached"]:
        return "中止"
    if block.get("estimated_funding_used"):
        return "完成（含估算资金费）"
    if execution["failed_orders"]:
        return "完成（有失败订单）"
    return "完成"


def _detail(execution):
    halt = execution.get("halt_reason")
    if halt:
        detail = execution.get("halt_detail")
        if isinstance(detail, dict) and "instrument" in detail and "quantity" in detail:
            detail = f"{detail['instrument']}，仓位 {detail['quantity']:+.10g}"
        return "，".join(str(x) for x in (execution["halt_date"], halt, detail) if x)
    return "—"


def _return(block):
    return (block.get("full") or {}).get("total_return")


def write_execution_report(out: Path, results: dict):
    """Use full-window fields only. Put any common prefix in a separate table."""
    lines = [
        "# DFQ 严格执行评估",
        "",
        "开盘价须可核验。明确标记为占位的开盘按缺价处理。"
        "账户中止时，整个区间的收益与涉及该账户的比较显示 NA。"
        "新单缺价按失败订单记账，完整完成的其他账户仍可报告。",
        "",
        "| 期间 | 策略 | 全成本账户 | 状态 | 累计收益 | 最后成功记账日 | 失败订单 | 中止详情 |",
        "|---|---|---|---|---:|---|---:|---|",
    ]
    comparisons, prefixes = [], []
    for name, stage in results["stages"].items():
        accounts = [("等权基准", "多头", stage["benchmark"]["all_costs"])]
        for arm, metrics in stage["arms"].items():
            accounts.extend([(arm, "多空", metrics["long_short"]["all_costs"]),
                             (arm, "多头", metrics["long_only"]["all_costs"])])
            excess = metrics["long_excess"]["all_costs"]
            gap = excess["long_minus_benchmark_total_return"] * 100 if excess is not None else None
            comparisons.append((name, f"{arm} 多头−等权", gap))
            prefix = metrics["long_excess_prefix"].get("all_costs")
            if prefix:
                prefixes.append((name, f"{arm} 多头−等权", prefix))
        for arm, book, block in accounts:
            e = block["execution"]
            lines.append(f"| {name} | {arm} | {book} | {_status(block)} | {_number(_return(block))} | "
                         f"{e['last_successful_day'] or '—'} | {e['failed_orders']} | {_detail(e)} |")
        for item in stage.get("paired", {}).values():
            if item["scenario"] != "all_costs":
                continue
            label = f"{item['left']}−{item['right']} 多空"
            comparisons.append((name, label, item.get("cumulative_return_gap_pp")))
            if item.get("common_prefix"):
                prefixes.append((name, label, item["common_prefix"]))

    lines.extend(["", "## 全区间配对差", "",
                  "| 期间 | 对照 | 收益差（百分点） |", "|---|---|---:|"])
    for name, label, gap in comparisons:
        value = "NA" if gap is None else f"{gap:+.2f}"
        lines.append(f"| {name} | {label} | {value} |")
    if prefixes:
        lines.extend(["", "## 共同记账前缀", "",
                      "终点为两账本共同的最后记账日。前缀末日可能仍有持仓。",
                      "", "| 期间 | 对照 | 首日 | 末日 | 天数 | 累计差（百分点） |",
                      "|---|---|---|---|---:|---:|"])
        for name, label, p in prefixes:
            gap = 100 * p["long_minus_benchmark_total_return"]
            lines.append(f"| {name} | {label} | {p['start']} | {p['through']} | {p['days']} | {gap:+.4f} |")
    lines.extend(["", "[机器可读指标](metrics.json) · [逐日账本](ledgers)", ""])
    target = out / "RESULTS.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target
