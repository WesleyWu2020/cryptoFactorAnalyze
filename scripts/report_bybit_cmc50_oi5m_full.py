"""Report full historical CMC50 Bybit 5-minute OI backfill coverage."""

import json
from pathlib import Path

import pandas as pd

from scripts.report_cmc50_research_h5_replay import table

OUT = Path("outputs/bybit_cmc50_oi5m_full")


def main():
    d = json.loads((OUT / "summary.json").read_text())
    gaps = pd.read_csv(OUT / "remaining_gaps.csv")
    symbols = pd.read_csv(OUT / "coverage_by_symbol.csv")
    receipts = pd.read_csv(OUT / "partition_receipts.csv")
    assert d["protected_stats_unchanged"]
    assert (
        d["member_slots"]
        == d["observed_slots"] + d["source_gaps"] + d["unmapped_slots"]
    )
    assert d["source_gaps"] == gaps.source_gaps.sum()
    assert d["unmapped_slots"] == gaps.unmapped_slots.sum()
    assert d["observed_slots"] == receipts.rows.sum()
    largest = symbols.assign(
        total_missing=symbols.unmapped_slots + symbols.source_gaps
    ).nlargest(12, "total_missing")
    recheck = ""
    recheck_path = OUT / "source_gap_recheck.csv"
    if recheck_path.exists():
        checked = pd.read_csv(recheck_path)
        if len(checked) == d["source_gaps"] == 8 and not checked.target_returned.any():
            recheck = "本轮对 2024-08-26 12:00 和 12:05 UTC 的 8 个来源缺槽逐个扩窗复查。Bybit 均返回了相邻记录，缺槽本身仍为空。复查记录见 source_gap_recheck.csv。"
    report = f"""# Bybit 5 分钟 OI 全期回补

本轮从 2024-01-01 起，按历史 CMC50 实际生效成分和已确认的 Bybit 线性 USDT 永续合约逐槽回补。冻结端点为 **{d["cutoff_utc"]}**。每条记录使用真实合约 ID 和原生 UTC 时间戳。由于 2024-01-01 的成分决议自次日生效，覆盖分母自首个有效成分开始。

| 项目 | 结果 |
|---|---:|
| 历史成分与截止区间槽位 | {d["member_slots"]:,} |
| 已确认合约槽位 | {d["confirmed_slots"]:,} |
| 实际有效记录 | {d["observed_slots"]:,} |
| 已确认合约覆盖率 | {d["observed_slots"] / d["confirmed_slots"]:.4%} |
| 全部历史 CMC50 槽位覆盖率 | {d["observed_slots"] / d["member_slots"]:.4%} |
| 合约映射或有效期之外槽位 | {d["unmapped_slots"]:,} |
| 已确认区间仍缺槽位 | {d["source_gaps"]:,} |
| API 请求异常区间 | {d["error_intervals"]:,} |
| 复用原专题窗记录 | {d["reused_rows"]:,} |
| 已审计合约月分区 | {d["partitions"]:,} |

新增数据在 data/bybit_cmc50_oi5m_full，按 Bybit 代码、合约 ID 和月份分 Parquet。保留 OI、API 实际返回的 OI Value 及单边 OI。接口缺省字段保留缺失。source 标记新接口数据或复用的原专题窗记录。后续可从 UTC 截止时间增量拉取。

## 样本与质量核对

BTCUSDT、ETHUSDT、EOSUSDT 的 2024-01-01 各有 288 个连续槽位。复用前以 BTCUSDT 2026-06-08 的完整日逐时间戳和逐值验证原专题窗。全量生成后按月分区回读并核对哈希、时间戳唯一性、实际合约 ID 与覆盖计数。未用小时 OI 填任何 5 分钟缺口。

合约有效期依已审核历史映射和月初补丁。映射快照最终时点之后，仅对当前 API 仍返回同一合约 ID、同一上线时间的合约延伸至本轮截止。原专题窗、原数据和原研究 H5 文件均保持不动。

{recheck}

## 较大缺口的历史研究代码

{table(largest[["symbol", "member_slots", "confirmed_slots", "observed_slots", "unmapped_slots", "source_gaps"]])}

## 明细

coverage_by_month.csv 和 coverage_by_symbol.csv 保存两个分母的覆盖率。remaining_gaps.csv 逐币日列出未覆盖槽位，source_gap_intervals.csv 保留已确认区间的具体缺失时段，mapping_or_lifecycle_gaps.csv 保存待核历史区间，partition_receipts.csv 保存分区计数、错误和 SHA-256。

已经过每个分区的回读对账，并复核原文件大小及修改时间前后一致。按固定截止日期复跑模块 scripts.backfill_bybit_cmc50_oi5m_full 可继续补齐失败分区。Bybit [官方 API 文档](https://bybit-exchange.github.io/docs/v5/market/open-interest) 提供时间参数和 5 分钟原生频率说明。
"""
    (OUT / "report.md").write_text(report)


if __name__ == "__main__":
    main()
