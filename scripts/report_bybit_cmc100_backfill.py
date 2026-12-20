"""Reconcile Bybit CMC100 backfills and write research coverage."""

import json

import pandas as pd

from scripts.backfill_bybit_cmc100 import OUT, UNIVERSE
from scripts.report_cmc50_research_h5_replay import table


def main():
    daily = pd.read_csv(OUT / "daily/coverage_by_coin_day.csv")
    receipts = pd.read_csv(OUT / "daily/receipts.csv")
    oi = pd.read_csv(OUT / "oi_5m/coverage_by_coin_day.csv")
    matches = pd.read_csv(OUT / "mapping_price_evidence.csv")
    summary = json.loads((OUT / "oi_5m/summary.json").read_text())
    total = pd.read_csv(UNIVERSE).binance_symbol.nunique()
    wide = daily.pivot(
        index=["date", "symbol"], columns="dataset", values=["observed", "before"]
    )
    both = (wide["observed"].funding & wide["observed"].kline_d).rename(
        "日 K 与资金费均有值"
    )
    oi["OI 至少一条"] = oi.observed_slots.gt(0)
    oi["OI 全天 288 槽"] = oi.observed_slots.eq(288)
    merged = oi.loc[oi.member_slots.eq(288)].merge(
        both.reset_index(), on=["date", "symbol"], validate="one_to_one"
    )
    assert len(merged) == len(both)
    breadth = merged.groupby("date")[
        ["日 K 与资金费均有值", "OI 至少一条", "OI 全天 288 槽"]
    ].sum()
    breadth.insert(0, "历史成分", merged.groupby("date").size())
    breadth.to_csv(OUT / "daily_breadth.csv")
    periods = [
        ("2024", "2024-01-01", "2025-01-01"),
        ("2025", "2025-01-01", "2026-01-01"),
        ("2026Q1–Q3", "2026-01-01", "2026-10-01"),
        ("全期", "2024-01-01", "2027-01-01"),
    ]
    grouped = pd.DataFrame(
        [
            {
                "区间": label,
                **breadth.loc[(breadth.index >= lo) & (breadth.index < hi)]
                .mean()
                .round(2)
                .to_dict(),
            }
            for label, lo, hi in periods
        ]
    )
    grouped.to_csv(OUT / "breadth_by_period.csv", index=False)
    prior = pd.read_csv("outputs/bybit_cmc50_oi5m_full/coverage_by_coin_day.csv")
    comparison = oi.merge(
        prior[["date", "symbol", "observed_slots"]],
        how="left",
        on=["date", "symbol"],
        suffixes=("", "_prior"),
    )
    comparison["observed_slots_prior"] = comparison.observed_slots_prior.fillna(
        0
    ).astype(int)
    prior_symbols = comparison.loc[
        comparison.observed_slots_prior.gt(0), "symbol"
    ].nunique()
    comparison.to_csv(OUT / "oi_5m/coverage_vs_cmc50.csv", index=False)
    assert (
        summary["confirmed_slots"] == summary["observed_slots"] + summary["source_gaps"]
    )
    assert (
        summary["member_slots"]
        == summary["confirmed_slots"] + summary["unmapped_slots"]
    )
    assert summary["observed_slots"] == int(oi.observed_slots.sum())
    assert not receipts.error.notna().any(), receipts.loc[receipts.error.notna()]
    rows, missing = [], []
    for label, key in (("日 K", "kline_d"), ("资金费", "funding")):
        daily_source = daily.loc[daily.dataset.eq(key)]
        observed = set(daily_source.loc[daily_source.observed, "symbol"])
        rows.append(
            [
                label,
                f"{daily_source.loc[daily_source.before, 'symbol'].nunique()}/{total}",
                f"{len(observed)}/{total}",
                f"{daily_source.observed.mean():.2%}",
                f"{receipts.loc[receipts.dataset.eq(key), 'added_rows'].sum():,.0f}",
            ]
        )
        missing.extend((key, x) for x in sorted(set(merged.symbol) - observed))
    observed_oi = set(oi.loc[oi["OI 至少一条"], "symbol"])
    missing_oi = sorted(set(oi.symbol) - observed_oi)
    missing.extend(("oi_5m", x) for x in missing_oi)
    pd.DataFrame(missing, columns=["dataset", "symbol"]).to_csv(
        OUT / "symbols_without_data.csv", index=False
    )
    added = int(
        (comparison.observed_slots - comparison.observed_slots_prior)
        .clip(lower=0)
        .sum()
    )
    rows.append(
        [
            "原生 5 分钟 OI",
            f"{prior_symbols}/{total}",
            f"{len(observed_oi)}/{total}",
            f"{summary['observed_slots'] / summary['member_slots']:.2%}",
            f"{added:,}",
        ]
    )
    coverage = pd.DataFrame(
        rows,
        columns=["数据", "同口径原覆盖", "回补后覆盖", "全部成分覆盖率", "新增记录"],
    )
    coverage.to_csv(OUT / "coverage.csv", index=False)
    names = "、".join(missing_oi)
    recheck_path = OUT / "oi_5m/source_gap_recheck.csv"
    recheck_note = ""
    if recheck_path.exists():
        retry = pd.read_csv(recheck_path)
        if (
            retry.missing_slots.sum() == summary["source_gaps"]
            and retry.returned_on_recheck.sum() == 0
        ):
            recheck_note = "对全部来源缺槽扩窗复查后，Bybit 仍未返回对应记录。复查记录见 oi_5m/source_gap_recheck.csv。"
    report = f"""# 历史 CMC100 Bybit 数据回补

按历史成分的实际生效日期和核验后的 Bybit 合约有效期回补。数据截止为 **2026-12-18 13:10 UTC**，截止时点排除。日 K 和资金费覆盖率按完整 UTC 币日统计，资金费币日有至少一笔实际结算即计为有值。OI 覆盖率按原生 5 分钟槽位统计。

{table(coverage)}

OI 共 {summary["observed_slots"]:,} 条有效记录，已确认合约槽位覆盖率 **{summary["observed_slots"] / summary["confirmed_slots"]:.6%}**。其中 {summary["source_gaps"]:,} 个已确认槽位缺少有效记录，另外 {summary["unmapped_slots"]:,} 个槽位缺少有效合约映射。OI 请求异常区间数为 {summary["error_intervals"]}。{recheck_note}

## 平均每日有效截面

{table(grouped)}

## 映射核验及剩余缺口

PUMP、NEIRO、LIT 和 LAYER 对照实际合约 ID、上线时间和成分期逐日价格后补入。mapping_price_evidence.csv 记录归一化价格比和日收益相关性。NEIRO 的价格比较用了 1,000 倍报价单位，Parquet 保留原生 Bybit 字段。

{table(matches[["binance_symbol", "bybit_symbol", "contract_id", "bybit_price_multiplier", "matched_days"]])}

全期尚无 OI 记录的研究代码为 **{names}**。已找到的 SKYAI 合约在其 CMC100 成分期前下市。币安人生的同名及 BINANCELIFEUSDT 未在 Bybit V5 返回有效合约。[Bybit SKYAI 下市公告](https://announcements.bybit.com/zh-MY/article/delisting-of-skyaiusdt-perpetual-contract-blt428b3a5df12fc452/)

## 数据与校验

独立 Parquet 目录为 data/bybit_cmc100_backfill。日 K、资金费按 Bybit 代码和合约 ID 存储，OI 额外按月份分区。日 K、资金费优先采用本轮 API 返回，经验证的旧记录保留为补充。币池沿用 Binance 永续历史 CMC100，原 CMC50、P0 数据和 H5 保持不动。BTC 日 K 与资金费样本对齐后批量回补。OI 小样本与逐月分区回读、哈希和覆盖对账已完成。[日 K 文档](https://bybit-exchange.github.io/docs/v5/market/kline) · [资金费文档](https://bybit-exchange.github.io/docs/v5/market/history-fund-rate) · [OI 文档](https://bybit-exchange.github.io/docs/v5/market/open-interest)

逐币日缺口见 daily/remaining_gaps.csv 和 oi_5m/remaining_gaps.csv。已确认合约的具体缺槽见 oi_5m/source_gap_intervals.csv。每日有效截面见 daily_breadth.csv。
"""
    (OUT / "report.md").write_text(report)


if __name__ == "__main__":
    main()
