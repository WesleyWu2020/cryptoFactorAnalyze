"""Evaluate repaired external fields on the unchanged GA coverage semantics."""

import json

import numpy as np
import pandas as pd

from Genetic_Algorithm.daily_intraday.operators import rolling_mean_available
from scripts import build_cmc100_external_daily as builder
from scripts.backfill_cmc100_external_gaps import BASE, OUT, SOURCE_FIELDS
from scripts.report_cmc50_research_h5_replay import table

REPAIRED = builder.DATA / "external_daily_cmc100_repaired"
START, END = "2024-04-01", "2024-12-31"
WINDOWS = (10, 20, 40)


def evaluate(frame, mask):
    values = {"raw": frame}
    for window in WINDOWS:
        values[f"rolling_{window}"] = rolling_mean_available(frame, window)
    denominator = int(mask.to_numpy().sum())
    return {
        label: float(
            (np.isfinite(value.reindex_like(mask)) & mask).to_numpy().sum()
            / denominator
        )
        for label, value in values.items()
    }


def main():
    frames = {
        field: pd.read_parquet(REPAIRED / f"{field}.parquet")
        for field in builder.FIELDS
    }
    first = next(iter(frames.values()))
    mask = builder.universe_mask(first.index, first.columns)
    mask = mask.loc[START:END]
    report, active_gaps = [], []
    for field, after in frames.items():
        before = pd.read_parquet(BASE / f"{field}.parquet")
        old, new = evaluate(before, mask), evaluate(after, mask)
        for frequency in old:
            report.append(
                (
                    field,
                    frequency,
                    old[frequency],
                    new[frequency],
                    new[frequency] >= 0.8,
                )
            )
        missing = mask & ~np.isfinite(after.reindex_like(mask))
        active_gaps.extend(
            (field, day, symbol)
            for day, symbol in missing.stack().loc[lambda x: x].index
        )
    coverage = pd.DataFrame(
        report, columns=["field", "operator", "before", "after", "meets_0_8"]
    )
    coverage.to_csv(OUT / "coverage_raw_rolling.csv", index=False)
    pd.DataFrame(active_gaps, columns=["field", "date", "symbol"]).to_csv(
        OUT / "remaining_active_gaps.csv", index=False
    )

    manifest = json.loads((REPAIRED / "_manifest.json").read_text())
    causal = manifest["causality"]["fields"]
    assert all(test["passed"] for test in causal.values())
    rolling = manifest["causality"]["rolling"]
    assert all(test["passed"] for test in rolling.values())
    max_diff = max(test["max_abs_diff"] for test in causal.values())
    thresholds = coverage.pivot(index="field", columns="operator", values="meets_0_8")
    gate = thresholds.all(axis=1)
    gate.rename("passes_raw_and_all_windows").to_csv(OUT / "field_coverage_gate.csv")
    show = coverage.loc[
        coverage.field.isin({*SOURCE_FIELDS.values(), "oi_chg_1d", "bybit_oi_chg_1d"})
        | coverage.field.str.startswith("spot_")
    ]
    tab = show.pivot(index="field", columns="operator", values=["before", "after"])
    readable = pd.DataFrame(index=tab.index)
    for frequency in ("raw", *(f"rolling_{w}" for w in WINDOWS)):
        readable[frequency] = [
            f"{a:.1%} → {b:.1%}"
            for a, b in zip(tab["before", frequency], tab["after", frequency])
        ]

    receipts = pd.read_csv(OUT / "binance_receipts.csv")
    bybit = pd.read_csv(OUT / "bybit_receipts.csv")
    counts = dict(receipts.groupby("source").rows.sum()) | dict(
        bybit.groupby("source").rows.sum()
    )
    xtz = receipts.loc[
        receipts.source.eq("metrics")
        & receipts.symbol.eq("XTZUSDT")
        & receipts.date.between("2024-01-01", "2024-11-01")
        & receipts.date.str.endswith("-01")
    ]
    receipt_table = pd.DataFrame(
        {
            "source": list(counts),
            "validated_rows_in_repair_partitions": list(counts.values()),
        }
    )
    below = ", ".join(gate.index[~gate])
    text = f"""# CMC100 外部日频面板缺口回补

评分覆盖按 2024-04-01 至 2024-12-31 原有历史成分的 **{int(mask.to_numpy().sum()):,}** 个 active cells 计算。仅使用原始交易所数据，保留原有每日最低样本数、Premium 非零判定及 GA available 窗口规则。回补从 2023-07-05 开始提供历史预热，原目录与 H5 保持不动。

{table(readable.reset_index())}

以 raw 和三个 available 窗口均达到 0.8 为本轮验收线，共 **{int(gate.sum())}/{len(gate)}** 个字段通过。仍有任一窗口未达标的字段为 {below}。

## 补数与剩余缺口

XTZUSDT 在抽查的 2024 年月初归档中，{int(xtz.usable.ge(144).sum())}/{len(xtz)} 个目标日恢复到至少 144 个有效槽位。Bybit 补回合约已经生效的月初或成分前置日，并按已核验的 Binance–Bybit 别名读取。Bybit OI 变动要求前后两日使用同一合约 ID。

{table(receipt_table)}

归档中存在真实记录数不足、交易对尚未上市或已下市、身份未确认等缺口。Premium 中已有完整 5 分钟时间网格但非零价格不足的日期仍按原门槛留空。逐字段缺失见 remaining_active_gaps.csv，源归档查询及校验结果见 binance_receipts.csv 和 bybit_request_log.csv。[Binance 公共数据说明](https://github.com/binance/binance-public-data)

## 因果和复现

使用 2024-12-31 UTC 日末 cutoff 重新读取并计算全字段，共 **{len(causal)}/{len(causal)}** 通过，另有 {len(rolling)} 组滚动窗口通过。缺失掩码一致，最大绝对差 **{max_diff:g}**。原时间窗口和覆盖分母保留。补数目录为 data/cmc100_external_gap_repair，重建面板为 data/external_daily_cmc100_repaired。
"""
    (OUT / "report.md").write_text(text)


if __name__ == "__main__":
    main()
