"""Publish the cross-venue ablation and paired intervals."""
from pathlib import Path
import json

import pandas as pd

from scripts.report_cmc50_research_h5_replay import table
from scripts.evaluate_cmc50_cross_venue_e import GROUPS, ARMS, a

OUT=Path('outputs/cmc50_cross_venue_e')
DISPLAY={'funding_spread':'资金费率差','oi_growth_spread':'OI 增速差','bybit_account_ratio':'Bybit 多空账户比'}


def main():
    results=pd.read_csv(OUT/'five_anchor_results.csv')
    coverage=pd.read_csv(OUT/'group_quarter_coverage.csv')
    timing=pd.read_csv(OUT/'cutoff_validation.csv')
    checks=pd.read_csv(OUT/'reader_cutoff_samples.csv')
    audit=json.loads((OUT/'audit.json').read_text())
    assert len(results)==210 and len(timing)==9 and len(checks)==10
    assert timing[['max_abs_diff','mask_diff']].eq(0).all().all()
    assert checks.max_abs_diff.eq(0).all() and audit['protected_stats_unchanged']
    levels=results[results.comparison.eq('level')]
    pairs=results[results.comparison.eq('paired')].copy()
    pairs['区间']=pairs.apply(lambda x:f"{x['mean']:+.6f} [{x.low90:+.6f}, {x.high90:+.6f}]",axis=1)
    report = """# 历史 CMC50 跨交易所数据单组消融

样本为 2024Q2 至 2026Q4 的 11 个前向季度，最后评分日为 2026-11-30。按每季保存的基础特征顺序和标签成熟边界重训 stump40，使用已对齐的共同开盘市场状态及共同有效训练标签。新增组只加一个跨所字段，参数、叠加权重、调仓起点及费用沿用冻结设置。

## 构造和可见时间

| 组 | 构造 |
|---|---|
| 资金费率差 | 同一 UTC 日已可见的 Binance 资金费事件之和减 Bybit 之和，每侧须至少有一条结算记录。日和反映实际结算次数。 |
| OI 增速差 | 两所均取 23:00 UTC 持仓量，分别计算相对 7 个日历日前的对数增速，再用 Binance 减 Bybit。两端 OI 须为正，Bybit 合约 ID 在七日跨度内连续一致。固定合约计价乘数在单所对数变化中抵消。 |
| Bybit 多空账户比 | 日多头账户份额除以空头账户份额，校验份额和接近 1，空头份额须为正。 |

全部日级聚合事件须在信号日次日 00:00 UTC 之前或当刻可见。Bybit 使用已确认的历史合约映射。Binance OI 取原生 5 分钟 Metrics，Bybit OI 取原生小时 OI，按精确日期配对，保留缺值。三个历史 cutoff 重算三组特征，共九项逐格一致。对 BTC、ETH、SOL 的五种源做两条日界边界检查，10 项均与完整读数按 available_at 截断一致。历史实际发布时间仍按 H5 记录的可见时间规则估计。

## 同覆盖对照

每组只使用当天该字段可用且具原 CMC50 交易资格的币，当日最少 10 个币，使五组截面分组具有基本宽度。每组的同覆盖 E 与新增 E 使用相同训练样本、标签和状态权重。少于 10 个币的调仓日目标为空仓。

- A2 使用冻结 A2 分数，按当组覆盖裁剪。
- A2+E frozen 为第六阶段已对齐的原 A2+E 评分，按当组覆盖裁剪。
- A2+E matched refit 在与新增组相同的覆盖上重训原 E，衡量新增字段对模型的边际作用。
- A2+E+source 在同覆盖模型中加该组一个字段。

四条账本使用相同 Binance 执行数据、手续费、滑点、资金费。FTM 在 2025-01-06 按 0.7702 末日收盘代理价结算，回放验证结算后持仓为零。净收益为逐日扣成本算术均值，单位 bp/日。Rank IC 在共同可评分的调仓信号日统计。90% 区间采用 4,000 次循环区块抽样，净收益块长 10 个账本日，IC 块长两个调仓信号。区间为名义值，五个起点共享大量日期。

"""
    net=pairs[pairs.metric.eq('net_bp')].copy()
    net['positive']=net['mean'].gt(0)
    net['interval_positive']=net.low90.gt(0)
    net['interval_negative']=net.high90.lt(0)
    overview=net.groupby(['group','baseline'],as_index=False).agg(
        min_delta_bp=('mean','min'),max_delta_bp=('mean','max'),
        positive_offsets=('positive','sum'),positive_intervals=('interval_positive','sum'),
        negative_intervals=('interval_negative','sum'))
    overview.to_csv(OUT/'net_increment_summary.csv',index=False)
    report+='## 净收益增量总览\n\n'+table(overview)+'\n\n各组使用各自的覆盖范围。增量按每组与对应基准的逐日配对计算。\n\n'
    score_rows=[]
    for name in GROUPS:
        score=pd.read_parquet(OUT/f'{name}_scores.parquet')
        for reference in ARMS[1:3]:
            score_rows.append(dict(group=name,baseline=reference,**a.deltas(score[reference],score[ARMS[-1]])))
    score_diff=pd.DataFrame(score_rows)
    assert score_diff.mask_diff.eq(0).all()
    score_diff.to_csv(OUT/'score_differences.csv',index=False)
    report+='## 共同覆盖的叠加分数差异\n\n'+table(score_diff)+'\n\n'
    for name in GROUPS:
        group=levels[levels.group.eq(name)]
        c=coverage[coverage.group.eq(name)]
        report+=f"## {DISPLAY[name]}\n\n季度训练覆盖 {int(c.train_rows.min()):,}–{int(c.train_rows.max()):,} 行，季度截面币数中位数范围 {c.median_coins.min():g}–{c.median_coins.max():g}。\n\n"
        for metric,title in [('net_bp','扣成本净收益 bp/日'),('rank_ic','Rank IC')]:
            stats=group[group.metric.eq(metric)].pivot(index='offset',columns='arm',values='mean').reindex(columns=ARMS).reset_index()
            paired=pairs[pairs.group.eq(name)&pairs.metric.eq(metric)].pivot(index='offset',columns='baseline',values='区间').reindex(columns=ARMS[:-1]).reset_index()
            report+=f"### {title}\n\n"+table(stats)+"\n\n新增组配对增量和 90% 区间\n\n"+table(paired)+"\n\n"
    report+="""## 复核

five_anchor_results.csv 保留指标与区间。daily_net、daily_ic 和 daily_paired 系列保存逐日数和配对差。group_quarter_coverage.csv 保留训练覆盖。cutoff_validation.csv、reader_cutoff_samples.csv 和 availability_source_audit.csv 保留可见性证据。原数据、H5、冻结配置和特征投影全程只读，受保护文件大小和修改时间前后一致。

复跑模块为 scripts.evaluate_cmc50_cross_venue_e，建议将 OPENBLAS_NUM_THREADS 和 OMP_NUM_THREADS 都设为 1。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    main()
