"""Report the repaired mapping, OI ablation and contribution stress tests."""
from pathlib import Path
import json

import pandas as pd

from scripts.report_cmc50_research_h5_replay import table
from scripts.report_cmc50_oi_growth import compact

OUT=Path('outputs/cmc50_oi_month_boundary')
OLD=Path('outputs/cmc50_oi_growth_deep_dive')


def main():
    a=json.loads((OUT/'audit.json').read_text())
    cover=pd.read_csv(OUT/'coverage_quarter.csv')
    candidate=pd.read_csv(OUT/'mapping_bridge_review.csv')
    receipts=pd.read_csv(OUT/'bridged_2300_observations.csv')
    cutoff=pd.read_csv(OUT/'cutoff_validation.csv')
    res=pd.read_csv(OUT/'quarterly_paired_components.csv')
    old=pd.read_csv(OLD/'quarterly_paired_components.csv')
    stress=pd.read_csv(OUT/'leave_top_segments_out.csv')
    assert a['protected_stats_unchanged'] and cutoff[['score_diff','mask_diff']].eq(0).all().all()
    assert len(res)==480 and set(res.offset)==set(range(5))
    before=old[(old.quarter.eq('all'))&old.metric.eq('net_bp')].groupby('component').delta.agg(['min','max'])
    after=res[(res.quarter.eq('all'))&res.metric.eq('net_bp')].groupby('component').delta.agg(['min','max'])
    levels=before.join(after,lsuffix='_before',rsuffix='_after').reset_index()
    q=res[res.quarter.eq('all')]
    subset=stress[stress.metric.eq('net_bp')&stress.component.isin(['total','oi_feature'])].copy()
    subset['pos']=subset.delta.gt(1e-9)
    subset['pos90']=subset.low90.gt(1e-9)
    subset['neg90']=subset.high90.lt(-1e-9)
    sensitivity=subset.groupby(['component','scenario'],as_index=False).agg(
        min_bp=('delta','min'),max_bp=('delta','max'),positive_offsets=('pos','sum'),
        positive_intervals=('pos90','sum'),negative_intervals=('neg90','sum'))
    segment_names=pd.read_csv(OUT/'segments.csv').set_index('segment')
    cuts=[]
    for comp in ('total','oi_feature'):
        rows=stress[(stress.metric=='net_bp')&(stress.component==comp)&stress.scenario.eq('shared_top5')]
        assert rows.segments_excluded.nunique(dropna=False)==1
        text=rows.segments_excluded.iloc[0]
        ids=[int(i) for i in str(text).split('|')] if pd.notna(text) else []
        for order,segment in enumerate(ids,1):
            row=segment_names.loc[segment]
            cuts.append(dict(比较=comp,名次=order,起始日=row.start,结束日=row.end))
    cut_table=pd.DataFrame(cuts)
    report=f"""# CMC50 OI 月初映射修正与归因

## 结论

修正后相对全覆盖原 A2+E 的总净收益增量有三个起点为正，其中两个名义 90% 区间下界高于零。增量主要来自交易覆盖变化及同覆盖重训。新增 OI 字段相对同覆盖重训基线有四个起点为负、一个为零。统一删除五起点总贡献最高的五个月段后，总增量只有两个起点为正，五个区间均跨零。

## 修正规则与覆盖

本次桥接只处理每月 1 日的单日空档。前后两段须明确匹配同一个 Binance 资产、CMC ID、Bybit 交易对和 Bybit 合约 ID。后一段决策日期须不晚于缺失日。映射的上下市窗口及独立 Bybit 合约登记都须覆盖空档当天，登记有冲突时保留原缺失。桥接时只从 H5 取当天原生 23:00 UTC、截止当日收盘已可见的正 OI。

共检查 {len(candidate):,} 条候选映射，接受 {a['bridged_coin_days']:,} 条，得到 {int(receipts.eligible_at_2300.sum()):,} 条合格的 23:00 Bybit 原生记录。每日使用两所 23:00 值比较七日对数增速，依旧要求八个日历日内的连续合约映射及原先的 10 币截面门槛。未使用后一天的 OI 值。历史合约身份根据冻结登记和成分决策日核验，H5 的数据可见时间假设照旧。

全期可评分信号日从 {a['old_active_days']} 增至 {a['new_active_days']}。币日从 {int(cover.old_tradable.sum()):,} 增至 {int(cover.new_tradable.sum()):,}，新增 {int(cover.recovered.sum()):,}，损失 {int(cover.lost.sum()):,}。已存在的 OI 特征逐值保持一致。四个 cutoff 前缀重算的数值和缺失掩码一致。

{table(candidate.groupby('reason').size().rename('候选数').reset_index())}

{table(cover)}

## 绩效拆解

交易覆盖变化以原 A2+E 全覆盖账本为基准，比较将原分数裁剪至修正后 OI 覆盖。第二步在同覆盖、同训练标签上重训原 E。第三步才新增 OI 增速差。三项逐日相加等于总增量。用相同的冻结配置、季度特征、五个起点、Binance 执行行情和成本重跑三条干预账本，原全覆盖对照沿用上轮已核验账本。FTM 仍在 2025-01-06 按 0.7702 末日收盘代理价结算，结算后持仓为零。

以下是修正前后的五起点日均净收益增量范围，单位 bp/日。

{table(levels)}

### 修正后净收益配对差及 90% 区间

{table(compact(q[q.metric.eq('net_bp')],'offset'))}

### 修正后 Rank IC 配对差及 90% 区间

{table(compact(q[q.metric.eq('rank_ic')],'offset'))}

各季度的净收益、Rank IC 水平及 90% 配对区间见 quarterly_paired_components.csv。Rank IC 以四条账本共同可评分的信号日配对，各账本按自身截面计算。净收益使用 10 个账本日区块，Rank IC 使用两个调仓信号。区间为 4,000 次循环区块抽样的名义 90% 区间。

## 最大贡献区间剔除

修复后连续覆盖可以跨越多月。剔除检验按 UTC 自然月划分，月内再按覆盖是否达到 10 币拆连续区间，共 {a['segments']} 段。净收益账本日归于最近一次已经执行的调仓信号。分别按各起点自身或五起点合计净收益的正贡献排序，删除贡献最大的 1、3、5 段。两侧删去相同日期，Rank IC 采用相同的删除名单。剔除作用于固定账本，保留原持仓路径。

{table(sensitivity)}

五起点合计贡献最大的五段

{table(cut_table)}

## 复查

- mapping_bridge_review.csv 保存接受和拒绝清单，bridged_2300_observations.csv 保存原生读数核验，coverage_coin_days.csv 保存逐币日差异。
- quarterly_paired_components.csv、leave_top_segments_out.csv 和 segment_contributions.csv 保存各项配对及区间。
- 原数据、H5、映射登记及相关基线全程只读，受保护文件大小和修改时间前后一致，新 H5 哈希已复核。
- 运行模块 scripts.replay_cmc50_oi_month_boundary 复跑，运行模块 scripts.report_cmc50_oi_month_boundary 生成报告。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    main()
