"""Report quarterly, side and episode contributions for account-ratio E."""
from pathlib import Path
import json

import pandas as pd

from scripts.report_cmc50_research_h5_replay import table

OUT=Path('outputs/cmc50_bybit_account_ratio_deep_dive')
TOL=1e-9


def report():
    audit=json.loads((OUT/'audit.json').read_text())
    assert audit['protected_stats_unchanged'] and audit['replay_ledgers_and_ic_exact_within_tolerance']
    period=pd.read_csv(OUT/'quarterly_paired.csv')
    sides=pd.read_csv(OUT/'side_attribution.csv')
    segments=pd.read_csv(OUT/'segment_contributions.csv')
    stress=pd.read_csv(OUT/'leave_top_segments_out.csv')
    focus=period[(period.offset.isin([0,2]))&(period.quarter.ne('all'))]
    order=focus[focus.metric.eq('net_bp')].sort_values(['offset','sum_delta'],ascending=[True,False])
    position=order.groupby('offset',as_index=False).head(4)
    net=period[(period.quarter.eq('all'))&period.metric.eq('net_bp')].set_index('offset')
    hints=[]
    for offset in (0,2):
        q=position[position.offset.eq(offset)].iloc[0]
        share=q.sum_delta/net.at[offset,'sum_delta']*100
        hints.append(f'起点 {offset} 最大贡献季为 **{q.quarter}**，贡献 **{q.sum_delta:+.2f} bp**，占全期配对日收益加总的 **{share:.1f}%**。')
    side=sides[(sides.offset.isin([0,2]))&(sides.quarter=='all')]
    side_q=sides[(sides.offset.isin([0,2]))&(sides.quarter.ne('all'))&sides.component.eq('net')]
    side_join=side_q.pivot(index=['offset','quarter'],columns='side',values='sum_delta').reset_index()
    assert len(side_join)==22
    primary=segments[(segments.scheme=='target_episode')&segments.offset.isin([0,2])]
    top=primary.sort_values(['offset','net_bp_sum'],ascending=[True,False]).groupby('offset').head(5)
    stress_view=stress[stress.scheme.eq('target_episode')].drop(columns='scheme')
    stress_view=stress_view[stress_view.offset.isin([0,2])]
    monthly=stress[stress.scheme.eq('calendar_month')&stress.metric.eq('net_bp')&
                    stress.offset.isin([0,2])].drop(columns=['scheme','metric'])
    pd.DataFrame(position).to_csv(OUT/'focus_quarter_contributions.csv',index=False)
    top.to_csv(OUT/'focus_top_episodes.csv',index=False)
    report=f"""# CMC50 Bybit 多空账户比深度归因

比较两条在相同修正后覆盖内训练、交易的账本。基准为同覆盖重训 A2+E，处理组仅新增 Bybit 日多空账户比。沿用上一轮的 11 个逐季模型、冻结持仓与成本协议、五个调仓起点、2025-01-06 按 0.7702 结算 FTM 的规则。使用冻结评分实际重放两条账本，分别与先前保存的逐日收益和 Rank IC 核对一致。原数据和 H5 全程只读。

## 结论

起点 0 和 2 的全期正增量主要来自空头。起点 0 的最大贡献段为 2025-02-14 至 02-28，起点 2 为 2025-05-02 至 05-06。各自剔除最大一段后，净收益增量仍为正，但 90% 区间均跨零。剔除五段后两个起点的点估计均为负。按自然月切段的敏感性检验得到同样的结论。两个起点的全期 Rank IC 增量区间均跨零。

## 全期与季度

净收益单位为 bp/日，季度贡献用当季日增量直接求和，单位 bp。信号 IC 和账本收益各自按其日期归季度。配对区间基于 4,000 次循环区块抽样，净收益块长 10 个账本日，IC 块长两个调仓信号。五个起点有大量重叠日期，区间为名义 90%。

{' '.join(hints)}

{table(period[period.quarter.eq('all')].drop(columns=['quarter','sum_delta']))}

起点 0 和 2 贡献最大的季度，含各季配对 90% 区间。

{table(position)}

## 多空两端

按实际仓位符号归属价格收益；按资金费结算时持仓归属资金费；按交易触及的多头或空头名义量拆分手续费与滑点，跨零成交分摊至两边。合约下市结算现金流归属结算时持仓一侧。所有组成先在各账本内除以上日权益，再做逐日处理减基准。费用和滑点以净收益方向列示。多空收益相加与逐日总账逐格核对。Rank IC 在完整可评分截面上计算。

{table(side.drop(columns=['quarter','n','sum_delta']))}

各季度多空端净贡献加总，单位 bp。币种、方向和成本进一步明细见各 offset 对应的季度和逐日 CSV。

{table(side_join)}

## 连续行情段与剔除检验

连续相邻的调仓信号若都使新增模型和基准的目标权重发生差异，则合并为一段；连续目标一致的信号也各自成段。用最近一次已执行的调仓批次归属每个账本日。IC 归原信号日。另按 UTC 自然月独立切段做敏感性核对。两种切法均先在完整样本内按各起点的区间累计正净收益贡献排序，再对两条固定账本删去相同日期。删段保留原仓位和资金路径。能删除的正贡献段数小于指定值时，删除全部符合条件的段。Rank IC 使用相同段名单。区间先在原日历上抽样，然后施加删除掩码。排名基于观察到的收益，删段区间用于判断集中度。

起点 0 和 2 的主要连续段

{table(top.drop(columns=['scheme']))}

起点 0 和 2 剔除最大 1、3、5 段后的净收益和 Rank IC

{table(stress_view)}

自然月切段敏感性

{table(monthly)}

## 复查

quarterly_paired.csv 保留五起点全部季度和全期指标。leave_top_segments_out.csv 保留五起点两种切段方式的净收益、Rank IC、90% 区间及删除名单。segment_contributions.csv 保留区间和多空贡献。side_attribution.csv 保留逐季四项成本收益归因。各 offset 的 daily_net、daily_ic、daily_sides 和 quarter_coin_sides CSV 保留明细。

重放运行模块 scripts.attribute_cmc50_bybit_ratio，报告运行模块 scripts.report_cmc50_bybit_ratio_attribution。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    report()
