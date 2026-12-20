"""Write the two-group month-boundary ablation report."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scripts.report_cmc50_research_h5_replay import table

OUT=Path('outputs/cmc50_cross_venue_month_boundary')
DISPLAY={'funding_spread':'资金费率差','bybit_account_ratio':'Bybit 多空账户比'}


def main():
    result=pd.read_csv(OUT/'quarterly_paired_results.csv')
    cov=pd.read_csv(OUT/'coverage_by_quarter.csv')
    daily=pd.read_csv(OUT/'coverage_by_date.csv')
    av=pd.read_csv(OUT/'bridged_availability.csv')
    cut=pd.read_csv(OUT/'cutoff_validation.csv')
    audit=json.loads((OUT/'audit.json').read_text())
    assert len(cut)==8 and cut[['mask_diff','max_abs_diff']].eq(0).all().all()
    assert audit['protected_stats_unchanged']
    assert len(result)==720 and set(result.offset)==set(range(5))
    by_source=av.groupby('source')[['raw_rows','late_rows','usable_rows']].sum().reset_index()
    by_day=daily.groupby('group').agg(old_days=('old',lambda x:x.gt(0).sum()),
                                     corrected_days=('corrected',lambda x:x.gt(0).sum())).reset_index()
    totals=cov.groupby('group')[['eligible','old','corrected','recovered']].sum().reset_index().merge(by_day,on='group')
    all_period=result[result.quarter.eq('all')].copy()
    all_period.to_csv(OUT/'five_anchor_results.csv',index=False)
    net=all_period[all_period.metric.eq('net_bp')].copy()
    net['positive']=net.delta.gt(1e-9)
    net['positive_interval']=net.low90.gt(1e-9)
    net['negative_interval']=net.high90.lt(-1e-9)
    summary=net.groupby(['group','baseline'],as_index=False).agg(
        min_bp=('delta','min'),max_bp=('delta','max'),positive_offsets=('positive','sum'),
        positive_intervals=('positive_interval','sum'),negative_intervals=('negative_interval','sum'))
    summary.to_csv(OUT/'net_increment_summary.csv',index=False)
    scores=[]
    for group in DISPLAY:
        f=pd.read_parquet(OUT/f'{group}_scores.parquet')
        x=f['A2+E matched refit']
        y=f['A2+E+source']
        assert x.notna().equals(y.notna())
        diff=(x-y).abs().to_numpy()
        scores.append(dict(group=group,compared_score_cells=int(x.count().sum()),
                           changed_score_cells=int((diff>1e-12).sum()),max_abs_score_diff=float(np.nanmax(diff,initial=0))))
    scores=pd.DataFrame(scores)
    scores.to_csv(OUT/'score_differences.csv',index=False)
    report=f"""# CMC50 资金费率差和 Bybit 多空账户比月初覆盖修正

本轮复用 OI 深度研究已经核验的 {audit['bridge_rows']:,} 条月初映射桥接。原 H5 和所有数据源以只读方式访问。修正仅作用于这两组研究特征。

## 结论

资金费率差与同覆盖重训 A2+E 的全部评分、逐日净收益及 Rank IC 一致。相对全覆盖原 A2+E 的差异来自覆盖与重训后的合并变化。Bybit 账户比相对同覆盖重训基线有两个起点正增量且名义 90% 区间在零以上，另外三个起点的增量为负且各区间跨零。账户比的新增净收益依赖调仓起点。

## 新增覆盖和时点验证

只在桥接清单列明的缺失日读取原生 Bybit 合约数据。资金费仍按同一 UTC 日已可见结算事件求和，Binance 减去 Bybit。账户比仍为 Bybit 多头账户份额除以空头份额，校验份额合法、空头份额为正、两份额之和接近 1。要求每条补入记录的 available_at 不晚于信号日次日 UTC 零点。缺值保留。旧特征有值的格子逐值保持一致。四个 cutoff 对两组分别重算前缀，八项的数值和缺失掩码一致。

{table(by_source)}

季度和全期覆盖均限定于原 CMC50 合格币日，沿用 10 币截面门槛。修正前后覆盖差异如下。

{table(totals)}

{table(cov)}

## 冻结实验和配对口径

2024Q2 至 2026Q4 共 11 季逐季前向，评分截止 2026-11-30。每季沿用冻结基础特征、stump40、六日标签成熟边界、状态权重和叠加权重。每组的新增 E 与同覆盖重训 E 使用同样训练币日、权重和交易覆盖。A2 使用同一交易覆盖。全覆盖原 A2+E 使用上轮用同一 H5 行情和结算核验的全覆盖账本，其交易覆盖保留完整。四条账本使用相同的价格、资金费、手续费和滑点，FTM 仍在 2025-01-06 按 0.7702 末日收盘代理价结算。

净收益为扣成本日均 bp，Rank IC 在四组都能评分的调仓日配对。全覆盖基准的 Rank IC 使用自身完整截面。90% 区间使用 4,000 次循环区块抽样，净收益块长 10 个账本日，Rank IC 块长两个调仓信号。五起点共享大量历史日期。季度结果按执行账本日或 IC 信号日各自归季。

## 净收益增量总览

{table(summary)}

新增字段相对同覆盖重训基线的叠加分数差异如下。

{table(scores)}

"""
    for group,title in DISPLAY.items():
        report+=f'## {title}\n\n'
        for metric,label in [('net_bp','扣成本净收益 bp/日'),('rank_ic','Rank IC')]:
            x=all_period[all_period.group.eq(group)&all_period.metric.eq(metric)].copy()
            x['配对差和90%区间']=x.apply(lambda row:f'{row.delta:+.6f} [{row.low90:+.6f}, {row.high90:+.6f}]',axis=1)
            levels=x.pivot(index='offset',columns='baseline',values='baseline_mean')
            levels['A2+E+source']=x.groupby('offset').source_mean.first()
            intervals=x.pivot(index='offset',columns='baseline',values='配对差和90%区间')
            report+=f'### {label}\n\n'+table(levels.reset_index())+'\n\n'+table(intervals.reset_index())+'\n\n'
    report+="""## 复核

coverage_coin_days.csv 保存逐币日差异，bridged_availability.csv 保存月初原生读数和可见时间，quarterly_paired_results.csv 保存逐季指标和配对区间。每个起点另有逐日收益、Rank IC 和差值表。H5 的 SHA-256 与原清单一致，保护文件大小及修改时间前后一致。

运行模块 scripts.replay_cmc50_funding_ratio_month_boundary 复跑，并运行 scripts.report_cmc50_funding_ratio_month_boundary 生成报告。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    main()
