"""Report the OI coverage, refit and feature bridge."""
from pathlib import Path
import json

import pandas as pd

from scripts.report_cmc50_research_h5_replay import table
from scripts.evaluate_cmc50_cross_venue_e import identity_grid

OUT=Path('outputs/cmc50_oi_growth_deep_dive')
TITLES={'coverage':'交易覆盖变化','matched_refit':'同覆盖重训','oi_feature':'新增 OI 特征','total':'相对原 A2+E 总增量'}


def compact(x, group):
    entries=x.copy()
    entries['区间']=entries.apply(lambda r:f"{r.delta:+.5f} [{r.low90:+.5f}, {r.high90:+.5f}]",axis=1)
    return entries.pivot(index=group,columns='component',values='区间').reindex(columns=TITLES).rename(columns=TITLES).reset_index()


def main():
    audit=json.loads((OUT/'audit.json').read_text())
    assert audit['full_baseline_replayed_and_compared'] and audit['protected_stats_unchanged']
    cover=pd.read_csv(OUT/'oi_coin_day_coverage.csv')
    quarter=pd.read_csv(OUT/'quarterly_paired_components.csv')
    stress=pd.read_csv(OUT/'leave_top_segments_out.csv')
    segment=pd.read_csv(OUT/'segments.csv')
    filtered=cover.loc[cover.first_loss.ne('kept')]
    groups=['day_23_pair','lag_23_pair','mapping_7d','breadth','kept']
    coverage=cover.groupby(['quarter','first_loss']).size().unstack(fill_value=0).reindex(columns=groups,fill_value=0)
    coverage['eligible']=coverage.sum(axis=1)
    waterfall=coverage.reset_index()
    venue_detail=[]
    for venue,col in [('Binance','binance'),('Bybit','bybit')]:
        for lag,p in [('当日',''),('七日前','lag_')]:
            a=f'{col}_{p}day_observations'
            b=f'{col}_{p}has_23_raw'
            no=cover[a].eq(0)
            timing=cover[a].gt(0)&cover[b].eq(0)
            venue_detail.append(dict(交易所=venue,端点=lag,无可见正OI币日=int(no.sum()),
                                    有其他时点但缺23点币日=int(timing.sum())))
    priority=filtered.groupby(['symbol','first_loss']).size().unstack(fill_value=0)
    priority=priority.reindex(columns=groups[:-1],fill_value=0)
    priority['合计']=priority.sum(axis=1)
    priority=priority.sort_values('合计',ascending=False).head(12).reset_index()
    stages=quarter[quarter.quarter.eq('all')]
    net=compact(stages[stages.metric.eq('net_bp')],'offset')
    ic=compact(stages[stages.metric.eq('rank_ic')],'offset')
    diag=stages[stages.metric.eq('net_bp')].groupby('component').delta.agg(['min','max'])
    top=stress[stress.metric.eq('net_bp')&stress.component.isin(['total','oi_feature'])].copy()
    top['positive']=top.delta.gt(1e-9)
    top['lower_positive']=top.low90.gt(1e-9)
    top['upper_negative']=top.high90.lt(-1e-9)
    px=top.groupby(['component','scenario'],as_index=False).agg(
        min_bp=('delta','min'),max_bp=('delta','max'),positive_offsets=('positive','sum'),
        positive_90_intervals=('lower_positive','sum'),negative_90_intervals=('upper_negative','sum'))
    meta=pd.DataFrame(venue_detail)
    clock_mapping=pd.DataFrame([
        {'诊断':'当日两所原生 23:00 均有值，Bybit 已映射的读数缺失',
         '币日':int((cover.binance_has_23_raw.eq(1)&cover.bybit_has_23_raw.eq(1)&~cover.bybit_23_mapped).sum())},
        {'诊断':'七日前两所原生 23:00 均有值，Bybit 已映射的读数缺失',
         '币日':int((cover.binance_lag_has_23_raw.eq(1)&cover.bybit_lag_has_23_raw.eq(1)&~cover.bybit_lag_23_mapped).sum())},
        {'诊断':'两个端点均有已映射的 23:00 读数，七日内合约 ID 不连续',
         '币日':int(cover.first_loss.eq('mapping_7d').sum())},
        {'诊断':'原生两所 23:00 均有值且满足连续映射，未达到当天 10 币门槛',
         '币日':int(cover.first_loss.eq('breadth').sum())},
    ])
    reject=cover.loc[cover.first_loss.eq('mapping_7d')].copy()
    days=pd.to_datetime(reject.date)
    lookup=identity_grid(pd.date_range(days.min()-pd.Timedelta(days=7),days.max()),
                         sorted(reject.symbol.unique()))
    boundary=[]
    for row in reject.itertuples(index=False):
        anchor=pd.Timestamp(row.date)
        span=lookup.loc[anchor-pd.Timedelta(days=7):anchor,row.symbol]
        absent=span[span.isna()].index
        boundary.append(dict(signal_date=row.date,symbol=row.symbol,same_endpoint_contract=row.same_endpoint_contract,
            absent_mapping_days='|'.join(str(q.date()) for q in absent),
            only_month_first_day_missing=len(absent)==1 and absent[0].day==1))
    boundary=pd.DataFrame(boundary)
    boundary.to_csv(OUT/'mapping_boundary_audit.csv',index=False)
    month_cause=int(boundary.only_month_first_day_missing.sum())
    first=cover[pd.to_datetime(cover.date).dt.day.eq(1)]
    raw_month_first=int((first.first_loss.eq('day_23_pair')&first.binance_has_23_raw.eq(1)&first.bybit_has_23_raw.eq(1)).sum())
    report=f"""# CMC50 OI 增速差深度归因

本轮仅检查 Binance–Bybit OI 增速差。窗口为 2024Q2 至 2026Q4，末日 2026-11-30。沿用冻结 A2、stump40、各季度的历史特征顺序、叠加权重及五个调仓起点。补跑全覆盖原 A2+E，逐日净收益和 Rank IC 与第六阶段已对齐账本一致。本阶段三条 OI 账本沿用第七阶段原有输出。

## 结论口径

总增量逐日拆为三项，交易覆盖变化等于原分数裁剪后减全覆盖，同覆盖重训等于裁剪样本重训减裁剪分数，新增 OI 等于加字段后减同覆盖重训。五个起点的日均扣成本净收益分解范围如下。

{table(diag.reset_index())}

四条账本使用统一的 Binance 执行行情及资金费、手续费和滑点。FTM 统一在 2025-01-06 以 0.7702 的末日收盘代理价结算。Rank IC 使用四条策略都可评分的调仓日期；覆盖项允许各策略用自身覆盖截面计算 IC，因此包含选币范围对 IC 的影响。净收益按逐日账本日期配对，三项相加精确对账总增量。

## 哪些币日被筛掉

从历史 CMC50 可交易币日出发。先要求当日两所 23:00 UTC 的正 OI 且当日截止可见，再要求七日前两所对应时点，然后要求 Bybit 合约 ID 在八个日历日连续相同，最后要求当日至少 10 个币。漏斗按首次失败归因，Bybit 的已映射 23:00 槽缺失也可能由映射不可用造成。逐币日表另有原生候选合同的正 OI 到达数、原生 23:00 标记、两个端点的映射标记和连续映射标记，方便区分这些原因。原生候选诊断不放开已确认映射约束。

{table(waterfall)}

各所原生候选数据缺口分开统计。同一币日可在多个端点出现。

{table(meta)}

原生读数与已映射读数的对应关系

{table(clock_mapping)}

七日连续映射这一步的 {len(boundary):,} 条失败中，{month_cause:,} 条仅缺每月 1 日的中间映射，两端均有读数且合约 ID 一致。另有 {raw_month_first:,} 条每月 1 日币日两所原生 23:00 均有读数，却未通过当日映射配对。快照映射采用左闭右开区间，旧段截至每月 1 日零点，下一段从每月 2 日生效。这在月初留下人为覆盖断点，七日要求再将断点传导到月初后续日期。逐币日映射断点见 mapping_boundary_audit.csv。本次账本仍用原覆盖规则，保留这部分覆盖变化供归因。

缺口最多的币种。完整清单见 coverage_loss_by_coin.csv。

{table(priority)}

## 五起点配对增量

净收益为 bp/日。括号内为 90% 区间。

{table(net)}

Rank IC 配对增量和 90% 区间。

{table(ic)}

各季度的原始指标均值、配对增量和区间见 quarterly_paired_components.csv。对每条逐日配对序列做 4,000 次循环区块抽样。净收益块长 10 个账本日，IC 块长 2 个调仓信号。有不同日期维度，两类指标各自在自身日期季度统计。

## 剔除贡献最大的行情段

将有至少 10 个有效 OI 名额的连续信号日期定义为一个活跃段；连续不足 10 个的日期也各自成段。共 {len(segment)} 段。账本日归于最近一次次日开盘执行的调仓批次，信号 IC 则直接按信号日归段。对每个比较按逐段累计净收益增量排序，分别按各起点自身和五起点汇总，剔除正贡献最大的 1、3、5 段。对 Rank IC 使用同一删除名单。使用原历区块抽样后再施加剔除掩码。

以下聚焦总增量及新增字段边际增量。正区间统计 90% 区间下界大于 1e-9 bp/日的起点数。正负起点也使用 1e-9 bp/日作为舍入容差。

{table(px)}

这些剔除结果衡量收益贡献集中度，使用事后贡献排名。报告中的剔除是对固定回放账本做相同日期的配对删除，保留原持仓路径。

## 复核

原数据、H5、冻结配置及关键产物全程只读。校验了原 H5 的 SHA-256、全覆盖账户与第六阶段历史输出、OI 资格掩码与第七阶段结果，以及逐日三项相加。各文件均位于本报告目录。

复跑模块为 scripts.audit_cmc50_oi_growth。使用 scripts.report_cmc50_oi_growth 重建本报告。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    main()
