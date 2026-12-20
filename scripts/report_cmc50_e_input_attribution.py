"""Generate the E substitution report and summarize the common FTM exit check."""
from pathlib import Path
import json

import pandas as pd

from scripts.report_cmc50_research_h5_replay import table

OUT=Path('outputs/cmc100_h5_e_attribution')


def main():
    quarter=pd.read_csv(OUT/'quarterly_substitutions.csv')
    base=pd.read_csv(OUT/'input_differences.csv')
    anchor=pd.read_csv(OUT/'five_anchor_differences.csv')
    samples=pd.read_csv(OUT/'training_sample_differences.csv')
    audits=json.loads((OUT/'final_audit.json').read_text())
    timeline=pd.read_csv(OUT/'state_inputs_daily.csv',parse_dates=['date'])
    assert len(anchor)==15 and len(quarter)==77
    names={'daily':'日线特征','funding':'日资金费特征','label_values':'标签值','sample':'训练样本与样本内标签排名',
           'state_weights':'状态权重','weights_only':'只替换状态权重'}
    summaries=[]
    for key,name in names.items():
        q=quarter[quarter.step.eq(key)]
        changed=q[q.step_score_changed.gt(0)|q.step_score_mask_diff.gt(0)]
        first=changed.iloc[0] if len(changed) else None
        summaries.append({'替换项':name,'首次分叉季度':first.quarter if first is not None else '无',
            '首个评分日':first.first_score_difference if first is not None else '—',
            '首次分叉评分变动格':first.step_score_changed if first is not None else 0,
            '有差异季度数':len(changed),'全期最大分数差':q.step_score_max_abs.max()})
    first_table=pd.DataFrame(summaries)
    first_quarter=quarter[(quarter.step.ne('old'))&(quarter.step_score_changed.gt(0)|quarter.step_score_mask_diff.gt(0))]
    first_quarter=first_quarter.iloc[0] if len(first_quarter) else None
    first_text=(f"最早分叉为 **{first_quarter.quarter}**，首个受影响评分日为 **{first_quarter.first_score_difference}**，"
                f"该步替换的是**{names[first_quarter.step]}**。该季变动 {int(first_quarter.step_score_changed):,} 个 E 分数，训练样本数仍为 {int(first_quarter.train_rows):,}。") if first_quarter is not None else '各步评分均一致。'
    first_train=timeline[timeline.date.between('2024-01-01','2024-03-26')]
    old_new=int(first_train.old_state.ne(first_train.h5_state).sum())
    shared_new=int(first_train.shared_open_mask_state.ne(first_train.h5_state).sum())
    observed=audits['independent_h5_e_match']
    archive=audits['old_overlay_vs_archived']
    samples_unique=samples[['signal_date','symbol','old_train','h5_train']].drop_duplicates()
    samples_unique.to_csv(OUT/'unique_training_sample_differences.csv',index=False)
    sample_summary=samples_unique.groupby('symbol').size().rename('不同币日数').reset_index().rename(columns={'symbol':'币种'})
    f=[]
    for offset in range(5):
        d=pd.read_csv(OUT/f'offset{offset}_daily.csv',header=[0,1,2],index_col=0,parse_dates=True)
        for arm in ('E','A2+E','High dispersion A2+E'):
            for variant in ('old','h5'):
                positions=d[arm,variant,'ftm_qty']
                current=positions.loc['2025-01-06':'2025-01-09']
                assert current.notna().all() and current.eq(0).all()
                f.append(dict(offset=offset,arm=arm,variant=variant,
                    qty_2025_01_05=positions.loc['2025-01-05'],
                    qty_after_settlement=positions.loc['2025-01-06'],
                    qty_on_delisting_day=positions.loc['2025-01-07'],
                    settlement_day_portfolio_net_bp=d.at[pd.Timestamp('2025-01-06'),(arm,variant,'net_bp')],
                    delisting_day_portfolio_net_bp=d.at[pd.Timestamp('2025-01-07'),(arm,variant,'net_bp')]))
    pd.DataFrame(f).to_csv(OUT/'ftm_common_settlement_check.csv',index=False)
    a=anchor[['offset','arm','net_old_bp','net_h5_bp','net_delta_bp','ic_old','ic_h5','ic_delta','score_changed']].copy()
    a.columns=['起点','策略','旧输入净收益','H5 输入净收益','净收益差','旧输入 Rank IC','H5 输入 Rank IC','IC 差','调仓日分数变动格']
    report=f"""# CMC50 E 重训差异归因

{first_text}

本轮比较现有旧库与新 H5，固定已校验的 CMC50 成分特征投影、恢复的训练配置、每季的特征顺序和选定字段、五日标签、六个日历日的标签成熟间隔、stump40 与叠加权重。旧库文件哈希与最初冻结账本的旧库哈希不同，因此同时保留了对归档分数的校验。H5 全量替换后的 E 分数与上轮独立重训比较，共同分数格 {observed['common']:,}，差异格 {observed['changed']:,}，最大差 {observed['max_abs']:.9g}。旧输入重训的 A2+E 与归档分数的最大差为 {archive['max_abs']:.3g}，缺失掩码差为 {archive['mask_diff']}。

## 逐项替换

从旧输入开始，依次替换模型日线字段、日资金费、双方共同存在的标签值、训练样本、状态权重。标签值一步保留旧样本与旧侧独有标签，下一步才应用新样本及其截面标签排名。状态权重一步固定前一步训练样本，再切换市场状态。附加的只替换状态权重实验从原旧输入出发。

{table(first_table)}

首个训练窗 2024-01-01 至 2024-03-26 有 **{old_new}** 个日期的市场状态不同。以两库共同有值的开盘格裁剪旧开盘面板后，与 H5 的状态差为 **{shared_new}** 个日期。状态按全开盘面板的截面中位数及滚动趋势、波动率计算，因此非交易成分及缺失格也会改变状态归类和训练权重。H5 日线目录缺少旧市场轴上的 EIGENUSDT、FTTUSDT、HNTUSDT 和 RAYUSDT。两库共同覆盖的开盘值逐值一致。

共同有效开盘价格产生的原始标签逐值一致。新增 H5 口径少了 MATIC 的 4 个币日标签和 FTM 的 6 个币日标签。日资金费有 1 个有效原值变化，但逐季替换未改变模型分数。逐季训练矩阵、标签排名、样本、权重及评分差异见 quarterly_substitutions.csv。原始样本差异按不同币日去重后归集如下。

{table(sample_summary)}

## 五起点对照

下表两侧共用 H5 执行价格、资金费、质量面板和评价标签。A2 分数、高分化状态、叠加权重和调仓日历也相同。三组只切换 E 训练输入。净收益为扣除手续费、滑点和资金费后的日均 bp，Rank IC 在共同可评分调仓日配对。

FTMUSDT 两侧统一在 2025-01-06 按 **0.7702** 显式终止结算，该价格为现有下市记录的末日收盘代理价。2025-01-07 起屏蔽开盘和目标权重。30 个策略侧与起点组合在结算日结束后和下市日的 FTM 持仓均为零。逐项替换保留各数据源原生训练开盘与标签，以识别历史训练差异；此处的统一结算应用于比较账本及评价标签。

{table(a)}

## 复核

- 报告数据来自 quarterly_substitutions.csv、five_anchor_differences.csv、state_inputs_daily.csv。
- 原始字段比较见 input_differences.csv。FTM 实际重放持仓见 ftm_common_settlement_check.csv。
- 日线、资金费和扩展投影均只读访问，受保护文件的大小和修改时间前后一致。快照、投影及配置哈希已核对。
- 执行命令为 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./.venv/bin/python -m scripts.attribute_cmc50_e_inputs`。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    main()
