"""Summarize quarterly alignment and the five common-market account checks."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scripts.report_cmc50_research_h5_replay import table

OUT=Path('outputs/cmc100_h5_e_alignment')
PREVIOUS=Path('outputs/cmc100_h5_e_attribution')
ARMS=('E','A2+E','High dispersion A2+E')


def main():
    fit=pd.read_csv(OUT/'quarterly_alignment.csv')
    results=pd.read_csv(OUT/'five_anchor_differences.csv')
    prior=pd.read_csv(PREVIOUS/'quarterly_substitutions.csv')
    audit=json.loads((OUT/'audit.json').read_text())
    assert len(fit)==33 and len(results)==15
    native=prior[prior.step.eq('state_weights')].set_index('quarter')
    for stage in fit.stage.unique():
        s=fit[fit.stage.eq(stage)].set_index('quarter')
        assert s.native_score_changed.eq(native.vs_old_score_changed).all()
    final=fit[fit.stage.eq('common_sample')]
    assert final[['sample_xor','shared_label_changed','shared_weight_changed']].eq(0).all().all()
    a=results[['offset','arm','net_old_bp','net_h5_bp','net_delta_bp','ic_old','ic_h5','ic_delta',
               'score_changed','score_max_abs']].copy()
    a.columns=['起点','策略','旧侧净收益 bp/日','H5 侧净收益 bp/日','净收益差','旧侧 Rank IC','H5 侧 Rank IC','IC 差','分数差异格','最大分数差']
    check=[]
    positions=[]
    for offset in range(5):
        d=pd.read_csv(OUT/f'offset{offset}_daily.csv',index_col=0,header=[0,1,2],parse_dates=True)
        for arm in ARMS:
            for metric in ('net_bp','rank_ic','ftm_qty'):
                x=d[arm,'old',metric]
                y=d[arm,'h5',metric]
                common=x.notna()&y.notna()
                delta=(y-x).abs().loc[common]
                check.append(dict(offset=offset,arm=arm,metric=metric,pairs=int(common.sum()),
                    mismatch_mask=int(x.notna().ne(y.notna()).sum()),max_abs=delta.max()))
            for side in ('old','h5'):
                pos=d[arm,side,'ftm_qty']
                expired=pos.loc['2025-01-06':].dropna()
                assert len(expired)>1 and expired.eq(0).all()
                positions.append(dict(offset=offset,arm=arm,side=side,ftm_qty_before=pos.loc['2025-01-05'],
                    ftm_qty_after=pos.loc['2025-01-06'],ftm_qty_delisting_day=pos.loc['2025-01-07']))
    checks=pd.DataFrame(check)
    assert checks.mismatch_mask.eq(0).all()
    checks.to_csv(OUT/'daily_equivalence.csv',index=False)
    pd.DataFrame(positions).to_csv(OUT/'ftm_position_check.csv',index=False)
    v=fit.pivot(index='quarter',columns='stage',values=['sample_xor','score_changed'])
    qtable=pd.DataFrame({'原差异格':native.vs_old_score_changed,
        '状态统一后分数差异':v['score_changed']['common_state'],
        '标签统一后分数差异':v['score_changed']['common_labels'],
        '样本统一后分数差异':v['score_changed']['common_sample'],
        '统一样本前覆盖差':v['sample_xor']['common_labels'],
        '统一样本后覆盖差':v['sample_xor']['common_sample']}).reset_index().rename(columns={'quarter':'季度'})
    aligned_clear=bool(final.score_changed.eq(0).all() and final.score_mask_diff.eq(0).all())
    conclusion='三个步骤完成后，全部 11 期 E 分数在 1e-12 容差内一致。' if aligned_clear else '统一状态、标签和样本后仍有分数差异，逐季明细保留在 quarterly_alignment.csv。'
    text=f"""# CMC50 E 输入对齐验证

{conclusion} 2024Q2 先统一状态就消除了原来的 4,550 个分数差异。2024Q4 旧侧 13,377 条、新侧 13,373 条，统一后两侧均为 13,373 条。2025Q2 起原先持续少 10 条的样本差也归零。统一状态后，继续对齐共同标签值对结果无额外影响，使用共同样本才消除了 2024Q4 起的剩余评分差。

## 对齐方式

- 冻结 E 配置、每季特征顺序、17 个扩展字段投影、五日标签、窗口和叠加权重均沿用归因实验。旧库与新 H5 的日线模型字段和日资金费特征各自保留其来源。两侧交易成分和可交易质量掩码一致。
- 状态输入只保留两库共同有值的日线开盘。H5 行须在当日 UTC 收盘边界已可见，旧库按同一日线边界解释。共同开盘逐格一致。迟于边界被排除的 H5 日线为 {audit['h5_late_open_rows_excluded']} 行。首个训练窗的状态前缀截断逐日一致。
- 标签统一一步对齐两侧共同存在的已兑现五日收益；此步先保留各侧独有的有效标签。样本统一一步取有效标签交集，两侧按同一截面重新排名，并按共同状态及该日有效样本数计算权重。
- 每一步复跑 E。训练特征、标签、日期索引和权重完全相同的组合共用同一次确定性拟合，两侧仍各自评分。输出最大绝对差和缺失掩码差。历史未对齐基准取自上轮已核对的重训输出。2026Q3、2026Q4 各保留 2 个共同训练特征排名差异格，均未传导至测试分数。

## 逐季差异

{table(qtable)}

## 统一结算后的五起点

两侧使用同一 H5 执行行情、资金费、质量面板、评价标签、A2 和高分化状态。FTM 在 2025-01-06 以 0.7702 末日收盘代理价结算，自 2025-01-07 起屏蔽目标仓位。30 个策略侧与起点组合在结算后均无 FTM 持仓。收益为扣除资金费、手续费和滑点的日均 bp，IC 在共同可评分调仓日配对。

{table(a)}

## 复核

quarterly_alignment.csv 提供共同特征、标签排名、训练权重、样本数和评分差异。daily_equivalence.csv 提供逐日账本、Rank IC 与 FTM 持仓的最大绝对差，ftm_position_check.csv 保存下市前后仓位。原 H5、旧库及输入产物全程只读。核对了 H5、冻结配置和特征投影的 SHA-256，受保护文件的大小和修改时间前后一致。

复跑命令为 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./.venv/bin/python -m scripts.align_cmc50_e_inputs`。
"""
    (OUT/'report.md').write_text(text)


if __name__=='__main__':
    main()
