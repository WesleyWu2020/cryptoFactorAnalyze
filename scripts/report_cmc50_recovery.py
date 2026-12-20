"""Summarize the artifact recovery, independent model replay and FTM audit."""
from pathlib import Path
import json
import pandas as pd

from scripts.report_cmc50_research_h5_replay import table

OUT=Path('outputs/cmc100_h5_recovery')


def main():
    scores=pd.read_csv(OUT/'independent_score_differences.csv')
    fits=pd.read_csv(OUT/'independent_e_fits.csv')
    returns=pd.read_csv(OUT/'independent_five_anchor_differences.csv')
    bridge=pd.read_csv(OUT/'ftm_delisting_differences.csv')
    fold=pd.read_csv(OUT/'restored_config_equivalence.csv')
    assert len(returns)==15 and len(fits)==11 and len(bridge)==15
    assert returns.status.eq('complete').all()
    assert not fold[['changed','mask_diff']].to_numpy().any()
    verify=json.loads((OUT/'restored_config_verified.json').read_text())
    assert verify['identical_to_completed_fitting_scores']
    assert bridge.single_open_bridge_residual_bp.abs().max()<1e-10
    tapes=pd.concat([pd.read_csv(p) for p in sorted((OUT/'independent_daily').glob('*_ftm.csv'))],ignore_index=True)
    assert len(tapes)==30
    tapes.to_csv(OUT/'independent_ftm_positions.csv',index=False)
    flows=returns[['offset','arm','original_net_bp','h5_net_bp','h5_minus_original_bp','original_rank_ic',
                   'h5_rank_ic','rank_ic_delta','target_changed','position_changed']].copy()
    flows.columns=['起点','策略','原净收益 bp/日','重算净收益 bp/日','净收益差','原 Rank IC','重算 Rank IC','IC 差','目标权重差异格','持仓差异格']
    train=fits[['quarter','original_train_rows','rebuilt_train_rows','original_weight_min','rebuilt_weight_min']]
    report=f"""# CMC50 冻结产物恢复和独立回放

## 恢复结果

从本地 Git 对象恢复 A2 因子清单及训练配置，两份文件与原运行 SHA256SUMS 完全一致。对象 ID、实际哈希和文件路径见 artifact_recovery.csv。也检查了工作区、附件、Codex 会话、Spotlight、Time Machine 本地快照与本地 Git 对象。原 E 扩展 H5 文件未找到与原哈希匹配的副本。

CMC100 扩展特征快照的哈希与生成清单一致，其生成代码在原 CMC50 当期成分格上保留冻结特征。已提取这部分共 17 个扩展字段，逐表回读核验。该投影与原扩展 H5 具有不同哈希。训练继续使用投影、核验过的新 H5 日线和事件、原质量面板、恢复的训练配置以及原逐季记录的特征顺序和训练边界。stump40、权重和高分化公式沿用冻结协议。2024Q2 至 2026Q4 共 11 期重新拟合 E，并在五个起点计算 A2、A2+E 和门控账本。

用恢复配置的截面标签变换重新验证打分，三组分数在 1e-12 容差内与已完成账本的打分一致。E 模型在新 H5 下的若干训练行数和状态样本权重不同，因此独立回放是迁移对照。A2 分数最大绝对差为 {scores.iloc[0].max_abs:.3g}，覆盖一致。

## 因子分数差异

{table(scores)}

## E 训练对账

{table(train)}

## 五个调仓起点

以下收益为扣除资金费、手续费和滑点后的日均净收益，以 bp/日计量。逐日结果保存在 independent_daily。

{table(flows)}

## FTMUSDT 下市日

2025-01-07，旧库保留了零成交的 0.7702 开盘占位值。H5 将这一价位留空。回放引擎对仍持有的 FTM 空头用最近可估值的 0.8281 强制清仓。逐组仓位、下单记录、价格收益、资金费、手续费和滑点均已落表。独立重算的持仓另列在 independent_ftm_positions.csv。

用同一套归档分数固定选币，只在内存中把 FTM 的该日开盘价从缺失改成 0.7702。五个起点、三组策略当天净收益均精确回到旧账本值。固定分数时，H5 下市日净收益差为 {bridge.h5_delta_bp.min():+.2f} 至 {bridge.h5_delta_bp.max():+.2f} bp。这个单价格实验隔离了下市处理。独立重训后的收益差也包含重新选币与持仓路径变化。

{table(bridge[['offset','arm','original','h5','h5_delta_bp','single_open_bridge_residual_bp']])}

## 复核

- scripts.audit_cmc50_ftm_delisting 重算固定分数的下市日归因。
- scripts.rebuild_cmc50_recovered_models 独立重算 A2、逐季训练 E 并回放。使用 --verify-recovered-config 可复核标签变换下的打分等价性。
- 新旧行情 H5 只读访问。新 H5 的 SHA-256 与快照 manifest 一致。恢复文件和派生输出均放在本报告目录下。
"""
    (OUT/'report.md').write_text(report)


if __name__=='__main__':
    main()
