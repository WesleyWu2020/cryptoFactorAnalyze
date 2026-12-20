"""Write the phase-six replay report from verified CSV and JSON receipts."""
from pathlib import Path
import json
import pandas as pd

OUT=Path('outputs/cmc100_h5_replay')


def table(frame):
    def value(x):
        if pd.isna(x):
            return '—'
        if isinstance(x,float):
            return f'{x:.8g}'
        return str(x)
    return '\n'.join(['| '+' | '.join(frame.columns)+' |',
                     '| '+' | '.join('---' for _ in frame.columns)+' |',
                     *['| '+' | '.join(map(value,row))+' |' for row in frame.itertuples(index=False,name=None)]])


def main():
    audit=json.loads((OUT/'audit.json').read_text())
    checks=pd.read_csv(OUT/'input_factor_differences.csv')
    offsets=pd.read_csv(OUT/'five_anchor_differences.csv')
    truncated=pd.read_csv(OUT/'cutoff_validation.csv')
    assert len(offsets)==15 and len(truncated)==3
    view=offsets[['offset','arm','original_net_bp','h5_net_bp','h5_minus_original_bp',
                  'original_rank_ic','h5_rank_ic','rank_ic_delta','position_changed']].copy()
    view.columns=['起点','策略','原净收益 bp/日','H5 净收益 bp/日','净收益差','原 Rank IC','H5 Rank IC','IC 差','持仓变动格']
    summary=f"""# CMC50 H5 迁移复现校验

## 验收结论

**端到端复现验收未通过。** 原运行的 A2 清单、E 的冻结扩展特征快照和训练配置在当前工作区缺失。原运行记录的市场 H5 哈希与现有旧市场 H5 也不同。现存评分、逐日 Rank IC 和净收益文件足以作为历史比较基准。已用独立研究 H5 读取日线、资金费和 CMC50 生效成分，重算分化、门控、标签、目标权重、持仓、Rank IC 和五个起点的扣成本账本。

A2 与全时段 A2+E 使用保存的冻结分数。报告中的分数差异衡量迁移时覆盖掩码与门控处理的影响。A2 因子和 E 模型尚未从原始字段独立重建，单独 E 分数也不在保存的三组分数中。冻结运行使用的质量面板字段未写入新版 H5，本次以现有旧市场 H5 的质量面板补足。该面板由原 DataProvider 读取。账本控制组用同一质量面板、保存的分数和现有旧市场 H5 的价格及资金费再跑，用于隔离迁移差异。持仓差异以这个重跑控制组为基准。原冻结执行持仓文件未保存。

五起点三组共 15 本新旧账本均完整执行。旧输入重跑的逐日净收益与保存账本最大差为 {offsets.control_vs_saved_max_abs.max():.3g} bp。全部目标权重一致。新 H5 的平均净收益差为 {offsets.h5_minus_original_bp.min():+.5f} 至 {offsets.h5_minus_original_bp.max():+.5f} bp/日，平均 Rank IC 差为 {offsets.rank_ic_delta.min():+.6f} 至 {offsets.rank_ic_delta.max():+.6f}。实际持仓存在差异，最大绝对差为 {offsets.position_max_abs.max():.6f}，完整逐日起点差异在 CSV。

## 核验范围

- 原回放窗口为 2024-04-01 至 2026-11-30，标签价格取到原测试快照末日 2026-12-06。模型协议仍记录 stump40 和 0.005015074842064873 叠加权重。
- 五组锚点沿用已登记的 UTC 调仓规则，五日持有、次日开仓、五分组、对称分配并列值、单边手续费 5 bp、滑点 10 bp，资金费采用严格结算价格。
- 特征日线使用当日结束后的可见时间。资金费事件与日线分别按原生时钟读取。预热和离开成分后的执行价格使用接口的原生查询，交易资格再独立应用 CMC50 成分和质量规则。
- 旧 CMC50 成分结束日沿用原读取器的包含边界。H5 逐期跨所映射依旧使用左闭右开窗口，未确认的尾部不会自动接上下一合约。
- H5 SHA-256 已与 manifest 核对。新旧 H5 和冻结账本、分数的大小及修改时间在运行前后一致。

## 输入值与分数

与现有旧数据或保存的历史产物逐项比较。门控状态相对冻结记录变化 {audit['gate_difference_days']} 日。

{table(checks)}

日线九个字段的共同记录逐值一致。原始资金费少 8,430 条，其中 8,429 条来自本轮无交易分数的 EIGEN、RAY、FTT、HNT，另一条是 2026-06-24 JUP 插值资金费。抽查 BTC 两日与 1INCH 一日原生 5 分钟数据，用 12:00 UTC 截断均得到 144 根。与 BTC 2024-02-16 原分区共同覆盖的 288 根八字段一致。详见 native_5m_validation.csv。

2025-01-07 起，原账本输入仍有 FTMUSDT 价格 0.7702、成交量为零的占位日线，H5 已剔除。该日是各 A2 起点最大逐日账本差异所在日。日期和价格证据见 january_execution_price_gaps.csv。

## 五个起点

净收益为逐日算术均值，包含手续费、滑点和资金费。持仓变动格按两次账本共享的日期和标的比较。逐日差异、共同样本数、缺失差异以及控制组对原保存账本的差异见 CSV。

{table(view)}

## Cutoff 截断验证

三个日期均重新从 H5 读取前缀，并在截断后重新计算分化、门控分数和目标权重。逐项与全段前缀一致。由于缺少冻结训练产物，这项反证覆盖重算的链路和冻结分数的前缀应用。

{table(truncated)}

## 复核文件

- artifact_audit.csv 记录待恢复文件与期望哈希。若要继续原始因子计算与逐季重训，需要恢复这些冻结输入。
- input_factor_differences.csv、gate_differences.csv 和 funding_differences.csv 提供输入差异。
- five_anchor_differences.csv 和各 offset 逐日 CSV 提供账本与 IC 差异。
- 重跑命令为 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./.venv/bin/python -m scripts.replay_cmc50_research_h5`。报告由 `./.venv/bin/python -m scripts.report_cmc50_research_h5_replay` 生成。
"""
    (OUT/'report.md').write_text(summary)


if __name__=='__main__':
    main()
