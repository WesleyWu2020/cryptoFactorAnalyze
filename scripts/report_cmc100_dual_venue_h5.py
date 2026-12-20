import json
from pathlib import Path

import pandas as pd

out=Path('outputs/cmc100_h5_snapshot')
manifest=json.loads((out/'manifest.json').read_text())
sample=json.loads((out/'sample_validation.json').read_text())
coverage=pd.read_csv(out/'coverage.csv')
gaps=pd.read_csv(out/'remaining_gaps.csv')
assert gaps.missing_slots.sum()==(coverage.expected_slots-coverage.observed_slots).sum()
assert not gaps.duplicated(['venue','dataset','symbol','date']).any()
prior=pd.read_csv('outputs/cmc100_p0_backfill/coverage_by_month.csv')
prior['venue']=prior.venue.str.lower()
keys=['month','venue','dataset','group']
check=coverage.merge(prior,on=keys,validate='one_to_one',suffixes=('','_phase3'))
check['denominator_delta_vs_phase3']=check.expected_slots-check.expected_slots_phase3
changed=check[check.denominator_delta_vs_phase3.ne(0)]
assert len(changed)==5 and changed.month.eq('2024-09').all() and changed.group.eq('CMC50').all()
check['snapshot_missing']=check.expected_slots-check.observed_slots
check['missing_delta_vs_phase3']=check.snapshot_missing-check.remaining_slots
check.to_csv(out/'reconciliation_vs_phase3.csv',index=False)
totals=coverage.groupby(['venue','dataset','group'])[['expected_slots','observed_slots']].sum()
table=(100*totals.observed_slots/totals.expected_slots).unstack('group').reindex(columns=['CMC50','CMC100新增']).round(4).reset_index()
text=['| 交易所 | 数据集 | 原 CMC50 % | 当期新增 % |','|---|---|---:|---:|']
for row in table.to_numpy():
    text.append('| '+' | '.join(map(str,row))+' |')
counts=pd.DataFrame(manifest['datasets']).groupby('venue').rows.agg(['size','sum'])
notes=f"""# CMC100 Binance–Bybit H5 快照校验

独立快照为 {manifest['h5']}。文件大小 {manifest['bytes']/1024**3:.2f} GiB，SHA-256 为 `{manifest['sha256']}`。共写入 {sum(counts['size']):,} 个行情分区和 {sum(counts['sum']):,} 行。历史成分、逐期映射、来源目录和质量表均保存在同一个 H5 内。

## 读写与数据核验

- 先用 {', '.join(sample['symbols'])} 做小样本，覆盖旧数据与新回补、已下市 Bybit 合约，以及 5 分钟、小时、日频和资金费事件。样本 {sample['partitions']} 个分区。BTCUSDT 2026-10-04 永续 5 分钟 288 根，末根可见时间为次日 00:00 UTC。1INCHUSDT 2024-01-02 Metrics 有 288 个槽位。EOSUSDT 已读回 Bybit 历史资金费。
- 样本截止检查以 2026-10-04 00:05 UTC 为界，只包含 00:00 开盘且已收盘的 K 线，排除了 00:05 开盘的 K 线。
- 全量逐分区写入后回读，精确比对时间戳、数值、列及来源标记。对同交易所、同数据集、同合约、同时间只保留一个有效记录。有效原数据优先，其次使用回补数据。原永续 5 分钟质量排除按各来源单独应用。资金费排除了 Binance 的插值记录。
- 记录了 {manifest['source_files']:,} 个输入文件的大小和修改时间，构建前后核对一致。H5 在校验后从临时文件原子改名。
- /meta/datasets 给出每个分区的符号、H5 key、时间范围、行数、重复和过滤统计。/meta/source_catalog 可通过 source_id 追溯各行。
- /universe/cmc50_monthly、/universe/cmc100_monthly 与 /meta/symbol_mapping 保存成分和有效区间。原始源中同名但未确认的 Bybit 序列可供审计。有效跨所样本须与 matched 映射区间相交，覆盖计算已应用此限制。
- 统一时间单位为 UTC epoch 毫秒。K 线可见时间为区间结束。Metrics、OI 和账户比沿用一个原生周期的保守延迟假设。Funding 为观测结算时间加 1 ms，Ticker 取文件日期下一 UTC 日。后两类和衍生统计的历史实际发布时间未逐条验证。/meta/availability_policy 记录此口径。
- 保留原生频率、非规则资金费时刻、预热历史和源端缺失。研究查询应过滤 available_at_ms。覆盖范围则固定至 2026-12-16 UTC，与前两阶段可比。Bybit 5 分钟 OI 只在 107 天专题窗计覆盖。
- 快照缺口从实际写入数据重新计算，共 {len(gaps):,} 条币日记录。Binance K 线有价格和时间格校验，Bybit 联合覆盖按时间戳与合约有效窗口裁剪。reconciliation_vs_phase3.csv 给出与第三阶段统计的逐月差异，2024 年 9 月 MATIC 的成分生效起止相等，本快照将其视为空区间，修正了第三阶段误计的一天分母。其余对照分母逐项相等。缺口数变化也可由重新校验、同时间合并或分段匹配产生。

- Bybit 永续 5 分钟、现货 5 分钟和 Premium Index 的研究字段仍待入库，目标数据集状态可查第一阶段 unavailable_local_datasets.csv。
## 全期覆盖

"""
notes+='\n'.join(text)+'\n\n'
notes+='重建命令为 `./.venv/bin/python -m scripts.build_cmc100_dual_venue_h5`。同名快照已存在时脚本拒绝覆盖。使用 `pd.read_hdf(path, "/meta/datasets")` 获取行情键。\n'
(out/'validation_report.md').write_text(notes)
print(table.to_string(index=False))
print('phase3 difference',check.groupby(['venue','dataset']).missing_delta_vs_phase3.sum().to_dict())
