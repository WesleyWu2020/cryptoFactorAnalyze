"""Reconcile the phase-three receipts against the frozen audit."""
from pathlib import Path
import pandas as pd

OUT = Path('outputs/cmc100_p0_backfill')
AUDIT = Path('outputs/cmc100_dual_venue_audit')
KEYS = ['venue','dataset','symbol','date']
GROUPS = ['venue','dataset','group']


def scope(f):
    return f[(f.venue.eq('Binance') & (
        f.dataset.eq('perp_5m') & f.group.eq('CMC50') |
        f.dataset.isin(['metrics_5m','premium_5m']) & f.group.eq('CMC100新增')
    )) | (f.venue.eq('Bybit') & f.dataset.isin(['funding','perp_1d','oi_1h','ratio_1d']))].copy()


def main():
    original = scope(pd.read_csv(AUDIT/'gaps.csv'))
    unresolved = pd.read_csv(OUT/'unconfirmed_mapping_gaps.csv',usecols=KEYS)
    parts = [pd.read_csv(p,dtype={'error':'string'}) for p in sorted((OUT/'receipts').glob('*/*.csv'))]
    receipts = pd.concat(parts,ignore_index=True).reindex(columns=KEYS+['new_slots','union_slots','error'])
    x = original.merge(receipts,on=KEYS,how='left',indicator='receipt',validate='one_to_one')
    x = x.merge(unresolved.assign(excluded=True),on=KEYS,how='left',validate='one_to_one')
    x['expected'] = x.observed_slots+x.missing_slots
    x['attempted'] = x.receipt.eq('both')
    x['excluded'] = x.excluded.eq(True)
    received = x.union_slots.fillna(x.new_slots).fillna(0)
    x['verified_slots'] = x[['observed_slots']].assign(received=received).max(axis=1).clip(upper=x.expected)
    x['remaining_slots'] = (x.expected-x.verified_slots).astype(int)
    x['status'] = 'unattempted'
    x.loc[x.attempted,'status'] = 'source_gap_or_invalid'
    x.loc[x.excluded,'status'] = 'mapping_or_interval_unconfirmed'
    x.loc[x.remaining_slots.eq(0),'status'] = 'complete'
    x.to_csv(OUT/'backfill_results.csv',index=False)
    x[x.remaining_slots.gt(0)].to_csv(OUT/'remaining_gaps.csv',index=False)
    baseline = scope(pd.read_csv(AUDIT/'coverage_by_symbol_month.csv'))
    expected = baseline.groupby(GROUPS).expected_slots.sum()
    month_keys = ['month']+GROUPS
    monthly = baseline.groupby(month_keys).agg(expected_slots=('expected_slots','sum'),
                                                before_missing=('missing_slots','sum'))
    monthly = monthly.join(x.groupby(month_keys).remaining_slots.sum()).fillna(0).reset_index()
    monthly['before_coverage_pct'] = 100*(1-monthly.before_missing/monthly.expected_slots)
    monthly['after_coverage_pct'] = 100*(1-monthly.remaining_slots/monthly.expected_slots)
    monthly.to_csv(OUT/'coverage_by_month.csv',index=False)
    totals = x.groupby(GROUPS).agg(before_missing=('missing_slots','sum'),remaining_slots=('remaining_slots','sum'),
        gap_days=('date','size'),attempted_days=('attempted','sum'),held_days=('excluded','sum')).join(expected).reset_index()
    totals['pending_days'] = totals.gap_days-totals.attempted_days-totals.held_days
    for state,col in [('before','before_missing'),('after','remaining_slots')]:
        totals[f'{state}_coverage_pct'] = (100*(1-totals[col]/totals.expected_slots)).round(4)
    assert totals.remaining_slots.le(totals.before_missing).all()
    totals.to_csv(OUT/'coverage.csv',index=False)
    display = totals[['venue','dataset','group','before_coverage_pct','after_coverage_pct','remaining_slots','pending_days']]
    table = ['| 交易所 | 数据集 | 分组 | 回补前 % | 回补后 % | 剩余槽位 | 待执行币日 |','|---|---|---|---:|---:|---:|---:|']
    table += ['| '+' | '.join(map(str,row))+' |' for row in display.to_numpy()]
    intro = """# CMC100 第三阶段 P0 回补

范围沿用第一阶段的历史成分和 UTC 截止日 2026-12-16。下载数据写入 data/cmc100_p0_backfill。原文件以只读方式访问。

## 样本校验

BTCUSDT 2026-10-04 Binance 永续 5 分钟包含 288 根有效 K 线，聚合 OHLC 与原日线一致。1INCHUSDT 2024-01-02 Binance Metrics 和 Premium Index 各通过 288 个槽位。Bybit BTCUSDT 2024-01-15 的资金费、日线、小时 OI 和日多空账户比分别得到 3、1、24 和 1 条，与本地历史记录逐值核对一致。

## 覆盖率

"""
    notes = """

## 口径与验证

- Binance 档案验证 SHA-256。永续 5 分钟检查时间格和价格范围。当天满 288 根且有参考日线时核对 OHLC。Premium 依次使用月归档、日归档和 REST。Metrics 使用每日档案。
- 资金费按有结算记录的币日衡量。Bybit 回补限于可定位到已匹配合约的完整 UTC 日。OI Value 缺失保留原状。
- Binance 残缺币日覆盖取原、新两套槽位计数的较大值。互补的残缺分区可能被低估。
- Bybit 日账户多空比按显式历史起止时间补查，查询参数见 [Bybit API 文档](https://bybit-exchange.github.io/docs/v5/market/long-short-ratio)。
- 剩余缺口按映射或区间待核、已尝试但源端缺失或校验失败、尚未尝试区分。回补失败理由保留在 CSV。
- 复跑模块 scripts.backfill_cmc100_p0。加 --sample 可单独复跑样本。运行 scripts.report_cmc100_p0_backfill 重算覆盖。
"""
    remaining = x[x.remaining_slots.gt(0)]
    assert remaining.remaining_slots.sum() == totals.remaining_slots.sum() == monthly.remaining_slots.sum()
    breakdown = remaining.groupby('status').size()
    breakdown_rows = [
        f"- 映射或合约窗口剔除 {breakdown.get('mapping_or_interval_unconfirmed',0):,} 条币日记录。",
        f"- 已尝试且仍有缺口 {breakdown.get('source_gap_or_invalid',0):,} 条币日记录。",
        f"- 尚未执行 {breakdown.get('unattempted',0):,} 条币日记录。",
    ]
    (OUT/'report.md').write_text(intro+'\n'.join(table)+notes+'\n## 剩余缺口\n\n'+'\n'.join(breakdown_rows)+'\n')
    print(display.to_string(index=False))

if __name__=='__main__':
    main()
