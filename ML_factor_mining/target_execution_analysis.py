"""Read-only accounting analysis of the preregistered target/execution run."""
from __future__ import annotations

import argparse
from html import escape
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.metrics import _daily_ic
from portfolio.fixed_artifacts import TABLES
from portfolio.improvement import common_universe
from portfolio.main_improvement import price_attribution
from portfolio.main_walkforward import file_hash, read_panel
from .artifacts import _json_safe, write_json
from .comparison import PERIODS, markdown_table
from .config import Config
from .targets import build_targets
from .target_execution_comparison import LABELS


def analyze(out):
    out = Path(out).resolve()
    if json.loads((out / 'state.json').read_text())['status'] != 'complete':
        raise ValueError('a passed completed run is required')
    experiment = json.loads((out / 'experiment.json').read_text())
    source = Path(experiment['source_run'])
    original = json.loads((source / 'experiment.json').read_text())
    panel = read_panel(load_strategy_config(original['strategy_config']), source / 'inputs/panel')
    metrics = pd.read_csv(out / 'metrics.csv')
    rows, coin_rows, exposures, returns = [], [], [], {}
    curves = pd.read_csv(out / 'net_equity.csv', index_col='date', parse_dates=True)
    for mode in LABELS:
        account = {key: pd.read_parquet(out / mode / 'all_costs' / f'{key}.parquet') for key in TABLES}
        ledger = account['ledger']
        returns[mode] = ledger['return']
        longs, shorts, coins = price_attribution(panel, account)
        dollars = account['positions'] * account['valuation_prices']
        equity_pre_cost = ledger.equity + ledger.fee + ledger.slippage
        gross = dollars.abs().sum(axis=1) / equity_pre_cost
        signed_net = dollars.sum(axis=1) / equity_pre_cost
        single = dollars.abs().max(axis=1) / equity_pre_cost
        for period, (start, end) in PERIODS.items():
            part = ledger.loc[start:end]
            loc = ledger.index.get_loc(part.index[0])
            before = ledger.equity.iloc[loc-1] if loc else panel.profile.initial_equity
            row = {'mode': mode, 'period': period,
                'long_pp': float(longs.loc[start:end].sum().sum() / before * 100),
                'short_pp': float(shorts.loc[start:end].sum().sum() / before * 100),
                'funding_pp': float(part.funding_cashflow.sum() / before * 100),
                'fee_pp': float(-part.fee.sum() / before * 100),
                'slippage_pp': float(-part.slippage.sum() / before * 100),
                'net_pp': float((part.equity.iloc[-1] / before - 1) * 100)}
            np.testing.assert_allclose(sum(row[k] for k in ('long_pp','short_pp','funding_pp','fee_pp','slippage_pp')),
                                       row['net_pp'], rtol=0, atol=1e-8)
            per_coin = coins.loc[start:end].sum() / before * 100
            np.testing.assert_allclose(per_coin.sum(), row['net_pp'], rtol=0, atol=1e-8)
            rows.append(row)
            coin_rows += [{'mode': mode, 'period': period, 'instrument': name, 'net_pp': float(value)}
                          for name, value in per_coin.items()]
            exposures.append({'mode': mode, 'period': period, 'mean_actual_gross': float(gross.loc[start:end].mean()),
                'max_actual_gross': float(gross.loc[start:end].max()),
                'max_abs_actual_net': float(signed_net.loc[start:end].abs().max()),
                'max_actual_single': float(single.loc[start:end].max()),
                'cash_fraction': float(gross.loc[start:end].lt(1e-12).mean()),
                'best_coin': per_coin.idxmax(), 'best_coin_pp': float(per_coin.max()),
                'other_coins_pp': float(per_coin.sum()-per_coin.max())})
    attribution = pd.DataFrame(rows)
    exposure = pd.DataFrame(exposures)
    attribution.to_csv(out / 'attribution.csv', index=False)
    pd.DataFrame(coin_rows).to_csv(out / 'coin_attribution.csv', index=False)
    exposure.to_csv(out / 'exposure.csv', index=False)
    policies = pd.read_csv(out / 'policy_decisions.csv', parse_dates=['date'])
    policies['year'] = policies.date.dt.year
    policies.groupby(['mode','year','reason']).size().rename('count').reset_index().to_csv(out / 'policy_reason_counts.csv', index=False)
    decisions = pd.read_csv(out / 'quarter_decisions.csv')
    # Horizon-matched IC is supplementary. Standard metrics retain common 1d IC.
    raw = {h: build_targets(panel.opens, common_universe(panel), Config(holding_days=h)).raw_return.unstack('instrument')
           for h in (1,3,5)}
    ic_rows = []
    for mode in LABELS:
        score = pd.read_parquet(out / mode / 'scores.parquet').reindex_like(panel.opens)
        parent_mode = {'execution':'original','combined':'target','rank_horizon_execution':'rank_horizon'}.get(mode, mode)
        h_by_quarter = decisions.loc[decisions['mode'].eq(parent_mode)].set_index('quarter').horizon.to_dict()
        parts = []
        for quarter, part in score.groupby(score.index.to_period('Q')):
            h = int(h_by_quarter.get(str(quarter), 1))
            ic = _daily_ic(part, raw[h].reindex_like(part)).set_index('date')
            ic['horizon'] = h
            parts.append(ic)
        daily = pd.concat(parts)
        for period, (start,end) in PERIODS.items():
            signals = daily.loc[pd.Timestamp(start)-pd.Timedelta(days=1):pd.Timestamp(end)-pd.Timedelta(days=2)]
            ic_rows.append({'mode': mode, 'period': period, 'horizon_matched_rank_ic': float(signals.rank_ic.mean())})
    pd.DataFrame(ic_rows).to_csv(out / 'horizon_matched_ic.csv', index=False)
    helper = source / 'diagnosis_20261003/analyze.py'
    spec = importlib.util.spec_from_file_location('target_statistics', helper)
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    inference = {}
    for period in ('2025','2026YTD','recent94'):
        start,end = PERIODS[period]
        for mode, control in [('target','original'),('execution','original'),('combined','original'),
                              ('combined','target'),('combined','expanding')]:
            inference[f'{period}:{mode}_minus_{control}'] = stats.mean_inference((returns[mode]-returns[control]).loc[start:end], lag=7)
    write_json(out / 'inference.json', _json_safe({'classification':'DIAGNOSTIC_ONLY','hac_lag':7,
        'multiplicity_adjusted':False,'helper_sha256':file_hash(helper),'statistics':inference}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    primary = ['original','target','execution','combined','rank_horizon','expanding']
    fig, axes = plt.subplots(2,2,figsize=(15,10),constrained_layout=True)
    for period, ax in zip(['2025','2026YTD'],axes[0]):
        start,end = PERIODS[period]
        for mode in primary:
            nav = curves[mode].loc[start:end]
            before = nav.iloc[0] / (1+returns[mode].loc[start:end].iloc[0])
            ax.plot(nav.index,nav/before,label=mode,linewidth=1.4)
        ax.set_title(f'{period}: all-cost NAV')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    selected = metrics.loc[metrics.period.eq('2026YTD') & metrics['mode'].isin(primary)]
    table = selected.pivot(index='mode',columns='scenario',values='total_return').reindex(primary)*100
    table.plot.bar(ax=axes[1,0],rot=25)
    axes[1,0].set_title('2026YTD: return by cost scenario (%)')
    exp = exposure.loc[exposure.period.eq('2026YTD')].set_index('mode').reindex(primary)
    axes[1,1].bar(primary,exp.mean_actual_gross*100,label='mean actual gross (%)')
    axes[1,1].bar(primary,exp.cash_fraction*100,alpha=.5,label='cash days (%)')
    axes[1,1].tick_params(axis='x',rotation=25)
    axes[1,1].legend(fontsize=8)
    axes[1,1].set_title('Exposure / cash: lower risk is not additional alpha')
    fig.savefig(out / 'target_execution_diagnosis.png',dpi=140)
    plt.close(fig)
    chunks = ['<h1>收益目标与交易层四组对照</h1>',f'<p>{escape(experiment["limitation"])}</p>',
        '<p>原方案必须复现上轮combined_sharpe；主方案combined事前固定。排名与收益幅度均用同一Ridge和历史特征名单。'
        '期限及alpha只按当季之前三个净夏普窗口选择，交易层阈值固定。收益幅度标签同时增加fit-only极端值裁剪，'
        '无法单独归因裁剪和标签。固定期限对照区分标签和频率；rank_horizon允许排名标签也选择期限。'
        '下表实际敞口按持仓估值计算，缓冲及h&gt;1会产生漂移。标准metrics.csv的RankIC仍是公共1日收益口径，'
        '按预测期限对齐的IC单列在horizon_matched_ic.csv；两者不能混用。</p>',
        '<img src="target_execution_diagnosis.png" style="width:100%;max-width:1400px">']
    markdown = ['# 收益目标与交易层四组对照','',experiment['limitation'],'']
    for period in ('2025','2026YTD','recent94'):
        net = metrics.loc[metrics.period.eq(period)&metrics.scenario.eq('all_costs'),
                          ['mode','total_return','sharpe','max_drawdown','turnover']]
        merged = net.merge(exposure.loc[exposure.period.eq(period),['mode','mean_actual_gross','cash_fraction']])
        merged[['total_return','max_drawdown','turnover','mean_actual_gross','cash_fraction']] *= 100
        chunks += [f'<h2>{period}</h2>',merged.to_html(index=False,float_format=lambda x:f'{x:.4f}')]
        markdown += [period,'',markdown_table(merged),'']
    chunks += ['<h2>季度选择（运行前有限候选）</h2>',decisions.to_html(index=False),
        '<h2>2026YTD多空及成本现金贡献（百分点，可相加）</h2>',
        attribution.loc[attribution.period.eq('2026YTD')].to_html(index=False,float_format=lambda x:f'{x:.4f}'),
        '<p>门控可能通过空仓改善净收益，不能据此声称产生新alpha。h&gt;1限额只约束新目标，'
        '保留持仓期间的实际单币/净敞口可能超出原每日限额，见exposure.csv。'
        '季度因果审计不消除名单发现及反复研究的测试集污染。HAC为未校正多重比较的诊断，'
        '2026Q4仅两次开盘边界，期末不足h天的最后持仓会提前清仓。</p>']
    html = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>收益目标与交易层对比</title>'
    html += '<style>body{font:15px system-ui;margin:28px;color:#182838}p{max-width:1250px;line-height:1.7}table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ddd;padding:7px}h2{margin-top:30px}</style>'
    (out / 'report.html').write_text(html+''.join(chunks)+'</html>',encoding='utf8')
    (out / 'assessment.md').write_text('\n'.join(markdown),encoding='utf8')
    write_json(out / 'manifest.json', {'status':'complete','artifact_hashes':{
        str(path.relative_to(out)):file_hash(path) for path in sorted(out.rglob('*'))
        if path.is_file() and path.name != 'manifest.json' and path.suffix != '.log'}})
    print('ANALYSIS COMPLETE',out,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    analyze(parser.parse_args().output)
