"""Run the pre-registered eight offline portfolio improvement controls."""
from __future__ import annotations

import argparse
from dataclasses import replace
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd

from daily_pipeline.config import load_strategy_config
from factor_common.reporting import _chart_block, _line_chart
from portfolio.fixed_artifacts import TABLES, write_json
from portfolio.fixed_audit import compare_matrix
from portfolio.improvement import (
    allocation_jobs, choose_allocation, choose_increment, common_universe,
    evaluate_training, matched_gross_targets, selection_jobs, short_features,
    strategy_targets,
)
from portfolio.main_walkforward import file_hash, metric_block, read_panel
from portfolio.walkforward import SearchConfig, account_targets, daily_weights, quarterly_windows


LABELS = {
    'A_baseline5': 'A 七因子等权5组', 'B_selected5': 'B 增量筛选5组',
    'C_risk5': 'C 筛选+空头风控5组', 'C0_matched5': 'C0 同敞口缩放5组',
    'D_baseline10': 'D 七因子等权10组', 'E_risk10': 'E 筛选+空头风控10组',
    'F_maxsharpe5': 'F 筛选+风控+最大夏普5组', 'G_robust5': 'G 筛选+风控+收缩稳健配权5组',
    'reference_expanding': '原Expanding参考', 'reference_rolling': '原Rolling参考',
}
PERIODS = {
    'development2025': ('2025-01-01', '2025-12-31'),
    '2026H1': ('2026-01-01', '2026-06-30'),
    '2026Q3': ('2026-07-01', '2026-09-30'),
    'OOS94_exposed': ('2026-07-01', '2026-10-02'),
    '2026YTD': ('2026-01-01', '2026-10-02'),
    'full': ('2025-01-01', '2026-10-02'),
}
LIMITATION = ('DEVELOPMENT_DIAGNOSTIC：固定名单的回溯研究；2026年已被查看。'
              '季度训练边界因果正确不证明名单发现与研究设计没有测试期信息。'
              '次日open执行、末日open清仓、365天年化、零无风险利率，手续费5bps、滑点10bps并计实际资金费。'
              '风控在日线信息可用后执行，无法阻止此前已发生的跳涨。未建模盘口冲击、保证金及强平。')


def training_schedules(panel, features, config, out, fingerprint):
    schedules = {'selection': [], 'maxsharpe': [], 'robust': []}
    for window in quarterly_windows(config, 'expanding'):
        path = out / f"fit_{window['effective_date']}.json"
        if path.exists():
            fitted = json.loads(path.read_text())
            if fitted['experiment_fingerprint'] != fingerprint:
                raise ValueError(f'incompatible fit receipt: {path}')
            print(f"RESUME {window['effective_date']}", flush=True)
        else:
            print(f"SELECT {window['effective_date']} through {window['train_ledger_end']}", flush=True)
            rows = evaluate_training(panel, features, window, selection_jobs(panel.names), config.workers)
            if any(row['status'] != 'complete' for row in rows):
                raise ValueError('incomplete selection training account')
            selected = choose_increment(rows, panel.names)
            print(f"REMOVED {selected['removed']}", flush=True)
            jobs, references = allocation_jobs(panel.names, selected, window, config)
            print(f"ALLOCATE {len(jobs)} unique candidates", flush=True)
            allocations = evaluate_training(panel, features, window, jobs, config.workers)
            if any(row['status'] != 'complete' for row in allocations):
                raise ValueError('incomplete allocation training account')
            fitted = {'experiment_fingerprint': fingerprint, 'window': window, 'selection': selected,
                      'allocation_candidates': allocations, 'allocation_references': references,
                      **{kind: choose_allocation(allocations, references, kind, panel.names)
                         for kind in ('maxsharpe', 'robust')}}
            write_json(path, fitted)
        for kind in schedules:
            schedules[kind].append({**window, **{k:v for k,v in fitted[kind].items() if k != 'candidates'}})
    write_json(out/'schedules.json', schedules)
    return schedules


def make_strategies(panel, features, schedules):
    eq = pd.DataFrame(1/len(panel.names), index=panel.opens.index, columns=panel.names)
    selected = daily_weights(panel, schedules['selection'])
    allocations = {k: daily_weights(panel, schedules[k]) for k in ('maxsharpe','robust')}
    definitions = {
        'A_baseline5': (eq, 5, False), 'B_selected5': (selected,5,False),
        'C_risk5': (selected,5,True), 'D_baseline10': (eq,10,False),
        'E_risk10': (selected,10,True), 'F_maxsharpe5': (allocations['maxsharpe'],5,True),
        'G_robust5': (allocations['robust'],5,True),
    }
    results = {}
    for mode, (weights, groups, risk) in definitions.items():
        target, diagnostics, _ = strategy_targets(panel, weights, groups, features if risk else None)
        results[mode] = {'weights': weights, 'targets': target, 'diagnostics': diagnostics}
    results['C0_matched5'] = {'weights': selected,
        'targets': matched_gross_targets(results['B_selected5']['targets'], results['C_risk5']['targets']),
        'diagnostics': results['B_selected5']['diagnostics']}
    np.testing.assert_allclose(results['C0_matched5']['targets'].abs().sum(axis=1),
                               results['C_risk5']['targets'].abs().sum(axis=1), atol=1e-12, rtol=0)
    for mode, result in results.items():
        t = result['targets']
        np.testing.assert_allclose(t.sum(axis=1), 0, atol=1e-12, rtol=0)
        assert (t.abs().sum(axis=1) <= .5+1e-12).all()
        assert (t.abs().max(axis=1) <= (.03 if mode in ('C_risk5','E_risk10','F_maxsharpe5','G_robust5') else .05)+1e-12).all()
    return {mode: results[mode] for mode in LABELS if mode in results}


def price_attribution(panel, account):
    positions, valuations = account['positions'], account['valuation_prices']
    before = positions.shift(1).fillna(0)
    opens = panel.opens.reindex(index=positions.index, columns=positions.columns)
    price = (before * (opens - valuations.shift(1))).fillna(0)
    long, short = price.where(before>0, 0), price.where(before<0, 0)
    orders = account['orders'].loc[account['orders'].status.eq('filled')].copy()
    for row in orders.loc[orders.reason.eq('contract_settlement')].itertuples():
        quantity = -row.order_quantity
        value = quantity*(row.price-opens.loc[row.date,row.instrument])
        price.loc[row.date,row.instrument] += value
        (long if quantity>0 else short).loc[row.date,row.instrument] += value
    ledger = account['ledger']
    np.testing.assert_allclose(price.sum(axis=1), ledger.price_pnl, rtol=0, atol=1e-9)
    np.testing.assert_allclose(long.sum(axis=1)+short.sum(axis=1), ledger.price_pnl, rtol=0, atol=1e-9)
    funding = account['funding'].copy()
    funding['date'] = pd.to_datetime(funding.funding_time, utc=True).dt.tz_localize(None).dt.normalize()
    def matrix(frame, column):
        if frame.empty:
            return positions*0
        return frame.pivot_table(index='date', columns='instrument', values=column, aggfunc='sum').reindex_like(positions).fillna(0)
    funds, fees, slippage = matrix(funding,'cashflow'), matrix(orders,'fee'), matrix(orders,'slippage')
    for a,b in [(funds,ledger.funding_cashflow),(fees,ledger.fee),(slippage,ledger.slippage)]:
        np.testing.assert_allclose(a.sum(axis=1),b,rtol=0,atol=1e-9)
    return long, short, price+funds-fees-slippage


def summarize_accounts(panel, accounts, out):
    summaries, attribution, coins, exposure, monthly = [], [], [], [], []
    for mode, scenarios in accounts.items():
        net = scenarios['all_costs']
        long, short, coin_pnl = price_attribution(panel, net)
        ledger = net['ledger']
        dollar = net['positions'] * net['valuation_prices']
        actual = dollar.abs().sum(axis=1).div(ledger.equity+ledger.fee+ledger.slippage)
        counts = pd.DataFrame({'long_count':dollar.gt(0).sum(axis=1), 'short_count':dollar.lt(0).sum(axis=1)})
        for period,(start,end) in PERIODS.items():
            part = ledger.loc[start:end]
            before = ledger.index.get_loc(part.index[0])-1
            baseline = ledger.equity.iloc[before] if before>=0 else panel.profile.initial_equity
            row = {'mode':mode,'label':LABELS[mode],'period':period,
                   'long_price_pp':long.loc[start:end].sum().sum()/baseline*100,
                   'short_price_pp':short.loc[start:end].sum().sum()/baseline*100,
                   'funding_pp':part.funding_cashflow.sum()/baseline*100,
                   'fee_pp':-part.fee.sum()/baseline*100,'slippage_pp':-part.slippage.sum()/baseline*100,
                   'net_return_pp':(part.equity.iloc[-1]/baseline-1)*100}
            np.testing.assert_allclose(sum(row[k] for k in ('long_price_pp','short_price_pp','funding_pp','fee_pp','slippage_pp')),
                                       row['net_return_pp'],rtol=0,atol=1e-8)
            attribution.append(row)
            per_coin = coin_pnl.loc[start:end].sum()/baseline*100
            np.testing.assert_allclose(per_coin.sum(), row['net_return_pp'],rtol=0,atol=1e-8)
            for instrument,value in per_coin.items():
                coins.append({'mode':mode,'period':period,'instrument':instrument,'net_pp':value})
            exposure.append({'mode':mode,'period':period,'mean_actual_gross':actual.loc[start:end].mean(),
                             'mean_long_count':counts.long_count.loc[start:end].mean(),
                             'mean_short_count':counts.short_count.loc[start:end].mean(),
                             'largest_positive_coin':per_coin.idxmax(),'largest_positive_coin_pp':per_coin.max(),
                             'largest_negative_coin':per_coin.idxmin(),'largest_negative_coin_pp':per_coin.min(),
                             'others_without_largest_positive_pp':per_coin.sum()-per_coin.max()})
            for scenario,account in scenarios.items():
                block = metric_block({**account,'ledger':account['ledger'].loc[start:end]})
                summaries.append({'mode':mode,'label':LABELS[mode],'period':period,'scenario':scenario,
                                  'status':block['status'],**block['full']})
        for month,part in ledger.groupby(ledger.index.to_period('M')):
            monthly.append({'mode':mode,'month':str(month),**metric_block({**net,'ledger':part})['full']})
    for name,records in [('metrics',summaries),('attribution',attribution),('coin_attribution',coins),
                         ('exposure',exposure),('monthly',monthly)]:
        pd.DataFrame(records).to_csv(out/f'{name}.csv',index=False)
    return pd.DataFrame(summaries), pd.DataFrame(exposure)


def audit_inputs(panel, bars, features, config, schedules, out):
    cutoff = pd.Timestamp('2026-06-29')
    cut = panel.slice(config.train_start,cutoff)
    cut_features = short_features(bars.loc[pd.to_datetime(bars.date).le(cutoff)], common_universe(cut))
    checks = {}
    for key in features:
        pd.testing.assert_frame_equal(features[key].loc[:cutoff],cut_features[key])
        checks[f'risk_feature/{key}'] = {'max_abs_diff':0.0}
    window = next(w for w in quarterly_windows(config,'expanding') if w['effective_date']=='2026-07-01')
    receipt = json.loads((out/'fit_2026-07-01.json').read_text())
    rows = evaluate_training(cut, cut_features, window, selection_jobs(cut.names), config.workers)
    for old,new in zip(receipt['selection']['candidates'],rows):
        for key in ('sharpe','total_return','max_drawdown'):
            np.testing.assert_allclose(old['metrics'][key],new['metrics'][key],rtol=0,atol=1e-12)
    selected = choose_increment(rows, cut.names)
    assert selected['weights']==receipt['selection']['weights']
    jobs,refs = allocation_jobs(cut.names,selected,window,config)
    needed = {receipt[k]['selected_candidate'] for k in ('maxsharpe','robust')}
    allocation_rows = evaluate_training(cut,cut_features,window,[j for j in jobs if j['candidate'] in needed],config.workers)
    original = {r['candidate']:r for r in receipt['allocation_candidates']}
    for row in allocation_rows:
        for key in ('sharpe','total_return','max_drawdown'):
            np.testing.assert_allclose(row['metrics'][key],original[row['candidate']]['metrics'][key],rtol=0,atol=1e-12)
    full_strategies = make_strategies(panel,features,schedules)
    cut_strategies = make_strategies(cut,cut_features,schedules)
    for mode in full_strategies:
        checks[f'{mode}/targets'] = compare_matrix(full_strategies[mode]['targets'],cut_strategies[mode]['targets'],cutoff)
    write_json(out/'audit.json',{'status':'passed','cutoff':str(cutoff.date()),'checks':checks,
        'real_quarter_selection_all_candidates_replayed':True,'selected_allocation_candidates_replayed':True,
        'scope':'New risk features and training/target prefixes; original raw factor cutoff audit is inherited, not re-certified here.'})


def report(metrics, exposure, accounts, out):
    net = metrics.loc[metrics.scenario.eq('all_costs')]
    write_json(out/'summary.json',net.to_dict(orient='records'))
    curves = pd.DataFrame({mode:scenarios['all_costs']['ledger'].equity for mode,scenarios in accounts.items()})
    curves.to_csv(out/'net_equity.csv',index_label='date')
    oos = curves.loc['2026-07-01':'2026-10-02'].div(curves.loc['2026-06-30'])
    chart = _line_chart('2026-07-01～10-02 净值',oos.index.strftime('%Y-%m-%d').tolist(),
                        {LABELS[k]:oos[k].tolist() for k in oos},y_name='NAV')
    tables = []
    for period in PERIODS:
        table = net.loc[net.period.eq(period),['label','total_return','sharpe','max_drawdown','turnover']].copy()
        for col in ('total_return','max_drawdown','turnover'):
            table[col]*=100
        table.columns=['方案','净收益%','净夏普','最大回撤%','日均换手%']
        tables.append(f'<h2>{escape(period)}</h2>'+table.to_html(index=False,float_format=lambda x:f'{x:.3f}'))
    head = ("<!doctype html><html lang='zh'><meta charset='utf-8'><title>因子筛选与空头风险对照</title>"
            "<script src='https://assets.pyecharts.org/assets/v5/echarts.min.js'></script>"
            "<style>body{font:15px system-ui;margin:28px;color:#183044}p{max-width:1150px;line-height:1.7}"
            "table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:7px}.chart{height:520px}</style>"
            f"<h1>因子增量筛选、空头风控、5/10组与配权对照</h1><p>{escape(LIMITATION)}</p>"
            "<p>8个方案及阈值在运行前登记。C0与C目标总敞口相同；F是完整训练最大夏普，G是50%等权收缩和季度稳定性目标。"
            "训练筛选最多移除一个因子，原共同币池保持一致。原Expanding/Rolling仅作冻结参考。</p>"
            "<p><a href='PLAN.md'>固定计划</a> · <a href='schedules.json'>季度因子和权重</a> · <a href='audit.json'>截止审计</a> · "
            "<a href='attribution.csv'>多空及成本归因</a> · <a href='exposure.csv'>敞口及集中度</a></p>")
    (out/'report.html').write_text(head+_chart_block('improvement_oos',chart)+''.join(tables)+
        '<h2>敞口和单币贡献</h2>'+exposure.loc[exposure.period.eq('OOS94_exposed')].to_html(index=False,float_format=lambda x:f'{x:.4f}')+'</html>')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(15,5))
    for mode in list(LABELS)[:8]:
        axes[0].plot(oos.index,(oos[mode]-1)*100,label=mode.split('_')[0])
    axes[0].set(title='Net return, Jul 1 - Oct 2 (%)',ylabel='Return (%)')
    axes[0].axhline(0,color='gray',lw=.6)
    axes[0].legend(ncol=4)
    m = net.loc[net.period.eq('OOS94_exposed')].set_index('mode').loc[list(LABELS)[:8]]
    axes[1].bar(np.arange(8),m.sharpe)
    axes[1].set_xticks(np.arange(8),[k.split('_')[0] for k in m.index])
    axes[1].set(title='Net annualized Sharpe, exposed 94 days',ylabel='Sharpe')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,default=Path('reports/portfolio/quarterly_sharpe_oos_20260701_20261002'))
    p.add_argument('--run-dir',type=Path,default=Path('reports/portfolio/incremental_risk_20261003'))
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    source,out=args.source_run.resolve(),args.run_dir.resolve()
    if not (out/'PLAN.md').exists():
        raise ValueError('register PLAN.md before running')
    experiment=json.loads((source/'experiment.json').read_text())
    assert json.loads((source/'manifest.json').read_text())['status']=='complete'
    assert file_hash(source/'inputs/crypto_quant.h5')==experiment['h5_sha256']
    strategy=load_strategy_config(experiment['strategy_config'])
    panel=read_panel(replace(strategy,h5_path=source/'inputs/crypto_quant.h5'),source/'inputs/panel')
    config=SearchConfig(test_end='2026-10-02',workers=args.workers)
    assert panel.profile.fee_rate==.0005 and panel.profile.slippage==.001
    hashes={str(path):file_hash(path) for path in [Path(__file__),Path(__file__).with_name('improvement.py'),out/'PLAN.md',
             Path('portfolio/walkforward.py'),Path('portfolio/walkforward_data.py'),Path('factor_common/backtest.py'),
             Path('factor_common/grouping.py'),Path('factor_common/funding.py'),Path('portfolio/risk/squeeze_stop.py')]}
    identity={'source_h5_sha256':experiment['h5_sha256'],'source_experiment_sha256':file_hash(source/'experiment.json'),
              'source_run':str(source),'code_hashes':hashes,'seed':config.seed,'candidates':config.candidates,
              'variants':list(LABELS)[:8],'classification':'DEVELOPMENT_DIAGNOSTIC','strict_strategy_oos':False}
    import hashlib
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    write_json(out/'experiment.json',{**identity,'fingerprint':fingerprint})
    write_json(out/'manifest.json',{'status':'running','experiment_fingerprint':fingerprint})
    bars=pd.read_hdf(source/'inputs/crypto_quant.h5','klines_daily')
    bars=bars.loc[pd.to_datetime(bars.date).le(panel.opens.index[-1]) & bars.symbol.isin(panel.opens.columns)]
    features=short_features(bars,common_universe(panel))
    for key,frame in features.items():
        frame.to_parquet(out/f'risk_{key}.parquet')
    schedules=training_schedules(panel,features,config,out,fingerprint)
    strategies=make_strategies(panel,features,schedules)
    accounts={}
    test=panel.slice('2024-12-31','2026-10-02')
    for mode,result in strategies.items():
        print(f'BACKTEST {mode}',flush=True)
        folder=out/mode
        folder.mkdir(exist_ok=True)
        for key,frame in result.items():
            frame.to_parquet(folder/f'{key}.parquet')
        targets=result['targets'].loc[test.opens.index]
        account=account_targets(test,targets,signal_start='2024-12-31',signal_end='2026-09-30')
        accounts[mode]=account['scenarios']
        for scenario,record in accounts[mode].items():
            if record['status']!='complete':
                raise ValueError(f'incomplete accounting: {mode}/{scenario}')
            directory=folder/scenario
            directory.mkdir(exist_ok=True)
            for table in TABLES:
                record[table].to_parquet(directory/f'{table}.parquet')
            write_json(directory/'metrics.json',metric_block(record))
    original=pd.read_parquet(source/'equal/all_costs/ledger.parquet')
    pd.testing.assert_frame_equal(accounts['A_baseline5']['all_costs']['ledger'],original,check_freq=False,check_exact=False,atol=1e-10,rtol=0)
    for mode in ('expanding','rolling'):
        accounts[f'reference_{mode}']={}
        for scenario in ('gross','trading_net','all_costs'):
            folder=source/mode/scenario
            accounts[f'reference_{mode}'][scenario]={table:pd.read_parquet(folder/f'{table}.parquet') for table in TABLES}
            accounts[f'reference_{mode}'][scenario].update(status='complete',diagnostics={})
    metrics,exposure=summarize_accounts(panel,accounts,out)
    print(metrics.loc[metrics.period.eq('OOS94_exposed') & metrics.scenario.eq('all_costs'),
                      ['mode','total_return','sharpe','max_drawdown']].to_string(index=False),flush=True)
    audit_inputs(panel,bars,features,config,schedules,out)
    report(metrics,exposure,accounts,out)
    for path,digest in hashes.items():
        assert file_hash(path)==digest,'source changed while running'
    receipts=[json.loads((out/f"fit_{w['effective_date']}.json").read_text()) for w in quarterly_windows(config,'expanding')]
    write_json(out/'manifest.json',{'status':'complete','experiment_fingerprint':fingerprint,'classification':'DEVELOPMENT_DIAGNOSTIC',
              'strict_strategy_oos':False,'variants':8,'quarter_windows':len(receipts),
              'selection_candidate_evaluations':sum(len(r['selection']['candidates']) for r in receipts),
              'allocation_candidate_evaluations':sum(len(r['allocation_candidates']) for r in receipts),
              'accounting_scenarios':24,'audit_status':'passed','baseline_ledger_matches':True,
              'matched_gross_targets_equal':True,'attribution_reconciled':True})
    print(f'COMPLETE {out}',flush=True)


if __name__=='__main__':
    main()
