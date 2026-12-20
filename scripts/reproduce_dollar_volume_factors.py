"""Fixed-definition replication, including requested and fully settled windows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_common import FactorManager
from factor_common.metrics import _ledger_summary

FACTORS = ('crypto_alpha_dollar_volume_var', 'crypto_alpha_dollar_volume_convergence_factor')


def complete_signal_end(requested_end, market_end):
    """One-day next-open entries need prices through signal day + two days."""
    return min(pd.Timestamp(requested_end), pd.Timestamp(market_end)-pd.Timedelta(days=2))


def scenario_certification(scenario):
    """Do not certify an assumed fill just because accounting reports complete."""
    diagnostics=scenario['diagnostics']
    reasons=[]
    if scenario['status']!='complete':
        reasons.append(diagnostics.get('halt_reason') or 'incomplete')
    for key in ('unpriceable_forced_exits','retrospective_nonexecution','missing_tail','final_quantities'):
        if diagnostics.get(key):
            reasons.append(key)
    return {'certified':not reasons,'reasons':reasons}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',default='2024-01-01')
    parser.add_argument('--end',default='2026-10-03')
    args=parser.parse_args(argv)
    output=ROOT/'outputs/dollar_volume_reproduction_20261004'
    output.mkdir(parents=True,exist_ok=True)
    store=ROOT/'data/crypto_quant.h5'
    before=hashlib.sha256(store.read_bytes()).hexdigest()
    base={'start':args.start,'rebalance_days':1,'n_groups':5,'fee_rate':.0005,
          'slippage':.001,'include_funding':True,'split_date':'2026-01-01'}
    requested=FactorManager(base_dir=ROOT/'data/factor_results/dollar_volume_reproduction/requested',
                            persist_evaluations=True)
    _,market_end=requested.dp.get_time_range()
    settled_end=complete_signal_end(args.end,market_end)
    if settled_end<pd.Timestamp(args.start):
        raise ValueError('no fully settled signal date exists in the requested interval')
    settled=FactorManager(base_dir=ROOT/'data/factor_results/dollar_volume_reproduction/settled',
                          persist_evaluations=True)
    results={};yearly=[]
    for name in FACTORS:
        source=ROOT/'factor_analyse/factor_mining'/f'{name}.py'
        print(f'Computing {name}: requested signals through {args.end}',flush=True)
        requested_result=requested.evaluate(source,params={**base,'end':args.end},plot=True)
        print(f'Requested status: {requested_result["status"]}; fully settled signals through {settled_end.date()}',flush=True)
        complete=settled.evaluate(source,params={**base,'end':str(settled_end.date())},plot=True)
        pd.testing.assert_frame_equal(complete['factor_value'],
            requested_result['factor_value'].loc[:settled_end])
        validation=complete['diagnostics']['validation']
        if validation['static_scan']['status']!='clean' or validation['cutoff']['status']!='verified':
            raise ValueError(f'{name}: causality validation is not certified')
        certifications={key:scenario_certification(block)
                        for key,block in complete['factor_result']['scenarios'].items()}
        for key in ('gross','trading_net'):
            if not certifications[key]['certified']:
                raise ValueError(f'{name}: settled {key} failed: {certifications[key]}')
        perf=complete['factor_performance']
        for scenario,block in complete['factor_result']['scenarios'].items():
            ledger=block['ledger']
            for year,piece in ledger.groupby(ledger.index.year):
                row={'factor':name,'scenario':scenario,'year':int(year),
                     'scenario_certified':certifications[scenario]['certified'],
                     'scope':'full' if certifications[scenario]['certified'] else 'known_segment_only',
                     'accounting_start':str(piece.index[0].date()),'accounting_end':str(piece.index[-1].date()),
                     **_ledger_summary(piece,periods_per_year=365)}
                yearly.append(row)
        reference=Path('/Users/dmiwu/work/PythonProject/cryptoAlpha/alphas/submit/20260521')/f'{name}.py'
        results[name]={
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'reference_sha256':hashlib.sha256(reference.read_bytes()).hexdigest() if reference.is_file() else None,
            'requested_signal_end':args.end,'requested_status':requested_result['status'],
            'requested_report':requested_result['paths']['report_path'],
            'requested_certification':{key:scenario_certification(block)
                                      for key,block in requested_result['factor_result']['scenarios'].items()},
            'requested_halts':{key:value['diagnostics'] for key,value in requested_result['factor_result']['scenarios'].items()},
            'settled_signal_end':str(settled_end.date()),'status':complete['status'],
            'scenario_certification':certifications,
            'scenario_diagnostics':{key:block['diagnostics'] for key,block in complete['factor_result']['scenarios'].items()},
            'performance':perf,'validation':validation,'value_diagnostics':complete['diagnostics']['value'],
            'report':complete['paths']['report_path'],'paths':complete['paths'],
        }
        print(json.dumps({'factor':name,'status':complete['status'],
                          'rank_ic':perf['samples']['full']['ic']['rank_ic_mean'],
                          'trading_net':perf['scenarios']['trading_net']['full'],
                          'report':complete['paths']['report_path']},default=str),flush=True)
    after=hashlib.sha256(store.read_bytes()).hexdigest()
    if before!=after:
        raise RuntimeError('H5 changed during replication; rerun against a stable source snapshot')
    summary={'requested_start':args.start,'requested_end':args.end,'market_end':str(market_end.date()),
             'settled_signal_end':str(settled_end.date()),'h5_sha256':after,'h5_unchanged':True,
             'profile':base,'factors':results,
             'limitations':['Binance historical Crypto50 replaces original Bybit tradable pool.',
                '5m sum(close*volume) approximates original 1m dollar_volume.',
                'Original lag=1 retained in addition to framework next-open execution.',
                'No effective members on 2024-01-01; first usable membership is 2024-01-02.',
                'Requested final signals lack 2026-10-04/05 execution tail; reported complete metrics stop at 2026-10-01 signals.',
                'Funding-inclusive all_costs is not certified when its coverage gate halts; known_segment is only a partial result.',
                'Retrospective user-requested 2026 results; no tuning or investment acceptance.']}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str)+'\n')
    pd.DataFrame(yearly).to_csv(output/'yearly_performance.csv',index=False)
    print('Summary:',output/'summary.json',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
