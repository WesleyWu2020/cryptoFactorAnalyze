"""Decompose CMC50 E coverage effects and replay five execution anchors."""
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.backtest import run_target_backtest
from factor_common.grouping import target_weights
from scripts.evaluate_cmc50_source_ablation import (
    CONTROL, OUT as INPUT, STORE, ceiling, digest, e, ml_nested, ml_objective_monthly,
    source_panels,
)

OUT = Path('outputs/cmc50_e_attribution')
START, END = e.TEST_START, e.TEST_END


def make_panel(market, mask, features):
    panel = copy(market)
    panel.eligible = mask
    panel.labels = market.labels.where(mask)
    result = ceiling.PanelData(panel)
    result.names = list(features)
    result.X = np.stack([ceiling._cross_rank(v.to_numpy(),result.eligible)
                         for v in features.values()],axis=-1)
    result.P = len(features)
    return result


def run_models(train, inference, regimes, choices, extra=()):
    output = {name:np.full((p.T,p.N),np.nan) for name,p in inference.items()}
    for outer in e.outer_months_2026():
        month = outer['month']
        start,end = e.train_bounds(outer['test_start'])
        fit_dates = train.dates[(train.dates>=start)&(train.dates<=end)]
        test = train.dates[(train.dates>=outer['test_start'])&(train.dates<=outer['test_end'])]
        choice = choices.loc[month]
        ids = [train.names.index(name) for name in [*choice.features.split(','),*extra]]
        params = next(v for v in ml_nested.SHALLOW_GRID if v['name']==choice.config)
        model,_,_ = ml_objective_monthly.fit_variant(train,fit_dates,test[:0],ids,params,regimes)
        loc = train.dates.isin(test)
        for name,panel in inference.items():
            output[name][loc] = ml_nested.predict(model,panel,ids,test)[loc]
    return output


def book(market, scores, offset):
    account = e.common.Account(market,START,END)
    profile = replace(account.profile, anchor_date=str((pd.Timestamp(account.profile.anchor_date)
                                                          +pd.Timedelta(days=offset)).date()))
    dates = account.opens.index
    execution = dates+pd.Timedelta(days=profile.signal_delay_days)
    days = dates[((execution-pd.Timestamp(profile.anchor_date)).days%5==0)
                 &(execution+pd.Timedelta(days=5)<=END)]
    targets = target_weights(scores.loc[START:END],profile)['long_short'].loc[days].fillna(0)
    targets = targets.reindex(dates)
    targets.loc[days[-1]+pd.Timedelta(days=5)] = 0
    result = run_target_backtest(targets,account.opens,account.events,account.quality,profile,
                                 signal_start=days[0],signal_end=days[-1],
                                 scenario_names=('all_costs',),force_exit_on_missing_open=True)
    assert result['status']=='complete',result['scenarios']['all_costs']['diagnostics']
    return result['scenarios']['all_costs'],profile


def attribute(scenario, profile):
    ledger = scenario['ledger']
    equity = ledger.equity.shift(fill_value=profile.initial_equity)
    positions, prices = scenario['positions'],scenario['valuation_prices']
    pre = positions.shift(fill_value=0)
    price = (pre*prices.diff()).fillna(0)
    parts = []
    for side,positive in [('long',True),('short',False)]:
        x = price.where(pre.gt(0) if positive else pre.lt(0),0).stack().rename('price').reset_index()
        x.columns = ['date','symbol','price']
        x['side']=side
        parts.append(x)
    result = pd.concat(parts).set_index(['date','symbol','side'])
    funding = scenario['funding'].copy()
    funding['date'] = pd.to_datetime(funding.funding_time,utc=True).dt.tz_convert(None).dt.normalize()
    funding['side'] = np.where(funding.quantity.gt(0),'long','short')
    f = funding.groupby(['date','instrument','side']).cashflow.sum()
    f.index.names = result.index.names
    result['funding']=f.reindex(result.index,fill_value=0)
    orders = scenario['orders'].query("status == 'filled'").copy()
    before = orders.target_quantity-orders.order_quantity
    after = orders.target_quantity
    denom = orders.order_quantity.abs()
    for cost in ('fee','slippage'):
        allocations=[]
        for side,sign in [('long',1),('short',-1)]:
            share=((after*sign).clip(lower=0)-(before*sign).clip(lower=0)).abs().div(denom).fillna(0)
            allocations.append(orders.assign(side=side,amount=orders[cost]*share))
        c = pd.concat(allocations).groupby(['date','instrument','side']).amount.sum()
        c.index.names=result.index.names
        result[cost]=c.reindex(result.index,fill_value=0)
    check=result.groupby(level='date').sum()
    np.testing.assert_allclose(check,ledger[['price_pnl','funding_cashflow','fee','slippage']],
                               atol=1e-9,rtol=0)
    result=result.mul(10000/equity,axis=0,level='date')
    result['net']=result.price+result.funding-result.fee-result.slippage
    np.testing.assert_allclose(result.net.groupby(level='date').sum(),ledger['return']*10000,
                               atol=1e-8,rtol=0)
    return result


def main(resume=False, pilot_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    source_hash=digest(STORE)
    market=source_panels.data_market('test')
    features={name:market.evaluator.features[name] for name in market.evaluator.feature_names}
    with pd.HDFStore(INPUT/'cmc50_source_features.h5','r') as store:
        raw={k:store[k] for k in store.keys() if k.split('/')[1] in ('oi','spot','premium')}
    masks={'full':market.eligible}
    for source in ('oi','spot'):
        relevant=[x for k,x in raw.items() if k.startswith(f'/{source}/')]
        masks[source]=market.eligible & np.logical_and.reduce([np.isfinite(x) for x in relevant])
    panels={k:make_panel(market,v,features) for k,v in masks.items()}
    choices=pd.read_csv(CONTROL/'fits_2026Q1Q3.csv').set_index('month')
    regimes=ml_nested.causal_regimes(market.open)
    if not pilot_only:
        if resume:
            summary=pd.read_csv(OUT/'anchors.csv')
            combined=pd.read_parquet(OUT/'attribution_daily.parquet')
        else:
            forecasts={}
            for train, trade in [('full',panels),('oi',{k:panels[k] for k in ('full','oi')}),
                                 ('spot',{k:panels[k] for k in ('full','spot')})]:
                forecasts.update({f'{train}_{k}':v for k,v in run_models(panels[train],trade,regimes,choices).items()})
                print('trained',train,flush=True)
            stats, detail, daily = [],[],[]
            for name,forecast in forecasts.items():
                score=pd.DataFrame(forecast,index=market.open.index,columns=market.open.columns)
                for offset in range(5):
                    ledger,profile=book(market,score,offset)
                    returns=ledger['ledger']['return']*10000
                    stats.append(dict(arm=name,offset=offset,days=len(returns),net_bp=returns.mean(),
                                      sharpe=returns.mean()/returns.std()*np.sqrt(365)))
                    daily.append(returns.rename('net_bp').reset_index().assign(arm=name,offset=offset))
                    if offset==0:
                        x=attribute(ledger,profile)
                        detail.append(x.reset_index().assign(arm=name))
            summary=pd.DataFrame(stats)
            summary.to_csv(OUT/'anchors.csv',index=False)
            pd.concat(daily).to_parquet(OUT/'daily.parquet',index=False)
            combined=pd.concat(detail)
            combined.to_parquet(OUT/'attribution_daily.parquet',index=False)
        fields=['price','funding','fee','slippage','net']
        n=summary.loc[summary.offset.eq(0)].set_index('arm').days
        for group,file in [('side','sides.csv'),('symbol','coins.csv')]:
            aggregated=combined.groupby(['arm',group])[fields].sum().div(n,axis=0,level='arm')
            aggregated.to_csv(OUT/file)
        previous=pd.read_csv(INPUT/'results.csv').set_index('experiment')
        actual=summary.loc[summary.offset.eq(0)].set_index('arm').net_bp
        for arm,old in [('full_full','e_full'),('oi_oi','oi_e'),('spot_spot','spot_e')]:
            np.testing.assert_allclose(actual[arm],previous.loc[old,'standalone_net_bp'],atol=1e-9,rtol=0)
        print(summary.pivot(index='offset',columns='arm',values='net_bp'),flush=True)
    # Mechanism pilot using existing daily inputs, with one matched control.
    extra={
        'oi_growth_x_premium':raw['/oi/oi_1d_log_change']*raw['/premium/premium_mean'],
        'spot_taker_x_return_spread':(raw['/spot/spot_taker_buy_share']-0.5)*raw['/spot/spot_perp_return_spread'],
    }
    matched=market.eligible & np.logical_and.reduce([np.isfinite(v) for v in extra.values()])
    control=make_panel(market,matched,features)
    enhanced=make_panel(market,matched,{**features,**extra})
    pilot=[]
    for label,panel,added in [('e',control,()),('interactions',enhanced,tuple(extra))]:
        pred=run_models(panel,{label:panel},regimes,choices,added)[label]
        score=pd.DataFrame(pred,index=market.open.index,columns=market.open.columns)
        ledger,_=book(market,score,0)
        ic=e.ml_rolling._ic_series(panel.market,pred,START,END).mean()
        pilot.append(dict(arm=label,net_bp=ledger['ledger']['return'].mean()*10000,rank_ic=ic,
                          test_coin_days=int(matched.loc[START:END].sum().sum())))
    pd.DataFrame(pilot).to_csv(OUT/'interaction_pilot.csv',index=False)
    assert digest(STORE)==source_hash

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--pilot-only',action='store_true')
    args=parser.parse_args()
    main(args.resume,args.pilot_only)
