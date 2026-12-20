"""Causal daily market-state calculations used by the CMC50 replays."""

import numpy as np
import pandas as pd


def build_states(close, eligible, oi, premium):
    btc = close['BTCUSDT'].where(close['BTCUSDT'].gt(0))
    log_price = np.log(btc)
    btc_ret = log_price.diff()
    asset_ret = np.log(close.where(close.gt(0))).diff().where(eligible)
    dispersion = asset_ret.std(axis=1).where(asset_ret.count(axis=1).ge(25))
    oi = oi.where(eligible)
    premium = premium.where(eligible)
    data = pd.DataFrame({
        'btc_trend_20d':log_price.diff(20),
        'btc_vol_20d':btc_ret.rolling(20).std(),
        'dispersion_7d':dispersion.rolling(7).mean(),
        'oi_growth_7d':oi.median(axis=1).where(oi.count(axis=1).ge(25)),
        'premium_mean':premium.median(axis=1).where(premium.count(axis=1).ge(25)),
    })
    for key in ('btc_vol_20d','dispersion_7d','oi_growth_7d','premium_mean'):
        data[key+'_threshold'] = data[key].shift(1).rolling(90,min_periods=60).median()
    states = pd.DataFrame(index=data.index)
    states['trend'] = pd.Series(np.where(data.btc_trend_20d.gt(0),'up','down'),index=data.index).where(data.btc_trend_20d.notna())
    for name,key in [('volatility','btc_vol_20d'),('dispersion','dispersion_7d')]:
        threshold=data[key+'_threshold']
        states[name]=pd.Series(np.where(data[key].gt(threshold),'high','low'),index=data.index).where(data[key].notna()&threshold.notna())
    required=['oi_growth_7d','premium_mean','oi_growth_7d_threshold','premium_mean_threshold']
    high=data.oi_growth_7d.gt(data.oi_growth_7d_threshold)&data.premium_mean.gt(data.premium_mean_threshold)
    states['leverage']=pd.Series(np.where(high,'crowded','other'),index=data.index).where(data[required].notna().all(axis=1))
    return data,states

