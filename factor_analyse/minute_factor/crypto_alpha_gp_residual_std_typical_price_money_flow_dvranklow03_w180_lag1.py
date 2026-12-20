"""crypto_alpha_gp_residual_std_typical_price_money_flow_dvranklow03_w180_lag1 — 从 reference/unsubmit 改写为本地 5m 数据版。

来源公式族：crypto_alpha_gp_residual_std_typical_price_money_flow_dvranklow03_w180_lag1。使用本地 crypto_quant_5m Parquet 字段 open, high, low, close, volume, quote_volume。
输出为日频：UTC 日 D 的信号只使用 D 日及更早已收盘 bar，框架 D+1 开盘执行。
分钟窗口按 5m bar 计；日聚合严格按 UTC 日分组。无外部库字段、未来 bar 或事后调参。
本地代理差异：money_flow≈typical_price×base_volume; dollar-volume rank→quote_volume rank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPE = "regular"
META = {
    "factor_name": "crypto_alpha_gp_residual_std_typical_price_money_flow_dvranklow03_w180_lag1",
    "author": "local",
    "level": "daily",
    "category": "momentum",
    "description": "5m OHLCV daily proxy for crypto_alpha_gp_residual_std_typical_price_money_flow_dvranklow03_w180_lag1",
}
DATA_PLAN = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "completed bars in UTC day D",
    "signal_available_at": "after the last contributing bar closes on D",
    "execution": "D+1 UTC daily open",
    "window_units": {"intraday": "5m bars", "smoothing": "calendar days"},
    "quality_policy": "framework point-in-time top50 and complete-kline mask; undefined values remain NaN",
    "aggregation_version": "local_5m_daily_proxy_v1",
}
SETTING = {
    "data_needed": ['open', 'high', 'low', 'close', 'volume', 'quote_volume'],
    "data_frequency": "5m",
    "universe": "historical_top50",
    "warmup_bars": 182,
    "preprocessing": "none",
    "params": {"mode": "residual_lowliq", "window_days": 180, "window_bars": 51840},
    "factor_direction": 1,
    "context_eligible": True,
}


def _clean(x):
    return x.replace([np.inf, -np.inf], np.nan)


def _daily_stats(ctx):
    ref = ctx["close"]
    idx = pd.DatetimeIndex(ref.index)
    days = pd.DatetimeIndex(idx.normalize().unique(), name="date")
    cols = ref.columns
    def get(name, default=None):
        if name in ctx:
            return ctx[name].astype("float64").reindex(index=idx, columns=cols)
        if default is None:
            return pd.DataFrame(np.nan, index=idx, columns=cols)
        return pd.DataFrame(default, index=idx, columns=cols, dtype="float64")
    o, h, l, c = get("open"), get("high"), get("low"), get("close")
    v, q = get("volume"), get("quote_volume")
    if "quote_volume" not in ctx:
        q = (c * v).where((c > 0) & (v >= 0))
    day = idx.normalize()
    first_close = c.groupby(day).first().reindex(days)
    first_o = o.groupby(day).first().reindex(days)
    # Some source factors only declare close; use the first completed 5m close
    # as their conservative daily anchor instead of silently emitting all NaN.
    first_o = first_o.where(first_o.notna(), first_close)
    last_c = c.groupby(day).last().reindex(days)
    day_h = h.groupby(day).max().reindex(days)
    day_l = l.groupby(day).min().reindex(days)
    day_v = v.clip(lower=0).groupby(day).sum(min_count=1).reindex(days)
    day_q = q.clip(lower=0).groupby(day).sum(min_count=1).reindex(days)
    dret = _clean(last_c / first_o.replace(0, np.nan) - 1.0)
    bar_ret = c.groupby(day).pct_change(fill_method=None)
    first_mask = pd.Series(day, index=idx).ne(pd.Series(day, index=idx).shift(1)).to_numpy()
    first_bar_open = o.copy()
    first_bar_open = first_bar_open.where(first_bar_open.notna(), c.groupby(day).transform("first"))
    bar_ret.iloc[np.flatnonzero(first_mask)] = (c.iloc[np.flatnonzero(first_mask)].to_numpy() /
                                                first_bar_open.iloc[np.flatnonzero(first_mask)].replace(0, np.nan).to_numpy() - 1)
    bar_ret = _clean(bar_ret)
    path = bar_ret.abs().groupby(day).sum(min_count=1).reindex(days)
    rv = np.sqrt(bar_ret.pow(2).groupby(day).sum(min_count=1).reindex(days))
    eff = _clean(dret.abs() / path.replace(0, np.nan))
    body = _clean((last_c - first_o).abs() / (day_h - day_l).replace(0, np.nan))
    vwap = _clean(day_q / day_v.replace(0, np.nan))
    vwap_gap = _clean(last_c / vwap - 1)
    # Daily bar-level associations are calculated from completed UTC-day bars only.
    absret = bar_ret.abs()
    intraday_corr = pd.DataFrame(np.nan, index=days, columns=cols, dtype=float)
    for d in days:
        pos = np.flatnonzero(day == d)
        for j, col in enumerate(cols):
            ar = absret.iloc[pos, j].to_numpy(dtype=float)
            qr = q.iloc[pos, j].to_numpy(dtype=float)
            ok = np.isfinite(ar) & np.isfinite(qr)
            if ok.sum() >= 3 and np.std(ar[ok]) > 0 and np.std(qr[ok]) > 0:
                intraday_corr.loc[d, col] = np.corrcoef(ar[ok], qr[ok])[0, 1]
    buy = get("taker_buy_quote_volume")
    if "taker_buy_quote_volume" in ctx:
        buy_q = buy.clip(lower=0).groupby(day).sum(min_count=1).reindex(days)
        flow = _clean(2 * buy_q / day_q.replace(0, np.nan) - 1)
    else:
        flow = _clean(dret * (day_v / day_v.rolling(20, min_periods=5).mean().replace(0, np.nan)))
    eligible_bar = ctx.get("__eligible__")
    if eligible_bar is None:
        eligible_daily = pd.DataFrame(True, index=days, columns=cols)
    else:
        eligible_bar = eligible_bar.reindex(index=idx, columns=cols).astype(bool)
        eligible_daily = eligible_bar.groupby(day).last().reindex(days).fillna(False)
    return {"days": days, "cols": cols, "index": idx, "day": day, "open": first_o, "high": day_h,
            "low": day_l, "close": last_c, "volume": day_v, "quote": day_q, "ret": dret,
            "bar_ret": bar_ret, "path": path, "rv": rv, "eff": eff, "body": body,
            "vwap": vwap, "vwap_gap": vwap_gap, "flow": flow, "intraday_corr": intraday_corr,
            "eligible": eligible_daily,
            "bars": {"open": o, "high": h, "low": l, "close": c, "volume": v, "quote": q}}


def _session_metric(s, start_hour, end_hour, tz="America/New_York"):
    idx = s["index"].tz_localize("UTC").tz_convert(tz)
    frame = s["bars"]["close"].copy()
    frame.index = idx
    op = s["bars"]["open"].copy(); op.index = idx
    vol = s["bars"]["volume"].copy(); vol.index = idx
    local_min = idx.hour * 60 + idx.minute
    start = start_hour * 60; end = end_hour * 60
    if end > start:
        mask = (local_min >= start) & (local_min < end)
    else:
        mask = (local_min >= start) | (local_min < end)
    mask = pd.Series(mask, index=idx)
    ret = frame.where(mask, axis=0).groupby(idx.normalize()).last() / op.where(mask, axis=0).groupby(idx.normalize()).first() - 1
    volsum = vol.where(mask, axis=0).groupby(idx.normalize()).sum(min_count=1)
    end_idx = pd.Series(idx, index=idx).where(mask).groupby(idx.normalize()).max()
    out_day = end_idx.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    ret.index = out_day.to_numpy()
    volsum.index = out_day.to_numpy()
    return ret.reindex(s["days"]), volsum.reindex(s["days"])


def _rolling_resid_std(y, x, window, min_periods=None):
    min_periods = max(5, window // 2) if min_periods is None else min_periods
    rolling_y = y.rolling(window, min_periods=min_periods)
    rolling_x = x.rolling(window, min_periods=min_periods)
    var_y = rolling_y.var(ddof=0)
    var_x = rolling_x.var(ddof=0)
    cov_xy = rolling_y.cov(x, ddof=0)
    residual_var = var_y - cov_xy.pow(2) / var_x.where(var_x > 1e-12)
    return np.sqrt(residual_var.clip(lower=0))


def _gp_terminal(s, mode, window_bars):
    bars = s["bars"]; idx=s["index"]; day=s["day"]; cols=s["cols"]
    close=bars["close"]; high=bars["high"]; low=bars["low"]; op=bars["open"]
    vol=bars["volume"]; q=bars["quote"]
    typical=(high+low+close)/3
    money=typical*vol
    barret=s["bar_ret"]
    out=pd.DataFrame(np.nan,index=s["days"],columns=cols,dtype=float)
    rankq=q.groupby(day).rank(pct=True)
    btc=bars["close"].groupby(day).last()
    dr=btc.pct_change(fill_method=None)
    btc_strength=(dr.sub(dr.get("BTCUSDT",pd.Series(np.nan,index=dr.index)),axis=0).rolling(5,min_periods=3).sum())
    for d in s["days"]:
        ix=idx.normalize()==d
        positions=np.flatnonzero(ix)
        if len(positions)==0: continue
        # Source window is measured in 1m bars; use the same elapsed horizon in 5m bars.
        n=max(1,min(int(window_bars),len(positions)))
        start=max(0,int(.30*(len(positions)-1))-n//2)
        start=min(start,len(positions)-n)
        take=positions[start:start+n]
        for j,col in enumerate(cols):
            a=money.iloc[take,j].to_numpy(float)
            if mode=="gp_cov": a=typical.iloc[take,j].to_numpy(float)
            if mode=="gp_btc_dispersion": bval=float(btc_strength.loc[d,col]) if d in btc_strength.index and col in btc_strength.columns else np.nan
            else:
                if mode=="gp_dispersion": b=close.iloc[take,j].to_numpy(float)
                else: b=q.iloc[take,j].to_numpy(float)
            valid=np.isfinite(a)
            if mode in ("gp_dispersion","gp_btc_dispersion"):
                # The source mark-price/BTC-strength field is absent from local 5m storage.
                if mode=="gp_btc_dispersion":
                    if not np.isfinite(bval): continue
                    b=np.arange(len(take),dtype=float)
                else: valid &= np.isfinite(b)
                if mode=="gp_dispersion":
                    rank=rankq.iloc[take,j].to_numpy(float); valid &= rank>=0.2
                else: valid &= np.abs(barret.iloc[take,j].to_numpy(float))>=np.nanquantile(np.abs(barret.iloc[take,j].to_numpy(float)),.2)
                if valid.sum()<6: continue
                order=np.argsort(b[valid],kind="stable"); vals=a[valid][order]
                means=[np.nanmean(x) for x in np.array_split(vals,6)]
                raw=np.nanstd(means,ddof=1)
                if mode=="gp_btc_dispersion": raw*=abs(bval)
            elif mode=="gp_slope":
                valid &= np.isfinite(b)
                if valid.sum()<8: continue
                x=b[valid]; y=a[valid]
                raw=np.cov(x,y,ddof=0)[0,1]/(np.var(x)+1e-12)
            else:
                x=q.iloc[take,j].to_numpy(float); valid &= np.isfinite(x)
                if valid.sum()<8: continue
                raw=np.cov(a[valid],x[valid],ddof=0)[0,1]
            out.loc[d,col]=raw
    if mode=="gp_dispersion" or mode=="gp_btc_dispersion": return -out.ewm(span=10,adjust=False,min_periods=1).mean()
    if mode=="gp_slope": return -out.ewm(span=20,adjust=False,min_periods=1).mean()
    return out


def calc_factor(data_ctx):
    s=_daily_stats(data_ctx); mode=SETTING["params"]["mode"]; w=SETTING["params"]["window_days"]
    x=s["ret"]; rv=s["rv"]; eff=s["eff"]; volume=s["volume"]
    activity=s["quote"].where(s["quote"].notna(),volume)
    logv=np.log1p(activity.clip(lower=0)); prior=logv.shift(1)
    vol_mean=prior.rolling(20,min_periods=10).mean(); vol_std=prior.rolling(20,min_periods=10).std(ddof=0)
    vol_surprise=(logv-vol_mean)/(vol_std.replace(0,np.nan))
    if mode=="body_sorted":
        out=pd.DataFrame(np.nan,index=x.index,columns=x.columns)
        for t in range(w-1,len(x)):
            body=s["body"].iloc[t-w+1:t+1]; ret=x.iloc[t-w+1:t+1]
            for j in range(x.shape[1]):
                valid=np.isfinite(body.iloc[:,j])&np.isfinite(ret.iloc[:,j])
                if valid.sum()<w: continue
                order=np.argsort(body.iloc[:,j].to_numpy()[valid],kind="stable"); vals=ret.iloc[:,j].to_numpy()[valid][order]
                k=max(1,w//2); lo=vals[:k].sum(); hi=vals[-k:].sum()
                if abs(lo)>1e-12: out.iloc[t,j]=hi/lo
    elif mode.startswith("gp_"):
        out=_gp_terminal(s,mode,SETTING["params"]["window_bars"])
        if mode=="gp_cov": out=out.ewm(span=7,adjust=False,min_periods=1).mean()
    elif mode=="market_turnover_corr":
        market_q=s["quote"].where(s["eligible"]).mean(axis=1); market_vol=market_q.pct_change(fill_method=None)
        out=x.rolling(90,min_periods=45).corr(pd.DataFrame(np.repeat(market_vol.to_numpy()[:,None],x.shape[1],axis=1),index=x.index,columns=x.columns))
        liquidity=logv.rolling(30,min_periods=15).mean(); out=out.sub(liquidity.where(s["eligible"]).rank(axis=1,pct=True),axis=0)
        out=-out.ewm(span=20,adjust=False,min_periods=1).mean()
    elif mode in ("quote_decay","low_turnover"):
        out=-vol_surprise.ewm(span=max(2,w),adjust=False,min_periods=1).mean()
    elif mode in ("residual_std","residual_lowliq"):
        y=s["vwap_gap"] if mode=="residual_std" else s["flow"]
        xliq=logv.rolling(20,min_periods=10).mean()
        out=-_rolling_resid_std(y,xliq,w)
    elif mode in ("group_path","main_force_vol"):
        signed=eff*np.sign(x)*vol_surprise.clip(-3,3)
        if mode=="group_path": out=(signed.abs().rolling(w,min_periods=max(5,w//2)).mean())
        else: out=-(rv.rolling(w,min_periods=max(5,w//2)).std(ddof=0))
    elif mode=="max_day_return": out=-x.abs().rolling(w,min_periods=max(5,w//2)).max()
    elif mode=="intraday_vol_adjusted": out=(x/(rv.replace(0,np.nan))).rolling(w,min_periods=max(5,w//2)).mean()*vol_surprise
    elif mode=="day_night_volume":
        early,ev=_session_metric(s,0,12,tz="UTC"); late,lv=_session_metric(s,12,0,tz="UTC")
        out=(late-early).rolling(w,min_periods=max(5,w//2)).mean()*np.log1p(lv.clip(lower=0))
    elif mode=="overnight_momentum": out=x.rolling(w,min_periods=max(5,w//2)).sum()
    elif mode.startswith("path_"):
        path=eff*np.sign(x)
        if mode=="path_history_reliability": raw=path.rolling(w,min_periods=max(5,w//2)).mean()
        elif mode=="path_idio_coherence": raw=path.sub(path.where(s["eligible"]).mean(axis=1),axis=0).rolling(w,min_periods=max(5,w//2)).mean()
        elif mode=="path_idio": raw=path.sub(path.where(s["eligible"]).mean(axis=1),axis=0)
        elif mode=="path_rv_adjusted": raw=path/(rv.replace(0,np.nan))
        else:
            med=path.rolling(w,min_periods=max(5,w//2)).median(); mad=(path-med).abs().rolling(w,min_periods=max(5,w//2)).median()
            raw=(path-med)/(1.4826*mad.replace(0,np.nan))
        out=raw.ewm(span=20,adjust=False,min_periods=1).mean()*np.sqrt(vol_surprise.abs().fillna(0)+1)
    elif mode=="jump_amount_corr":
        jumps=(s["bar_ret"].abs().groupby(s["day"]).max().reindex(x.index))
        out=-jumps.rolling(w,min_periods=max(5,w//2)).corr(logv)
    elif mode=="peak_count":
        peaks=pd.DataFrame(0.0,index=s["days"],columns=s["cols"])
        bars=s["bars"]
        for d in s["days"]:
            pos=np.flatnonzero(s["index"].normalize()==d)
            if len(pos)<3: continue
            hh=bars["high"].iloc[pos].to_numpy(float); ll=bars["low"].iloc[pos].to_numpy(float)
            peak=(hh[1:-1]>hh[:-2])&(hh[1:-1]>=hh[2:])&(hh[1:-1]/np.maximum(ll[1:-1],1e-12)>1.002)
            peaks.loc[d]=peak.sum(axis=0)
        out=-peaks.rolling(w,min_periods=w).sum()
    elif mode in ("valley_vwap","valley_vmacd","valley_vwap_pct"):
        gap=s["vwap_gap"]
        if mode=="valley_vwap": raw=-gap
        elif mode=="valley_vmacd": raw=-gap.ewm(span=12,adjust=False).mean()+gap.ewm(span=26,adjust=False).mean()
        else: raw=-gap.rank(axis=1,pct=True)
        out=raw.rolling(w,min_periods=max(5,w//2)).mean()
    elif mode=="reversal_maxret": out=-x.rolling(w,min_periods=max(5,w//2)).max()+x.rolling(max(2,w//2),min_periods=2).mean()
    elif mode=="rpv_stability": out=s["intraday_corr"].rolling(w,min_periods=max(5,w//2)).std(ddof=0)
    elif mode=="session_signed_mom":
        ret,_=_session_metric(s,8,16)
        out=ret.rolling(w,min_periods=w).sum()
    elif mode=="volume_price_skew":
        bars=s["bars"]; out=pd.DataFrame(np.nan,index=s["days"],columns=s["cols"])
        for d in s["days"]:
            pos=np.flatnonzero(s["index"].normalize()==d)
            for j in range(len(s["cols"])):
                p=bars["close"].iloc[pos,j].to_numpy(float); v=bars["volume"].iloc[pos,j].to_numpy(float)
                ok=np.isfinite(p)&np.isfinite(v)&(v>=0)
                if ok.sum()<10 or v[ok].sum()<=0: continue
                edges=np.quantile(p[ok],np.linspace(0,1,11)); bins=np.searchsorted(edges[1:-1],p[ok],side="right")
                hist=np.bincount(bins,weights=v[ok],minlength=10); weights=hist/(hist.sum()+1e-12); z=np.arange(10)
                mu=(z*weights).sum(); sd=np.sqrt(((z-mu)**2*weights).sum())
                if sd>0: out.iloc[s["days"].get_loc(d),j]=3*(mu-np.searchsorted(np.cumsum(weights),.5))/sd
        out=out.rolling(w,min_periods=max(5,w//2)).mean()
    elif mode in ("down_fall_vol","updown_vol"):
        barret=s["bar_ret"]; vol=s["bars"]["volume"]
        positive=barret.where(barret>0); negative=barret.where(barret<0)
        pvol=vol.where(barret>0).groupby(s["day"]).sum(min_count=1).reindex(x.index)
        nvol=vol.where(barret<0).groupby(s["day"]).sum(min_count=1).reindex(x.index)
        down=negative.pow(2).groupby(s["day"]).sum(min_count=1).reindex(x.index).pow(.5)
        up=positive.pow(2).groupby(s["day"]).sum(min_count=1).reindex(x.index).pow(.5)
        raw=(down/(nvol+1)) if mode=="down_fall_vol" else (up/(pvol+1)-down/(nvol+1))
        out=-raw.rolling(w,min_periods=max(5,w//2)).mean()
    elif mode=="volume_energy_div": out=(x.abs()/(np.log1p(s["quote"])+1e-12)).rolling(w,min_periods=max(5,w//2)).corr(vol_surprise)
    elif mode=="volume_price_corr": out=s["intraday_corr"].rolling(w,min_periods=max(5,w//2)).mean()
    elif mode=="surge_vol": out=-(vol_surprise.clip(lower=0)*rv).rolling(w,min_periods=max(5,w//2)).mean()
    else: raise ValueError(f"unsupported mode: {mode}")
    out=_clean(out).reindex(index=s["days"],columns=s["cols"])
    out.index.name="date"; out.columns.name=None
    return out
