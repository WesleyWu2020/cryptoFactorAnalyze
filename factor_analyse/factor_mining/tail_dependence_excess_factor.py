"""Finite lower-tail co-occurrence beyond a matched Gaussian rank reference.

This is not an asymptotic tail coefficient, a copula graph replication, or
causal identification of crash aversion. Fractional rank products have finite
sample interpolation bias: identical n=252 margins give L=.99365079, G=1.
All measurements use <= signal day.
"""
import math
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtri
from scipy.stats import rankdata

TYPE='regular'
META={'factor_name':'tail_dependence_excess_factor','author':'local','level':'daily',
      'category':'risk','description':'252day finite10pct lower-tail co-occurrence excess over Gaussian rank dependence'}
SETTING={'data_needed':['close'],'universe':'historical_top50','data_frequency':'daily',
         'context_eligible':True,'warmup_bars':253,'preprocessing':'mad_rank',
         'group_tie_policy':'symmetric_fractional','factor_direction':1,
         'params':{'window':252,'min_observations':200,'tail_probability':.10,
                   'min_other_members':20,'correlation_roundoff':64*np.finfo(float).eps}}
ITER_NOTE={'op_type':'add_factor','factor_family':'systematic_tail_risk',
 'hypothesis':'Excess joint lower-tail vulnerability beyond Gaussian rank dependence may require compensation, unlike ordinary linear market exposure; crowded risk or estimation noise can instead dominate',
 'change':'252calendar/200paired own versus leave-own-out PIT market finite10pct co-occurrence minus deterministic Gaussian normal-score reference; matched raw co-occurrence control and native positive-excess state',
 'expected':'Positive next-open prediction; within positive excess, candidate-minus-raw-tail daily rank-return slope positive. Relative proxy comparison cannot establish causal risk compensation',
 'evidence_plan_ref':'outputs/factor_mine_tail_dependence_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD={'mechanism_id':'downside_state_risk_compensation',
 'proxy_id':'ltd10_excess_gaussian_rank252_min200_loo20',
 'actors_and_constraint':'Crash-averse investors may discount assets that lose diversification in extreme market declines; investor preferences/holdings and structural risk prices unobserved',
 'payoff_channel':'Persistent joint loss exposure may lower current prices and raise required returns after next open; pricing horizon and local compensation remain unproven',
 'state_and_timing':'252calendar paired structural exposure,>=200 observations. Native positive empirical-minus-Gaussian tail dependence. Known after Dclose, entryD+1open',
 'observable_mapping':'Direct finite10pct rank-tail coincidence of own/LOOmarket daily returns; Gaussian normal-score reference measures ordinary rank association. Not asymptotic LTD, synchronized crash probability forecast, or an identified price of risk',
 'competing_explanation':'Ordinary market dependence or raw tail coincidence accounts for ordering. Necessary raw-L control tests value of excess adjustment; remaining beta/volatility/momentum and model misspecification confounds not eliminated',
 'finite_sample_limit':'Fractional rank-tail products are a finite interpolation convention, not calibrated crash probabilities. Identical nonconstant n252 margins give L=.99365079 vsG1; samplecount/ties and model misspecification can affect excess',
 'novel_prediction':'Copula lower-tail co-occurrence excess distinguishes shapes with similar ordinary dependence; differs from old stress-conditional OLS beta/residual mean and downside/upside Pearson-correlation difference',
 'minimal_test':ITER_NOTE['evidence_plan_ref'],
 'source_and_transfer':'Chabi-Yo/Ruenzi/Weigert2018 JFQA publisher abstract, doi10.1017/S0022109018000121, equity LTD premium; Mallela/Leonelli2026 arxiv2606.16840 abstract, crypto extremal graphs vs Gaussian ordinary dependence. Neither validates this adjusted daily perpetual proxy'}
SEMANTIC_PLAN={'event':{'id':'lower_tail_dependence','statement':'Finite joint lower-tail dependence beyond Gaussian rank reference'},
 'context':None,'qualities':[{'id':'persistence','statement':'252calendar structural estimate,200paired minimum'}],
 'direction':{'id':'premium','statement':'Compensation for excess common crash exposure'},
 'output':{'id':'rank','statement':'Daily cross-sectional excess score'},'fields':['close'],
 'expected_horizon':'1d','search_mode':'explore',
 'semantic_key':'lower_tail_dependence|-|persistence|premium|rank','MECHANISM_CARD':MECHANISM_CARD,
 'invalidation':'Investment failures constrain fixed proxy; a valid relative contrast does not prove causal preferences or reject every tail-risk mechanism'}


def tail_weights(values,p):
    """Lowest n*p rank slots, fractionally shared among tied observations."""
    x=np.asarray(values,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not 0<p<=.5:
        raise ValueError('finite nonempty one-dimensional margin and 0<p<=.5 required')
    lo=rankdata(x,method='min')-1
    size=rankdata(x,method='max')-lo
    return np.clip((len(x)*p-lo)/size,0.,1.)


def gaussian_tail_conditional(rho,p):
    """C_Gaussian(p,p;rho)/p via deterministic, nonsingular angle integral."""
    if not np.isfinite(rho) or abs(rho)>1 or not 0<p<=.5:return np.nan
    if rho==1:return 1.
    if rho==-1:return 0.
    z=float(ndtri(p))
    integral=quad(lambda theta:math.exp(-z*z/(1+math.sin(theta))),0.,math.asin(rho),
                  epsabs=1e-12,epsrel=1e-12,limit=100)[0]
    return float(np.clip((p*p+integral/(2*math.pi))/p,0.,1.))


def pair_statistics(own,market,p):
    x,y=np.asarray(own,float),np.asarray(market,float)
    valid=np.isfinite(x)&np.isfinite(y);x,y=x[valid],y[valid];n=len(x)
    bad={'tail':np.nan,'gaussian':np.nan,'excess':np.nan,'n':n}
    if n<2 or np.ptp(x)==0 or np.ptp(y)==0:return bad
    zx,zy=[ndtri(rankdata(v,method='average')/(n+1)) for v in (x,y)]
    rho=float(np.clip(np.corrcoef(zx,zy)[0,1],-1.,1.))
    if 1-abs(rho)<=SETTING['params']['correlation_roundoff']:rho=math.copysign(1.,rho)
    empirical=float(np.clip(np.dot(tail_weights(x,p),tail_weights(y,p))/(n*p),0.,1.))
    gaussian=gaussian_tail_conditional(rho,p)
    return {'tail':empirical,'gaussian':gaussian,'excess':empirical-gaussian,'n':n}


def measurement_components(data_ctx):
    close=data_ctx['close'].astype(float);idx,cols=close.index,close.columns
    if not idx.is_unique or not idx.is_monotonic_increasing:raise ValueError('daily index must be unique and increasing')
    eligible=data_ctx['__eligible__'].reindex_like(close).eq(True)
    prior=close.shift(1)
    good=(eligible&eligible.shift(1,fill_value=False)&np.isfinite(close)&np.isfinite(prior)&(close>0)&(prior>0))
    ret=(close/prior-1).where(good)
    finite=np.isfinite(ret);total=ret.sum(axis=1,min_count=1).to_numpy()[:,None]
    count=finite.sum(axis=1).to_numpy()[:,None]-finite.astype(int)
    p=SETTING['params']
    # Zero only in masked summation; absent observations remain NaN features.
    market=(total-ret.where(finite,0.))/count.where(count>=p['min_other_members'])
    arrays={k:np.full(close.shape,np.nan) for k in ('candidate','control','state','gaussian','n_observations')}
    x,y=ret.to_numpy(),market.to_numpy();window=p['window'];minimum=p['min_observations']
    for day in range(minimum,len(idx)):
        start=max(0,day-window+1)
        for j in np.flatnonzero(np.isfinite(x[day])&np.isfinite(y[day])):
            a,b=x[start:day+1,j],y[start:day+1,j]
            if (np.isfinite(a)&np.isfinite(b)).sum()<minimum:continue
            s=pair_statistics(a,b,p['tail_probability'])
            arrays['candidate'][day,j]=s['excess'];arrays['control'][day,j]=s['tail']
            arrays['state'][day,j]=max(s['excess'],0.)
            arrays['gaussian'][day,j]=s['gaussian'];arrays['n_observations'][day,j]=s['n']
    result={k:pd.DataFrame(v,index=idx,columns=cols).where(eligible) for k,v in arrays.items()}
    result['market']=market
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
