"""Asset-specific residual peer momentum; lagged graph, daily close signal.

Similarity is a statistical proxy, not an observed economic/directed network.
The target is excluded from every peer's current market benchmark.
"""
import numpy as np
import pandas as pd

TYPE='regular'
META={'factor_name':'peer_residual_diffusion_factor','author':'local','level':'daily',
      'category':'momentum','description':'Lagged similarity peers residual momentum without own-current-return gap'}
SETTING={'data_needed':['close'],'universe':'historical_top50','context_eligible':True,
         'warmup_bars':63,'preprocessing':'mad_rank',
         'params':{'formation_days':60,'min_pairs':40,'momentum_days':5,'peers':5,'min_other_members':20},'factor_direction':1}
ITER_NOTE={'op_type':'add_factor','factor_family':'momentum',
 'hypothesis':'Asset-specific similar peers may transmit previously observed relative-price information with delay; peer residual momentum predicts target next-open continuation',
 'change':'Prior60day positive residual-return correlations choose5peers with40pairs; weighted5day peer return excluding both peer and target from market. No explicit own-current-return subtraction',
 'expected':'Positive candidate rank prediction; within opposing peer/own momentum, candidate slope exceeds ordinary own reversal. Symmetric similarity does not establish directed information transmission',
 'evidence_plan_ref':'outputs/factor_mine_peer_diffusion_20261022/plan_rb1.json#evidence'}
MECHANISM_CARD={'mechanism_id':'leadlag_information_diffusion',
 'proxy_id':'lagged60_residual_corr_top5_peer_mom5_pair_excluded_market_min40',
 'actors_and_constraint':'Attention-limited participants may update related assets at different speeds; account attention and true economic relationships are unobserved',
 'payoff_channel':'Information already incorporated in peers may propagate to a target later; common sentiment or ordinary reversal may instead explain apparent spillover',
 'state_and_timing':'Five-day peer moves and graph estimated through t-1 are known at t close. Multi-day formation motivates but does not prove survival to D+1 entry',
 'observable_mapping':'Lagged correlation is undirected statistical similarity, not sector membership or causal leadership. Pair-excluded market removes mechanical own-current-return contribution from peer movements',
 'competing_explanation':'Target own-return reversal explains apparent convergence. Compare exact matched negative own5day relative momentum inside opposed-sign state; remaining momentum, factor and sector confounds are not eliminated',
 'novel_prediction':'Asset-specific residual peers rather than one global top10leader group; old gap degenerated to own reversal. No current target return term in candidate; test with target-current-price perturbation',
 'minimal_test':ITER_NOTE['evidence_plan_ref'],
 'source_and_transfer':'Pu et al2023 arXiv2308.11294, network momentum in multiasset futures, abstract read; Hoang2025 doi10.1016/j.iref.2025.104635, contemporaneous crypto price-level comovement, institutional abstract read. Neither validates this similarity proxy or daily crypto forecasting direction'}
SEMANTIC_PLAN={'event':{'id':'peer_residual_momentum','statement':'Asset-specific lagged-similarity peer moves excluding common market'},
 'context':None,'qualities':[{'id':'persistence','statement':'Five-day peer movement with lagged60day graph'}],
 'direction':{'id':'continuation','statement':'Peer movement predicts target future movement in same direction'},
 'output':{'id':'rank','statement':'One cross-sectional daily score'},'fields':['close'],'expected_horizon':'1d',
 'semantic_key':'peer_residual_momentum|-|persistence|continuation|rank','search_mode':'explore',
 'MECHANISM_CARD':MECHANISM_CARD,'invalidation':'Reject fixed implementation at unchanged investment gates; no causal interpretation of correlation or insignificant contrast'}


def paired_correlation(values,min_pairs):
    """Pair-centered Pearson matrix over exactly the paired finite observations."""
    good=np.isfinite(values).astype(float)
    x=np.where(np.isfinite(values),values,0.)
    n=good.T@good
    sx=x.T@good
    square=(x*x).T@good
    safe=np.where(n>0,n,np.nan)
    cov=x.T@x-sx*sx.T/safe
    vx=square-sx*sx/safe
    vy=vx.T
    denominator=np.sqrt(np.maximum(vx*vy,0.))
    with np.errstate(invalid='ignore',divide='ignore'):
        corr=cov/denominator
    return np.where((n>=min_pairs)&(vx>1e-12)&(vy>1e-12),np.clip(corr,-1,1),np.nan)


def measurement_components(data_ctx):
    p=SETTING['params'];close=data_ctx['close'].astype(float)
    eligible=data_ctx['__eligible__'].reindex_like(close).fillna(False).astype(bool)
    prev=close.shift(1)
    good=eligible&eligible.shift(1,fill_value=False)&np.isfinite(close)&np.isfinite(prev)&(close>0)&(prev>0)
    ret=(np.log(close.where(close>0))-np.log(prev.where(prev>0))).where(good)
    r=ret.to_numpy();finite=np.isfinite(r);zero=np.where(finite,r,0.)
    counts=finite.sum(axis=1);total=zero.sum(axis=1)
    denom=counts[:,None]-finite
    market=np.divide(total[:,None]-zero,denom,out=np.full_like(r,np.nan),where=denom>=p['min_other_members'])
    residual=r-market
    own=pd.DataFrame(residual,index=close.index,columns=close.columns).rolling(p['momentum_days'],min_periods=p['momentum_days']).sum().to_numpy()
    score=np.full_like(r,np.nan);peer_count=np.full_like(r,np.nan)
    names=np.asarray(close.columns.astype(str))
    for t in range(p['min_pairs'],len(close)):
        ids=np.flatnonzero(eligible.iloc[t].to_numpy()&np.isfinite(own[t]))
        if len(ids)<=p['peers']:continue
        history=residual[max(0,t-p['formation_days']):t][:,ids] # graph ends at t-1
        corr=paired_correlation(history,p['min_pairs'])
        recent=slice(t-p['momentum_days']+1,t+1)
        for local,target in enumerate(ids):
            weights=corr[local].copy();weights[local]=np.nan
            possible=np.flatnonzero(np.isfinite(weights)&(weights>0))
            if len(possible)<p['peers']:continue
            order=np.lexsort((names[ids[possible]],-weights[possible]))
            peers=ids[possible[order[:p['peers']]]]
            w=weights[possible[order[:p['peers']]]]
            # Both target and peer are excluded each observed day. This is not
            # peer return minus a market that mechanically contains the target.
            pair_denom=counts[recent,None]-finite[recent,target,None]-finite[recent][:,peers]
            pair_total=total[recent,None]-zero[recent,target,None]-zero[recent][:,peers]
            benchmark=np.divide(pair_total,pair_denom,out=np.full_like(pair_total,np.nan),where=pair_denom>=p['min_other_members'])
            peer_moves=r[recent][:,peers]-benchmark
            if not np.isfinite(peer_moves).all():continue
            score[t,target]=np.average(peer_moves.sum(axis=0),weights=w)
            peer_count[t,target]=len(peers)
    supported=np.isfinite(score)
    outputs={'candidate':score,'control':np.where(supported,-own,np.nan),
             'state':np.where(supported,np.maximum(-score*own,0.),np.nan),
             'own_momentum':np.where(supported,own,np.nan),'n_peers':peer_count}
    return {k:pd.DataFrame(v,index=close.index,columns=close.columns) for k,v in outputs.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
