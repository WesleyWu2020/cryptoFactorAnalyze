"""Leaders selected by mean quote activity over previous7 complete eligible days only. For each coin remove itself from leader set; require>=2 eligible leaders each bar. Historical beta=cov(own bar r,leave-self-out group r)/var(group r), >=1000 prior pairs. Current group shock=sum final24 group r; own response=sum final24 own r. Gap=beta*shock-own_response. Own P=final24 quote-weighted f. Alignment=clip(1+sign(shock)*P/0.5,0,2)/2. Candidate=Gap*Alignment, control=Gap, state=Alignment. No beta or leader identity fit on current/future day; insufficient history NaN.

Signal observable after D UTC close; execution at D+1 open. Fixed +1 hypothesis.
"""
from collections import deque
import numpy as np
from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels, volume_segments, partial_corr

TYPE = "regular"
META = {"factor_name": 'intraday_market_response_gap_factor', "author": "local", "level": "daily", "category": "microstructure", "description": 'Leaders selected by mean quote activity over previous7 complete eligible days only. For each coin remove itself from leader set; require>=2 eligible leaders each bar. Historical beta=cov(own bar r,leave-self-out group r)/var(group r), >=1000 prior pairs. Current group shock=sum final24 group r; own response=sum final24 own r. Gap=beta*shock-own_response. Own P=final24 quote-weighted f. Alignment=clip(1+sign(shock)*P/0.5,0,2)/2. Candidate=Gap*Alignment, control=Gap, state=Alignment. No beta or leader identity fit on current/future day; insufficient history NaN.'}
SETTING = {"data_needed": FIELDS.copy(), "data_frequency": "5m", "intraday_window_minutes": 1440, "context_eligible": True, "universe": "historical_top50", "warmup_bars": 7, "preprocessing": "none", "params": {'bars_per_day': 288, 'epsilon': 1e-12, 'vwap_tolerance': 1e-08, 'history_days': 7, 'leader_count': 3, 'min_group': 2, 'response_bars': 24, 'min_history_pairs': 1000, 'flow_alignment_scale': 0.5}, "factor_direction": 1}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": 'Prior high-activity leaders can transmit common price shocks with delay. Own opposing active flow weakens catch-up interpretation; membership and historical beta are point in time.', "change": 'Leaders selected by mean quote activity over previous7 complete eligible days only. For each coin remove itself from leader set; require>=2 eligible leaders each bar. Historical beta=cov(own bar r,leave-self-out group r)/var(group r), >=1000 prior pairs. Current group shock=sum final24 group r; own response=sum final24 own r. Gap=beta*shock-own_response. Own P=final24 quote-weighted f. Alignment=clip(1+sign(shock)*P/0.5,0,2)/2. Candidate=Gap*Alignment, control=Gap, state=Alignment. No beta or leader identity fit on current/future day; insufficient history NaN.', "expected": "Fixed positive next-open rb1 return association; no sign/parameter search", "is_result": "PREREGISTERED_NOT_EVALUATED"}
SEMANTIC_PLAN = {"event": {"id": 'intraday_structure', "statement": 'Leaders selected by mean quote activity over previous7 complete eligible days only. For each coin remove itself from leader set; require>=2 eligible leaders each bar. Historical beta=cov(own bar r,leave-self-out group r)/var(group r), >=1000 prior pairs. Current group shock=sum final24 group r; own response=sum final24 own r. Gap=beta*shock-own_response. Own P=final24 quote-weighted f. Alignment=clip(1+sign(shock)*P/0.5,0,2)/2. Candidate=Gap*Alignment, control=Gap, state=Alignment. No beta or leader identity fit on current/future day; insufficient history NaN.'}, "context": None, "qualities": [{"id": "taker_confirm", "statement": "Observable active-flow timing or conditioning"}], "direction": {"id": 'relative_value', "statement": "Fixed prior sign +1"}, "output": {"id": "rank", "statement": "Daily continuous candidate"}, "mechanism": 'Prior high-activity leaders can transmit common price shocks with delay. Own opposing active flow weakens catch-up interpretation; membership and historical beta are point in time.', "fields": FIELDS.copy(), "expected_horizon": "1d", "invalidation": "Nonpositive candidate-minus-control conditional rank-return slope or support failure", "search_mode": "explore", "semantic_key": "intraday_structure|-|taker_confirm|relative_value|rank"}
MECHANISM_CARD = {"mechanism_id": 'market_response_gap', "proxy_id": 'intraday_market_response_gap_factor', "actors_and_constraint": 'Prior high-activity leaders can transmit common price shocks with delay. Own opposing active flow weakens catch-up interpretation; membership and historical beta are point in time.', "payoff_channel": "The fixed directional mechanism may complete after next open", "state_and_timing": "Full day D information only; state>0 preregistered condition", "observable_mapping": 'Leaders selected by mean quote activity over previous7 complete eligible days only. For each coin remove itself from leader set; require>=2 eligible leaders each bar. Historical beta=cov(own bar r,leave-self-out group r)/var(group r), >=1000 prior pairs. Current group shock=sum final24 group r; own response=sum final24 own r. Gap=beta*shock-own_response. Own P=final24 quote-weighted f. Alignment=clip(1+sign(shock)*P/0.5,0,2)/2. Candidate=Gap*Alignment, control=Gap, state=Alignment. No beta or leader identity fit on current/future day; insufficient history NaN.', "competing_explanation": "Price/flow timing may reflect contemporaneous information or noise; identity unobservable", "novel_prediction": "Candidate has positive incremental return association versus its ablation control within state>0", "minimal_test": {"direction": 1, "rebalance_days": 1, "n_groups": 5, "primary_contrast": "Datewise rank-return slope(candidate)-rank-return slope(control), within state>0, next-open rb1", "support": "Strict complete eligible coherent288-bar day; native event/pair/history support; no missing fill", "decision": "Fixed-plan IS evidence only; no sign flip"}, "evidence_plan_ref": "outputs/factor_mine_intraday_six_20261007/evidence_plan.json#intraday_market_response_gap_factor", "source_and_transfer": "Economic hypothesis implemented with raw bar proxies; not established empirical alpha"}
DATA_PLAN = {"input_mode": "raw_5m_to_daily", "source": "provider supplied raw5m matrices", "source_bar_frequency": "5m", "output_frequency": "daily", "bar_scope_utc": "D [00:00,24:00) exactly288 grid bars", "signal_available_at": "After last D bar closes", "execution": "D+1 open", "window_units": {"intraday": "5m bars", "warmup": "calendar days"}, "quality_policy": "All raw fields finite; positive OHLC/activity; coherent high/low; 0<=taker<=q; q/volume within bar low/high; constant returns or missing days NaN; no filling", "aggregation_version": "intraday_sequence_v1", "formula": 'Leaders selected by mean quote activity over previous7 complete eligible days only. For each coin remove itself from leader set; require>=2 eligible leaders each bar. Historical beta=cov(own bar r,leave-self-out group r)/var(group r), >=1000 prior pairs. Current group shock=sum final24 group r; own response=sum final24 own r. Gap=beta*shock-own_response. Own P=final24 quote-weighted f. Alignment=clip(1+sign(shock)*P/0.5,0,2)/2. Candidate=Gap*Alignment, control=Gap, state=Alignment. No beta or leader identity fit on current/future day; insufficient history NaN.'}

def measurement_components(data_ctx):
    p=SETTING['params'];result=None;history=deque(maxlen=p['history_days'])
    for day,a,good,result in panels(data_ctx,p):
        prior=list(history)
        if a is not None and len(prior)==p['history_days'] and all(h is not None for h in prior):
            # Leader identities freeze before D; nonmembers never contribute.
            hq=np.stack([h['activity'] for h in prior])
            history_complete=np.isfinite(hq).all(axis=0)
            activity=np.where(history_complete,np.mean(hq,axis=0),-np.inf)
            order=np.argsort(-activity,kind='stable')
            leaders=order[np.isfinite(activity[order])][:p['leader_count']]
            for j in np.flatnonzero(good):
                group=leaders[leaders!=j]
                if len(group)<p['min_group']: continue
                xs=[];ys=[]
                for h in prior:
                    ok=h['eligible'][:,group].sum(axis=1)>=p['min_group']
                    ok &= h['eligible'][:,j]
                    count=h['eligible'][:,group].sum(axis=1)
                    gx=np.sum(np.where(h['eligible'][:,group],h['r'][:,group],0),axis=1)/np.maximum(count,1)
                    xs.append(gx[ok]);ys.append(h['r'][ok,j])
                x=np.concatenate(xs);y=np.concatenate(ys)
                if len(x)<p['min_history_pairs'] or min(np.std(x),np.std(y))<=p['epsilon']: continue
                beta=np.mean((x-x.mean())*(y-y.mean()))/np.var(x)
                w=p['response_bars'];elig=a['eligible'][-w:,group]
                count=elig.sum(axis=1)
                if (count<p['min_group']).any(): continue
                market=np.sum(np.where(elig,a['r'][-w:,group],0),axis=1)/count
                shock=market.sum()
                if abs(shock)<=p['epsilon']: continue
                response=a['r'][-w:,j].sum();q=a['quote_volume'][-w:,j]
                pressure=np.sum(q*a['f'][-w:,j])/q.sum()
                alignment=np.clip(1+np.sign(shock)*pressure/p['flow_alignment_scale'],0,2)/2
                gap=beta*shock-response;row=result['candidate'].index.get_loc(day)
                result['candidate'].iloc[row,j]=gap*alignment
                result['control'].iloc[row,j]=gap
                result['state'].iloc[row,j]=alignment
        if a is None: history.append(None)
        else:
            # Freeze a prior-day valid-member support summary; incomplete days excluded.
            a['eligible'] &= good[None,:]
            history.append({'activity':np.where(good,a['quote_volume'].mean(axis=0),np.nan),
                            'r':a['r'],'eligible':a['eligible']})
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
