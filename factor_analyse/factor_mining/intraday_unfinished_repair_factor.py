"""Earliest bar after12 and before final12 with negative r, f<=-0.1, q>=daily80th percentile. Anchor=sum pre12 q/sum pre12 volume. G=max(log(anchor/final_close),0). Fade=max(sell_share_event-sell_share_post,0)/sell_share_event. Candidate=G*Fade, control=G, state=Fade. Event absent NaN; complete repair legitimately zero gap.

Signal observable after D UTC close; execution at D+1 open. Fixed +1 hypothesis.
"""
import numpy as np
from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels, volume_segments, partial_corr

TYPE = "regular"
META = {"factor_name": 'intraday_unfinished_repair_factor', "author": "local", "level": "daily", "category": "microstructure", "description": 'Earliest bar after12 and before final12 with negative r, f<=-0.1, q>=daily80th percentile. Anchor=sum pre12 q/sum pre12 volume. G=max(log(anchor/final_close),0). Fade=max(sell_share_event-sell_share_post,0)/sell_share_event. Candidate=G*Fade, control=G, state=Fade. Event absent NaN; complete repair legitimately zero gap.'}
SETTING = {"data_needed": FIELDS.copy(), "data_frequency": "5m", "intraday_window_minutes": 1440, "context_eligible": True, "universe": "historical_top50", "warmup_bars": 0, "preprocessing": "none", "params": {'bars_per_day': 288, 'epsilon': 1e-12, 'vwap_tolerance': 1e-08, 'pre_bars': 12, 'post_bars': 12, 'shock_quantile': 0.8, 'sell_threshold': 0.1}, "factor_direction": 1}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": 'Temporary selling leaves a displacement from the pre-event transacted-price anchor; fading selling with unfinished repair predicts further recovery. Anchor is a traded-price proxy, not fair value.', "change": 'Earliest bar after12 and before final12 with negative r, f<=-0.1, q>=daily80th percentile. Anchor=sum pre12 q/sum pre12 volume. G=max(log(anchor/final_close),0). Fade=max(sell_share_event-sell_share_post,0)/sell_share_event. Candidate=G*Fade, control=G, state=Fade. Event absent NaN; complete repair legitimately zero gap.', "expected": "Fixed positive next-open rb1 return association; no sign/parameter search", "is_result": "PREREGISTERED_NOT_EVALUATED"}
SEMANTIC_PLAN = {"event": {"id": 'large_move', "statement": 'Earliest bar after12 and before final12 with negative r, f<=-0.1, q>=daily80th percentile. Anchor=sum pre12 q/sum pre12 volume. G=max(log(anchor/final_close),0). Fade=max(sell_share_event-sell_share_post,0)/sell_share_event. Candidate=G*Fade, control=G, state=Fade. Event absent NaN; complete repair legitimately zero gap.'}, "context": None, "qualities": [{"id": "taker_confirm", "statement": "Observable active-flow timing or conditioning"}], "direction": {"id": 'reversal', "statement": "Fixed prior sign +1"}, "output": {"id": "rank", "statement": "Daily continuous candidate"}, "mechanism": 'Temporary selling leaves a displacement from the pre-event transacted-price anchor; fading selling with unfinished repair predicts further recovery. Anchor is a traded-price proxy, not fair value.', "fields": FIELDS.copy(), "expected_horizon": "1d", "invalidation": "Nonpositive candidate-minus-control conditional rank-return slope or support failure", "search_mode": "explore", "semantic_key": "large_move|-|taker_confirm|reversal|rank"}
MECHANISM_CARD = {"mechanism_id": 'unfinished_repair', "proxy_id": 'intraday_unfinished_repair_factor', "actors_and_constraint": 'Temporary selling leaves a displacement from the pre-event transacted-price anchor; fading selling with unfinished repair predicts further recovery. Anchor is a traded-price proxy, not fair value.', "payoff_channel": "The fixed directional mechanism may complete after next open", "state_and_timing": "Full day D information only; state>0 preregistered condition", "observable_mapping": 'Earliest bar after12 and before final12 with negative r, f<=-0.1, q>=daily80th percentile. Anchor=sum pre12 q/sum pre12 volume. G=max(log(anchor/final_close),0). Fade=max(sell_share_event-sell_share_post,0)/sell_share_event. Candidate=G*Fade, control=G, state=Fade. Event absent NaN; complete repair legitimately zero gap.', "competing_explanation": "Price/flow timing may reflect contemporaneous information or noise; identity unobservable", "novel_prediction": "Candidate has positive incremental return association versus its ablation control within state>0", "minimal_test": {"direction": 1, "rebalance_days": 1, "n_groups": 5, "primary_contrast": "Datewise rank-return slope(candidate)-rank-return slope(control), within state>0, next-open rb1", "support": "Strict complete eligible coherent288-bar day; native event/pair/history support; no missing fill", "decision": "Fixed-plan IS evidence only; no sign flip"}, "evidence_plan_ref": "outputs/factor_mine_intraday_six_20261007/evidence_plan.json#intraday_unfinished_repair_factor", "source_and_transfer": "Economic hypothesis implemented with raw bar proxies; not established empirical alpha"}
DATA_PLAN = {"input_mode": "raw_5m_to_daily", "source": "provider supplied raw5m matrices", "source_bar_frequency": "5m", "output_frequency": "daily", "bar_scope_utc": "D [00:00,24:00) exactly288 grid bars", "signal_available_at": "After last D bar closes", "execution": "D+1 open", "window_units": {"intraday": "5m bars", "warmup": "calendar days"}, "quality_policy": "All raw fields finite; positive OHLC/activity; coherent high/low; 0<=taker<=q; q/volume within bar low/high; constant returns or missing days NaN; no filling", "aggregation_version": "intraday_sequence_v1", "formula": 'Earliest bar after12 and before final12 with negative r, f<=-0.1, q>=daily80th percentile. Anchor=sum pre12 q/sum pre12 volume. G=max(log(anchor/final_close),0). Fade=max(sell_share_event-sell_share_post,0)/sell_share_event. Candidate=G*Fade, control=G, state=Fade. Event absent NaN; complete repair legitimately zero gap.'}

def measurement_components(data_ctx):
    p=SETTING['params'];result=None
    for day,a,good,result in panels(data_ctx,p):
        if a is None: continue
        for j in np.flatnonzero(good):
            q,f,r=a['quote_volume'][:,j],a['f'][:,j],a['r'][:,j]
            events=np.flatnonzero((q>=np.quantile(q,p['shock_quantile']))&(r<0)&(f<=-p['sell_threshold']))
            events=events[(events>=p['pre_bars'])&(events<len(r)-p['post_bars'])]
            if not len(events): continue
            k=events[0];start=k-p['pre_bars']
            anchor=np.sum(q[start:k])/np.sum(a['volume'][start:k,j])
            gap=max(np.log(anchor/a['close'][-1,j]),0)
            post=max(-np.sum(q[k+1:]*f[k+1:])/np.sum(q[k+1:]),0)
            event=-f[k];fade=max(event-post,0)/event
            row=result['candidate'].index.get_loc(day)
            result['candidate'].iloc[row,j]=gap*fade
            result['control'].iloc[row,j]=gap
            result['state'].iloc[row,j]=fade
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
