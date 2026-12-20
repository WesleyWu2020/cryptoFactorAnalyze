"""A=partial_corr(f[k-1],r[k]|r[k-1])-partial_corr(r[k-1],f[k]|f[k-1]). P=quote-weighted final12 flow. Candidate=A*P, control=P, state=A. All within-day descriptive correlations, >=240 paired bars; no forecast fit. Positive asymmetry condition predicts continuation along recent pressure.

Signal observable after D UTC close; execution at D+1 open. Fixed +1 hypothesis.
"""
import numpy as np
from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels, volume_segments, partial_corr

TYPE = "regular"
META = {"factor_name": 'intraday_flow_lead_asymmetry_factor', "author": "local", "level": "daily", "category": "microstructure", "description": 'A=partial_corr(f[k-1],r[k]|r[k-1])-partial_corr(r[k-1],f[k]|f[k-1]). P=quote-weighted final12 flow. Candidate=A*P, control=P, state=A. All within-day descriptive correlations, >=240 paired bars; no forecast fit. Positive asymmetry condition predicts continuation along recent pressure.'}
SETTING = {"data_needed": FIELDS.copy(), "data_frequency": "5m", "intraday_window_minutes": 1440, "context_eligible": True, "universe": "historical_top50", "warmup_bars": 0, "preprocessing": "none", "params": {'bars_per_day': 288, 'epsilon': 1e-12, 'vwap_tolerance': 1e-08, 'recent_bars': 12, 'min_pairs': 240}, "factor_direction": 1}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": 'Flow-first versus price-first timing distinguishes delayed price response from reactive trading, without identifying informed participants.', "change": 'A=partial_corr(f[k-1],r[k]|r[k-1])-partial_corr(r[k-1],f[k]|f[k-1]). P=quote-weighted final12 flow. Candidate=A*P, control=P, state=A. All within-day descriptive correlations, >=240 paired bars; no forecast fit. Positive asymmetry condition predicts continuation along recent pressure.', "expected": "Fixed positive next-open rb1 return association; no sign/parameter search", "is_result": "PREREGISTERED_NOT_EVALUATED"}
SEMANTIC_PLAN = {"event": {"id": 'intraday_structure', "statement": 'A=partial_corr(f[k-1],r[k]|r[k-1])-partial_corr(r[k-1],f[k]|f[k-1]). P=quote-weighted final12 flow. Candidate=A*P, control=P, state=A. All within-day descriptive correlations, >=240 paired bars; no forecast fit. Positive asymmetry condition predicts continuation along recent pressure.'}, "context": None, "qualities": [{"id": "taker_confirm", "statement": "Observable active-flow timing or conditioning"}], "direction": {"id": 'continuation', "statement": "Fixed prior sign +1"}, "output": {"id": "rank", "statement": "Daily continuous candidate"}, "mechanism": 'Flow-first versus price-first timing distinguishes delayed price response from reactive trading, without identifying informed participants.', "fields": FIELDS.copy(), "expected_horizon": "1d", "invalidation": "Nonpositive candidate-minus-control conditional rank-return slope or support failure", "search_mode": "explore", "semantic_key": "intraday_structure|-|taker_confirm|continuation|rank"}
MECHANISM_CARD = {"mechanism_id": 'flow_lead_asymmetry', "proxy_id": 'intraday_flow_lead_asymmetry_factor', "actors_and_constraint": 'Flow-first versus price-first timing distinguishes delayed price response from reactive trading, without identifying informed participants.', "payoff_channel": "The fixed directional mechanism may complete after next open", "state_and_timing": "Full day D information only; state>0 preregistered condition", "observable_mapping": 'A=partial_corr(f[k-1],r[k]|r[k-1])-partial_corr(r[k-1],f[k]|f[k-1]). P=quote-weighted final12 flow. Candidate=A*P, control=P, state=A. All within-day descriptive correlations, >=240 paired bars; no forecast fit. Positive asymmetry condition predicts continuation along recent pressure.', "competing_explanation": "Price/flow timing may reflect contemporaneous information or noise; identity unobservable", "novel_prediction": "Candidate has positive incremental return association versus its ablation control within state>0", "minimal_test": {"direction": 1, "rebalance_days": 1, "n_groups": 5, "primary_contrast": "Datewise rank-return slope(candidate)-rank-return slope(control), within state>0, next-open rb1", "support": "Strict complete eligible coherent288-bar day; native event/pair/history support; no missing fill", "decision": "Fixed-plan IS evidence only; no sign flip"}, "evidence_plan_ref": "outputs/factor_mine_intraday_six_20261007/evidence_plan.json#intraday_flow_lead_asymmetry_factor", "source_and_transfer": "Economic hypothesis implemented with raw bar proxies; not established empirical alpha"}
DATA_PLAN = {"input_mode": "raw_5m_to_daily", "source": "provider supplied raw5m matrices", "source_bar_frequency": "5m", "output_frequency": "daily", "bar_scope_utc": "D [00:00,24:00) exactly288 grid bars", "signal_available_at": "After last D bar closes", "execution": "D+1 open", "window_units": {"intraday": "5m bars", "warmup": "calendar days"}, "quality_policy": "All raw fields finite; positive OHLC/activity; coherent high/low; 0<=taker<=q; q/volume within bar low/high; constant returns or missing days NaN; no filling", "aggregation_version": "intraday_sequence_v1", "formula": 'A=partial_corr(f[k-1],r[k]|r[k-1])-partial_corr(r[k-1],f[k]|f[k-1]). P=quote-weighted final12 flow. Candidate=A*P, control=P, state=A. All within-day descriptive correlations, >=240 paired bars; no forecast fit. Positive asymmetry condition predicts continuation along recent pressure.'}

def measurement_components(data_ctx):
    p=SETTING['params'];result=None
    for day,a,good,result in panels(data_ctx,p):
        if a is None: continue
        for j in np.flatnonzero(good):
            r,f,q=a['r'][:,j],a['f'][:,j],a['quote_volume'][:,j]
            if len(r)-1<p['min_pairs']: continue
            forward=partial_corr(f[:-1],r[1:],r[:-1],p['epsilon'])
            reverse=partial_corr(r[:-1],f[1:],f[:-1],p['epsilon'])
            if not np.isfinite(forward+reverse): continue
            asym=forward-reverse;w=p['recent_bars'];pressure=np.sum(q[-w:]*f[-w:])/np.sum(q[-w:])
            result['candidate'].iloc[result['candidate'].index.get_loc(day),j]=asym*pressure
            result['control'].iloc[result['control'].index.get_loc(day),j]=pressure
            result['state'].iloc[result['state'].index.get_loc(day),j]=asym
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
