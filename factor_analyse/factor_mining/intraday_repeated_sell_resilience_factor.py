"""For consecutive 12-bar sell-pressure blocks, matched net-selling-imbalance quote masses (Q*max(-F,0), not gross sell turnover) (ratio 0.5..2) with flow imbalance<=-0.1: I=-sum(bar log return)/sell_share. Candidate=mean(I_earlier-I_later), control=mean(-I_later), state=mean(sell_share_later). Requires >=1 matched pair, otherwise NaN. Lower subsequent matched-pressure impact predicts positive recovery.

Signal observable after D UTC close; execution at D+1 open. Fixed +1 hypothesis.
"""
import numpy as np
from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels, volume_segments, partial_corr

TYPE = "regular"
META = {"factor_name": 'intraday_repeated_sell_resilience_factor', "author": "local", "level": "daily", "category": "microstructure", "description": 'For consecutive 12-bar sell-pressure blocks, matched net-selling-imbalance quote masses (Q*max(-F,0), not gross sell turnover) (ratio 0.5..2) with flow imbalance<=-0.1: I=-sum(bar log return)/sell_share. Candidate=mean(I_earlier-I_later), control=mean(-I_later), state=mean(sell_share_later). Requires >=1 matched pair, otherwise NaN. Lower subsequent matched-pressure impact predicts positive recovery.'}
SETTING = {"data_needed": FIELDS.copy(), "data_frequency": "5m", "intraday_window_minutes": 1440, "context_eligible": True, "universe": "historical_top50", "warmup_bars": 0, "preprocessing": "none", "params": {'bars_per_day': 288, 'epsilon': 1e-12, 'vwap_tolerance': 1e-08, 'block_bars': 12, 'sell_threshold': 0.1, 'pressure_ratio_min': 0.5, 'pressure_ratio_max': 2.0, 'min_pairs': 1}, "factor_direction": 1}
ITER_NOTE = {"op_type": "add_factor", "hypothesis": 'Observed active selling may be absorbed more readily as liquidity supply rebuilds. OHLCV cannot identify suppliers or inventories.', "change": 'For consecutive 12-bar sell-pressure blocks, matched net-selling-imbalance quote masses (Q*max(-F,0), not gross sell turnover) (ratio 0.5..2) with flow imbalance<=-0.1: I=-sum(bar log return)/sell_share. Candidate=mean(I_earlier-I_later), control=mean(-I_later), state=mean(sell_share_later). Requires >=1 matched pair, otherwise NaN. Lower subsequent matched-pressure impact predicts positive recovery.', "expected": "Fixed positive next-open rb1 return association; no sign/parameter search", "is_result": "PREREGISTERED_NOT_EVALUATED"}
SEMANTIC_PLAN = {"event": {"id": 'intraday_structure', "statement": 'For consecutive 12-bar sell-pressure blocks, matched net-selling-imbalance quote masses (Q*max(-F,0), not gross sell turnover) (ratio 0.5..2) with flow imbalance<=-0.1: I=-sum(bar log return)/sell_share. Candidate=mean(I_earlier-I_later), control=mean(-I_later), state=mean(sell_share_later). Requires >=1 matched pair, otherwise NaN. Lower subsequent matched-pressure impact predicts positive recovery.'}, "context": None, "qualities": [{"id": "taker_confirm", "statement": "Observable active-flow timing or conditioning"}], "direction": {"id": 'reversal', "statement": "Fixed prior sign +1"}, "output": {"id": "rank", "statement": "Daily continuous candidate"}, "mechanism": 'Observed active selling may be absorbed more readily as liquidity supply rebuilds. OHLCV cannot identify suppliers or inventories.', "fields": FIELDS.copy(), "expected_horizon": "1d", "invalidation": "Nonpositive candidate-minus-control conditional rank-return slope or support failure", "search_mode": "explore", "semantic_key": "intraday_structure|-|taker_confirm|reversal|rank"}
MECHANISM_CARD = {"mechanism_id": 'repeated_sell_resilience', "proxy_id": 'intraday_repeated_sell_resilience_factor', "actors_and_constraint": 'Observed active selling may be absorbed more readily as liquidity supply rebuilds. OHLCV cannot identify suppliers or inventories.', "payoff_channel": "The fixed directional mechanism may complete after next open", "state_and_timing": "Full day D information only; state>0 preregistered condition", "observable_mapping": 'For consecutive 12-bar sell-pressure blocks, matched net-selling-imbalance quote masses (Q*max(-F,0), not gross sell turnover) (ratio 0.5..2) with flow imbalance<=-0.1: I=-sum(bar log return)/sell_share. Candidate=mean(I_earlier-I_later), control=mean(-I_later), state=mean(sell_share_later). Requires >=1 matched pair, otherwise NaN. Lower subsequent matched-pressure impact predicts positive recovery.', "competing_explanation": "Price/flow timing may reflect contemporaneous information or noise; identity unobservable", "novel_prediction": "Candidate has positive incremental return association versus its ablation control within state>0", "minimal_test": {"direction": 1, "rebalance_days": 1, "n_groups": 5, "primary_contrast": "Datewise rank-return slope(candidate)-rank-return slope(control), within state>0, next-open rb1", "support": "Strict complete eligible coherent288-bar day; native event/pair/history support; no missing fill", "decision": "Fixed-plan IS evidence only; no sign flip"}, "evidence_plan_ref": "outputs/factor_mine_intraday_six_20261007/evidence_plan.json#intraday_repeated_sell_resilience_factor", "source_and_transfer": "Economic hypothesis implemented with raw bar proxies; not established empirical alpha"}
DATA_PLAN = {"input_mode": "raw_5m_to_daily", "source": "provider supplied raw5m matrices", "source_bar_frequency": "5m", "output_frequency": "daily", "bar_scope_utc": "D [00:00,24:00) exactly288 grid bars", "signal_available_at": "After last D bar closes", "execution": "D+1 open", "window_units": {"intraday": "5m bars", "warmup": "calendar days"}, "quality_policy": "All raw fields finite; positive OHLC/activity; coherent high/low; 0<=taker<=q; q/volume within bar low/high; constant returns or missing days NaN; no filling", "aggregation_version": "intraday_sequence_v1", "formula": 'For consecutive 12-bar sell-pressure blocks, matched net-selling-imbalance quote masses (Q*max(-F,0), not gross sell turnover) (ratio 0.5..2) with flow imbalance<=-0.1: I=-sum(bar log return)/sell_share. Candidate=mean(I_earlier-I_later), control=mean(-I_later), state=mean(sell_share_later). Requires >=1 matched pair, otherwise NaN. Lower subsequent matched-pressure impact predicts positive recovery.'}

def measurement_components(data_ctx):
    p=SETTING['params']; result=None
    for day,a,good,result in panels(data_ctx,p):
        if a is None: continue
        w=p['block_bars'];q=a['quote_volume'];f=a['f'];r=a['r']
        for j in np.flatnonzero(good):
            qb=q[:,j].reshape(-1,w).sum(axis=1)
            fb=(q[:,j]*f[:,j]).reshape(-1,w).sum(axis=1)/qb
            rb=r[:,j].reshape(-1,w).sum(axis=1)
            events=np.flatnonzero(fb<=-p['sell_threshold'])
            earlier,later=events[:-1],events[1:]
            sell=qb*np.maximum(-fb,0)
            ratio=sell[later]/sell[earlier]
            matched=(ratio>=p['pressure_ratio_min'])&(ratio<=p['pressure_ratio_max'])
            earlier,later=earlier[matched],later[matched]
            if len(later)<p['min_pairs']: continue
            impact=-rb/np.maximum(-fb,p['epsilon'])
            result['candidate'].iloc[result['candidate'].index.get_loc(day),j]=np.mean(impact[earlier]-impact[later])
            result['control'].iloc[result['candidate'].index.get_loc(day),j]=np.mean(-impact[later])
            result['state'].iloc[result['candidate'].index.get_loc(day),j]=np.mean(-fb[later])
    return result


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
