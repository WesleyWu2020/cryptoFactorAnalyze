"""Residual upside jump mass weighted by observable post-event buy-pressure fade.

Full-day descriptive measurement, available only after UTC close. Flow is a
proxy for aggressor pressure; investor identity and news content are unknown.
"""
from copy import deepcopy
import numpy as np

from factor_analyse.factor_mining._intraday_sequence import FIELDS, panels
from factor_analyse.factor_mining import intraday_idiosyncratic_upside_jump_factor as residual_jump

TYPE = 'regular'
META = {'factor_name': 'intraday_jump_flow_exhaustion_factor', 'author': 'local',
        'level': 'daily', 'category': 'microstructure',
        'description': '20d residual upside jump share weighted by post-event vs late buy pressure'}
SETTING = deepcopy(residual_jump.SETTING)
SETTING['params'].update(post_bars=12, late_bars=12)
ITER_NOTE = {
    'op_type': 'add_factor',
    'hypothesis': 'Unconditional residual jump share failed IS; fading post-jump buy pressure may distinguish temporary overpricing from persistent information pressure',
    'change': 'Retain causal lag20 beta, residual jump threshold,20d smoothing and direction; weight positive residual jump variance before final24bars by signed positive-flow change from following12 to final12bars',
    'expected': 'Higher fading-buy-pressure weighted jump mass predicts lower next-open return; versus matched jump-mass control, negative rank-return slope strengthens in positive-fade state',
    'evidence_plan_ref': 'outputs/factor_mine_jump_flow_response_20261021/plan.json#evidence',
}
MECHANISM_CARD = {
    'mechanism_id': 'lottery_demand_extreme_upside_overpricing',
    'proxy_id': 'lag20_loo_residual_upjump_mass_post12_minus_late12_positive_flow_mean20',
    'actors_and_constraint': 'Temporary speculative buying may unwind after pressure fades; informed or sustained demand may instead persist. Neither participant identity nor information is observed',
    'payoff_channel': 'Incomplete correction of temporary pressure may continue after next open; rapid intraday exhaustion could remove all tradeable effect',
    'state_and_timing': 'All event and response bars from completed day D; previous20calendar days beta and20day mean. Entry D+1 open',
    'observable_mapping': 'ri-lag_beta*equalweight_other_PIT_r; positive3sigmaBV jumps times positive-taker-flow decline. Proxy only, not identified private news, attention or liquidation',
    'competing_explanation': 'Persistent informed flow supports prices; generic signed late flow or volatility explains ranking instead of event-specific exhaustion',
    'novel_prediction': 'Signed post-event flow fade differentiates equal jump mass; prior price-led-attention required delayed activity bursts after raw two-sided earliest event, not residual jump composition',
    'minimal_test': ITER_NOTE['evidence_plan_ref'],
    'source_and_transfer': 'arXiv1412.4503 Bitcoin metaorders motivate temporary/permanent distinction;2026 JFM101047 and IREF105876 publisher search abstracts only (full pages unavailable).5m bars cannot replicate metaorder/orderbook identification; daily alpha unproven',
}
SEMANTIC_PLAN = {
    'event': {'id': 'intraday_structure', 'statement': 'Post-positive-residual-jump pressure sequence'},
    'context': None,
    'qualities': [{'id': 'taker_confirm', 'statement': 'Signed post-event vs final-hour positive taker flow'},
                  {'id': 'persistence', 'statement': 'Complete20calendar day mean'}],
    'direction': {'id': 'reversal', 'statement': 'Temporary upside demand fading predicts reversal'},
    'output': {'id': 'rank', 'statement': 'Daily MAD rank'},
    'fields': FIELDS.copy(), 'expected_horizon': '1d', 'MECHANISM_CARD': MECHANISM_CARD,
    'semantic_mutation': {'parent': 'intraday_idiosyncratic_upside_jump_factor',
                          'changed': 'tail_asymmetry/persistence -> intraday_structure/persistence,taker_confirm; event-window matched control; same lineage and original cumulative budget'},
}
DATA_PLAN = deepcopy(residual_jump.DATA_PLAN)
DATA_PLAN.update(source_snapshot_ref='outputs/factor_mine_jump_flow_response_20261021/plan.json#snapshot',
                 aggregation_version='residual_jump_post_late_pressure_v1',
                 event_support='k<264; following12 bars exclude event; final12 disjoint; every eligible positive jump weighted by residual squared return; overlapping event-response windows are not independent samples',
                 quality_policy=residual_jump.DATA_PLAN['quality_policy']+'; legal no eligible event0; no post/late positive buy pressure0; continued buying gives signed negative score')


def _daily_response(residual, quote, flow, good, params):
    """One completed day's arrays -> matching candidate/control/state arrays."""
    n = params['bars_per_day']
    rv = np.sum(residual ** 2, axis=0)
    bv = np.pi / 2 * n / (n - 1) * np.sum(np.abs(residual[1:]) * np.abs(residual[:-1]), axis=0)
    threshold = params['jump_sigma'] * np.sqrt(bv / n)
    supported = good & np.isfinite(rv) & (rv > params['epsilon'] ** 2)
    size = residual.shape[1]
    output = {key: np.full(size, np.nan) for key in ('candidate', 'control', 'state', 'event_count')}
    post, late = params['post_bars'], params['late_bars']
    for j in np.flatnonzero(supported):
        events = np.flatnonzero(residual[:n-post-late, j] > threshold[j])
        last = max(float(np.sum(quote[-late:, j] * flow[-late:, j]) / np.sum(quote[-late:, j])), 0.)
        mass = residual[events, j] ** 2 / rv[j]
        fades = np.array([max(float(np.sum(quote[k+1:k+1+post, j] * flow[k+1:k+1+post, j]) /
                                   np.sum(quote[k+1:k+1+post, j])), 0.) - last for k in events])
        output['candidate'][j] = np.sum(mass * fades)
        output['control'][j] = np.sum(mass)
        output['state'][j] = np.sum(mass * np.maximum(fades, 0.))
        output['event_count'][j] = len(events)
    return output


def measurement_components(data_ctx):
    # Reuse the frozen predecessor's tested lagged centered OLS rather than
    # duplicating beta estimation. A second in-memory day pass builds responses.
    beta = residual_jump.measurement_components(data_ctx)['state']
    p = SETTING['params']
    result = None
    for day, a, good, result in panels(data_ctx, p):
        if a is None:
            continue
        r = a['r']
        count = good.sum() - good.astype(int)
        total = np.where(good[None, :], r, 0.).sum(axis=1, keepdims=True)
        market = (total - np.where(good[None, :], r, 0.)) / np.maximum(count, 1)[None, :]
        residual = r - market * beta.loc[day].to_numpy()[None, :]
        out = _daily_response(residual, a['quote_volume'], a['f'], good & (count >= p['min_other_members']), p)
        for key in ('candidate', 'control', 'state'):
            result[key].loc[day] = out[key]
    if result is None:
        raise ValueError('nonempty five-minute context required')
    w = p['smoothing']
    return {key: value.rolling(w, min_periods=w).mean() for key, value in result.items()}


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['candidate']
