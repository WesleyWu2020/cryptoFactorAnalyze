"""Finite, versioned event-pressure/response hypothesis and necessary controls.

This bank is research only. It does not register a discovered alpha or change
the standard baseline bank, direction calibration, or admission rules.
"""
from .daily_intraday.expression import Node


def research_bank():
    pressure = Node('event_pressure_5m_daily_v4')
    response = Node('event_response_5m_daily_v4')
    magnitude = Node('abs', (pressure,))
    # Fix the smoothing before labels. The existing parameter gate checks 16/24
    # days at perturbation=.2, rather than selecting a winning window.
    def smooth(node):
        return Node('rolling_mean_available', (node,), window=20)
    return {
        'pressure_magnitude': smooth(magnitude),
        'response': smooth(response),
        'interaction': smooth(Node('multiply', (magnitude, response))),
        'daily_pressure': smooth(Node('taker_quote_ratio')),
        'daily_return': smooth(Node('return_1d')),
    }


MECHANISM_CARD = {
    'mechanism_id': 'pressure_conditioned_response_continuation',
    'proxy_id': 'max_absolute_hourly_signed_quote_pressure_next_hour_v4',
    'actors_and_constraint': 'Hypothesized delayed adjustment after aggressive flow; participant identity is unobserved.',
    'payoff_channel': 'Hypothesized persistence in post-pressure price response beyond next-open execution; unverified.',
    'state_and_timing': 'All event and following-hour observations lie inside a fully closed UTC day; next-day execution, hold 3 days.',
    'observable_mapping': 'Taker quote imbalance measures aggressive-flow pressure, not net inflow, liquidation, or inventory.',
    'competing_explanation': 'Response is only contemporaneous price adjustment or ordinary momentum, exhausted before next open.',
    'novel_prediction': 'Pressure magnitude times following response improves the fixed response-only/daily-pressure/daily-return controls.',
    'expected_raw_direction': 1,
    'direction_policy': 'GA still calibrates in 2024Q2; a negative calibrated direction cannot support this positive-direction mechanism.',
    'minimal_test': 'One fixed five-member bank; fixed 20-day smoothing and 16/24-day parameter neighbors; no sign/window grid.',
    'source_and_transfer': 'Exploratory hypothesis from saved training redundancy/quality diagnostics; no external empirical mechanism claim.',
}
