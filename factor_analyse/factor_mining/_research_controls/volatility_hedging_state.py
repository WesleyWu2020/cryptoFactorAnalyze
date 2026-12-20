"""Native positive broad variance surprise state; diagnostic only."""
from copy import deepcopy
from factor_analyse.factor_mining.volatility_hedging_factor import (
    SETTING as BASE_SETTING, measurement_components)
TYPE = 'regular'
META = {'factor_name': 'volatility_hedging_state', 'author': 'local', 'level': 'daily',
        'category': 'diagnostic', 'description': 'Positive LOO broad log variance surprise at signal close'}
SETTING = deepcopy(BASE_SETTING)
SETTING['preprocessing'] = 'none'


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['state']
