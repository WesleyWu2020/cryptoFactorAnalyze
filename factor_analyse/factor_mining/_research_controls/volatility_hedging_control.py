"""Necessary own-volatility feedback control; diagnostic only, no alpha admission."""
from copy import deepcopy
from factor_analyse.factor_mining.volatility_hedging_factor import (
    SETTING as BASE_SETTING, measurement_components)
TYPE = 'regular'
META = {'factor_name': 'volatility_hedging_control', 'author': 'local', 'level': 'daily',
        'category': 'diagnostic', 'description': 'Same-mask partial return beta to own variance surprise'}
SETTING = deepcopy(BASE_SETTING)


def calc_factor(data_ctx):
    return measurement_components(data_ctx)['control']
