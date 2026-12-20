import numpy as np
import pandas as pd
import pytest
from scipy.stats import t
from Genetic_Algorithm.pressure_inference_guard import guarded_interval


def series(n=361):
    return pd.Series(np.sin(np.arange(n)/19)+.1*np.cos(np.arange(n)/7),index=pd.date_range('2024-07-01',periods=n))


def test_hull_only_widens_original_and_correct_family_tail():
    s=series();original=[-.01,.01]
    r=guarded_interval(s,original_interval=original)
    assert r['interval'][0]<=original[0] and r['interval'][1]>=original[1]
    assert r['critical_t']==pytest.approx(t.ppf(1-.05/6,5))
    assert r['estimate']==s.mean() and r['degrees_of_freedom']==5
    assert not r['deployed']


def test_unequal_groups_keep_daily_mean_center():
    s=series();r=guarded_interval(s,original_interval=[-10,10])
    assert np.mean(r['group_estimates'])==pytest.approx(s.mean(),abs=1e-14)
    assert r['group_standard_error']==pytest.approx(np.std(r['group_estimates'],ddof=1)/np.sqrt(6))
    assert r['group_statistic']==pytest.approx(s.mean()/r['group_standard_error'])


@pytest.mark.parametrize('case',['nan','gap','duplicate','short','constant'])
def test_missing_degenerate_or_invalid_calendar_refuses(case):
    s=series()
    if case=='nan':s.iloc[4]=np.nan
    elif case=='gap':s=s.drop(s.index[4])
    elif case=='duplicate':s.index=pd.DatetimeIndex([s.index[0]]+list(s.index[:-1]))
    elif case=='short':s=s.iloc[:119]
    else:s[:]=1.
    assert guarded_interval(s,original_interval=[-1,1])['status']=='UNAVAILABLE'


def test_does_not_bypass_original_interval_failure():
    r=guarded_interval(series(),original_interval=[np.nan,1])
    assert r['status']=='UNAVAILABLE'


def test_later_dates_cannot_change_original_group_data():
    s=series();cutoff=s.index[179]
    prefix=s.loc[:cutoff].copy()
    s.loc[s.index>cutoff]=1e8
    pd.testing.assert_series_equal(s.loc[:cutoff],prefix)
    assert guarded_interval(s.loc[:cutoff],original_interval=[-1,1])==guarded_interval(prefix,original_interval=[-1,1])
