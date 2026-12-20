import numpy as np
import pandas as pd
import pytest
from scripts.audit_ga_event_timing import event_metadata


def bars(hour):
    d=pd.date_range('2024-07-01',periods=288,freq='5min')
    c=100*np.exp(np.arange(288)*.0001)
    q=np.full(288,100.)
    b=q/2
    b[hour*12:(hour+1)*12]=80.
    return pd.DataFrame(dict(date=d,close_time=d+pd.Timedelta(minutes=5)-pd.Timedelta(milliseconds=1),
        open=np.r_[100.,c[:-1]],close=c,quote_volume=q,taker_buy_quote_volume=b))


@pytest.mark.parametrize('hour',[0,11,22])
def test_hour_mapping_and_causal_cutoff(hour):
    f=bars(hour)
    m=event_metadata(f)
    assert m['event_hour']==hour and m['response_to_next_open_hours']==22-hour
    assert m['pressure']==pytest.approx(.6)
    later=pd.concat([f,bars(hour).assign(date=lambda x:x.date+pd.Timedelta(days=1))])
    pd.testing.assert_frame_equal(later.iloc[:288],f)
    assert event_metadata(later.iloc[:288])==m


def test_earliest_tie_and_last_hour_excluded():
    f=bars(1)
    f.loc[36:47,'taker_buy_quote_volume']=80.
    f.loc[276:287,'taker_buy_quote_volume']=100.
    assert event_metadata(f)['event_hour']==1


def test_missing_bar_and_invalid_close_refused():
    f=bars(1)
    with pytest.raises(ValueError):event_metadata(f.iloc[1:])
    f.loc[0,'close_time']+=pd.Timedelta(milliseconds=1)
    with pytest.raises(ValueError):event_metadata(f)
