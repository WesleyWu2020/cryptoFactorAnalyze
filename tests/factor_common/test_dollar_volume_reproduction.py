import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_common.data_provider import DataProvider
from factor_common.loader import load_factor


ROOT = Path(__file__).parents[2]
REFERENCE = Path('/Users/dmiwu/work/PythonProject/cryptoAlpha/alphas/submit/20260521')
NAMES = ('crypto_alpha_dollar_volume_var', 'crypto_alpha_dollar_volume_convergence_factor')


def original(name):
    path = REFERENCE / f'{name}.py'
    if not path.is_file():
        pytest.skip('external reference file unavailable; pure-formula tests still run')
    spec = importlib.util.spec_from_file_location('original_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def minute_input():
    index = pd.date_range('2023-12-01', periods=35*288, freq='5min', name='date')
    day = np.repeat(np.arange(35), 288)
    close = pd.DataFrame({'AUSDT': 100 + day*.3, 'BUSDT': 20 + day*.1}, index=index)
    volume = pd.DataFrame({'AUSDT': 10 + np.sin(np.arange(len(index))), 'BUSDT': 8+day}, index=index)
    quote = close * volume * 1.03
    return close, volume, quote


@pytest.mark.parametrize('name', NAMES)
def test_daily_formula_matches_original_on_identical_five_minute_inputs(name):
    close, volume, quote = minute_input()
    field = 'dollar_volume' if name == NAMES[0] else 'turnover'
    inputs = close * volume if field == 'dollar_volume' else quote
    expected = original(name).calc_factor({field: inputs}).resample('1440min',origin='epoch').last()
    daily = inputs.clip(lower=0).resample('1440min', origin='epoch', closed='left', label='left').sum()
    key = 'dollar_volume_5m_daily' if field == 'dollar_volume' else 'turnover_5m_daily'
    spec = load_factor(ROOT/'factor_analyse/factor_mining'/f'{name}.py')
    actual = spec.calc_factor({key: daily})
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(actual.loc[:'2023-12-30'], spec.calc_factor({key:daily.loc[:'2023-12-30']}))


def test_streamed_amount_fields_distinguish_close_volume_and_real_quote(h5_fixture, tmp_path):
    close, volume, quote = minute_input()
    root=tmp_path/'five_minute'
    frame=pd.DataFrame({'date':close.index, 'close':close.AUSDT, 'volume':volume.AUSDT,
                        'quote_volume':quote.AUSDT})
    frame['close_time']=frame.date+pd.Timedelta(minutes=5,milliseconds=-1)
    for month, bars in frame.groupby(frame.date.dt.strftime('%Y-%m')):
        path=root/'klines/AUSDT'/f'{month}.parquet';path.parent.mkdir(parents=True,exist_ok=True)
        bars.to_parquet(path,index=False)
    dp=DataProvider(h5_fixture,intraday_dir=root,as_of='2024-01-03')
    dollar=dp.get_single_data('dollar_volume_5m_daily',start='2023-12-01',end='2024-01-04')
    turnover=dp.get_single_data('turnover_5m_daily',start='2023-12-01',end='2024-01-04')
    expected=(close*volume).resample('1D').sum().loc[:'2024-01-03','AUSDT']
    np.testing.assert_allclose(dollar.AUSDT,expected)
    np.testing.assert_allclose(turnover.AUSDT,expected*1.03)
    assert dollar.index[-1]==pd.Timestamp('2024-01-03')
    # Preserve the original resample.sum convention for an all-empty symbol/day.
    assert dollar.BUSDT.eq(0).all()
    path=root/'klines/AUSDT/2024-01.parquet';bars=pd.read_parquet(path)
    bars.loc[bars.date.eq(pd.Timestamp('2024-01-02')), 'quote_volume']+=10
    bars.to_parquet(path,index=False)
    updated=dp.get_single_data('turnover_5m_daily',start='2023-12-01',end='2024-01-04')
    assert updated.loc['2024-01-02','AUSDT']==pytest.approx(turnover.loc['2024-01-02','AUSDT']+10)
    (root/'quality_exclusions.json').write_text(json.dumps([{'symbol':'AUSDT','date':'2024-01-02','reason':'source_conflict'}]))
    excluded=dp.get_single_data('turnover_5m_daily',start='2023-12-01',end='2024-01-04')
    assert pd.isna(excluded.loc['2024-01-02','AUSDT'])


@pytest.mark.parametrize('name',NAMES)
def test_formula_one_day_lag_and_complete_windows(name):
    daily=pd.DataFrame({'A':[1.,2.,3.,4.,5.]*6},index=pd.date_range('2024-01-01',periods=30,name='date'))
    key='dollar_volume_5m_daily' if name==NAMES[0] else 'turnover_5m_daily'
    spec=load_factor(ROOT/'factor_analyse/factor_mining'/f'{name}.py')
    first=spec.calc_factor({key:daily})
    assert first.iloc[:20].isna().all().all()
    assert first.iloc[20:].notna().all().all()
    changed=daily.copy();changed.iloc[25]=1e10
    second=spec.calc_factor({key:changed})
    pd.testing.assert_frame_equal(first.iloc[:26],second.iloc[:26])
    assert not first.iloc[26:].equals(second.iloc[26:])


def test_requested_signal_tail_is_not_silently_counted_as_settled():
    from scripts.reproduce_dollar_volume_factors import complete_signal_end
    assert complete_signal_end('2026-10-03','2026-10-03')==pd.Timestamp('2026-10-01')
    assert complete_signal_end('2025-12-31','2026-10-03')==pd.Timestamp('2025-12-31')


def test_certification_rejects_fallback_exit_despite_framework_complete_status():
    from scripts.reproduce_dollar_volume_factors import scenario_certification
    fallback={'status':'complete','diagnostics':{'unpriceable_forced_exits':[
        {'date':'2026-10-04','instrument':'BTCUSDT','price':100.}]}}
    assert scenario_certification(fallback)=={
        'certified':False,'reasons':['unpriceable_forced_exits']}
    assert scenario_certification({'status':'incomplete','diagnostics':{
        'halt_reason':'unresolved_funding_coverage'}})=={
        'certified':False,'reasons':['unresolved_funding_coverage']}
    assert scenario_certification({'status':'complete','diagnostics':{}})=={
        'certified':True,'reasons':[]}
