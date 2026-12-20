import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[2] / 'outputs/factor_mine_intraday_six_20261007/run_batch.py'

def module():
    assert PATH.exists(), 'batch runner is not implemented yet'
    spec = importlib.util.spec_from_file_location('six_runner', PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def test_missing_formal_metric_fails_and_negative_ic_cannot_pass():
    m = module()
    sample={'ic': {'rank_ic_mean': -.04,'icir': .2,'t_stat': 3}, 'coverage': {'mean_label_coverage': .9}}
    net={'annual_return': .2,'sharpe':2,'max_drawdown':.1,'turnover':.4}
    failures=m.is_failures(sample,net,.2,.8)
    assert 'RankIC_direction' in failures
    net['sharpe']=None
    assert 'sharpe' in m.is_failures(sample,net,.2,.8)
    assert 'signal_coverage' in m.is_failures(sample,net,.2,.4)

def test_date_block_interval_keeps_positive_constant_and_nan_absence():
    m=module()
    result=m.block_interval(pd.Series(np.ones(100)*.2))
    assert np.allclose(result,[.2,.2])
    assert m.block_interval(pd.Series([np.nan])) is None

def test_expanding_fit_never_uses_unmatured_month_labels():
    m=module()
    dates=pd.date_range('2024-01-01','2025-12-31')
    cols=list('ABCDEFGHIJKL')
    rng=np.random.default_rng(71)
    x=pd.DataFrame(rng.normal(size=(len(dates),len(cols))),index=dates,columns=cols)
    y=.02*x
    f=x.copy()
    pred,folds=m.incremental_sequence([x],f,y,horizon=1)
    assert len(pred)>300 and len(folds)==12
    for row in folds:
        assert pd.Timestamp(row['max_train_signal'])+pd.Timedelta(days=2)<=pd.Timestamp(row['prediction_start'])
    y2=y.copy(); y2.loc['2025-06-01':]+=100
    pred2,_=m.incremental_sequence([x],f,y2,horizon=1)
    pd.testing.assert_frame_equal(pred.loc[:'2025-05-31'],pred2.loc[:'2025-05-31'])

def test_cost_wear_requires_observed_gross_and_safe_null_metrics():
    m=module()
    assert not m.cost_wear({'annual_return':.2},{'annual_return':None,'sharpe':None,'turnover':None})
    assert not m.cost_wear({'annual_return':None},{'annual_return':-.2,'sharpe':-.1,'turnover':2})
    assert m.cost_wear({'annual_return':.2},{'annual_return':-.1,'sharpe':-.3,'turnover':1.2})

def test_bootstrap_counts_calendar_days_without_compressing_missing_dates():
    m=module()
    dates=pd.date_range('2025-01-01',periods=100)
    series=pd.Series(np.arange(100,dtype=float)/100,index=dates)
    series.iloc[1::2]=np.nan
    series.iloc[-1]=.99
    assert m.block_interval(series)==m.block_interval(series.dropna())

def test_frozen_registration_rejects_modified_runner_and_plan():
    m=module()
    import hashlib,json
    plan={'runner_sha256':'frozen-runtime','scope':{'horizon':1}}
    plan['artifact_hash']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    m.verify_plan(plan,'frozen-runtime')
    import pytest
    with pytest.raises(RuntimeError,match='runner'):
        m.verify_plan(plan,'changed-runtime')
    plan['scope']['horizon']=3
    with pytest.raises(RuntimeError,match='plan'):
        m.verify_plan(plan,'frozen-runtime')

def test_empty_incremental_support_preserves_calendar_and_returns_no_ratio():
    m=module()
    dates=pd.date_range('2024-01-01','2025-12-31')
    empty=pd.DataFrame(np.nan,index=dates,columns=list('ABCDEFGHIJKL'))
    seq,folds=m.incremental_sequence([empty],empty,empty)
    assert len(seq)==365 and seq.delta_loss.notna().sum()==0 and folds==[]
    assert m.relative_improvement(None,seq.baseline_loss.mean()) is None
    assert m.relative_improvement(1.,0.) is None
    assert m.evidence_status(None,None,0)=='INCONCLUSIVE'
