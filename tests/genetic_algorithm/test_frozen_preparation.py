from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import json
from pathlib import Path
import pandas as pd
import pytest
from Genetic_Algorithm import cost_fitness as cf
from Genetic_Algorithm.frozen_preparation import preparation_account_bundle,PreparationAccountBundle,current_preparation_bundle
from Genetic_Algorithm.search_budget import accounting_budget,backtest_category
from scripts.verify_ga_telemetry import synthetic_case,assert_same


def run(directory,run_id='cold',change=None,preparing=True,bundle=True):
    from contextlib import nullcontext
    data,cfg,values=synthetic_case()
    data=SimpleNamespace(**data.__dict__)
    # Isolate persistent reuse from the older in-memory preparation cache.
    cfg.behavior_account_search=False
    if change: data,cfg,values=change(data,cfg,values)
    scope=preparation_account_bundle(directory,campaign_id='synthetic-campaign',run_id=run_id) if bundle else nullcontext()
    with scope,accounting_budget(data,4,separate_preparation=True) as budget:
        budget.preparing=preparing
        with backtest_category('fixed_baselines'):
            result=cf.evaluate_dual_window(values,data,cfg,1,data.stage.start,data.stage.end,include_positions=True)
        report=budget.report()
    return result,report


@pytest.fixture(scope='module')
def cold_bundle(tmp_path_factory):
    directory=tmp_path_factory.mktemp('frozen-prep')
    result,report=run(directory)
    assert report['actual_calls']==report['preparation_used']==1
    return directory,result,report


def test_default_off_no_hash_or_bundle_report(tmp_path,monkeypatch):
    monkeypatch.setattr(PreparationAccountBundle,'key',lambda *a:pytest.fail('disabled bundle constructed identity'))
    _,report=run(tmp_path,bundle=False)
    assert report['actual_calls']==1 and 'preparation_bundle_reuse' not in report
    assert not list(tmp_path.iterdir()) and current_preparation_bundle() is None


def test_real_synthetic_cold_warm_exact_and_source_charge_not_recharged(cold_bundle):
    directory,cold,report=cold_bundle
    warm,budget=run(directory,'warm')
    assert_same(cold,warm)
    assert budget['actual_calls']==budget['used']==budget['preparation_used']==0
    reuse=budget['preparation_bundle_reuse']
    assert reuse=={'requests':1,'hits':1,'misses':0,'stores':0,'origin_calls_reused':1,'source_runs':{'cold':1}}
    assert report['preparation_bundle_reuse']['stores']==1
    warm['all_costs']['ledger'].iloc[0,0]=-123
    next_result,_=run(directory,'third')
    assert_same(cold,next_result)
    for entry in directory.iterdir():
        for file in entry.iterdir():assert file.stat().st_nlink==1 and not file.stat().st_mode&0o222


@pytest.mark.parametrize('kind',['signal','opens','eligible','quality','funding','account_quality','fee','horizon','calendar','config','library_context'])
def test_relevant_input_change_forces_miss_without_reusing_old_evidence(cold_bundle,tmp_path,kind,monkeypatch):
    import shutil
    original,_,_=cold_bundle
    directory=tmp_path/'cache';shutil.copytree(original,directory)
    def change(data,cfg,values):
        if kind=='signal':values.iloc[0,0]+=.1
        elif kind=='opens':data.opens.iloc[0,0]*=1.01
        elif kind=='eligible':data.eligible.iloc[0,0]=not data.eligible.iloc[0,0]
        elif kind=='quality':data.quality_eligible.iloc[0,0]=not data.quality_eligible.iloc[0,0]
        elif kind=='funding':data.funding_events.loc[data.funding_events.index[0],'funding_rate']+=.00001
        elif kind=='account_quality':data.accounting_quality['additional_known_quality']=True
        elif kind=='fee':monkeypatch.setitem(cf._REPLAY_OVERRIDES,'fee_rate',cf._REPLAY_OVERRIDES['fee_rate']*2)
        elif kind=='horizon':cfg.hold_days=5
        elif kind=='calendar':data.stage=replace(data.stage,end=data.stage.end-pd.Timedelta(days=1))
        elif kind=='config':cfg.seed+=1
        elif kind=='library_context':cfg.reference_factor='different-frozen-library'
        return data,cfg,values
    _,report=run(directory,'changed',change)
    assert report['actual_calls']==1
    assert report['preparation_bundle_reuse']['hits']==0


def test_corruption_rejected_without_fallback_call(cold_bundle,tmp_path):
    import shutil
    original,_,_=cold_bundle;directory=tmp_path/'corrupt';shutil.copytree(original,directory)
    file=next(directory.glob('*/frame_*.parquet'));file.chmod(0o644);file.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='entry rejected'):
        run(directory,'corrupt-read')


def test_search_never_reads_or_writes_preparation_bundle(cold_bundle):
    directory,_,_=cold_bundle
    _,report=run(directory,'search',preparing=False)
    assert report['actual_calls']==1 and report['used']==1
    assert 'preparation_bundle_reuse' not in report


def test_campaign_isolation_and_context_cleanup(tmp_path):
    with preparation_account_bundle(tmp_path,campaign_id='a',run_id='one'):
        with pytest.raises(ValueError,match='nested'):
            with preparation_account_bundle(tmp_path,campaign_id='b',run_id='two'):pass
    assert current_preparation_bundle() is None
    data,cfg,values=synthetic_case()
    with preparation_account_bundle(tmp_path,campaign_id='b',run_id='other') as bundle:
        first=bundle.key(('same-account',),cfg,cf.run_backtest)
    with preparation_account_bundle(tmp_path,campaign_id='c',run_id='other') as bundle:
        assert first!=bundle.key(('same-account',),cfg,cf.run_backtest)


def test_incomplete_account_never_stored(tmp_path,monkeypatch):
    data,cfg,values=synthetic_case();cfg.behavior_account_search=False
    from factor_common import backtest
    def incomplete(*a,**kw):return {'status':'incomplete','scenarios':{}}
    monkeypatch.setattr(cf,'run_backtest',incomplete)
    with preparation_account_bundle(tmp_path,campaign_id='x',run_id='failed'),accounting_budget(data,2,separate_preparation=True) as budget:
        budget.preparing=True
        with pytest.raises(KeyError):cf.evaluate_dual_window(values,data,cfg,1,data.stage.start,data.stage.end)
        assert budget.preparation_used==1
    assert not list(tmp_path.iterdir())


def test_source_and_reference_inventory_drift_rejected(tmp_path,monkeypatch):
    from Genetic_Algorithm import frozen_preparation as fp
    data,cfg,values=synthetic_case()
    with preparation_account_bundle(tmp_path,campaign_id='sources',run_id='one') as bundle:
        inventory=fp._inventory
        monkeypatch.setattr(fp,'_inventory',lambda root:{**inventory(root),'factor_analyse/factor_mining/GP_Factor/changed.py':'changed'})
        with pytest.raises(ValueError,match='runtime sources changed'):
            bundle.key(('account',),cfg,cf.run_backtest)


def test_wrong_stage_or_nonseparate_budget_refused(tmp_path):
    data,cfg,values=synthetic_case()
    with preparation_account_bundle(tmp_path,campaign_id='scope',run_id='one'),accounting_budget(data,4) as budget:
        budget.preparing=True
        with pytest.raises(ValueError,match='separately charged'):
            cf.evaluate_dual_window(values,data,cfg,1,data.stage.start,data.stage.end)
        assert budget.used==0


def test_manifest_is_auditable_not_only_an_opaque_key(cold_bundle):
    from Genetic_Algorithm.artifacts import read_verified_manifest
    directory,_,_=cold_bundle
    manifest=read_verified_manifest(next(directory.glob('*/manifest.json')))
    assert manifest['identity']['runtime_sources']
    assert manifest['identity']['config']['hold_days']==3
    assert manifest['origin_physical_calls']==1 and manifest['source_run_id']=='cold'


def test_screening_cannot_load_training_preparation(tmp_path):
    data,cfg,values=synthetic_case()
    data=SimpleNamespace(**data.__dict__)
    data.stage=replace(data.stage,name='screen')
    with preparation_account_bundle(tmp_path,campaign_id='scope',run_id='screen'),accounting_budget(data,4,separate_preparation=True) as budget:
        budget.preparing=True
        with pytest.raises(ValueError,match='bounded training stage'):
            cf.evaluate_dual_window(values,data,cfg,1,data.stage.start,data.stage.end)
        assert budget.preparation_used==0


def test_full_frame_bytes_digest_binds_cells_axes_and_dtypes():
    from Genetic_Algorithm.frozen_preparation import frame_bytes_digest
    original=pd.DataFrame({'x':[1.,2.]},index=pd.date_range('2024-01-01',periods=2))
    expected=frame_bytes_digest(original)
    assert frame_bytes_digest(original.copy())==expected
    changed=original.copy();changed.iloc[0,0]+=.01
    assert frame_bytes_digest(changed)!=expected
    assert frame_bytes_digest(original.astype('float32'))!=expected
    assert frame_bytes_digest(original.rename(columns={'x':'y'}))!=expected
    changed=original.copy();changed.index=changed.index+pd.Timedelta(days=1)
    assert frame_bytes_digest(changed)!=expected
