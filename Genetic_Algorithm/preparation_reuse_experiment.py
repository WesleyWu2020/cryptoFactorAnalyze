"""Preparation-only cold/warm experiment; exits at the fixed-baseline callback."""
from dataclasses import asdict,is_dataclass,replace
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd
from .artifacts import read_verified_manifest,write_artifact
from .config import load_config
from .runtime_snapshot import verify_runtime_snapshot

# Operational fields are retained in the raw observation, excluded only from
# economic equivalence. No gate, parameter value, failure reason or score removed.
OPERATIONAL_FIELDS=frozenset({'account_observability','training_backtest_calls','backtest_count'})


class PreparationComplete(Exception):
    pass


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def canonical(value,*,economic=False):
    if is_dataclass(value):return {'dataclass':type(value).__name__,'value':canonical(asdict(value),economic=economic)}
    if isinstance(value,(pd.DataFrame,pd.Series)):
        frame=value.to_frame() if isinstance(value,pd.Series) else value
        return {'frame':hashlib.sha256(frame.to_parquet(index=True)).hexdigest(),
            'series':isinstance(value,pd.Series),'name':canonical(value.name,economic=economic) if isinstance(value,pd.Series) else None,
            'index_freq':getattr(value.index,'freqstr',None)}
    if isinstance(value,dict):
        rows=[[canonical(k,economic=economic),canonical(v,economic=economic)] for k,v in value.items()
              if not (economic and isinstance(k,str) and k in OPERATIONAL_FIELDS)]
        return {'dict':sorted(rows,key=lambda row:json.dumps(row[0],sort_keys=True))}
    if isinstance(value,(tuple,list,set,frozenset)):
        items=[canonical(v,economic=economic) for v in value]
        if isinstance(value,(set,frozenset)):items.sort(key=lambda v:json.dumps(v,sort_keys=True))
        return {type(value).__name__:items}
    if value is pd.NaT:return {'nat':True}
    if isinstance(value,pd.Timestamp):return {'timestamp':value.isoformat()}
    if isinstance(value,np.ndarray):return {'array':canonical(value.tolist(),economic=economic),'dtype':str(value.dtype),'shape':list(value.shape)}
    if isinstance(value,np.generic):return canonical(value.item(),economic=economic)
    if isinstance(value,float):return {'float':value.hex()}
    if value is None or isinstance(value,(bool,int,str)):return value
    raise TypeError('unsupported equivalence value: '+type(value).__name__)


def value_digest(value,*,economic=False):
    return hashlib.sha256(json.dumps(canonical(value,economic=economic),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def experiment_config(root):
    return replace(load_config(Path(root)/'Genetic_Algorithm/configs/demand_reserve_3d_library.json'),
        seed=42001,generations=32,search_backtest_budget=128,search_evaluation_budget=1024,
        search_strategy='genetic',route_aware_parent_budget=True)


def verify_inputs(directory,expected_manifest):
    directory=Path(directory);manifest=read_verified_manifest(directory/'snapshot.json')
    if digest(directory/'snapshot.json')!=expected_manifest or manifest.get('training_only') is not True or manifest['last_loaded_stage_end'][:10]!='2025-06-30':
        raise ValueError('bounded frozen training inputs required')
    for row in manifest['files']:
        path=directory/row['path']
        if path.stat().st_nlink!=1 or path.stat().st_mode&0o222 or digest(path)!=row['sha256']:
            raise ValueError('private input changed: '+row['path'])
    return manifest


def run_preparation(data,cfg,folder,bundle_dir,*,campaign_id,arm,remaining_cap):
    from . import cost_fitness,search_budget
    from .evolution import search
    from .frozen_preparation import preparation_account_bundle
    if arm not in ('cold','warm') or remaining_cap<0 or remaining_cap>512:raise ValueError('invalid arm/aggregate remainder')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    window=cost_fitness._run_window_backtest
    physical=search_budget.run_accounted_backtest
    raw_rows=[];calls=0;captured={}
    def progress(stage):
        budget=search_budget.current_budget()
        write_artifact(folder/'progress.json',{'at':datetime.now(timezone.utc).isoformat(),'phase':stage,
            'arm':arm,'physical_calls':calls,'aggregate_remaining_at_start':remaining_cap,
            'raw_window_requests':len(raw_rows),'budget':budget.report() if budget else None})
    def observed_physical(panel_data,function,*args,**kwargs):
        nonlocal calls
        budget=search_budget.current_budget()
        if budget is None or not budget.preparing or budget.data is not panel_data:
            raise AssertionError('preparation-only worker attempted a search account')
        if calls>=remaining_cap:raise ValueError('aggregate512 physical-call cap reached; no retry')
        calls+=1;progress('physical_call_start')
        result=physical(panel_data,function,*args,**kwargs)
        progress('physical_call_complete');return result
    def observed_window(panel,panel_data,config,profile,start,end,signal_end,kind):
        budget=search_budget.current_budget()
        if budget is None or not budget.preparing:raise AssertionError('account requested outside preparation')
        result=window(panel,panel_data,config,profile,start,end,signal_end,kind)
        raw_rows.append({'sequence':len(raw_rows)+1,'category':budget.category,
            'identity':value_digest((cost_fitness._account_input_key(panel,panel_data,profile),
                cost_fitness._account_frame_hash(panel_data.quality_eligible),str(start),str(end),str(signal_end),kind)),
            'raw_result':value_digest(result)})
        return result
    def stop_at_baselines(log):
        if log.get('phase')!='fixed_baselines':raise AssertionError('breeding/evolution entered')
        budget=search_budget.current_budget()
        if budget.used!=0 or not data.baseline_evidence.get('ready'):raise AssertionError('not a complete preparation checkpoint')
        reference=[record for bank in data.reference_evidence.values() for record in bank]
        payload={'baseline_evidence':data.baseline_evidence,'fitness':data.fitness_diagnostics,
                 'selection':data.selection_evidence,'reference':reference}
        captured.update(budget=budget.report(),log=log,
            qualification_digest=value_digest(payload,economic=True),
            qualification=canonical(payload,economic=True),
            operational_fitness=canonical(data.fitness_diagnostics),
            baseline_ids=sorted(data.baseline_evidence['fixed_ids']),
            admitted_baseline_ids=sorted(a['expression_id'] for a in data.baseline_evidence['accounts']),
            comparison_ids=sorted(data.baseline_evidence.get('comparison_accounts',{})))
        raise PreparationComplete('declared preparation checkpoint reached')
    cost_fitness._run_window_backtest=observed_window;search_budget.run_accounted_backtest=observed_physical
    started=perf_counter()
    try:
        with search_budget.backtest_total_limit(512),search_budget.backtest_telemetry(folder/'accounts.jsonl',arm=arm,seed=cfg.seed) as recorder,preparation_account_bundle(
                bundle_dir,campaign_id=campaign_id,run_id=str(folder)):
            try:search(data,cfg,progress_callback=stop_at_baselines)
            except PreparationComplete:pass
            else:raise AssertionError('search returned instead of preparation-only checkpoint')
        elapsed=perf_counter()-started
    finally:
        cost_fitness._run_window_backtest=window;search_budget.run_accounted_backtest=physical
    captured['budget']['telemetry']=recorder.report()
    budget=captured['budget']
    if budget['used']!=0 or budget['actual_calls']!=calls or calls!=recorder.report()['physical_calls_started'] or not recorder.report()['complete']:
        raise ValueError('physical accounting failed')
    write_artifact(folder/'qualification.json',{'digest':captured['qualification_digest'],'value':captured.pop('qualification')},immutable=True)
    write_artifact(folder/'operational_fitness.json',{'value':captured.pop('operational_fitness')},immutable=True)
    write_artifact(folder/'raw_accounts.json',{'rows':raw_rows},immutable=True)
    report={'status':'preparation_complete','arm':arm,'preparation_seconds':elapsed,
        'physical_calls':calls,'logical_raw_windows':len(raw_rows),'budget':budget,
        'qualification_digest':captured['qualification_digest'],
        'baseline_ids':captured['baseline_ids'],'admitted_baseline_ids':captured['admitted_baseline_ids'],
        'comparison_ids':captured['comparison_ids'],'raw_window_digest':value_digest(raw_rows),
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'evolution_executed':False,'search_calls':0,'market_label_diagnostic_queries':0,
        'uses_2026':False,'new_factor_certified':False,'operational_exclusions':sorted(OPERATIONAL_FIELDS)}
    write_artifact(folder/'performance.json',report,immutable=True)
    return report


def worker(design_path,arm,remaining_cap):
    from .data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
    from .daily_intraday.features import stage_fields
    from .walk_forward import _require_search_history
    from .temporal import calibrate_state_risk
    root=Path(__file__).resolve().parents[1];verify_runtime_snapshot(root)
    design=read_verified_manifest(design_path)
    if design['kind']!='ga_preparation_cold_warm_v1' or design['aggregate_physical_cap']!=512 or design['order']!=['cold','warm']:
        raise ValueError('invalid frozen experiment')
    cfg=experiment_config(root)
    if canonical(asdict(cfg))!=design['config']:raise ValueError('config changed')
    for rel,sha in design['runtime_hashes'].items():
        if digest(root/rel)!=sha:raise ValueError('runtime changed')
    folder=Path(design['run_dir'])/arm
    inputs=Path(design['inputs']);verify_inputs(inputs,design['input_manifest_sha256'])
    started=perf_counter();calibration=calibrate_state_risk(cfg)
    if calibration['status']!='passed':raise ValueError('state-risk calibration failed; no market preparation')
    data=load_stage(inputs/'crypto_quant.h5',cfg.research_stage_plan.training_stage,cfg.max_history,
                    stage_fields(cfg),include_accounting=True,bounded_intraday=True,
                    signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
    _require_search_history(data,cfg)
    if data.stage.end.strftime('%Y-%m-%d')!='2025-06-30' or data.opens.index.max()>data.stage.end:
        raise ValueError('unexpected training boundary')
    load_seconds=perf_counter()-started
    report=run_preparation(data,cfg,folder,design['bundle_dir'],campaign_id=design['campaign_id'],arm=arm,remaining_cap=remaining_cap)
    write_artifact(folder/'load.json',{'state_calibration':calibration,'load_and_calibration_seconds':load_seconds,
        'fingerprint':data.fingerprint,'accounting_fingerprint':data.audit.get('accounting_fingerprint'),
        'stage':asdict(data.stage),'preparation_seconds':report['preparation_seconds']},immutable=True)
    verify_inputs(inputs,design['input_manifest_sha256']);verify_runtime_snapshot(root)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design',required=True,type=Path);p.add_argument('--arm',required=True,choices=('cold','warm'))
    p.add_argument('--remaining-cap',required=True,type=int);a=p.parse_args()
    try:worker(a.design.resolve(),a.arm,a.remaining_cap)
    except Exception as exc:
        design=read_verified_manifest(a.design);folder=Path(design['run_dir'])/a.arm;folder.mkdir(parents=True,exist_ok=True)
        write_artifact(folder/'failure.json',{'error':str(exc),'type':type(exc).__name__,
            'no_retry':True,'at':datetime.now(timezone.utc).isoformat()},immutable=True)
        raise
