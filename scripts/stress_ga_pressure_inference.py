"""Frozen synthetic stress suite for the unchanged six-group interval candidate."""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import os

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.daily_intraday.operators import rolling_mean_available
from Genetic_Algorithm.pressure_diagnostic import diagnose,STATISTICS
from Genetic_Algorithm.pressure_inference_guard import guarded_interval,METHOD
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot,verify_runtime_snapshot
from factor_common.labels import make_labels
from scripts.calibrate_ga_pressure_temporal import sequences,wilson
from scripts.check_ga_pressure_support import diagnostic_contract

SCENARIOS=('weak_effect','regime_flip','null_response_common_shock')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def draws(seed):
    dates=pd.date_range('2024-04-01','2025-06-30',name='date')
    columns=pd.Index(['S%02d'%i for i in range(50)],name='instrument')
    rng=np.random.default_rng(seed);shape=(len(dates),len(columns))
    response=rng.normal(size=shape)
    state=np.empty(shape,bool);state[0]=rng.random(shape[1])<.5
    for t in range(1,len(dates)):state[t]=np.logical_xor(state[t-1],rng.random(shape[1])<.06)
    noise=rng.normal(0,.015,size=shape)
    shock_rng=np.random.default_rng(np.random.SeedSequence([seed,772]))
    common=np.empty(len(dates));common[0]=shock_rng.normal(0,.02)
    for t in range(1,len(dates)):
        common[t]=.8*common[t-1]+shock_rng.normal(0,.02*np.sqrt(1-.8**2))
    return dates,columns,response,state,noise,common


def build_world(inputs,scenario):
    """Causal extension of the original world(), retaining real MA20 and labels."""
    if scenario not in (*SCENARIOS,'baseline_reference','missing_days'):raise ValueError('unknown frozen stress')
    dates,columns,response,state,noise,common=inputs
    n,k=response.shape
    def frame(v):return pd.DataFrame(v,index=dates,columns=columns)
    observed=response.copy()
    missing=(np.arange(n)[:,None]+7*np.arange(k)[None,:])%53==0
    observed[missing]=np.nan
    outage=(dates.isin(pd.to_datetime(['2024-08-15','2024-11-15']))|
        ((dates>=pd.Timestamp('2025-01-12'))&(dates<=pd.Timestamp('2025-01-18'))))
    if scenario=='missing_days':observed[outage]=np.nan
    raw=frame(observed);smooth=rolling_mean_available(raw,20)
    logopen=np.zeros((n,k));beta=np.linspace(.3,1.7,k)
    for t in range(1,n):
        drift=0.
        if scenario!='null_response_common_shock' and t>=2:
            magnitude=.0006 if scenario=='weak_effect' else .012
            if scenario=='regime_flip' and dates[t-2]>=pd.Timestamp('2025-01-01'):magnitude=-.012
            drift=magnitude*np.where(state[t-2],1.,-1.)*np.nan_to_num(smooth.iloc[t-2].to_numpy())/.23
        shock=common[t]*beta if scenario=='null_response_common_shock' else 0.
        logopen[t]=logopen[t-1]+noise[t]+drift+shock
    opens=frame(np.exp(logopen))
    # Synthetic continuous market: close(t) = open(t+1), already known at day end.
    known_close=frame(np.exp(np.vstack([logopen[1:],logopen[-1:]])))
    momentum=rolling_mean_available(known_close.pct_change(fill_method=None),20)
    quality=(np.arange(n)[:,None]+11*np.arange(k)[None,:])%97!=0
    if scenario=='missing_days':quality[outage]=False
    panels=dict(pressure=frame(.5*np.sign(observed)*np.where(state,1.,-1.)),response=raw,response20=smooth,
        momentum20=momentum,pit=frame(np.ones((n,k),bool)),quality=frame(quality))
    signals=pd.date_range('2024-07-01','2025-06-26',name='date')
    labels=make_labels(opens,3).loc[signals]  # synthetic evaluation-only future data
    return {name:f.loc[signals] for name,f in panels.items()},labels,opens


def stress_world(seed,scenario):return build_world(draws(seed),scenario)


def prepare(output):
    output.mkdir(parents=True,exist_ok=False)
    source_names=['scripts/stress_ga_pressure_inference.py','scripts/calibrate_ga_pressure_temporal.py',
        'scripts/check_ga_pressure_support.py','Genetic_Algorithm/pressure_inference_guard.py',
        'Genetic_Algorithm/pressure_diagnostic.py','Genetic_Algorithm/pressure_support.py','Genetic_Algorithm/evidence.py',
        'Genetic_Algorithm/daily_intraday/operators.py','Genetic_Algorithm/operators.py',
        'factor_common/research/evidence.py','factor_common/labels.py','tests/genetic_algorithm/test_pressure_inference_stress.py']
    closed=['outputs/ga_pressure_inference_followup_20261102/calibration/summary.json',
        'outputs/ga_pressure_inference_followup_20261102/verification.json',
        'outputs/ga_pressure_temporal_calibration_20261102/summary.json',
        'Genetic_Algorithm/runs/gp_pressure_diagnostic_prepared_20261102/summary.json',
        'outputs/ga_pressure_label_queries/ba133a0128bab4dbd3fd7ecebab34224360c0547ea4e40b51d1a37af95b8303b.json']
    plan={'kind':'pressure_inference_stress_v1','frozen_at':datetime.now(timezone.utc).isoformat(),
        'source_root':str(ROOT),'result_root':str(output/'calibration'),'method':METHOD,
        'source_hashes':{p:digest(ROOT/p) for p in source_names},'closed_artifacts':{p:digest(ROOT/p) for p in closed},
        'reference_seeds':list(range(970000,970128)),'evaluation_seeds':list(range(980000,980128)),
        'missing_seeds':list(range(985000,985032)),'preflight_seeds':[990001,990002],
        'scenarios':list(SCENARIOS),'paired_scenarios':True,'reference_worlds_per_scenario':128,
        'evaluation_worlds_per_scenario':128,'total_worlds':800,
        'parameters':{'weak_drift':.0006,'base_drift':.012,'regime_flip_signal_date':'2025-01-01',
            'common_shock_AR':.8,'common_shock_stationary_sd':.02,'asset_betas':[.3,1.7],
            'missing_dates':['2024-08-15','2024-11-15','2025-01-12..2025-01-18']},
        'candidate_unchanged':True,'group_count':6,'block_days':10,'repeats':999,'bootstrap_seed':42001,
        'family_alpha':.05,'family_size':3,
        'truth':'finite-calendar expected3statistics separately estimated from128 reference worlds; null response slopes0 by score-sign symmetry; other99% normal Monte Carlo bands approximate',
        'acceptance':{'coverage':'all128 intervals available; family possible noncoverage Wilson95 upper<=.10 per scenario',
            'weak_precision':'if all3 independent truth bands positive, joint positive-lower Wilson95 lower>=.50; otherwise UNRESOLVED_TRUTH; inadequate power is separate from coverage failure',
            'regime_scope':'common-mean assumption deliberately violated; report coverage but do not grant arbitrary-regime validity even if screen passes',
            'missing':'all32 worlds must return UNAVAILABLE for all3 full-calendar sequences and compressed-dropna sequences; refusal is not coverage success',
            'null_false_support':'joint positive lower count Wilson95 upper<=.10; response slopes true0, loss difference is not forced0'},
        'failure_policy':'no seed replacement, extra sample, group/block/threshold change, market labels or auto-deployment',
        'market_label_queries':0,'physical_backtest_calls':0,'ga_training_launched':False}
    write_artifact(output/'plan.json',plan,immutable=True);(output/'plan.json').chmod(0o444)
    runtime=output/'runtime';create_runtime_snapshot(ROOT,runtime,output/'plan.json')
    for relative in source_names:
        p=runtime/relative
        if not p.exists():p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,p);p.chmod(0o444)
        if digest(p)!=plan['source_hashes'][relative]:raise ValueError('source snapshot mismatch')
    return runtime


def evaluate(output,plan):
    from factor_common import backtest,data_provider
    def forbidden(*a,**kw):raise AssertionError('market data and accounts prohibited')
    backtest.run_backtest=data_provider.DataProvider=forbidden
    output.mkdir(parents=True,exist_ok=False)
    write_artifact(output/'execution_started.json',{'at':datetime.now(timezone.utc).isoformat()},immutable=True)
    refused=[]
    for seed in plan['missing_seeds']:
        panels,target,_=stress_world(seed,'missing_days')
        result=diagnose(panels,target,diagnostic_contract());seq=sequences(result)
        statuses=[guarded_interval(s)['status'] for s in seq]
        compressed=[guarded_interval(s.dropna())['status'] for s in seq]
        if any(v!='UNAVAILABLE' for v in statuses+compressed):raise ValueError('missing-date guard admitted evidence')
        refused.append({'seed':seed,'statuses':statuses,'dropna_statuses':compressed,
            'missing_dates':[int(s.isna().sum()) for s in seq], 'calendar_lengths':[len(s) for s in seq]})
    write_artifact(output/'missing_refusal.json',{'status':'REFUSAL_VERIFIED_NOT_COVERAGE',
        'worlds':len(refused),'rows':refused},immutable=True)
    reports={}
    for scenario in plan['scenarios']:
        ref=[]
        for i,seed in enumerate(plan['reference_seeds']):
            panels,target,_=stress_world(seed,scenario)
            r=diagnose(panels,target,diagnostic_contract());ref.append([float(s.mean()) for s in sequences(r)])
            if (i+1)%16==0:
                write_artifact(output/'progress.json',{'scenario':scenario,'phase':'reference','worlds_done':i+1,'worlds_total':128})
                print(scenario,'reference',i+1,'/128',flush=True)
        ref=np.asarray(ref);pd.DataFrame(ref,columns=STATISTICS).to_parquet(output/(scenario+'_reference.parquet'),index=False)
        mu=ref.mean(axis=0);se=ref.std(axis=0,ddof=1)/np.sqrt(128)
        band=np.column_stack([mu-2.576*se,mu+2.576*se])
        if scenario=='null_response_common_shock':mu[:2]=0.;band[:2]=0.
        write_artifact(output/(scenario+'_truth.json'),{'point':mu.tolist(),'band99':band.tolist(),'mc_se':se.tolist()},immutable=True)
        records=[];regime=[]
        for i,seed in enumerate(plan['evaluation_seeds']):
            panels,target,opens=stress_world(seed,scenario)
            r=diagnose(panels,target,diagnostic_contract());seq=sequences(r)
            if not r['support'].paired_supported.all():raise ValueError('unexpected unsupported complete-calendar world; no redraw')
            if i==0:
                sample=output/(scenario+'_first_world');sample.mkdir()
                for name,f in panels.items():f.to_parquet(sample/(name+'.parquet'))
                target.to_parquet(sample/'synthetic_labels.parquet');opens.to_parquet(sample/'synthetic_opens.parquet')
                for name in ('daily_slopes','daily_losses'):r[name].to_parquet(sample/(name+'.parquet'))
                write_artifact(sample/'fits.json',{'folds':r['folds']},immutable=True)
            regime.append({'seed':seed,**{name+'_'+period:float(s.loc[lo:hi].mean())
                for name,s in zip(STATISTICS,seq) for period,lo,hi in (
                    ('pre','2024-07-01','2024-12-31'),('post','2025-01-01','2025-06-26'))}})
            for method in ('original_block10',METHOD):
                original=[r['summary']['statistics'][s]['interval'] for s in STATISTICS]
                ci=original if method=='original_block10' else [guarded_interval(s,original_interval=b)['interval'] for s,b in zip(seq,original)]
                available=all(v is not None for v in ci)
                if available:
                    ci=np.asarray(ci);possible=(ci[:,0]>band[:,0])|(ci[:,1]<band[:,1]);definite=(ci[:,0]>band[:,1])|(ci[:,1]<band[:,0])
                else:ci=np.full((3,2),np.nan);possible=definite=np.ones(3,bool)
                records.append({'seed':seed,'method':method,'available':available,
                    'possible_noncoverage':bool(possible.any()),'definite_noncoverage':bool(definite.any()),
                    'all_positive':bool(available and (ci[:,0]>0).all()),
                    **{s+'_estimate':float(seq[j].mean()) for j,s in enumerate(STATISTICS)},
                    **{s+'_lower':float(ci[j,0]) for j,s in enumerate(STATISTICS)},
                    **{s+'_upper':float(ci[j,1]) for j,s in enumerate(STATISTICS)},
                    **{s+'_covered':bool(available and ci[j,0]<=mu[j]<=ci[j,1]) for j,s in enumerate(STATISTICS)}})
            if (i+1)%16==0:
                write_artifact(output/'progress.json',{'scenario':scenario,'phase':'evaluation','worlds_done':i+1,'worlds_total':128})
                print(scenario,'evaluation',i+1,'/128',flush=True)
        table=pd.DataFrame(records);table.to_parquet(output/(scenario+'_evaluation.parquet'),index=False)
        stages=pd.DataFrame(regime);stages.to_parquet(output/(scenario+'_regimes.parquet'),index=False)
        rows=[]
        for method,g in table.groupby('method'):
            n=len(g);miss=int(g.possible_noncoverage.sum());power=int(g.all_positive.sum())
            available=bool(g.available.all());coverage=available and wilson(miss,n)[1]<=.10
            positive_truth=bool((band[:,0]>0).all())
            weak=('SUFFICIENT' if wilson(power,n)[0]>=.50 else 'INSUFFICIENT') if positive_truth else 'UNRESOLVED_TRUTH'
            rows.append({'method':method,'worlds':n,'all_available':available,
                'family_possible_noncoverage':miss,'family_possible_noncoverage_wilson95':wilson(miss,n),
                'family_definite_noncoverage':int(g.definite_noncoverage.sum()),'coverage_screen_passed':coverage,
                'individual_point_coverage':{s:float(g[s+'_covered'].mean()) for s in STATISTICS},
                'joint_positive':power,'joint_positive_wilson95':wilson(power,n),
                'reference_truth_all_positive':positive_truth,'weak_precision':weak,
                'null_false_support_screen_passed':bool(wilson(power,n)[1]<=.10) if scenario=='null_response_common_shock' else None})
        reports[scenario]={'rows':rows,'scope':'deliberately nonstationary; no common-mean or arbitrary-regime assurance' if scenario=='regime_flip' else 'registered stress only',
            'pre_post_mean':stages.drop(columns='seed').mean().to_dict()}
        write_artifact(output/(scenario+'_summary.json'),reports[scenario],immutable=True)
    original_root=Path(plan['source_root'])
    for rel,sha in {**plan['source_hashes'],**plan['closed_artifacts']}.items():
        if digest(original_root/rel)!=sha:raise ValueError('original committed history/source changed')
    coverage=all(next(r for r in report['rows'] if r['method']==METHOD)['coverage_screen_passed'] for report in reports.values())
    write_artifact(output/'summary.json',{'status':'complete','method':METHOD,
        'complete_calendar_coverage_screen':'PASSED_SCREEN' if coverage else 'FAILED_SCREEN',
        'missing_data_scope':'UNSUPPORTED_REFUSAL_VERIFIED','scenarios':reports,'worlds':800,
        'candidate_deployed':False,'market_design_ready':False,
        'next_action':'preserve limits/failures; missing dates unsupported, regime validity not established; no automatic market execution',
        'market_label_queries':0,'physical_backtest_calls':0,'ga_training_launched':False,
        'artifact_hashes':{str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}},immutable=True)


def worker(plan_path):
    runtime=verify_runtime_snapshot(ROOT)
    if runtime is None:raise ValueError('private runtime required')
    plan=read_verified_manifest(plan_path)
    if (plan['kind']!='pressure_inference_stress_v1' or plan['method']!=METHOD or
            len(plan['reference_seeds'])!=128 or len(plan['evaluation_seeds'])!=128 or
            plan['scenarios']!=list(SCENARIOS) or plan['candidate_unchanged'] is not True):raise ValueError('invalid stress plan')
    for rel,sha in plan['source_hashes'].items():
        if digest(ROOT/rel)!=sha:raise ValueError('private source changed')
    output=Path(plan['result_root'])
    try:
        evaluate(output,plan)
        for rel,sha in plan['source_hashes'].items():
            if digest(ROOT/rel)!=sha:raise ValueError('private source changed after execution')
        if not verify_runtime_snapshot(ROOT):raise ValueError('private runtime changed')
    except Exception as exc:
        output.mkdir(parents=True,exist_ok=True)
        write_artifact(output/'failure.json',{'error':str(exc),'type':type(exc).__name__},immutable=True)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--output',type=Path);g.add_argument('--worker-plan',type=Path);a=p.parse_args()
    if a.worker_plan:worker(a.worker_plan.resolve())
    else:
        output=a.output.resolve();runtime=prepare(output)
        command=[sys.executable,'-u','-B',str(runtime/'scripts/stress_ga_pressure_inference.py'),
            '--worker-plan',str(runtime/'launch_config.json')]
        env={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1'}
        result=subprocess.run(command,cwd=runtime,env=env)
        write_artifact(output/'worker_exit.json',{'exit_code':result.returncode},immutable=True)
        if result.returncode:raise SystemExit(result.returncode)
