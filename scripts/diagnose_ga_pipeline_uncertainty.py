"""Synthetic-only conditional-path variance audit and known-DGP detection benchmark.

No interval candidate is deployed. Sorting thresholds are a benchmark for one
specified exchangeable null distribution, not a composite market mean test.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.pressure_diagnostic import diagnose,STATISTICS
from Genetic_Algorithm.pressure_inference_guard import guarded_interval
from Genetic_Algorithm.runtime_snapshot import create_runtime_snapshot,verify_runtime_snapshot
from scripts.stress_ga_pressure_inference import draws,build_world
from scripts.calibrate_ga_pressure_temporal import sequences,wilson
from scripts.check_ga_pressure_support import diagnostic_contract

PREFIX_END=pd.Timestamp('2024-09-30')


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def conditioned_inputs(history_seed,branch):
    """Condition on raw/state through Sep30 and price innovations through Oct1.

    In the original continuous synthetic market close(Sep30)=open(Oct1). All
    later innovations are independently redrawn, state/common AR continuations
    start at their last known values. H includes latent common-factor history.
    """
    values=list(draws(history_seed));dates,columns=values[:2]
    rng=np.random.default_rng(np.random.SeedSequence([history_seed,1103,branch]))
    signal_future=dates>PREFIX_END
    price_future=dates>PREFIX_END+pd.Timedelta(days=1)
    values[2]=values[2].copy();values[2][signal_future]=rng.normal(size=(signal_future.sum(),len(columns)))
    values[3]=values[3].copy()
    for t in np.flatnonzero(signal_future):values[3][t]=np.logical_xor(values[3][t-1],rng.random(len(columns))<.06)
    values[4]=values[4].copy();values[4][price_future]=rng.normal(0,.015,size=(price_future.sum(),len(columns)))
    values[5]=values[5].copy()
    for t in np.flatnonzero(price_future):values[5][t]=.8*values[5][t-1]+rng.normal(0,.02*np.sqrt(1-.8**2))
    return tuple(values)


def history_hash(inputs):
    dates=inputs[0];stream=hashlib.sha256()
    for j in (2,3,4,5):
        cutoff=PREFIX_END if j in (2,3) else PREFIX_END+pd.Timedelta(days=1)
        stream.update(inputs[j][dates<=cutoff].tobytes())
    return stream.hexdigest()


def variance_components(values):
    """Nested iid histories/conditionally iid futures; no negative clipping.

    W=E[s²_within], B=Var(history mean)-W/R, V=B+W. H is whole
    known history, so B is not a pure coefficient-estimation component.
    """
    x=np.asarray(values,float)
    if x.ndim!=3 or x.shape[0]<2 or x.shape[1]<2 or not np.isfinite(x).all():
        raise ValueError('finite history x branch x statistic array required')
    histories,branches,_=x.shape
    within=x.var(axis=1,ddof=1).mean(axis=0)
    mean_variance=x.mean(axis=1).var(axis=0,ddof=1)
    between=mean_variance-within/branches
    total=between+within
    rows=[]
    for j in range(x.shape[2]):
        valid=bool(between[j]>=0 and total[j]>0)
        rows.append({'within_future_variance':float(within[j]),'history_mean_variance':float(mean_variance[j]),
            'between_history_variance_unclipped':float(between[j]),'estimated_total_variance':float(total[j]),
            'history_fraction':float(between[j]/total[j]) if valid else None,
            'status':'ESTIMATED' if valid else 'INCONCLUSIVE_MONTE_CARLO_COMPONENT',
            'independent_history_units':histories,'branches_per_history':branches})
    return rows


def null_thresholds(reference):
    x=np.asarray(reference,float)
    if x.shape!=(512,3) or not np.isfinite(x).all():raise ValueError('exactly512 finite3stat null reference worlds required')
    k=math.ceil((len(x)+1)*(1-.05/3))
    critical=np.maximum(0.,np.sort(x,axis=0)[k-1])
    marginal=(len(x)+1-k)/(len(x)+1)
    return {'thresholds':critical.tolist(),'order_one_based':k,'reference_worlds':len(x),
        'marginal_exchangeability_bound':marginal,'family_union_bound':3*marginal,
        'strict_exceedance':True,'zero_floor':True,
        'scope':'one specified iid null DGP only; not composite null, mean confidence interval or market procedure'}


def benchmark_inputs(seed,scenario):
    values=list(draws(seed))
    if scenario=='matched_null':
        values[5]=np.zeros_like(values[5]);return build_world(values,'null_response_common_shock')
    if scenario=='weak_effect':return build_world(values,'weak_effect')
    if scenario=='transfer_common_shock':return build_world(values,'null_response_common_shock')
    raise ValueError('unknown frozen benchmark scenario')


def pipeline(panels,target):
    result=diagnose(panels,target,diagnostic_contract())
    if not result['support'].paired_supported.all():raise ValueError('unsupported world; no replacement/redraw')
    return result,sequences(result)


def prepare(output):
    output.mkdir(parents=True,exist_ok=False)
    sources=['scripts/diagnose_ga_pipeline_uncertainty.py','scripts/stress_ga_pressure_inference.py',
        'scripts/calibrate_ga_pressure_temporal.py','scripts/check_ga_pressure_support.py',
        'Genetic_Algorithm/pressure_diagnostic.py','Genetic_Algorithm/pressure_inference_guard.py',
        'Genetic_Algorithm/pressure_support.py','Genetic_Algorithm/evidence.py',
        'Genetic_Algorithm/daily_intraday/operators.py','Genetic_Algorithm/operators.py',
        'factor_common/research/evidence.py','factor_common/labels.py',
        'tests/genetic_algorithm/test_pipeline_uncertainty.py']
    closed=['outputs/ga_pressure_inference_stress_20261102/calibration/summary.json',
        'outputs/ga_pressure_inference_stress_20261102_delivery/scope_decision.json',
        'outputs/ga_pressure_inference_followup_20261102/calibration/summary.json',
        'Genetic_Algorithm/runs/gp_pressure_diagnostic_prepared_20261102/summary.json',
        'outputs/ga_pressure_label_queries/ba133a0128bab4dbd3fd7ecebab34224360c0547ea4e40b51d1a37af95b8303b.json']
    plan={'kind':'pipeline_uncertainty_detection_audit_v1','frozen_at':datetime.now(timezone.utc).isoformat(),
        'source_root':str(ROOT),'result_root':str(output/'study'),
        'source_hashes':{n:digest(ROOT/n) for n in sources},'closed_artifacts':{n:digest(ROOT/n) for n in closed},
        'history_seeds':list(range(1000000,1000024)),'branches':8,
        'nested_scenarios':['weak_effect','null_response_common_shock'],
        'prefix_definition':'raw response/state<=Sep30; noise/common<=Oct1 (closeSep30=openOct1); includes latent factor history',
        'null_reference_seeds':list(range(1010000,1010512)),
        'evaluation_seeds':list(range(1020000,1020128)),
        'benchmark_scenarios':['matched_null','weak_effect','transfer_common_shock'],
        'preflight_seeds':[1030001,1030002],'worlds':1280,
        'nested_metrics':[*STATISTICS,'october_delta_loss','later_delta_loss'],
        'variance_estimator':'W=mean within unbiased sample variance; B=var24history means-W/8; total=B+W; retain negativeB and mark INCONCLUSIVE; no treating192branches as iid histories',
        'benchmark':'512reference null, k=ceil(513*(1-.05/3))=505; strict statistic>max(0,kth null order statistic); all3exceed for joint detection',
        'acceptance':{'matched_null':'family-any exceedance Wilson95 upper<=.10; joint separately reported; theoretical union bound only under exact specified null exchangeability',
            'weak':'joint detection Wilson95 lower>=.50 identifies distinguishability by this benchmark; failure does not prove no test can detect',
            'transfer':'sentinel using mismatched null thresholds; report without claiming exchangeability validity',
            'variance':'descriptive finite24x8 decomposition with no pure-training or causal attribution and no inferential pass flag'},
        'failure_policy':'preserve; no extra seeds, threshold/DGP/group/interval tuning, or market queries',
        'deployment':'never deploy known-DGP benchmark as market test; unchanged candidate remains NOT_READY',
        'market_label_queries':0,'physical_backtest_calls':0,'ga_training_launched':False}
    write_artifact(output/'plan.json',plan,immutable=True);(output/'plan.json').chmod(0o444)
    runtime=output/'runtime';create_runtime_snapshot(ROOT,runtime,output/'plan.json')
    for rel in sources:
        p=runtime/rel
        if not p.exists():p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,p);p.chmod(0o444)
        if digest(p)!=plan['source_hashes'][rel]:raise ValueError('runtime source differs')
    return runtime


def evaluate(output,plan):
    from factor_common import backtest,data_provider
    def forbidden(*a,**kw):raise AssertionError('market providers/accounts prohibited in pure simulation')
    backtest.run_backtest=data_provider.DataProvider=forbidden
    output.mkdir(parents=True,exist_ok=False)
    write_artifact(output/'execution_started.json',{'at':datetime.now(timezone.utc).isoformat()},immutable=True)
    nested_reports={}
    for scenario in plan['nested_scenarios']:
        all_values=[];rows=[];fit_audits=[]
        for h,seed in enumerate(plan['history_seeds']):
            branch_values=[];base_fit=None;hashes=[]
            for branch in range(plan['branches']):
                inputs=conditioned_inputs(seed,branch);hashes.append(history_hash(inputs))
                panels,target,_=build_world(inputs,scenario);result,seq=pipeline(panels,target)
                fits=result['folds'];first=fits[0]['fit']
                if base_fit is None:base_fit=first
                if first!=base_fit:raise ValueError('October training model changed despite fixed known history')
                for f in fits:
                    if pd.Timestamp(f['max_train_exit'])>=pd.Timestamp(f['prediction_start']):raise ValueError('immature training target')
                losses=seq[2];metrics=[float(s.mean()) for s in seq]+[float(losses.loc['2024-10'].mean()),float(losses.loc['2024-11':].mean())]
                branch_values.append(metrics)
                original=result['summary']['statistics']['incremental_delta_loss']['interval']
                guard=guarded_interval(losses,original_interval=original)
                rows.append({'history_seed':seed,'branch':branch,**dict(zip(plan['nested_metrics'],metrics)),
                    'block_halfwidth':(original[1]-original[0])/2,
                    'guard_halfwidth':(guard['interval'][1]-guard['interval'][0])/2,
                    'reported_group_variance':guard['group_standard_error']**2})
                fit_audits.append({'history_seed':seed,'branch':branch,'history_sha256':hashes[-1],
                    'october_fit':first,'january_fit':fits[3]['fit'],
                    'max_train_exits':[f['max_train_exit'] for f in fits]})
            if len(set(hashes))!=1:raise ValueError('conditional branches did not hold history fixed')
            all_values.append(branch_values)
            write_artifact(output/'progress.json',{'phase':'conditional_futures','scenario':scenario,'histories_done':h+1,'histories_total':24})
            print(scenario,'history',h+1,'/24',flush=True)
        table=pd.DataFrame(rows);table.to_parquet(output/(scenario+'_nested.parquet'),index=False)
        write_artifact(output/(scenario+'_fits.json'),{'rows':fit_audits},immutable=True)
        components=variance_components(all_values)
        nested_reports[scenario]={'components':dict(zip(plan['nested_metrics'],components)),
            'mean_reported_group_variance':float(table.reported_group_variance.mean()),
            'mean_block_halfwidth':float(table.block_halfwidth.mean()),'mean_guard_halfwidth':float(table.guard_halfwidth.mean()),
            'independent_history_units':24,'branches_per_history':8,
            'scope':'between history includes all known features/prices/latent states, not solely fitting;24units only; no causal attribution or nominal intervals'}
        write_artifact(output/(scenario+'_variance.json'),nested_reports[scenario],immutable=True)
    reference=[]
    for i,seed in enumerate(plan['null_reference_seeds']):
        panels,target,_=benchmark_inputs(seed,'matched_null');_,seq=pipeline(panels,target)
        reference.append([float(s.mean()) for s in seq])
        if (i+1)%32==0:
            write_artifact(output/'progress.json',{'phase':'null_reference','worlds_done':i+1,'worlds_total':512})
            print('null reference',i+1,'/512',flush=True)
    reference=np.asarray(reference);pd.DataFrame(reference,columns=STATISTICS).to_parquet(output/'null_reference.parquet',index=False)
    thresholds=null_thresholds(reference);write_artifact(output/'null_thresholds.json',thresholds,immutable=True)
    reports={}
    for scenario in plan['benchmark_scenarios']:
        rows=[]
        for i,seed in enumerate(plan['evaluation_seeds']):
            panels,target,_=benchmark_inputs(seed,scenario);r,seq=pipeline(panels,target)
            stats=np.asarray([float(s.mean()) for s in seq]);exceed=stats>np.asarray(thresholds['thresholds'])
            guard=[guarded_interval(s,original_interval=r['summary']['statistics'][name]['interval']) for s,name in zip(seq,STATISTICS)]
            rows.append({'seed':seed,**dict(zip(STATISTICS,stats)),
                'benchmark_family_any':bool(exceed.any()),'benchmark_joint':bool(exceed.all()),
                **{name+'_exceed':bool(exceed[j]) for j,name in enumerate(STATISTICS)},
                'original_joint':bool(all(r['summary']['statistics'][s]['interval'][0]>0 for s in STATISTICS)),
                'guard_joint':bool(all(v['interval'] is not None and v['interval'][0]>0 for v in guard))})
            if (i+1)%16==0:
                write_artifact(output/'progress.json',{'phase':'benchmark_evaluation','scenario':scenario,'worlds_done':i+1,'worlds_total':128})
                print(scenario,'evaluation',i+1,'/128',flush=True)
        table=pd.DataFrame(rows);table.to_parquet(output/(scenario+'_benchmark.parquet'),index=False)
        report={key:{'count':int(table[key].sum()),'worlds':128,'rate':float(table[key].mean()),
            'wilson95':wilson(int(table[key].sum()),128)} for key in ('benchmark_family_any','benchmark_joint','original_joint','guard_joint')}
        report['scope']='mismatched-DGP sentinel; no exchangeability guarantee' if scenario=='transfer_common_shock' else 'specified generator benchmark only'
        reports[scenario]=report;write_artifact(output/(scenario+'_benchmark.json'),report,immutable=True)
    for rel,sha in {**plan['source_hashes'],**plan['closed_artifacts']}.items():
        if digest(Path(plan['source_root'])/rel)!=sha:raise ValueError('committed source/closed history changed')
    matched=reports['matched_null']['benchmark_family_any']['wilson95'][1]<=.10
    weak=reports['weak_effect']['benchmark_joint']['wilson95'][0]>=.50
    write_artifact(output/'summary.json',{'status':'complete','worlds':1280,'nested':nested_reports,'benchmark':reports,
        'matched_null_screen_passed':matched,'weak_benchmark_detection_sufficient':weak,
        'interval_candidate_deployed':False,'market_design_ready':False,'known_DGP_benchmark_is_not_market_inference':True,
        'market_label_queries':0,'physical_backtest_calls':0,'ga_training_launched':False,
        'limits':['24independent histories x8conditional futures; noisy variance components',
            'history component is not pure training/model coefficient uncertainty',
            'null sorting thresholds only valid under specified iid null-DGP exchangeability, not composite null or mean-CI coverage',
            'benchmark power is not an optimal-test upper bound; no market transfer',
            'old weak/common-shock interval failures remain unchanged'],
        'artifact_hashes':{str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}},immutable=True)


def worker(plan_path):
    if not verify_runtime_snapshot(ROOT):raise ValueError('private runtime required')
    plan=read_verified_manifest(plan_path)
    if plan['kind']!='pipeline_uncertainty_detection_audit_v1' or plan['worlds']!=1280:raise ValueError('invalid frozen plan')
    for rel,sha in plan['source_hashes'].items():
        if digest(ROOT/rel)!=sha:raise ValueError('private source changed')
    output=Path(plan['result_root'])
    try:
        evaluate(output,plan)
        assert verify_runtime_snapshot(ROOT)
        assert all(digest(ROOT/rel)==sha for rel,sha in plan['source_hashes'].items())
    except Exception as exc:
        output.mkdir(parents=True,exist_ok=True)
        write_artifact(output/'failure.json',{'type':type(exc).__name__,'error':str(exc)},immutable=True)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--output',type=Path);g.add_argument('--worker-plan',type=Path);a=p.parse_args()
    if a.worker_plan:worker(a.worker_plan.resolve())
    else:
        output=a.output.resolve();runtime=prepare(output)
        command=[sys.executable,'-u','-B',str(runtime/'scripts/diagnose_ga_pipeline_uncertainty.py'),
            '--worker-plan',str(runtime/'launch_config.json')]
        r=subprocess.run(command,cwd=runtime,env={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1'})
        write_artifact(output/'worker_exit.json',{'exit_code':r.returncode},immutable=True)
        raise SystemExit(r.returncode)
