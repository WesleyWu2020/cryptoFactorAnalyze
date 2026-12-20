"""New independent synthetic worlds: variance diagnosis and one fixed interval guard.

No market data/targets are loaded. The original real diagnostic remains closed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.pressure_diagnostic import diagnose,STATISTICS,_paired_sample,_rank
from Genetic_Algorithm.pressure_inference_guard import guarded_interval,METHOD
from factor_common.research.evidence import block_interval
from scripts.calibrate_ga_pressure_temporal import world,sequences,wilson
from scripts.check_ga_pressure_support import diagnostic_contract


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def fixed_model_losses(panels,target,folds):
    """Apply frozen independent donor fits, retaining the original paired sample.

    This is a diagnostic control with a conditional-on-donor estimand. It is not
    an alternative estimate of the refitted model's unconditional loss target.
    """
    design=diagnostic_contract()
    states,common,_=_paired_sample(panels,target,design['label_support'])
    rx,rm,ry=[_rank(f,common) for f in (panels['response20'],panels['momentum20'],target)]
    a=states['aligned'].to_numpy(float)
    x=np.stack([rx.to_numpy(),rm.to_numpy(),a,a*rx.to_numpy()],axis=2)
    rows=[]
    for fold in folds:
        if fold['status']!='SCORED':raise ValueError('donor lacks a frozen monthly model')
        start=pd.Timestamp(fold['prediction_start'])
        if pd.Timestamp(fold['max_train_exit'])>=start:raise ValueError('donor model contains immature training labels')
        test=common.to_numpy() & ((target.index>=start)&(target.index<=start.to_period('M').end_time))[:,None]
        d,c=np.nonzero(test)
        fit=fold['fit']
        xx=(x[test]-np.asarray(fit['means']))/np.asarray(fit['scales'])
        pred=[]
        for width,coefficient in zip((3,4),fit['coefficients']):
            pred.append(np.column_stack([np.ones(len(xx)),xx[:,:width]])@coefficient)
        y=ry.to_numpy()[test]
        rows.append(pd.DataFrame({'date':target.index[d],'instrument':target.columns[c],
            'baseline_prediction':pred[0],'augmented_prediction':pred[1],
            'delta_loss':(y-pred[0])**2-(y-pred[1])**2}))
    cells=pd.concat(rows,ignore_index=True)
    calendar=pd.date_range('2024-10-01','2025-06-26')
    return cells.groupby('date').delta_loss.mean().reindex(calendar),cells


def make_plan(output):
    output.mkdir(parents=True,exist_ok=False)
    files=['scripts/diagnose_ga_pressure_inference.py','scripts/calibrate_ga_pressure_temporal.py',
        'scripts/check_ga_pressure_support.py','Genetic_Algorithm/pressure_inference_guard.py',
        'Genetic_Algorithm/pressure_diagnostic.py','Genetic_Algorithm/pressure_support.py',
        'Genetic_Algorithm/evidence.py','Genetic_Algorithm/daily_intraday/operators.py',
        'Genetic_Algorithm/operators.py','factor_common/research/evidence.py','factor_common/labels.py',
        'tests/genetic_algorithm/test_pressure_inference_guard.py','tests/genetic_algorithm/test_pressure_inference_followup.py']
    commitments={p:digest(ROOT/p) for p in files}
    closed=['outputs/ga_pressure_temporal_calibration_20261102/summary.json',
        'Genetic_Algorithm/runs/gp_pressure_diagnostic_prepared_20261102/summary.json',
        'outputs/ga_pressure_label_queries/ba133a0128bab4dbd3fd7ecebab34224360c0547ea4e40b51d1a37af95b8303b.json']
    plan={'kind':'pressure_inference_independent_followup_v1','frozen_at':datetime.now(timezone.utc).isoformat(),
        'registration':'post-failed-simulation method development; fresh independent-world calibration, not market evidence',
        'source_hashes':commitments,'closed_artifacts':{p:digest(ROOT/p) for p in closed},
        'reference_seeds':list(range(930000,930128)),'evaluation_seeds':list(range(940000,940128)),
        'donor_seed':950001,'preflight_seeds':[960001,960002],
        'scenarios':['independent_prices_null','causal_conditional_positive'],
        'generator':'exact prior world() recipe; all seed streams disjoint from prior64/64 worlds',
        'arms':['monthly_refit','fixed_independent_donor'],
        'candidate_method':METHOD,'group_count':6,'block_days':10,'bootstrap_replicates':999,
        'bootstrap_seed':42001,'family_alpha':.05,'family_size':3,
        'truth':'refit expected finite-calendar mean and fixed-donor conditional mean estimated separately from128 reference worlds; null slopes exactly0; other99% normal MC bands approximate',
        'primary_acceptance':{'scope':'monthly_refit only; each of two scenarios',
            'coverage':'family possible noncoverage Wilson95 upper<=.10',
            'power':'positive truth bands all>0 and all3 lower>0 rate Wilson95 lower>=.50',
            'candidate_availability':'all evaluation intervals available; missing/constant produces UNAVAILABLE, no dropping/redraw',
            'formal_alpha':'nominal family.05 unchanged; .10 only finite calibration screening criterion'},
        'diagnosis':'compare across-world SD, SE/interval width, misses both tails, monthly mean-loss profiles and monthly cross-world error correlations under refit vs fixed donor; different estimands, no additive variance or causal attribution claim',
        'failure_policy':'preserve any failure; no sample extension, seed replacement, method/group tuning, or market query',
        'deployment':'candidate remains disconnected even if screening passes; no exact95% coverage/search-bias/market-effectiveness claim',
        'market_label_queries':0,'physical_backtest_calls':0,'market_data_read':False,
        'versions':{p:importlib.metadata.version(p) for p in ('numpy','pandas','scipy')}}
    write_artifact(output/'plan.json',plan,immutable=True)
    for relative in files:
        dest=output/'sources'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((ROOT/relative).read_bytes());dest.chmod(0o444)
    return plan


def all_sequences(panels,target,donor):
    result=diagnose(panels,target,diagnostic_contract())
    seq=sequences(result)
    fixed,_=fixed_model_losses(panels,target,donor['folds'])
    original=[result['summary']['statistics'][s]['interval'] for s in STATISTICS]
    fixed_interval=block_interval(fixed,repeats=999,block_days=10,alpha=.05/3,seed=42001)
    return result,seq+[fixed],original+[fixed_interval]


def summarize(table,truth,positive,method,mode):
    chosen=table[(table.method==method)&(table.model==mode)]
    n=len(chosen);miss=int(chosen.possible_noncoverage.sum());power=int(chosen.all_positive.sum())
    available=bool(chosen.available.all())
    coverage=available and wilson(miss,n)[1]<=.10
    positive_truth=bool((truth[:,0]>0).all())
    power_pass=(not positive) or (positive_truth and wilson(power,n)[0]>=.50)
    return {'model':mode,'method':method,'worlds':n,'available':available,
        'family_possible_noncoverage':miss,'family_possible_noncoverage_wilson95':wilson(miss,n),
        'family_definite_noncoverage':int(chosen.definite_noncoverage.sum()),
        'individual_point_coverage':{s:float(chosen[s+'_covered'].mean()) for s in STATISTICS},
        'all_positive':power,'power_wilson95':wilson(power,n),'reference_truth_all_positive':positive_truth,
        'coverage_screen_passed':coverage,'power_screen_passed':power_pass,'screen_passed':coverage and power_pass}


def execute(output,plan):
    write_artifact(output/'execution_started.json',{'at':datetime.now(timezone.utc).isoformat()},immutable=True)
    from factor_common import backtest,data_provider
    def forbidden(*args,**kwargs):
        raise AssertionError('market provider and trading accounts prohibited in synthetic-only study')
    backtest.run_backtest=data_provider.DataProvider=forbidden
    reports={}
    for positive,name in ((False,'independent_prices_null'),(True,'causal_conditional_positive')):
        donor=diagnose(*world(plan['donor_seed'],positive),diagnostic_contract())
        write_artifact(output/(name+'_donor.json'),{'seed':plan['donor_seed'],'folds':donor['folds']},immutable=True)
        reference=[]
        for i,seed in enumerate(plan['reference_seeds']):
            _,seq,_=all_sequences(*world(seed,positive),donor)
            reference.append([float(s.mean()) for s in seq])
            if (i+1)%16==0:
                write_artifact(output/'progress.json',{'scenario':name,'phase':'reference','worlds_done':i+1,'worlds_total':128})
                print(name,i+1,'/128 reference worlds',flush=True)
        reference=np.asarray(reference)
        names=[*STATISTICS,'fixed_donor_delta_loss']
        pd.DataFrame(reference,columns=names).to_parquet(output/(name+'_reference.parquet'),index=False)
        mean=reference.mean(axis=0);se=reference.std(axis=0,ddof=1)/np.sqrt(len(reference))
        truth=np.column_stack([mean-2.576*se,mean+2.576*se])
        if not positive:mean[:2]=0.;truth[:2]=0.
        write_artifact(output/(name+'_truth.json'),{'point':mean.tolist(),'band99':truth.tolist(),'mc_se':se.tolist(),
            'names':names,'independent_reference_worlds':len(reference),'approximate_truth_band':True},immutable=True)
        records=[];monthly=[];interval_details=[]
        for i,seed in enumerate(plan['evaluation_seeds']):
            result,seq,original=all_sequences(*world(seed,positive),donor)
            if not result['support'].paired_supported.all():raise ValueError('unsupported simulated date; no redraw')
            guarded=[guarded_interval(s,original_interval=ci) for s,ci in zip(seq,original)]
            for model,last in (('monthly_refit',2),('fixed_independent_donor',3)):
                order=[0,1,last]
                month_means=seq[last].groupby(seq[last].index.to_period('M')).mean()
                monthly.append({'seed':seed,'model':model,**{str(m):float(v) for m,v in month_means.items()}})
                for method in ('original_block10',METHOD):
                    ci=[original[j] if method=='original_block10' else guarded[j]['interval'] for j in order]
                    available=all(v is not None for v in ci)
                    if available:
                        ci=np.asarray(ci);band=truth[order];point=mean[order]
                        possible=(ci[:,0]>band[:,0])|(ci[:,1]<band[:,1])
                        definite=(ci[:,0]>band[:,1])|(ci[:,1]<band[:,0])
                        covered=(ci[:,0]<=point)&(ci[:,1]>=point)
                    else:
                        ci=np.full((3,2),np.nan);possible=definite=np.ones(3,bool);covered=np.zeros(3,bool)
                    records.append({'seed':seed,'model':model,'method':method,'available':available,
                        'possible_noncoverage':bool(possible.any()),'definite_noncoverage':bool(definite.any()),
                        'all_positive':bool(available and (ci[:,0]>0).all()),
                        **{s+'_covered':bool(covered[j]) for j,s in enumerate(STATISTICS)},
                        **{s+'_estimate':float(seq[order[j]].mean()) for j,s in enumerate(STATISTICS)},
                        **{s+'_lower':float(ci[j,0]) for j,s in enumerate(STATISTICS)},
                        **{s+'_upper':float(ci[j,1]) for j,s in enumerate(STATISTICS)}})
                interval_details.append({'seed':seed,'model':model,'guards':[guarded[j] for j in order]})
            write_artifact(output/'progress.json',{'scenario':name,'phase':'evaluation','worlds_done':i+1,'worlds_total':128})
            if (i+1)%16==0:print(name,i+1,'/128 evaluation worlds',flush=True)
        table=pd.DataFrame(records);table.to_parquet(output/(name+'_evaluation.parquet'),index=False)
        month_table=pd.DataFrame(monthly);month_table.to_parquet(output/(name+'_monthly.parquet'),index=False)
        write_artifact(output/(name+'_guard_details.json'),{'records':interval_details},immutable=True)
        rows=[];diagnosis={}
        for model,order in (('monthly_refit',[0,1,2]),('fixed_independent_donor',[0,1,3])):
            for method in ('original_block10',METHOD):
                rows.append(summarize(table,truth[order],positive,method,model))
            values=table[(table.model==model)&(table.method=='original_block10')]
            effects={}
            for j,stat in enumerate(STATISTICS):
                estimates=values[stat+'_estimate'];lo=values[stat+'_lower'];hi=values[stat+'_upper'];mu=mean[order[j]]
                effects[stat]={'reference_mean':float(mu),'evaluation_mean':float(estimates.mean()),
                    'across_world_sd':float(estimates.std(ddof=1)),
                    'median_original_halfwidth':float(((hi-lo)/2).median()),
                    'interval_entirely_below_truth':int((hi<mu).sum()),'interval_entirely_above_truth':int((lo>mu).sum())}
            mt=month_table[month_table.model==model].drop(columns=['seed','model'])
            corr=mt.corr();off=corr.to_numpy()[np.triu_indices(len(corr),1)]
            diagnosis[model]={'statistics':effects,'monthly_expected_loss':mt.mean().to_dict(),
                'monthly_cross_world_correlations':corr.to_dict(),
                'median_cross_month_correlation':float(np.nanmedian(off)),
                'interpretation':'descriptive comparison of different refit/unconditional and fixed-donor/conditional targets; not a variance decomposition'}
        reports[name]={'rows':rows,'diagnosis':diagnosis}
        write_artifact(output/(name+'_summary.json'),reports[name],immutable=True)
    for relative,sha in {**plan['source_hashes'],**plan['closed_artifacts']}.items():
        if digest(ROOT/relative)!=sha:raise ValueError('committed source/closed history changed')
    passed=all(next(r for r in report['rows'] if r['model']=='monthly_refit' and r['method']==METHOD)['screen_passed'] for report in reports.values())
    write_artifact(output/'summary.json',{'status':'complete','candidate_calibration':'PASSED_SCREEN' if passed else 'FAILED_SCREEN',
        'method':METHOD,'scenarios':reports,'candidate_deployed':False,
        'market_label_queries':0,'physical_backtest_calls':0,'market_data_read':False,
        'original_market_conclusion_unchanged':True,
        'next_action':'independent further protocol review before any market design; no auto-deployment' if passed else 'preserve failure; no market query; further simulation method design required',
        'limits':['finite128-world screening is not exact family coverage','fixed donor changes estimand; comparison cannot establish additive training uncertainty',
            'complete finite-calendar guard does not support missing dates','six groups may remain dependent under shared fitting or nonstationarity'],
        'artifact_hashes':{str(p.relative_to(output)):digest(p) for p in output.glob('*') if p.is_file()}},immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();output=a.output.resolve()
    plan=make_plan(output)
    try:execute(output,plan)
    except Exception as exc:
        write_artifact(output/'failure.json',{'type':type(exc).__name__,'error':str(exc)},immutable=True)
        raise
