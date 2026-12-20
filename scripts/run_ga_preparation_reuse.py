"""Freeze and run one historical training preparation-only cold/warm pair."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.runtime_snapshot import _inventory,create_runtime_snapshot,verify_runtime_snapshot
from Genetic_Algorithm.source_snapshot import create_snapshot
from Genetic_Algorithm.preparation_reuse_experiment import digest,experiment_config,canonical,verify_inputs
from dataclasses import asdict


def prepare(output,origin,zero_access_parent=None):
    output.mkdir(parents=True,exist_ok=False)
    cfg=experiment_config(ROOT);sources=_inventory(ROOT)
    original=read_verified_manifest(origin/'snapshot.json')
    verify_inputs(origin,digest(origin/'snapshot.json'))
    registration={'kind':'preparation_only_pair_registration_v1','at':datetime.now(timezone.utc).isoformat(),
        'authorization':'user OK，进行下一步操作 after preparation-only historical cold/warm proposal, total cap512',
        'config':canonical(asdict(cfg)),'order':['cold','warm'],'aggregate_physical_cap':512,
        'source_hashes':sources,'origin_inputs':str(origin),'origin_manifest_sha256':digest(origin/'snapshot.json'),
        'new_search':False,'new_diagnostic_label_queries':0,'uses_2026':False,
        'success':'functional: identical raw-window outputs and economic evidence, all counts reconcile, no search; observed efficiency: warm physical calls<cold and warm preparation seconds<cold; one-pair observation only, no factor claim',
        'failure':'preserve first failure, stop pair, no retry/reseed/cap extension or source hash patching',
        'limitations':'one ordered cold/warm pair; shared frozen campaign inputs/results; OS cache/order confounding, not independent factor evidence'}
    write_artifact(output/'registration.json',registration,immutable=True)
    inputs=output/'inputs'
    create_snapshot(origin/'crypto_quant.h5',inputs,cfg,cfg.research_stage_plan.independent_start,
                    cfg.research_stage_plan.independent_end,training_only=True)
    copied=read_verified_manifest(inputs/'snapshot.json')
    if [(r['path'],r['sha256']) for r in original['files']]!=[(r['path'],r['sha256']) for r in copied['files']]:
        raise ValueError('new input snapshot differs from bounded historical origin')
    closed_paths=['outputs/ga_preparation_bundle_implementation_20261103/verification.json',
        'outputs/ga_preparation_bundle_implementation_20261103/completion.json',
        'outputs/ga_weighted_pipeline_20261102/study/summary.json',
        'Genetic_Algorithm/runs/gp_pressure_diagnostic_prepared_20261102/summary.json',
        'outputs/ga_pressure_label_queries/ba133a0128bab4dbd3fd7ecebab34224360c0547ea4e40b51d1a37af95b8303b.json',
        'Genetic_Algorithm/runs/gp_tail_ab_20261102/summary.json']
    if zero_access_parent is not None:
        parent=Path(zero_access_parent)
        failure=read_verified_manifest(parent/'cold/failure.json')
        if failure['error']!='config changed' or (parent/'cold/accounts.jsonl').exists() or (parent/'warm').exists():
            raise ValueError('parent was not the specifically verified zero-access configuration failure')
        registration['implementation_repair_parent']={'run_dir':str(parent),'failure_sha256':digest(parent/'cold/failure.json'),
            'design_sha256':digest(parent/'design.json'),'market_provider_loads':0,'physical_calls':0,
            'scope':'JSON tuple/list equality fix only; no parent retry or outcome-driven change; aggregate cap remains512'}
    design={**registration,'kind':'ga_preparation_cold_warm_v1','frozen_at':datetime.now(timezone.utc).isoformat(),
        'run_dir':str(output),'inputs':str(inputs),'input_manifest_sha256':digest(inputs/'snapshot.json'),
        'bundle_dir':str(output/'preparation_accounts'),'campaign_id':output.name,
        'runtime_hashes':sources,'launcher_sha256':digest(__file__),
        'closed_hashes':{p:digest(ROOT/p) for p in closed_paths},
        'economic_exclusions':['account_observability','training_backtest_calls','backtest_count'],
        'per_arm_logical_total_limit':512,'search_config_cap_unchanged':128,
        'hard_aggregate_guard':'before each real run_accounted_backtest, remaining512 minus prior arm calls',
        'checkpoint':'existing progress_callback phase=fixed_baselines after bank ready, before initial population'}
    write_artifact(output/'design.json',design,immutable=True);(output/'design.json').chmod(0o444)
    for arm in ('cold','warm'):
        create_runtime_snapshot(ROOT,output/(arm+'.runtime'),output/'design.json')
    assert _inventory(output/'cold.runtime')==_inventory(output/'warm.runtime')==sources==_inventory(ROOT)
    verify_inputs(inputs,design['input_manifest_sha256'])
    write_artifact(output/'prepared.json',{'status':'prepared','input_files':len(copied['files']),
        'inputs_independent_readonly':True,'runtimes_identical':True,
        'design_sha256':digest(output/'design.json'),'physical_calls':0},immutable=True)
    return design


def execute(output,session):
    design=read_verified_manifest(output/'design.json');prepared=read_verified_manifest(output/'prepared.json')
    if digest(__file__)!=design['launcher_sha256'] or digest(output/'design.json')!=prepared['design_sha256']:
        raise ValueError('launcher/design changed')
    write_artifact(output/'execution_started.json',{'at':datetime.now(timezone.utc).isoformat(),'session':session},immutable=True)
    pointer={'kind':design['kind'],'status':'running','run_dir':str(output),'tmux_session':session,
        'started_at':datetime.now(timezone.utc).isoformat(),'physical_cap':512,'search':False}
    def update(**values):
        pointer.update(values)
        for name in ('/tmp/ga_current_training_latest.json','/tmp/ga_preparation_reuse_latest.json'):
            p=Path(name);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(pointer,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
    rows=[];actual=0;update()
    try:
        for arm in design['order']:
            runtime=output/(arm+'.runtime');verify_runtime_snapshot(runtime)
            update(arm=arm,progress=str(output/arm/'progress.json'),actual_calls_completed_arms=actual)
            command=[sys.executable,'-u','-B','-m','Genetic_Algorithm.preparation_reuse_experiment',
                '--design',str(runtime/'launch_config.json'),'--arm',arm,'--remaining-cap',str(512-actual)]
            env={**os.environ,'PYTHONPATH':str(runtime),'PYTHONDONTWRITEBYTECODE':'1',
                 **{n:'1' for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}
            started=perf_counter()
            with (output/(arm+'.console.log')).open('x') as log:
                result=subprocess.run(command,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
            write_artifact(output/(arm+'.exit.json'),{'exit_code':result.returncode,'process_seconds':perf_counter()-started},immutable=True)
            if result.returncode:raise ValueError(arm+' failed; stop without retry')
            row=read_verified_manifest(output/arm/'performance.json');rows.append(row);actual+=row['physical_calls']
            if actual>512 or row['search_calls']!=0:raise ValueError('physical/search scope mismatch')
        cold,warm=rows
        equivalent=(cold['qualification_digest']==warm['qualification_digest'] and
                    cold['raw_window_digest']==warm['raw_window_digest'] and
                    cold['baseline_ids']==warm['baseline_ids'] and
                    cold['admitted_baseline_ids']==warm['admitted_baseline_ids'] and
                    cold['comparison_ids']==warm['comparison_ids'])
        if not equivalent:raise ValueError('raw accounts/qualification mismatch; preserve pair, no acceptance')
        for rel,sha in design['closed_hashes'].items():
            if digest(ROOT/rel)!=sha:raise ValueError('closed history changed')
        bundle=Path(design['bundle_dir']);entries=list(bundle.iterdir())
        summary={'status':'preparation_pair_complete','rows':rows,'aggregate_physical_calls':actual,
            'raw_accounts_and_economic_qualification_identical':equivalent,
            'preparation_time_change_fraction':warm['preparation_seconds']/cold['preparation_seconds']-1,
            'physical_calls_saved':cold['physical_calls']-warm['physical_calls'],
            'bundle_entries':len(entries),'bundle_bytes':sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()),
            'observed_efficiency_passed':warm['physical_calls']<cold['physical_calls'] and warm['preparation_seconds']<cold['preparation_seconds'],
            'one_ordered_pair_only':True,'general_speedup_proved':False,
            'independent_factor_replication':False,'new_factor_certified':False,'search_executed':False,
            'new_diagnostic_label_queries':0,'uses_2026':False,'limitations':design['limitations']}
        write_artifact(output/'summary.json',summary,immutable=True)
        update(status='preparation_pair_complete',exit_code=0,actual_calls=actual,completed_at=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        write_artifact(output/'failure.json',{'error':str(exc),'type':type(exc).__name__,'completed_arm_calls':actual,
            'no_retry':True,'at':datetime.now(timezone.utc).isoformat()},immutable=True)
        update(status='failed',exit_code=1,error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','execute'))
    p.add_argument('--output',required=True,type=Path);p.add_argument('--origin-inputs',type=Path)
    p.add_argument('--session',default='ga_preparation_reuse_20261103');p.add_argument('--zero-access-parent',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.output.resolve(),a.origin_inputs.resolve(),a.zero_access_parent.resolve() if a.zero_access_parent else None)
    else:execute(a.output.resolve(),a.session)
