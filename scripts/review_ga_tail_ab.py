"""One-shot closeout of saved tail A/B artifacts; no prices, labels or accounts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Genetic_Algorithm.artifacts import read_verified_manifest,write_artifact
from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
from Genetic_Algorithm.daily_intraday.expression import Node, expression_hash


def review(root,output):
    summary=read_verified_manifest(root/'summary.json')
    design=read_verified_manifest(root/'design.json')
    preparation=read_verified_manifest(root/'preparation.json')
    assert summary['status']=='training_complete'
    assert preparation['input_bytes_equal']
    runtimes={a:verify_runtime_snapshot(root/(a+'.runtime')) for a in design['order']}
    differences=sorted(n for n in runtimes['legacy']['files'] if runtimes['legacy']['files'][n]!=runtimes['tail']['files'][n])
    assert differences==['Genetic_Algorithm/evolution.py','Genetic_Algorithm/search_budget.py']
    rows=[]
    for arm in design['order']:
        observed=read_verified_manifest(root/arm/'training/controls_01/observed_genetic_s42001.json')
        research=observed['research'];budget=research['backtest_budget']
        assert budget['actual_calls']==budget['used']+budget['preparation_used']<=512
        assert budget['used']<=128
        log=root/arm/'training/controls_01/observed_genetic_s42001.telemetry.jsonl'
        events=[json.loads(line) for line in log.read_text().splitlines()]
        types={k:[r for r in events if r['event']==k] for k in ('budget_charge','call_start','call_end')}
        assert all(len(v)==budget['actual_calls'] for v in types.values())
        assert {r['call_sequence'] for r in types['call_start']}=={r['call_sequence'] for r in types['call_end']}
        assert all(r['outcome']=='returned' for r in types['call_end'])
        charged=Counter((r['phase'],r['category']) for r in types['budget_charge'])
        # BacktestBudget.calls_by_category includes BOTH phases; preparation
        # has a separate subset counter even when categories share a name.
        assert {phase for phase,category in charged} <= {'search','preparation'}
        total_by_category=Counter()
        for (phase,category),n in charged.items():
            total_by_category[category]+=n
        assert dict(total_by_category)==budget['calls_by_category']
        preparation_by_category={category:n for (phase,category),n in charged.items() if phase=='preparation'}
        assert preparation_by_category==budget['preparation_calls_by_category']
        assert sum(preparation_by_category.values())==budget['preparation_used']
        assert sum(n for (phase,category),n in charged.items() if phase=='search')==budget['used']
        schedule=research['feedback_schedule']
        assert schedule['age_and_parent_quotas_unit']=='full generation'
        # Unresolved evidence is reported, not silently promoted into a success gate.
        fitness=observed['fitness']
        experiment=read_verified_manifest(root/arm/'training/experiment.json')
        def tree(payload):
            return Node(op=payload['op'],field=payload.get('field'),window=payload.get('window'),
                children=tuple(tree(child) for child in payload.get('children',[])))
        baseline_ids={expression_hash(tree(payload)) for payload in experiment['fixed_baselines']['genetic_s42001']}
        new={key:value for key,value in fitness.items() if key not in baseline_ids}
        positions={v.get('position_membership_id') for v in new.values()}-{None,''}
        accounts={v.get('behavior_account_id') for v in new.values()}-{None,''}
        rows.append({'arm':arm,'actual_calls':budget['actual_calls'],'search_calls':budget['used'],
            'preparation_calls':budget['preparation_used'],'new_diagnostic_records':len(new),
            'distinct_position_membership_ids':len(positions),'position_membership_ids':sorted(positions),
            'distinct_behavior_account_ids':len(accounts),'certified':len(observed['candidates']),
            'pending':len(observed['pending_candidates']),'feedback_pending_at_end':schedule['pending_at_end'],
            'stop_reason':schedule['stop_reason'],'empty_batches':research['scheduled_discovery']['empty_batch_count'],
            'tail':research.get('demand_feedback_reserve',{}).get('tail_policy'),
            'scheduled_discovery':{k:v for k,v in research['scheduled_discovery'].items() if k!='empty_batches'},
            'search_physical_seconds':sum(r['elapsed_ns'] for r in types['call_end'] if r['phase']=='search')/1e9,
            'preparation_physical_seconds':sum(r['elapsed_ns'] for r in types['call_end'] if r['phase']=='preparation')/1e9})
    assert sum(r['actual_calls'] for r in rows)==summary['actual_calls']<=1024
    write_artifact(output,{'status':'closed_artifacts_verified','at':datetime.now(timezone.utc).isoformat(),
        'summary_sha256':summary['sha256'],'runtime_differences':differences,'rows':rows,
        'timing':summary['search_time_change_fraction'],
        'resource_overlap_note':'legacy preparation overlapped the authorized pure synthetic calibration, minute timing audit and tests; total wall time cannot isolate scheduler speedup',
        'stable_speedup_established':False,'market_effectiveness_established':False,
        'identity_scope':'exact position identities, not pairwise overlap or independent alpha; records may include unqualified/negative candidates',
        'market_label_queries_by_this_review':0,'backtest_calls_by_this_review':0,
        'feedback_gate':'review pending count and scheduled-discovery evidence; a clean exit is not proof of full feedback qualification'},immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        deadline=time.monotonic()+3*3600
        while not (a.run/'summary.json').exists():
            if (a.run/'failure.json').exists():
                raise RuntimeError('A/B failed; preserving original failure without retry')
            if time.monotonic()>deadline:
                raise TimeoutError('closeout watcher elapsed; no new experiment launched')
            time.sleep(20)
    review(a.run.resolve(),a.output.resolve())
