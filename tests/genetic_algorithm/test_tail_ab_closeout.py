import json
from pathlib import Path
import pytest
from Genetic_Algorithm.artifacts import write_artifact, read_verified_manifest
from scripts import review_ga_tail_ab as audit


def prepare(tmp_path,monkeypatch, preparation=False):
    root=tmp_path/'run';root.mkdir()
    write_artifact(root/'summary.json',dict(status='training_complete',actual_calls=2*(1+int(preparation)),search_time_change_fraction=-.1),immutable=True)
    write_artifact(root/'design.json',dict(order=['legacy','tail']),immutable=True)
    write_artifact(root/'preparation.json',dict(input_bytes_equal=True),immutable=True)
    monkeypatch.setattr(audit,'verify_runtime_snapshot',lambda p:dict(files={
        'Genetic_Algorithm/evolution.py':str(p),'Genetic_Algorithm/search_budget.py':str(p)}))
    for arm in ('legacy','tail'):
        folder=root/arm/'training/controls_01';folder.mkdir(parents=True)
        write_artifact(root/arm/'training/experiment.json',dict(fixed_baselines={'genetic_s42001':[]}),immutable=True)
        observed=dict(research=dict(backtest_budget=dict(actual_calls=1+int(preparation),used=1,preparation_used=int(preparation),
            calls_by_category={'random_exploration':1+int(preparation)},
            preparation_calls_by_category={'random_exploration':1} if preparation else {}),
            feedback_schedule=dict(age_and_parent_quotas_unit='full generation',pending_at_end=0,stop_reason='ceiling'),
            scheduled_discovery=dict(empty_batch_count=0,empty_batches=[])),
            fitness={'one':{'position_membership_id':'same'},'two':{'position_membership_id':'same'}},
            candidates=[],pending_candidates=[])
        write_artifact(folder/'observed_genetic_s42001.json',observed,immutable=True)
        events=[dict(event='budget_charge',phase='search',category='random_exploration'),
            dict(event='call_start',call_sequence=1),dict(event='call_end',call_sequence=1,outcome='returned',phase='search',elapsed_ns=1)]
        if preparation:
            events.extend([dict(event='budget_charge',phase='preparation',category='random_exploration'),
                dict(event='call_start',call_sequence=2),
                dict(event='call_end',call_sequence=2,outcome='returned',phase='preparation',elapsed_ns=1)])
        (folder/'observed_genetic_s42001.telemetry.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    return root


def test_closeout_deduplicates_positions_and_keeps_timing_limit(tmp_path,monkeypatch):
    root=prepare(tmp_path,monkeypatch)
    output=tmp_path/'receipt.json'
    audit.review(root,output)
    r=read_verified_manifest(output)
    assert r['rows'][0]['distinct_position_membership_ids']==1
    assert not r['stable_speedup_established']
    assert r['backtest_calls_by_this_review']==0


def test_closeout_refuses_missing_physical_completion(tmp_path,monkeypatch):
    root=prepare(tmp_path,monkeypatch)
    path=root/'tail/training/controls_01/observed_genetic_s42001.telemetry.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n')
    with pytest.raises(AssertionError):audit.review(root,tmp_path/'receipt.json')


def test_closeout_reconciles_inclusive_categories_and_shared_preparation_category(tmp_path,monkeypatch):
    root=prepare(tmp_path,monkeypatch,preparation=True)
    output=tmp_path/'receipt.json'
    audit.review(root,output)
    row=read_verified_manifest(output)['rows'][0]
    assert row['actual_calls']==2 and row['preparation_calls']==row['search_calls']==1
