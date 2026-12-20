"""Frozen finite comparisons and context-bound research memory (synthetic only)."""
from copy import deepcopy
import importlib

import pytest
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact


def comparison_api():
    try:
        return importlib.import_module('factor_common.research.comparison')
    except ModuleNotFoundError:
        pytest.fail('comparison API has not been implemented')


def memory_api():
    try:
        return importlib.import_module('factor_common.research.memory')
    except ModuleNotFoundError:
        pytest.fail('scoped memory API has not been implemented')


def scope():
    return dict(label_contract='next_open_v1', horizon=1, data_snapshot='data-sha',
                universe='pit-v1', proxy_id='proxy-v1', formula_version='v1',
                baseline_pool_hash='pool-sha')


def draft():
    return dict(comparison_id='synthetic', contract={**{k:v for k,v in scope().items() if k not in ('proxy_id','formula_version')},
                 'input_hash':'input-sha','code_hash':'code-sha'}, model_configuration={'provider':'offline', 'model':'none'},
                limits=dict(formal_is=2, label_looks=3, tokens=100, api_calls=2,
                            cpu_seconds=60, wall_seconds=120), seeds=[11, 29],
                arms=[dict(arm_id='random', search_mode='random', memory_mode='facts_only'),
                      dict(arm_id='feedback', search_mode='llm_feedback', memory_mode='facts_plus_heuristics')])


def test_freeze_requires_complete_finite_matched_contract_and_is_immutable(tmp_path):
    api = comparison_api()
    output = tmp_path / 'comparison.json'
    api.freeze_comparison(draft(), output)
    assert read_verified_manifest(output)['seeds'] == [11, 29]
    with pytest.raises(FileExistsError):
        api.freeze_comparison(draft(), output)
    for mutate in (lambda d: d['contract'].pop('baseline_pool_hash'),
                   lambda d: d['limits'].update(tokens=float('inf')),
                   lambda d: d.update(seeds=[11,11]),
                   lambda d: d['arms'][1].update(seeds=[29])):
        invalid = draft()
        mutate(invalid)
        with pytest.raises(ValueError):
            api.freeze_comparison(invalid, tmp_path / 'bad.json')


def run_records(tmp_path):
    records = []
    for arm in draft()['arms']:
        for seed in draft()['seeds']:
            candidate_path = tmp_path / f"candidate-{arm['arm_id']}-{seed}.json"
            write_artifact(candidate_path,dict(schema_version=1,phase='is',decision_class='IS_PASS',
                research_id=f"research-{arm['arm_id']}-{seed}",batch_id='batch-1',
                query_id=f"plan-{arm['arm_id']}-{seed}:candidate-a:is",
                plan_sha256=f"plan-{arm['arm_id']}-{seed}",candidate_id='candidate-a',
                evaluation_id=f"evaluation-{arm['arm_id']}-{seed}",
                run_id=f"run-{arm['arm_id']}-{seed}",
                contract=draft()['contract'],model_configuration=draft()['model_configuration'],
                memory_use=[],failures=[],metrics={'rank_ic_mean':0.1},
                query_counts=dict(formal_is=1,label_looks=2,oos=0),
                resources=dict(tokens=0,api_calls=0,cpu_seconds=1,wall_seconds=2)),immutable=True)
            result = dict(schema_version=1, arm_id=arm['arm_id'],seed=seed,state='COMPLETE',
                          comparison_sha256=read_verified_manifest(tmp_path/'comparison.json')['sha256'],
                          contract=draft()['contract'],model_configuration=draft()['model_configuration'],
                          limits=draft()['limits'],candidate_artifacts=[dict(path=str(candidate_path),
                          sha256=read_verified_manifest(candidate_path)['sha256'])],
                          resources=dict(tokens=0,api_calls=0,cpu_seconds=1,wall_seconds=2),
                          query_counts=dict(formal_is=1,label_looks=2,oos=0))
            path = tmp_path / f"{arm['arm_id']}-{seed}.json"
            write_artifact(path, result, immutable=True)
            records.append(dict(path=str(path),sha256=read_verified_manifest(path)['sha256']))
    return records


def test_summary_preserves_failed_runs_counts_and_all_resource_dimensions(tmp_path):
    api = comparison_api()
    path = tmp_path / 'comparison.json'
    api.freeze_comparison(draft(), path)
    records = run_records(tmp_path)
    result = read_verified_manifest(records[0]['path'])
    result.update(state='INTERRUPTED',candidate_artifacts=[],
        query_counts={'formal_is':2,'label_looks':3,'oos':0}, resources={
        'tokens':100,'api_calls':2,'cpu_seconds':61,'wall_seconds':121})
    failure_path = tmp_path / 'interrupted.json'
    write_artifact(failure_path,result,immutable=True)
    records[0] = dict(path=str(failure_path),sha256=read_verified_manifest(failure_path)['sha256'])
    summary = api.summarize_comparison(path, records)
    random = summary['arms']['random']
    assert random['independent_runs'] == 2
    assert random['states'] == {'INTERRUPTED':1,'COMPLETE':1}
    assert random['usage']['cpu_seconds']['values'] == [61,1]
    assert summary['runs'][0]['exhausted_resources'] == list(draft()['limits'])
    assert random['candidate_counts']['values'] == [0,1]
    assert summary['arms']['feedback']['decision_counts'] == {'IS_PASS':2}
    assert 'unseen' in summary['limitations'].lower()
    assert 'ai_score' not in summary


@pytest.mark.parametrize('problem',['unknown_arm','missing_seed','duplicate','stale_pool','fake_success','bad_hash'])
def test_summary_rejects_unmatched_or_unverified_runs(tmp_path, problem):
    api = comparison_api()
    path = tmp_path / 'comparison.json'
    api.freeze_comparison(draft(),path)
    records = run_records(tmp_path)
    if problem == 'missing_seed': records.pop()
    elif problem == 'duplicate': records.append(deepcopy(records[0]))
    elif problem == 'bad_hash': records[0]['sha256'] = 'fake'
    else:
        result=read_verified_manifest(records[0]['path'])
        if problem == 'unknown_arm': result['arm_id'] = 'unknown'
        elif problem == 'stale_pool': result['contract']['baseline_pool_hash'] = 'old'
        else: result.pop('candidate_artifacts')
        invalid_path=tmp_path/'invalid.json'
        write_artifact(invalid_path,result,immutable=True)
        records[0]=dict(path=str(invalid_path),sha256=read_verified_manifest(invalid_path)['sha256'])
    with pytest.raises(ValueError): api.summarize_comparison(path,records)



def memory_record(tmp_path, category='history'):
    path = tmp_path / 'evidence.json'
    if not path.exists(): write_artifact(path,{'fact':'synthetic failure'},immutable=True)
    return dict(category=category,context=scope(),
                evidence_refs=[dict(path=str(path),sha256=read_verified_manifest(path)['sha256'])],
                judgment_applied='prioritize simpler proxy within this exact scope',
                alternatives_prioritized=['proxy-a'], alternatives_discarded=['proxy-b'])


def test_memory_exact_scope_categories_and_immutable_history(tmp_path):
    api = memory_api()
    paths=[]
    for category in ('history','current_frontier','heuristics'):
        path=tmp_path/f'{category}.json'
        api.record_memory_use(path,memory_record(tmp_path,category))
        paths.append(path)
    selected=api.applicable_memory(paths,scope())
    assert len(selected['history']) == len(selected['current_frontier']) == 1
    assert selected['heuristics'] == []
    assert len(api.applicable_memory(paths,scope(),include_heuristics=True)['heuristics']) == 1
    stale={**scope(),'baseline_pool_hash':'old-pool'}
    assert not any(api.applicable_memory(paths,stale,include_heuristics=True).values())
    with pytest.raises(FileExistsError): api.record_memory_use(paths[0],memory_record(tmp_path))


def test_memory_rejects_missing_scope_missing_evidence_and_permanent_metric_bans(tmp_path):
    api = memory_api()
    for change in (lambda r:r['context'].pop('formula_version'),
                   lambda r:r.update(evidence_refs=[]),
                   lambda r:r.update(permanent_family_ban=True)):
        record=memory_record(tmp_path)
        change(record)
        with pytest.raises(ValueError): api.record_memory_use(tmp_path/'bad.json',record)
    with pytest.raises(ValueError): api.applicable_memory([],{'horizon':1})


def test_failed_run_retains_charges_and_decision_count_distributions(tmp_path):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    result=read_verified_manifest(records[0]['path'])
    result.update(state='FAILED',candidate_artifacts=[])
    failure=tmp_path/'failure.json'
    write_artifact(failure,result,immutable=True)
    records[0]=dict(path=str(failure),sha256=read_verified_manifest(failure)['sha256'])
    summary=api.summarize_comparison(manifest,records)
    random=summary['arms']['random']
    assert random['decision_count_distributions']['IS_PASS']['values'] == [0,1]
    assert random['unresolved_formal_is']['values'] == [1,0]
    assert random['query_counts']['label_looks']['values'] == [2,2]


def test_memory_cli_retrieval_and_tampered_evidence(tmp_path,capsys):
    api=memory_api()
    record=memory_record(tmp_path)
    path=tmp_path/'memory.json'
    api.record_memory_use(path,record)
    context_path=tmp_path/'context.json'
    import json
    context_path.write_text(json.dumps(scope()))
    api.main(['retrieve',str(context_path),str(path)])
    assert len(json.loads(capsys.readouterr().out)['history']) == 1
    evidence=tmp_path/'evidence.json'
    evidence.write_text('{"sha256":"wrong"}')
    with pytest.raises(ValueError): api.applicable_memory([path],scope())


def test_summary_rejects_candidate_contract_mismatch_even_with_valid_hash(tmp_path):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    candidate['contract']['data_snapshot']='different-data'
    candidate_path=tmp_path/'foreign-candidate.json'
    write_artifact(candidate_path,candidate,immutable=True)
    run['candidate_artifacts']=[dict(path=str(candidate_path),sha256=read_verified_manifest(candidate_path)['sha256'])]
    run_path=tmp_path/'foreign-run.json'
    write_artifact(run_path,run,immutable=True)
    records[0]=dict(path=str(run_path),sha256=read_verified_manifest(run_path)['sha256'])
    with pytest.raises(ValueError): api.summarize_comparison(manifest,records)


def test_record_run_freezes_verified_outcomes_and_rejects_unknown_seed(tmp_path):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    record=read_verified_manifest(records[0]['path'])
    output=tmp_path/'recorded-run.json'
    api.record_comparison_run(manifest,record,output)
    assert read_verified_manifest(output)['seed']==11
    with pytest.raises(FileExistsError): api.record_comparison_run(manifest,record,output)
    record['seed']=999
    with pytest.raises(ValueError): api.record_comparison_run(manifest,record,tmp_path/'bad-run.json')



def replace_run(tmp_path, records, index, run, name):
    path=tmp_path/f'{name}.json'
    write_artifact(path,run,immutable=True)
    records[index]=dict(path=str(path),sha256=read_verified_manifest(path)['sha256'])


def replace_candidate(tmp_path, run, candidate, name):
    path=tmp_path/f'{name}.json'
    write_artifact(path,candidate,immutable=True)
    run['candidate_artifacts']=[dict(path=str(path),sha256=read_verified_manifest(path)['sha256'])]


@pytest.mark.parametrize('reuse',['manifest','query'])
def test_summary_rejects_candidate_reused_as_an_independent_run(tmp_path,reuse):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    first=read_verified_manifest(records[0]['path'])
    second=read_verified_manifest(records[1]['path'])
    if reuse == 'manifest':
        second['candidate_artifacts']=first['candidate_artifacts']
    else:
        candidate=read_verified_manifest(first['candidate_artifacts'][0]['path'])
        candidate['metrics']['rank_ic_mean']=0.2
        replace_candidate(tmp_path,second,candidate,'duplicate-query')
    replace_run(tmp_path,records,1,second,'reuse-run')
    with pytest.raises(ValueError,match='reused|duplicate'):
        api.summarize_comparison(manifest,records)


@pytest.mark.parametrize('field',['formal_is','label_looks','oos','cpu_seconds','tokens','api_calls','wall_seconds'])
def test_summary_rejects_run_underreporting_candidate_charges(tmp_path,field):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    if field in candidate['query_counts']:
        candidate['query_counts'][field] = run['query_counts'][field] + 1
    else:
        candidate['resources'][field] = run['resources'][field] + 1
    replace_candidate(tmp_path,run,candidate,'expensive-candidate')
    replace_run(tmp_path,records,0,run,'underreported-run')
    with pytest.raises(ValueError,match='candidate|query'):
        api.summarize_comparison(manifest,records)


@pytest.mark.parametrize('field',['query_counts','resources','research_id','query_id'])
def test_summary_requires_actual_candidate_counts_resources_and_identity(tmp_path,field):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    candidate.pop(field)
    replace_candidate(tmp_path,run,candidate,'incomplete-candidate')
    replace_run(tmp_path,records,0,run,'incomplete-run')
    with pytest.raises(ValueError,match='candidate'):
        api.summarize_comparison(manifest,records)


def test_summary_requires_frozen_comparison_link(tmp_path):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    run.pop('comparison_sha256')
    replace_run(tmp_path,records,0,run,'unlinked-run')
    with pytest.raises(ValueError,match='comparison'):
        api.summarize_comparison(manifest,records)


def test_candidate_costs_sum_but_parallel_wall_uses_maximum(tmp_path):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    candidate.update(query_id='another-query',evaluation_id='another-evaluation')
    candidate['query_counts']['label_looks']=1
    path=tmp_path/'second-candidate.json'
    write_artifact(path,candidate,immutable=True)
    run['candidate_artifacts'].append(dict(path=str(path),sha256=read_verified_manifest(path)['sha256']))
    run['query_counts'].update(formal_is=2,label_looks=3)
    # Two simultaneous 2-second tasks can consume two CPU seconds in two wall seconds.
    run['resources'].update(cpu_seconds=2,wall_seconds=2)
    replace_run(tmp_path,records,0,run,'parallel-run')
    assert api.summarize_comparison(manifest,records)['runs'][0]['candidate_count']==2
    run['resources']['cpu_seconds']=1
    replace_run(tmp_path,records,0,run,'parallel-underreported-run')
    with pytest.raises(ValueError,match='candidate'):
        api.summarize_comparison(manifest,records)


@pytest.mark.parametrize('section,field,value',[
    ('resources','tokens',None),('resources','api_calls',True),
    ('resources','cpu_seconds',float('nan')),('resources','wall_seconds',-1),
    ('query_counts','formal_is',None),('query_counts','label_looks',1.5),
    ('query_counts','oos',False)])
def test_candidate_accounting_rejects_missing_or_invalid_dimensions(tmp_path,section,field,value):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    if value is None:
        candidate[section].pop(field)
    else:
        candidate[section][field]=value
    replace_candidate(tmp_path,run,candidate,'invalid-accounting-candidate')
    replace_run(tmp_path,records,0,run,'invalid-accounting-run')
    with pytest.raises(ValueError,match='candidate'):
        api.summarize_comparison(manifest,records)


@pytest.mark.parametrize('state',['COMPLETE','FAILED','INTERRUPTED'])
def test_partial_candidate_accounting_requires_terminal_failure(tmp_path,state):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    run['state']=state
    run['query_counts']['formal_is']=2
    replace_run(tmp_path,records,0,run,'partial-accounting-run')
    if state == 'COMPLETE':
        with pytest.raises(ValueError,match='complete runs'):
            api.summarize_comparison(manifest,records)
    else:
        assert api.summarize_comparison(manifest,records)['runs'][0]['unresolved_formal_is']==1



@pytest.mark.parametrize('provenance',['missing_model','unknown_model','different_model',
                                      'missing_memory','unknown_memory'])
def test_candidate_provenance_is_required_and_model_must_match(tmp_path,provenance):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    if provenance == 'missing_model': candidate.pop('model_configuration')
    elif provenance == 'unknown_model': candidate['model_configuration']=None
    elif provenance == 'different_model': candidate['model_configuration']={'model':'foreign'}
    elif provenance == 'missing_memory': candidate.pop('memory_use')
    else: candidate['memory_use']=None
    replace_candidate(tmp_path,run,candidate,'unknown-provenance-candidate')
    replace_run(tmp_path,records,0,run,'unknown-provenance-run')
    with pytest.raises(ValueError,match='candidate.*(?:model|memory)'):
        api.summarize_comparison(manifest,records)


@pytest.mark.parametrize('category',['history','current_frontier','heuristics'])
@pytest.mark.parametrize('arm_index',[0,2])
def test_candidate_memory_must_obey_frozen_arm_mode(tmp_path,category,arm_index):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    memory_path=tmp_path/'memory.json'
    memory_api().record_memory_use(memory_path,memory_record(tmp_path,category))
    run=read_verified_manifest(records[arm_index]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    candidate['memory_use']=[dict(path=str(memory_path),sha256=read_verified_manifest(memory_path)['sha256'])]
    replace_candidate(tmp_path,run,candidate,'memory-candidate')
    replace_run(tmp_path,records,arm_index,run,'memory-run')
    if arm_index == 0 and category == 'heuristics':
        with pytest.raises(ValueError,match='facts_only.*heuristic'):
            api.summarize_comparison(manifest,records)
    else:
        assert api.summarize_comparison(manifest,records)['runs'][arm_index]['candidate_count']==1


def test_candidate_memory_refs_are_verified_instead_of_trusting_claimed_mode(tmp_path):
    api=comparison_api()
    manifest=tmp_path/'comparison.json'
    api.freeze_comparison(draft(),manifest)
    records=run_records(tmp_path)
    run=read_verified_manifest(records[0]['path'])
    candidate=read_verified_manifest(run['candidate_artifacts'][0]['path'])
    candidate['memory_use']=[dict(path=str(tmp_path/'absent-memory.json'),sha256='invented',category='history')]
    replace_candidate(tmp_path,run,candidate,'unverified-memory-candidate')
    replace_run(tmp_path,records,0,run,'unverified-memory-run')
    with pytest.raises(ValueError,match='evidence|memory'):
        api.summarize_comparison(manifest,records)
