"""Finite matched search comparisons from verified, independently recorded runs.

This module freezes and summarizes records. It neither mines candidates nor
invokes models. Candidate counts are outcomes within runs, not sample sizes.
"""
from collections import Counter
from copy import deepcopy
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from .memory import _validate_record as _validate_memory_record, _verified_ref

LIMIT_FIELDS = ('formal_is', 'label_looks', 'tokens', 'api_calls', 'cpu_seconds', 'wall_seconds')
SEARCH_MODES = {'template', 'random', 'llm_batch', 'llm_feedback'}
MEMORY_MODES = {'facts_only', 'facts_plus_heuristics'}
STATES = {'COMPLETE', 'FAILED', 'INTERRUPTED'}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _validate_draft(draft):
    if not isinstance(draft, dict) or not draft.get('comparison_id'):
        raise ValueError('comparison_id required')
    contract = draft.get('contract', {})
    required = {'input_hash', 'code_hash', 'data_snapshot', 'baseline_pool_hash',
                'label_contract', 'horizon', 'universe'}
    if not isinstance(contract, dict) or not required <= set(contract):
        raise ValueError('comparison requires complete input/data/code/label/pool identities')
    if any(not contract[k] for k in required):
        raise ValueError('comparison identities must be nonempty')
    if type(contract['horizon']) is not int or contract['horizon'] not in (1, 3, 5):
        raise ValueError('registered comparison horizon must be 1, 3, or 5')
    if not isinstance(draft.get('model_configuration'), dict) or not draft['model_configuration']:
        raise ValueError('model configuration must be frozen, including offline modes')
    limits = draft.get('limits', {})
    if set(limits) != set(LIMIT_FIELDS) or any(not _number(v) for v in limits.values()):
        raise ValueError('all six finite resource limits must be frozen')
    if any(type(limits[k]) is not int for k in LIMIT_FIELDS[:4]):
        raise ValueError('query, token and API limits must be integers')
    seeds = draft.get('seeds')
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('matched independent seeds must be distinct integers')
    arms = draft.get('arms')
    if not isinstance(arms, list) or len(arms) < 2:
        raise ValueError('comparison requires at least two arms')
    ids = []
    for arm in arms:
        if not isinstance(arm, dict) or not isinstance(arm.get('arm_id'), str) or not arm['arm_id']:
            raise ValueError('arm_id required')
        ids.append(arm['arm_id'])
        if arm.get('search_mode') not in SEARCH_MODES or arm.get('memory_mode') not in MEMORY_MODES:
            raise ValueError('unsupported search or memory mode')
        for key in ('contract', 'limits', 'model_configuration', 'seeds'):
            if key in arm and arm[key] != draft[key]:
                raise ValueError('arms must share the frozen contract, model, limits and seeds')
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate comparison arm')
    json.dumps(draft, allow_nan=False)


def freeze_comparison(draft, output):
    """Freeze a matched finite comparison before its independent searches."""
    _validate_draft(draft)
    return write_artifact(output, {**deepcopy(draft), 'schema_version': 1}, immutable=True)


def _distribution(values):
    return {'values': values, 'n': len(values), 'mean': mean(values),
            'median': median(values), 'min': min(values), 'max': max(values)}


def _accounting(record, subject):
    resources, counts = record.get('resources'), record.get('query_counts')
    if (not isinstance(resources, dict) or set(resources) != set(LIMIT_FIELDS[2:])
            or not isinstance(counts, dict) or set(counts) != {'formal_is', 'label_looks', 'oos'}):
        raise ValueError(f'{subject} requires actual resources and query_counts in all dimensions')
    if (any(not _number(v) for v in resources.values())
            or any(type(v) is not int or v < 0 for v in counts.values())
            or any(type(resources[k]) is not int for k in ('tokens', 'api_calls'))):
        raise ValueError(f'{subject} resources and query_counts must be finite and nonnegative')
    return resources, counts


def _candidate_accounting(candidates, resources, counts, state):
    identities = []
    for candidate in candidates:
        if candidate.get('schema_version') != 1 or any(
                not isinstance(candidate.get(k), str) or not candidate[k].strip()
                for k in ('research_id', 'query_id')):
            raise ValueError('candidate requires actual research_id/query_id identity and schema_version')
        identities.append((candidate['research_id'], candidate['query_id']))
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate candidate query identity in run')
    accounting = [_accounting(candidate, 'candidate') for candidate in candidates]
    total_counts = {key: sum(c[key] for _, c in accounting) for key in counts}
    if any(total_counts[key] > counts[key] for key in counts):
        raise ValueError('candidate query_counts exceed recorded run query_counts')
    for key in resources:
        values = [r[key] for r, _ in accounting]
        # Evaluations may run concurrently. CPU/API/token costs add; elapsed wall does not.
        total = max(values, default=0) if key == 'wall_seconds' else sum(values)
        if total > resources[key] and not math.isclose(total, resources[key], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f'candidate {key} exceeds recorded run resources')
    unresolved = counts['formal_is'] - total_counts['formal_is']
    if state == 'COMPLETE' and unresolved:
        raise ValueError('complete runs must account for every charged formal IS query')
    return identities, unresolved


def _candidate_provenance(candidates, manifest, arm):
    for candidate in candidates:
        model = candidate.get('model_configuration')
        if not isinstance(model, dict) or not model:
            raise ValueError('candidate model provenance unavailable; explicit model_configuration required')
        if model != manifest['model_configuration']:
            raise ValueError('candidate model_configuration differs from frozen comparison')
        memory = candidate.get('memory_use')
        if not isinstance(memory, list):
            raise ValueError('candidate memory provenance unavailable; explicit memory_use list required')
        for ref in memory:
            item = _verified_ref(ref)
            _validate_memory_record(item)
            if arm['memory_mode'] == 'facts_only' and item['category'] == 'heuristics':
                raise ValueError('facts_only arm cannot consume heuristic memory')


def _validate_run(record, manifest):
    arms = [arm for arm in manifest['arms'] if arm['arm_id'] == record.get('arm_id')]
    if len(arms) != 1:
        raise ValueError('unknown comparison arm')
    for key in ('contract', 'model_configuration', 'limits'):
        if record.get(key) != manifest[key]:
            raise ValueError(f'incompatible run {key}')
    if type(record.get('seed')) is not int:
        raise ValueError('run seed must be an independent integer seed')
    if record.get('state') not in STATES:
        raise ValueError('run requires a recorded terminal state')
    resources, counts = _accounting(record, 'run')
    if counts['oos']:
        raise ValueError('finite IS comparison cannot consume OOS')
    candidates = record.get('candidate_artifacts')
    if not isinstance(candidates, list):
        raise ValueError('recorded candidate manifests required, including unsuccessful outcomes')
    verified = [_verified_ref(ref) for ref in candidates]
    hashes = [ref['sha256'] for ref in candidates]
    if len(set(hashes)) != len(hashes):
        raise ValueError('duplicate candidate manifest in run')
    if any(c.get('contract') != manifest['contract'] for c in verified):
        raise ValueError('candidate contract differs from frozen comparison')
    if any(c.get('phase') != 'is' or not isinstance(c.get('decision_class'), str) for c in verified):
        raise ValueError('candidate records must be IS result manifests')
    _candidate_provenance(verified, manifest, arms[0])
    identities, unresolved = _candidate_accounting(verified, resources, counts, record['state'])
    usage = {**resources, **{k: counts[k] for k in ('formal_is', 'label_looks')}}
    return {**record, 'usage': usage,
            'candidate_count': len(verified),
            'unresolved_formal_is': unresolved,
            'candidate_query_identities': identities,
            'decisions': dict(Counter(c['decision_class'] for c in verified)),
            'exhausted_resources': [k for k in LIMIT_FIELDS if usage[k] >= manifest['limits'][k]]}


def record_comparison_run(manifest_path, record, output):
    """Validate and freeze one completed, failed, or interrupted independent run.

    Generation resources must include all external model costs. This is a record
    of execution, not an attestation by this module that generation occurred.
    """
    manifest = read_verified_manifest(manifest_path)
    _validate_draft(manifest)
    _validate_run(record, manifest)
    if (record.get('arm_id') not in {a['arm_id'] for a in manifest['arms']}
            or record['seed'] not in manifest['seeds']):
        raise ValueError('run arm/seed is outside the frozen comparison')
    return write_artifact(output, {**record, 'schema_version': 1,
                                  'comparison_sha256': manifest['sha256']}, immutable=True)


def _run(ref, manifest):
    record = _verified_ref(ref)
    if record.get('comparison_sha256') != manifest['sha256']:
        raise ValueError('run belongs to a different frozen comparison')
    return {**_validate_run(record, manifest), 'result_ref': ref}


def summarize_comparison(manifest_path, run_records):
    """Describe matched independent runs, retaining failure and resource exhaustion.

    Each item in ``run_records`` is {path, sha256} referring to an immutable
    per-run manifest. It contains arm_id/seed, the exact frozen contract/model/
    limits, state, resources, query_counts, and every candidate_artifacts ref.
    External generator/API costs belong to the per-run resources too. Candidate
    model_configuration and memory_use must be explicit: older artifacts with
    absent provenance cannot substantiate a controlled model/memory comparison.
    """
    manifest = read_verified_manifest(manifest_path)
    _validate_draft(manifest)
    if isinstance(run_records, (str, Path)):
        run_records = json.loads(Path(run_records).read_text(encoding='utf-8'))
    runs = [_run(ref, manifest) for ref in run_records]
    expected = {(a['arm_id'], seed) for a in manifest['arms'] for seed in manifest['seeds']}
    keys = [(r.get('arm_id'), r.get('seed')) for r in runs]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError('unknown, missing, duplicate or unmatched arm/seed runs')
    seen_hashes, seen_queries = set(), set()
    for run in runs:
        hashes = {ref['sha256'] for ref in run['candidate_artifacts']}
        queries = set(run['candidate_query_identities'])
        if hashes & seen_hashes or queries & seen_queries:
            raise ValueError('candidate manifest or query identity reused across independent runs')
        seen_hashes.update(hashes)
        seen_queries.update(queries)
    arms = {}
    for arm in manifest['arms']:
        group = [r for r in runs if r['arm_id'] == arm['arm_id']]
        decisions = Counter()
        for run in group:
            decisions.update(run['decisions'])
        arms[arm['arm_id']] = {
            'independent_runs': len(group), 'states': dict(Counter(r['state'] for r in group)),
            'usage': {k: _distribution([r['usage'][k] for r in group]) for k in LIMIT_FIELDS},
            'query_counts': {k: _distribution([r['query_counts'][k] for r in group])
                             for k in ('formal_is', 'label_looks', 'oos')},
            'decision_count_distributions': {k: _distribution([r['decisions'].get(k, 0) for r in group])
                                             for k in sorted(decisions)},
            'candidate_counts': _distribution([r['candidate_count'] for r in group]),
            'unresolved_formal_is': _distribution([r['unresolved_formal_is'] for r in group]),
            'decision_counts': dict(decisions)}
    return {'comparison_sha256': manifest['sha256'], 'arms': arms, 'runs': runs,
            'limitations': 'Descriptive matched independent-run distributions only. Candidate counts '
            'are not independent trials. No unseen IS claim or adaptive-search corrected inference; '
            'no OOS result or scalar AI score is inferred.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze = sub.add_parser('freeze')
    freeze.add_argument('draft')
    freeze.add_argument('output')
    record = sub.add_parser('record-run')
    record.add_argument('manifest')
    record.add_argument('record', help='JSON execution record including all costs and candidate refs')
    record.add_argument('output')
    summary = sub.add_parser('summarize')
    summary.add_argument('manifest')
    summary.add_argument('run_records', help='JSON array of immutable per-run path/sha256 refs')
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        path = freeze_comparison(json.loads(Path(args.draft).read_text()), args.output)
        print(path)
    elif args.command == 'record-run':
        print(record_comparison_run(args.manifest, json.loads(Path(args.record).read_text()), args.output))
    else:
        print(json.dumps(summarize_comparison(args.manifest, args.run_records), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
