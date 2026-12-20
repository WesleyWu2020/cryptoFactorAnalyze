"""Immutable research judgments with exact, executable applicability scopes.

Memory is evidence about a declared proxy and data contract, never a permanent
family exclusion inferred from a disappointing metric. Facts and heuristics are
returned separately; callers must explicitly opt in to the latter.
"""
import argparse
from pathlib import Path
import json
import re

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact

SCOPE_FIELDS = frozenset({'label_contract', 'horizon', 'data_snapshot', 'universe',
                          'proxy_id', 'formula_version', 'baseline_pool_hash'})
CATEGORIES = ('history', 'current_frontier', 'heuristics')


def _validate_context(context):
    if not isinstance(context, dict) or set(context) != SCOPE_FIELDS:
        raise ValueError('memory context requires all exact scope fields')
    if type(context['horizon']) is not int or context['horizon'] not in (1, 3, 5):
        raise ValueError('registered memory horizon must be 1, 3, or 5')
    if any(not value for value in context.values()):
        raise ValueError('memory scope values must be nonempty')
    json.dumps(context, allow_nan=False)


def _verified_ref(ref):
    if not isinstance(ref, dict) or not ref.get('path') or not ref.get('sha256'):
        raise ValueError('evidence requires a path and manifest sha256')
    try:
        result = read_verified_manifest(ref['path'])
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError('unreadable or invalid evidence manifest') from exc
    if result['sha256'] != ref['sha256']:
        raise ValueError('evidence manifest does not match reference sha256')
    return result


def _validate_record(record):
    _validate_context(record.get('context'))
    if record.get('category') not in CATEGORIES:
        raise ValueError('memory category must separate history, frontier and heuristics')
    if not isinstance(record.get('judgment_applied'), str) or not record['judgment_applied'].strip():
        raise ValueError('memory must explain the judgment actually applied')
    for key in ('alternatives_prioritized', 'alternatives_discarded'):
        values = record.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError('memory must record prioritized and discarded alternatives')
    if not record.get('evidence_refs') or not isinstance(record['evidence_refs'], list):
        raise ValueError('memory requires immutable evidence references')
    for ref in record['evidence_refs']:
        _verified_ref(ref)
    if (record.get('permanent_family_ban') or record.get('family_ban')
            or re.search(r'permanent\w*\s+(?:family\s+)?ban', record['judgment_applied'], re.I)):
        raise ValueError('metric-driven permanent family bans are not research memory')
    json.dumps(record, allow_nan=False)


def record_memory_use(output, record):
    """Publish one immutable, evidence-linked application of a research judgment."""
    _validate_record(record)
    return write_artifact(output, {**record, 'schema_version': 1}, immutable=True)


def applicable_memory(records, context, *, include_heuristics=False):
    """Return only exact-scope records; absent fields never behave as wildcards.

    ``records`` is an iterable of immutable manifest paths, or a directory that
    contains only memory JSON manifests. Frontier snapshots remain immutable
    records; consumers can inspect their provenance without rewriting history.
    """
    _validate_context(context)
    if isinstance(records, (str, Path)):
        path = Path(records)
        records = sorted(path.glob('*.json')) if path.is_dir() else [path]
    selected = {category: [] for category in CATEGORIES}
    for path in records:
        record = read_verified_manifest(path)
        _validate_record(record)
        if record['context'] != context:
            continue
        if record['category'] == 'heuristics' and not include_heuristics:
            continue
        selected[record['category']].append(record)
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    record = sub.add_parser('record')
    record.add_argument('draft', help='JSON scoped memory application')
    record.add_argument('output')
    retrieve = sub.add_parser('retrieve')
    retrieve.add_argument('context', help='JSON exact applicability scope')
    retrieve.add_argument('records', nargs='+', help='immutable memory manifests')
    retrieve.add_argument('--include-heuristics', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'record':
        print(record_memory_use(args.output, json.loads(Path(args.draft).read_text())))
    else:
        print(json.dumps(applicable_memory(args.records, json.loads(Path(args.context).read_text()),
                         include_heuristics=args.include_heuristics), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
