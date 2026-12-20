"""Audit frozen discovery controls without confusing qualification with provenance."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math

from .artifacts import read_verified_manifest, write_artifact


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def record_flags(record):
    q = record.get('absolute_quality')
    positive = finite(q) and q > 0 and record.get('exploration_validity_passed') is True
    comparison = record.get('reference_comparison', {}).get('comparisons')
    low_library_similarity = bool(comparison) and not any(c.get('too_similar') for c in comparison)
    route = record.get('qualification', {})
    qualified = route.get('status') == 'frozen'
    increment = (qualified and route.get('route') in {'fixed_baseline', 'independent'}
                 and route.get('increment_required') is False) or (
                 qualified and route.get('route') == 'replacement' and route.get('increment_required') is True
                 and record.get('baseline_incremental', {}).get('passed') is True)
    temporal = record.get('temporal_state', {})
    no_loss = (temporal.get('full_state_coverage') is True and
               temporal.get('risk_status') == 'no_confirmed_loss' and not temporal.get('confirmed_loss_cells'))
    parameter = record.get('training_parameter_stability', {})
    absolute_parameter = parameter.get('absolute_stability_status') in {'passed', 'not_applicable'}
    profit_certificate = (temporal.get('admission_status') == 'passed' and
        (parameter.get('applicable') is False or parameter.get('neighbor_state_stability_status') == 'passed'))
    return dict(positive_absolute_quality=positive,
        absolute_quality_gate=positive and record.get('absolute_quality_reasons') == [],
        low_library_similarity=low_library_similarity, route_increment_satisfied=bool(increment),
        no_confirmed_state_loss=no_loss, absolute_parameter_pass=absolute_parameter,
        complete_time_state_profit_certificate=profit_certificate)


def diagnostic_funnel(records):
    order = ['positive_absolute_quality', 'absolute_quality_gate', 'low_library_similarity',
             'route_increment_satisfied', 'no_confirmed_state_loss', 'absolute_parameter_pass',
             'complete_time_state_profit_certificate']
    selected = list(records.values())
    counts = {'diagnosed_records': len(selected)}
    for key in order:
        selected = [r for r in selected if record_flags(r)[key]]
        counts[key] = len(selected)
    assert list(counts.values()) == sorted(counts.values(), reverse=True)
    positives = [r for r in records.values() if record_flags(r)['positive_absolute_quality']]
    return {'ordered_counts': counts,
        'positive_routes': dict(Counter(r.get('qualification', {}).get('route', 'unknown') for r in positives)),
        'positive_parameter_status': dict(Counter(r.get('training_parameter_stability', {}).get('absolute_stability_status', 'unchecked') for r in positives)),
        'positive_risk_status': dict(Counter(r.get('temporal_state', {}).get('risk_status', 'missing') for r in positives)),
        'positive_time_status': dict(Counter(r.get('temporal_state', {}).get('admission_status', 'missing') for r in positives)),
        'positive_saved_reason_counts': dict(Counter(s for r in positives for s in r.get('reasons', []))),
        'known_library_duplicate_positive': sum(not record_flags(r)['low_library_similarity'] for r in positives if r.get('reference_comparison', {}).get('comparisons')),
        'scope': 'ordered post-hoc evidence availability; not a replay of execution order or substitute admission rule'}



def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid nonnegative count: {name}")
    return value


def training_budget_audit(budget):
    """Reconcile physical calls, keeping nested and inherited attribution separate."""
    if budget.get('training_only') is not True:
        raise ValueError('requires training-only budget')
    used = _count(budget.get('used'), 'used')
    separated = budget.get('budget_scope') == 'new_search_calls; preparation charged separately'
    preparation = _count(budget.get('preparation_used'), 'preparation_used') if separated else 0
    actual = _count(budget.get('actual_calls', used), 'actual_calls')
    categories = budget.get('calls_by_category')
    if not isinstance(categories, dict):
        raise ValueError('missing actual-call categories')
    if actual != used + preparation or sum(_count(v, k) for k, v in categories.items()) != actual:
        raise ValueError('training budget does not reconcile')
    limit = budget.get('limit')
    if limit is not None and used > _count(limit, 'limit'):
        raise ValueError('search exceeded frozen limit')
    prep_categories = budget.get('preparation_calls_by_category')
    if separated and prep_categories is not None:
        if sum(_count(v, k) for k, v in prep_categories.items()) != preparation:
            raise ValueError('preparation categories do not reconcile')
        if any(v > categories.get(k, 0) for k, v in prep_categories.items()):
            raise ValueError('preparation category exceeds total category')
    if separated and preparation > _count(budget.get('preparation_limit'), 'preparation_limit'):
        raise ValueError('preparation exceeded frozen limit')
    return {
        **{k: budget.get(k) for k in ('limit', 'used', 'preparation_limit', 'preparation_used',
             'actual_calls', 'certified_cache_hits', 'budget_scope', 'unit')},
        'actual_calls': actual, 'calls_by_category': categories,
        'preparation_calls_by_category': prep_categories,
        'preparation_included_in_used': not separated,
        'reconciled': True,
        'missing_optional_fields': [k for k in ('certified_cache_hits', 'preparation_calls_by_category')
                                    if k not in budget],
    }


def training_identity_summary(records):
    """Count stored exact identities; membership signs do not prove independence."""
    result = {'records': len(records), 'distinct_expression_ids': len({i for i, _ in records})}
    for name, field in [('formula_direction', 'direction'),
                        ('position_membership', 'position_membership_id'),
                        ('behavior_account', 'behavior_account_id')]:
        measured = [(i, r) for i, r in records if r.get(field) is not None]
        keys = {(i, r[field]) if field == 'direction' else r[field] for i, r in measured}
        result[name] = {'observations_with_identity': len(measured), 'unique': len(keys),
                        'missing': len(records) - len(measured)}
    result['scope'] = ('exact stored identities in a common training/accounting context; '
                       'membership hashes contain signs only; behavior hashes also contain ranks, '
                       'weights, profiles and returns; different hashes do not prove low correlation')
    return result


def training_record_evidence(identifier, record, reference_ids):
    flags = record_flags(record)
    comparisons = record.get('reference_comparison', {}).get('comparisons')
    measured_ids = {c.get('reference_id') for c in comparisons or []}
    complete = bool(reference_ids) and measured_ids == set(reference_ids)
    library = ('UNAVAILABLE' if not complete else
               'duplicate' if any(c.get('too_similar') is True for c in comparisons) else
               'low_similarity' if all(c.get('too_similar') is False for c in comparisons) else 'UNAVAILABLE')
    flags['low_library_similarity'] = library == 'low_similarity'
    parameter = record.get('training_parameter_stability', {})
    temporal = record.get('temporal_state', {})
    return {
        'expression_id': identifier, 'direction': record.get('direction'),
        'position_membership_id': record.get('position_membership_id'),
        'behavior_account_id': record.get('behavior_account_id'),
        'accounting_fingerprint': record.get('accounting_fingerprint'),
        'training_backtest_calls_attribution': record.get('training_backtest_calls'),
        'absolute_quality': record.get('absolute_quality'), 'flags': flags,
        'signal_validity': record.get('exploration_validity_passed'),
        'library_status': library, 'qualification_route': record.get('qualification', {}).get('route'),
        'absolute_parameter_status': parameter.get('absolute_stability_status', 'UNAVAILABLE'),
        'neighbor_state_status': parameter.get('neighbor_state_stability_status', 'UNAVAILABLE'),
        'state_risk_status': temporal.get('risk_status', 'UNAVAILABLE'),
        'time_state_status': temporal.get('admission_status', 'UNAVAILABLE'),
        'saved_reasons': record.get('reasons'),
        'source': f'fitness.{identifier}',
    }


def training_evidence_funnel(records):
    """Post-hoc evidence availability, never reconstructed execution order."""
    keys = ['positive_absolute_quality', 'absolute_quality_gate', 'low_library_similarity',
            'route_increment_satisfied', 'no_confirmed_state_loss', 'absolute_parameter_pass',
            'complete_time_state_profit_certificate']
    selected = list(records)
    counts = {'diagnosed_records': len(selected)}
    for key in keys:
        selected = [r for r in selected if r['flags'][key]]
        counts[key] = len(selected)
    positives = [r for r in records if r['flags']['positive_absolute_quality']]
    return {'ordered_counts': counts,
        'positive_statuses': {k: dict(Counter(r[k] for r in positives)) for k in (
            'library_status', 'qualification_route', 'absolute_parameter_status',
            'neighbor_state_status', 'state_risk_status', 'time_state_status')},
        'positive_reason_counts': dict(Counter(reason for r in positives for reason in r['saved_reasons'] or [])),
        'all_saved_reason_counts': dict(Counter(reason for r in records for reason in r['saved_reasons'] or [])),
        'scope': 'post-hoc joint evidence funnel; failures and unavailable evidence are separate in status tables; not execution order'}


def training_parent_audit(observed):
    """Use decision-time lineage only, never final evidence to certify old parents."""
    generations = observed['generations']
    policy = observed['research'].get('parent_pool_policy', {})
    first, all_classes, first_classes, evidence_status, reasons = [], Counter(), Counter(), Counter(), Counter()
    quota_rows, opportunities = [], []
    for generation in generations:
        generation_classes = Counter()
        for row in generation.get('variation_lineage', []):
            parents, classes = row.get('parents', []), row.get('parent_pool_classes', [])
            if len(classes) != len(parents):
                evidence_status['parent_class_UNAVAILABLE'] += len(parents)
            all_classes.update(classes)
            generation_classes.update(classes)
            if row.get('first_evaluation'):
                first.append(row)
                first_classes.update(classes)
            evidence = row.get('parent_budget_evidence', [])
            for index, kind in enumerate(classes):
                item = evidence[index] if index < len(evidence) else None
                if item is None:
                    evidence_status['decision_evidence_UNAVAILABLE'] += 1
                    continue
                evidence_status['decision_evidence_present'] += 1
                if kind in {'research', 'elite'}:
                    evidence_status['main_measured'] += 1
                    if item.get('main_budget_eligible') is not True:
                        evidence_status['main_not_eligible'] += 1
                if kind == 'repair':
                    reasons.update(item.get('reasons', []))
        cap = policy.get('repair_uses_per_generation')
        quota_rows.append({'generation': generation['generation'],
                           'recorded_parent_classes': dict(generation_classes), 'repair_cap': cap})
        for item in generation.get('exploration_archive') or []:
            opportunities.append({k: item.get(k) for k in ('expression_id', 'age', 'actual_contributions',
                'new_evaluated_children', 'effective_offspring', 'opportunity_protected', 'parent_pool')})
    violations = [r for r in quota_rows if r['repair_cap'] is not None and
                  r['recorded_parent_classes'].get('repair', 0) > r['repair_cap']]
    saved = policy.get('actual_parent_uses')
    return {
        'all_proposal_parent_classes': dict(all_classes), 'first_evaluation_parent_classes': dict(first_classes),
        'saved_actual_parent_uses': saved, 'saved_uses_match_lineage': saved == dict(all_classes) if saved is not None else None,
        'first_evaluated_children': len(first),
        'effective_first_children': sum(r.get('effective_offspring') is True for r in first),
        'decision_time_evidence': dict(evidence_status), 'repair_reason_contributions': dict(reasons),
        'per_generation_quota': quota_rows, 'repair_quota_violations': violations,
        'opportunity_snapshots': opportunities or None,
        'opportunity_scope': 'saved end-of-generation snapshots, repeated individuals; not full decision history',
        'scope': 'proposal contributions are not distinct parents, paid calls, or saved calls; legacy eligibility is UNAVAILABLE without decision-time evidence',
    }


def training_arm_audit(observed, config, reference_ids):
    research, fitness = observed['research'], observed['fitness']
    budget = training_budget_audit(research['backtest_budget'])
    fixed = {r['expression_id'] for r in research['baseline_search']['records']}
    records = [training_record_evidence(i, r, reference_ids) for i, r in sorted(fitness.items())]
    new = [r for r in records if r['expression_id'] not in fixed]
    pair = research.get('pair_discovery', {})
    if pair:
        calls = pair['actual_base_account_calls']
        if (calls != sum(pair['calls_by_expression'].values()) or
                calls != budget['calls_by_category'].get('pair_discovery', 0) or
                calls > pair['base_account_call_cap']):
            raise ValueError('pair subbudget does not reconcile')
    lineage = [r for g in observed['generations'] for r in g.get('variation_lineage', []) if r.get('first_evaluation')]
    source_ids = {'fixed_baseline': fixed,
                  'independent_pair': set(pair.get('calls_by_expression', {})),
                  'parent_variation': {r['child'] for r in lineage},
                  'independent_random': set(research.get('search_strategy', {}).get('proposal_expression_ids', []))}
    for r in records:
        r['is_fixed_baseline'] = r['expression_id'] in fixed
        matches = [name for name, ids in source_ids.items() if r['expression_id'] in ids]
        r['discovery_source'] = matches[0] if len(matches) == 1 else 'ambiguous' if matches else 'UNAVAILABLE'
    statuses = {'certified': observed['candidates'], 'pending': observed.get('pending_candidates', [])}
    selections = {}
    for name, candidates in statuses.items():
        ids = {r['expression_id'] for r in candidates}
        if not ids <= set(fitness):
            raise ValueError('selected candidate has no training evidence')
        selections[name] = {'total': len(ids), 'new_ids': sorted(ids - fixed),
                           'new_count': len(ids - fixed)}
    fixed_membership = {r['position_membership_id'] for r in records if r['expression_id'] in fixed and r['position_membership_id']}
    fixed_behavior = {r['behavior_account_id'] for r in records if r['expression_id'] in fixed and r['behavior_account_id']}
    cycle = research.get('research_cycle_budget', {})
    attributed = [r['training_backtest_calls_attribution'] for r in records]
    attribution_sum = sum(attributed) if all(type(v) is int for v in attributed) else None
    return {'seed': config['seed'], 'search_strategy': config['search_strategy'],
        'route_aware_parent_budget': config.get('route_aware_parent_budget', False),
        'training_fingerprint': observed['fingerprint'], 'budget': budget,
        'stop_reason': research.get('search_strategy', {}).get('stop_reason', 'UNAVAILABLE'),
        'records_including_fixed': len(records), 'new_records': len(new),
        'new_funnel': training_evidence_funnel(new),
        'new_identities': training_identity_summary([(r['expression_id'], r) for r in new]),
        'selections': selections,
        'new_exact_aliases_of_fixed': {
            'position_membership': sum(r['position_membership_id'] in fixed_membership for r in new),
            'behavior_account': sum(r['behavior_account_id'] in fixed_behavior for r in new)},
        'discovery_sources': {name: training_evidence_funnel([r for r in records if r['discovery_source'] == name])
                              for name in (*source_ids, 'UNAVAILABLE', 'ambiguous')},
        'parents': training_parent_audit(observed),
        'candidate_call_attribution': {'sum': attribution_sum, 'physical_calls': budget['actual_calls'],
            'difference': attribution_sum - budget['actual_calls'] if attribution_sum is not None else None,
            'scope': 'diagnostic attribution includes copied preparation entries; not physical accounting or a savings estimate'},
        'cycle': {k: cycle.get(k) for k in ('actual_calls', 'call_cap', 'complete_feedback', 'incomplete_cohorts',
                                           'productive_records', 'progress_records')},
        'feedback_statuses': dict(Counter(r.get('status', 'UNAVAILABLE') for r in
                                          research.get('diagnostic_variation', {}).get('outcomes', []))),
        'decision_parameter_statuses': dict(Counter(r.get('reason', 'UNAVAILABLE') for r in
            research.get('decision_parameter_schedule', {}).get('latest_decisions', {}).values())),
        'timing_and_per_candidate_category_calls': {'status': 'UNAVAILABLE',
            'reason': 'not reconstructed from final diagnostic totals or post-hoc evidence'},
        'records': records,
    }


def audit_search(observed, tested, screening):
    research = observed['research']
    fixed = {r['expression_id'] for r in research.get('baseline_search', {}).get('records', [])}
    pairs = research.get('pair_discovery', {})
    pair_ids = {i for i, n in pairs.get('calls_by_expression', {}).items() if n > 0}
    random_ids = set(research.get('search_strategy', {}).get('proposal_expression_ids', []))
    lineage = {}
    for generation in observed['generations']:
        for row in generation.get('variation_lineage', []):
            if row.get('first_evaluation'):
                lineage.setdefault(row['child'], row)
    certified = {c['expression_id'] for c in observed['candidates']}
    pending = {c['expression_id'] for c in observed.get('pending_candidates', [])}
    passed = []
    for identifier, verdict in tested['search']['records'].items():
        if not verdict.get('pipeline_passed'):
            continue
        if not verdict['diagnostic_passed'] or screening[identifier]['status'] != 'accepted':
            raise ValueError('pipeline pass lacks screening or joint-test support')
        sources = [name for name, ids in [('fixed_baseline', fixed), ('independent_pair', pair_ids),
                   ('parent_variation', set(lineage)), ('independent_random', random_ids)] if identifier in ids]
        if len(sources) > 1:
            raise ValueError('ambiguous first-evaluation provenance')
        record = observed['fitness'][identifier]
        passed.append({'expression_id': identifier, 'source': sources[0] if sources else 'other_independent_or_initial',
            'training_certification': 'certified' if identifier in certified else 'pending' if identifier in pending else 'unknown',
            'parents': lineage.get(identifier, {}).get('parents', []),
            'qualification_route': record.get('qualification', {}).get('route'),
            'baseline_comparison_kind': record.get('baseline_incremental', {}).get('kind'),
            'behavior_account_id': record.get('behavior_account_id'),
            'position_membership_id': record.get('position_membership_id')})
    budget = research['backtest_budget']
    actual = budget.get('actual_calls', budget['used'])
    if actual != budget['used'] + budget.get('preparation_used', 0):
        raise ValueError('preparation/search accounting does not reconcile')
    if sum(budget['calls_by_category'].values()) != actual:
        raise ValueError('category calls do not reconcile with actual calls')
    if budget['used'] > budget['limit']:
        raise ValueError('search exceeded frozen budget')
    if pairs and (pairs['actual_base_account_calls'] != budget['calls_by_category'].get('pair_discovery', 0)
            or pairs['actual_base_account_calls'] > pairs['base_account_call_cap']):
        raise ValueError('pair calls do not reconcile with their subcap')
    feedback = research.get('diagnostic_variation', {}).get('outcomes', [])
    return {'passed_records': passed, 'passed_count': len(passed),
        'passed_by_source': dict(Counter(r['source'] for r in passed)),
        'certified_pass_count': sum(r['training_certification'] == 'certified' for r in passed),
        'pending_pass_count': sum(r['training_certification'] == 'pending' for r in passed),
        'first_evaluated_parent_children': len(lineage),
        'effective_offspring': sum(bool(r.get('effective_offspring')) for r in lineage.values()),
        'productive_feedback_records': sum(bool(r.get('productive')) for r in feedback),
        'progress_feedback_records': sum(bool(r.get('progress')) for r in feedback),
        'research_cycle_actual_calls': research.get('research_cycle_budget', {}).get('actual_calls', 0),
        'search_calls': budget['used'], 'preparation_calls': budget.get('preparation_used', 0),
        'actual_training_calls': actual, 'calls_by_category': budget['calls_by_category'],
        'stop_reason': research.get('search_strategy', {}).get('stop_reason'),
        'pair_calls': pairs.get('actual_base_account_calls', 0)}


def audit_run(root, output):
    root = Path(root).resolve()
    summary = read_verified_manifest(root / 'summary.json')
    plan = read_verified_manifest(root / 'experiment.json')
    controls = json.loads((root / 'synthetic_summary.json').read_text())['controls']
    if (summary['status'] != 'complete' or not summary.get('synthetic_only')
            or summary.get('uses_2026') is not False or plan.get('uses_2026') is not False
            or len(controls) != plan['synthetic_searches']):
        raise ValueError('audit requires the complete frozen synthetic suite')
    rows, commitments = [], {}
    if len({c['control'] for c in controls}) != len(controls):
        raise ValueError('duplicate control summary')
    for control in controls:
        if Path(control['control']).name != control['control']:
            raise ValueError('invalid control folder')
        folder = root / 'synthetic' / control['control']
        artifacts = {}
        for name in ['observed.json', 'independent_diagnostics.json', 'screening.json', 'summary.json', 'oracle_training.json']:
            artifacts[name] = read_verified_manifest(folder / name)
            commitments[str(folder / name)] = artifacts[name]['sha256']
        if {k: v for k, v in artifacts['summary.json'].items() if k != 'sha256'} != control:
            raise ValueError('mutable aggregate disagrees with immutable per-control summary')
        row = audit_search(artifacts['observed.json'], artifacts['independent_diagnostics.json'], artifacts['screening.json'])
        if row['passed_count'] != control['search_pipeline_pass_count']:
            raise ValueError('summary pass count disagrees with committed gate records')
        oracle = artifacts['oracle_training.json']
        oracle_calls = oracle['additional_training_backtest_calls']
        if oracle_calls != oracle['backtest_budget']['used'] or oracle_calls != sum(oracle['backtest_budget']['calls_by_category'].values()):
            raise ValueError('oracle training calls do not reconcile')
        rows.append({'control': control['control'], 'seed': control['seed'], 'strength': control['strength'],
            'group': control['discovery_group'], 'additional_test_calls': artifacts['independent_diagnostics.json'].get('additional_backtest_calls'),
            'oracle_training_calls': oracle_calls,
            **row})
    groups = {}
    for group in sorted({r['group'] for r in rows}):
        selected = [r for r in rows if r['group'] == group]
        groups[group] = {'search_calls': sum(r['search_calls'] for r in selected),
            'actual_training_calls': sum(r['actual_training_calls'] for r in selected),
            'passed_by_source': dict(sum((Counter(r['passed_by_source']) for r in selected), Counter())),
            'productive_feedback_records': sum(r['productive_feedback_records'] for r in selected),
            'progress_feedback_records': sum(r['progress_feedback_records'] for r in selected),
            'parent_origin_pass_records': sum(r['passed_by_source'].get('parent_variation', 0) for r in selected)}
    return write_artifact(output, {'kind': 'frozen_discovery_provenance_cost_audit_v2',
        'source_run': str(root), 'source_summary_sha256': summary['sha256'], 'source_plan_sha256': plan['sha256'],
        'artifacts': commitments, 'rows': rows, 'groups': groups, 'uses_2026': False,
        'scope': 'dependent within-run records; provenance is not qualification; synthetic controls are not market factors',
        'cost_coverage': {'training_search_and_preparation': 'fully reconciled per actual invocation',
            'oracle_training': 'separately reconciled', 'q4_search_and_oracle': 'separately recorded',
            'q3_screening': 'not separately counted in the frozen source; no full-pipeline call total claimed'},
        'all_controls_reported': True, 'search_engine_modified': False}, immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(audit_run(args.run_dir, args.output))


if __name__ == '__main__':
    main()
