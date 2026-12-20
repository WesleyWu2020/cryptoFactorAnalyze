"""Validate an interrupted, nonempty frozen bank without running another search.

Execute this file as a script: business/data modules are imported exclusively
from the original read-only runtime. Only the declared checker file is revised.
Original run artifacts, runtime, input snapshot and statuses are never written.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_payload(stage):
    return dict(name=stage.name, start=stage.start.isoformat(), end=stage.end.isoformat())


def load_checker(path):
    spec = importlib.util.spec_from_file_location('revised_frozen_bank_checker', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_source(source):
    from Genetic_Algorithm.artifacts import read_verified_manifest
    from Genetic_Algorithm.baselines import requires_increment
    from Genetic_Algorithm.cli import _tree
    from Genetic_Algorithm.config import SearchConfig, explicit_research_stage_plan
    from Genetic_Algorithm.daily_intraday.expression import expression_hash
    from Genetic_Algorithm.incremental import reference_library_snapshot
    from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
    from Genetic_Algorithm.walk_forward import (configured_research_folds,
        _chronological_runtime_hashes, _chronological_source_snapshot)
    import Genetic_Algorithm.walk_forward as walk_forward

    source = Path(source).resolve()
    runtime_root = Path(str(source) + '.runtime')
    if not Path(walk_forward.__file__).resolve().is_relative_to(runtime_root):
        raise ValueError('validation must use the original frozen business/data runtime')
    runtime = verify_runtime_snapshot(runtime_root)
    original = read_verified_manifest(source / 'experiment.json')
    market = source / 'market'
    plan = read_verified_manifest(market / 'experiment.json')
    if (original.get('kind') not in {'parent_budget_market_pilot_v1', 'cold_start_market_pilot_v1'}
            or original['runtime_sha256'] != runtime['sha256']
            or plan['runtime_snapshot_sha256'] != runtime['sha256']
            or plan['runtime_hashes'] != _chronological_runtime_hashes()
            or original.get('uses_2026') is not False or plan.get('uses_2026') is not False
            or original['search_configurations'] != plan['arms']):
        raise ValueError('source experiment/runtime/search commitments differ')
    config = SearchConfig(**original['base_config'])
    stage = explicit_research_stage_plan(config)
    if stage is None or stage.independent_stage.end.year >= 2026:
        raise ValueError('recovery requires the frozen pre-2026 explicit calendar')
    inputs_path = Path(str(source) + '.inputs') / 'snapshot.json'
    inputs = read_verified_manifest(inputs_path)
    h5 = inputs_path.parent / inputs['h5']
    folds = configured_research_folds(config, original['design']['first_outer'], original['design']['last_outer'])
    if (inputs['sha256'] != original['inputs_sha256']
            or inputs['sha256'] != plan['input_snapshot_sha256']
            or inputs['snapshot_stats'] != plan['source_stats']
            or inputs['snapshot_stats'] != _chronological_source_snapshot(h5, config, folds)
            or reference_library_snapshot(config) != plan['reference_library']):
        raise ValueError('frozen input/reference-library commitment changed')
    folder = market / 'controls_01'
    bank = read_verified_manifest(folder / 'candidate_bank.json')
    screening = read_verified_manifest(folder / 'screening.json')
    if (len(folds) != 1 or bank['plan_sha256'] != plan['sha256'] or bank['status'] != 'frozen'
            or not bank['entries'] or bank['train'] != stage_payload(stage.training_stage)
            or bank['independent'] != stage_payload(stage.independent_stage)
            or bank['screen'] != stage_payload(stage.screening_stage)
            or screening['stage'] != bank['screen']
            or screening['bank_sha256'] != bank['sha256']
            or set(screening['records']) != set(bank['entries'])
            or screening['ranking_feedback'] is not False or screening['refill_permitted'] is not False):
        raise ValueError('frozen bank/screening commitment differs')
    artifacts = {}
    for path in [source / 'experiment.json', market / 'experiment.json', inputs_path,
            source / 'state_risk_calibration.json', source / 'training_coverage_plan.json',
            folder / 'candidate_bank.json', folder / 'screening.json',
            market / 'evidence_calibration.json', folder / 'bank_evidence_calibration.json',
            source / 'failure.json', market / 'failure.json']:
        artifacts[str(path)] = read_verified_manifest(path)['sha256']
    if (read_verified_manifest(source / 'state_risk_calibration.json')['status'] != 'passed'
            or not read_verified_manifest(source / 'training_coverage_plan.json')['certification_feasible']):
        raise ValueError('original risk/coverage preflight did not pass')
    if read_verified_manifest(market / 'failure.json')['error'] != 'frozen-bank synthetic null calibration failed':
        raise ValueError('unsupported interruption; inspect original failure')
    if any(path.exists() for path in [folder / 'independent_gate.json',
            folder / 'independent_account_returns.csv', market / 'summary.json', source / 'summary.json']):
        raise ValueError('independent results already exist; another final test is forbidden')
    progress = json.loads((market / 'progress.json').read_text())
    if progress['finished_searches'] != len(plan['arms']) or progress['total_searches'] != len(plan['arms']):
        raise ValueError('not all source searches completed')
    for arm in plan['arms']:
        path = folder / ('observed_' + arm + '.json')
        record = read_verified_manifest(path)
        if record['fingerprint'] != bank['training_fingerprint']:
            raise ValueError('search checkpoint has a different training fingerprint')
        artifacts[str(path)] = record['sha256']
    for entry in bank['entries'].values():
        candidate = entry['candidate']
        if (not entry['arms'] or set(entry['arms']) - set(plan['arms'])
                or candidate['direction'] not in (-1, 1)
                or expression_hash(_tree(candidate['ast'])) != candidate['expression_id']):
            raise ValueError('invalid frozen candidate commitment')
        requires_increment(entry)
    return dict(source=source, runtime=runtime, original=original, market_plan=plan,
        inputs=inputs, h5=h5, config=config, stage=stage, bank=bank, screening=screening,
        artifacts=artifacts)


def evaluate_bank(bank, screening, data, config, checker):
    """Reuse the original business checks and standalone dual-account evaluator."""
    from Genetic_Algorithm.baselines import requires_increment
    from Genetic_Algorithm.cli import _tree
    from Genetic_Algorithm.cost_fitness import evaluate_dual_window
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.evolution import Candidate
    from Genetic_Algorithm.walk_forward import _screen_chronological_candidate

    cache, accounts, minimums, full_records = {}, {}, {}, {}
    stage = data.stage

    def account(item):
        key = item['expression_id'], item['direction']
        if key not in cache:
            values = evaluate_tree(_tree(item['ast']), data.features, data.eligible).loc[data.opens.index]
            cache[key] = evaluate_dual_window(values, data, config, item['direction'], stage.start, stage.end)
        return cache[key]

    for key, entry in bank['entries'].items():
        item = entry['candidate']
        candidate = Candidate(_tree(item['ast']), item['expression_id'], tuple(item['score']),
                              direction=item['direction'])
        full_records[key] = _screen_chronological_candidate(candidate, data, config, bank['training_context'])
        dual = account(item)
        for scenario in ('all_costs', 'trading_net'):
            name = key + ':' + scenario
            accounts[name] = dual[scenario]['returns']
            if requires_increment(entry):
                base = account(entry['anchor'])[scenario]['returns']
                if not base.index.equals(accounts[name].index):
                    raise ValueError('frozen child/anchor dates differ')
                accounts[name + ':increment'] = accounts[name] - base
                minimums[name + ':increment'] = config.baseline_min_daily_improvement
    joint = checker.simultaneous_mean_gate(accounts, minimums=minimums,
        repeats=config.evidence_bootstrap_repeats, block_days=config.evidence_block_days,
        lags=config.net_hac_lags, alpha=config.evidence_alpha,
        seed=config.evidence_seed + 1, min_days=config.min_quarter_days)
    joint['multiple_comparisons_scope'] = 'all original frozen hypotheses across all strategies and seeds, including screening failures'
    records = {}
    for key, entry in bank['entries'].items():
        record = full_records[key]
        names = [key + ':' + scenario + suffix for scenario in ('all_costs', 'trading_net')
                 for suffix in (('', ':increment') if requires_increment(entry) else ('',))]
        evidence = {name: joint['records'][name] for name in names}
        passed = bool(evidence) and all(v['passed'] for v in evidence.values())
        reasons = list(record['reasons'])
        if screening['records'][key]['status'] != 'accepted':
            reasons.append('precommitted screening quarter rejected candidate')
        if not passed:
            reasons.append('independent joint net/delta evidence fails')
        records[key] = dict(record, business_status=record['status'],
            status='rejected' if reasons else 'accepted', reasons=reasons,
            independent_evidence=dict(passed=passed, hypotheses=evidence,
                candidate_bank_sha256=bank['sha256'], anchor=entry['anchor'], ranking_feedback=False,
                qualification=entry.get('qualification'), increment_required=requires_increment(entry)))
    return joint, records, accounts


def run(source, output, checker_path, holdouts_path, verify_only=False):
    from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.daily_intraday.features import stage_fields
    from Genetic_Algorithm.baselines import requires_increment
    import pandas as pd

    context = verify_source(source)
    output, checker_path, holdouts_path = map(lambda p: Path(p).resolve(), (output, checker_path, holdouts_path))
    source = context['source']
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('revised validation must use a separate sibling run')
    if output.parent != source.parent:
        raise ValueError('revised validation must use the original runs directory')
    checker_digest = digest(checker_path)
    driver_digest = digest(__file__)
    checker = load_checker(checker_path)
    holdouts = read_verified_manifest(holdouts_path)
    config = context['config']
    settings = dict(alpha=config.evidence_alpha, repeats=config.evidence_bootstrap_repeats,
                    block_days=config.evidence_block_days, hac_lags=config.net_hac_lags)
    if (holdouts.get('kind') != 'synthetic_final_evidence_holdouts_v1'
            or holdouts['status'] != 'passed' or holdouts['evidence_sha256'] != checker_digest
            or holdouts['uses_market_data'] is not False or holdouts['settings'] != settings
            or holdouts.get('uses_2026') is not False
            or len(holdouts['rows']) != 8
            or any(not row['passed'] or row['trials'] < 400 for row in holdouts['rows'])):
        raise ValueError('independent synthetic holdouts do not certify this checker/settings')
    hashes = context['artifacts']
    bank, screen = context['bank'], context['screening']
    width = sum(4 if requires_increment(e) else 2 for e in bank['entries'].values())
    info = dict(kind='revised_frozen_bank_validation_v1', source_run=str(source),
        preserved_searches=len(context['market_plan']['arms']), new_search_calls=0,
        source_artifacts=hashes, original_runtime_sha256=context['runtime']['sha256'],
        checker_sha256=checker_digest, driver_sha256=driver_digest, holdouts_sha256=holdouts['sha256'],
        bank_sha256=bank['sha256'], screening_sha256=screen['sha256'], hypothesis_count=width,
        statistical_protocol_changed_after_search=True, only_tightens_original_test=True,
        original_failure_preserved=True, candidates_changed=False, thresholds_loosened=False,
        uses_2026=False, unseen_claim_permitted=False, automatic_export_or_admission=False)
    if verify_only:
        return info
    # Store the lock/sole-test reservation beside the old run, never inside it.
    import fcntl
    lock = Path(str(source) + '.validation.lock').open('a+')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError('another frozen-bank validation is running') from exc
    reservation = Path(str(source) + '.validation_commitment.json')
    if reservation.exists():
        raise ValueError('a revised sole-test reservation already exists: ' + str(reservation))
    output.mkdir(parents=True, exist_ok=False)
    plan = write_artifact(output / 'experiment.json', info, immutable=True)
    plan_hash = read_verified_manifest(plan)['sha256']

    def guard():
        if (digest(checker_path) != checker_digest or digest(__file__) != driver_digest
                or read_verified_manifest(plan)['sha256'] != plan_hash
                or read_verified_manifest(holdouts_path)['sha256'] != holdouts['sha256']):
            raise ValueError('revised validation commitment changed')
        again = verify_source(source)
        if again['artifacts'] != hashes:
            raise ValueError('original frozen artifacts changed during validation')
        if reservation.exists():
            reserved = read_verified_manifest(reservation)
            if reserved['validation_run'] != str(output) or reserved['plan_sha256'] != plan_hash:
                raise ValueError('sole-test reservation changed')

    def phase(name):
        write_artifact(output / 'progress.json', dict(phase=name, plan_sha256=plan_hash,
            completed_searches=info['preserved_searches'], new_search_calls=0))

    (output / 'status.txt').write_text('running\n')
    try:
        phase('verify_frozen_input_bytes')
        for item in context['inputs']['files']:
            path = context['h5'].parent / item['path']
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                    raise ValueError('frozen input bytes changed: ' + item['path'])
        phase('revised_synthetic_calibration')
        for name, count, strong in [('preflight', 6, True), ('frozen_bank', width, False)]:
            calibration = checker.calibrate_evidence_gate(repeats=config.evidence_bootstrap_repeats,
                block_days=config.evidence_block_days, lags=config.net_hac_lags,
                alpha=config.evidence_alpha, seed=config.evidence_seed,
                accounts_count=count, require_strong_control=strong)
            write_artifact(output / (name + '_calibration.json'), calibration, immutable=True)
            if calibration['status'] != 'passed':
                raise ValueError('revised synthetic calibration failed; final account not loaded')
        guard()
        write_artifact(reservation, dict(validation_run=str(output), plan_sha256=plan_hash,
            bank_sha256=bank['sha256'], checker_sha256=checker_digest,
            status='sole revised independent test reserved; no further test/refill permitted'), immutable=True)
        phase('load_frozen_independent_stage')
        # The original runtime may predate the signal policy keyword.
        signal_policy = context.get('market_plan', {}).get('signal_eligibility')
        data = load_stage(context['h5'], context['stage'].independent_stage, config.max_history,
                          stage_fields(config), include_accounting=True, bounded_intraday=True,
                          **({'signal_eligibility': signal_policy} if signal_policy else {}))
        guard()
        phase('independent_joint_validation')
        joint, records, accounts = evaluate_bank(bank, screen, data, config, checker)
        guard()
        pd.DataFrame(accounts).to_csv(output / 'independent_account_returns.csv')
        gate = write_artifact(output / 'independent_gate.json', dict(bank_sha256=bank['sha256'],
            screening_sha256=screen['sha256'], plan_sha256=plan_hash, joint_test=joint, records=records,
            promotion_fingerprint=data.fingerprint, stage=asdict(context['stage'].independent_stage),
            accounting_fingerprint=data.audit['accounting_fingerprint'], status='complete',
            uses_2026=False, ranking_feedback=False, statistical_protocol_changed_after_search=True), immutable=True)
        arms = {}
        for arm in context['market_plan']['arms']:
            keys = [key for key, entry in bank['entries'].items() if arm in entry['arms']]
            arms[arm] = dict(shortlist_count=len(keys), selected_count=sum(records[k]['status'] == 'accepted' for k in keys),
                accepted=[k for k in keys if records[k]['status'] == 'accepted'])
        summary = write_artifact(output / 'summary.json', dict(**info, status='complete',
            unique_candidates=len(records), screening_accepted=sum(v['status'] == 'accepted' for v in screen['records'].values()),
            final_accepted=sum(v['status'] == 'accepted' for v in records.values()), arms=arms,
            gate=str(gate), plan_sha256=plan_hash), immutable=True)
        guard()
        phase('complete')
        (output / 'status.txt').write_text('complete\n')
        return str(summary)
    except Exception as exc:
        write_artifact(output / 'failure.json', dict(error=str(exc), type=type(exc).__name__), immutable=True)
        (output / 'status.txt').write_text('failed\n')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--checker', required=True)
    parser.add_argument('--holdouts', required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    # The driver itself is frozen separately. No module from the current
    # business/search workspace may leak into this old-run continuation.
    if any(name == 'Genetic_Algorithm' or name.startswith('Genetic_Algorithm.') for name in sys.modules):
        raise ValueError('frozen validation must start in a fresh interpreter')
    source = Path(args.source_run).resolve()
    runtime = Path(str(source) + '.runtime')
    # An executed Genetic_Algorithm/*.py directory would otherwise expose its
    # data.py as top-level "data", shadowing the original data namespace.
    blocked = {Path(__file__).resolve().parent, Path.cwd(), source.parent.parent, source.parent.parent.parent}
    sys.path[:] = [str(runtime)] + [p for p in sys.path if p and Path(p).resolve() not in blocked]
    import Genetic_Algorithm.evolution as evolution
    import Genetic_Algorithm.walk_forward as walk_forward
    def no_search(*args, **kwargs):
        raise RuntimeError('new search is forbidden during frozen-bank validation')
    evolution.search = walk_forward.search = no_search
    print(run(args.source_run, args.output, args.checker, args.holdouts, args.verify_only), flush=True)


if __name__ == '__main__':
    main()
