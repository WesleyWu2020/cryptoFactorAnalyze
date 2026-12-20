"""Freeze and check shared training inputs for the pair queue experiment."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.cost_fitness import complete_state_coverage, cost_profile, training_regime_context
from Genetic_Algorithm.daily_intraday.features import stage_fields
from Genetic_Algorithm.data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
from Genetic_Algorithm.preparation_reuse_experiment import digest, experiment_config, verify_inputs
from Genetic_Algorithm.runtime_snapshot import _inventory, create_runtime_snapshot, verify_runtime_snapshot
from Genetic_Algorithm.source_snapshot import create_snapshot
from Genetic_Algorithm.walk_forward import _require_search_history
from factor_common.funding import ACCEPTED_COVERAGE_STATUSES
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frozen-input-run', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        config = experiment_config(ROOT)
        plan = config.research_stage_plan
        stage = plan.training_stage
        config_path = output / 'reference_config.json'
        write_artifact(config_path, asdict(config), immutable=True)
        source_run = args.frozen_input_run.resolve() if args.frozen_input_run else output
        if args.frozen_input_run:
            if read_verified_manifest(source_run / 'reference_config.json') != read_verified_manifest(config_path):
                raise ValueError('frozen input configuration differs from requested configuration')
            runtime = source_run / 'runtime'
        else:
            runtime = create_runtime_snapshot(ROOT, output / 'runtime', config_path)
        frozen_runtime = verify_runtime_snapshot(runtime)
        if _inventory(ROOT) != frozen_runtime['files']:
            raise ValueError('runtime differs from frozen inputs experiment')
        inputs = source_run / 'inputs'
        if not args.frozen_input_run:
            print('Freezing bounded training input inventory', flush=True)
            create_snapshot(ROOT / 'data/crypto_quant.h5', inputs, config,
                            plan.independent_start, plan.independent_end, training_only=True)
        h5 = inputs / 'crypto_quant.h5'
        snapshot_hash = digest(inputs / 'snapshot.json')
        manifest = verify_inputs(inputs, snapshot_hash)
        print(f'Checking coverage of {len(manifest["files"])} frozen files', flush=True)
        data = load_stage(h5, stage, config.max_history, stage_fields(config),
                          include_accounting=True, bounded_intraday=True,
                          signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
        write_artifact(output / 'training_audit.json', {
            'training_only': True, 'stage': asdict(stage), 'fingerprint': data.fingerprint,
            'audit': data.audit,
        }, immutable=True)
        _require_search_history(data, config)

        eligible = data.market_membership.reindex_like(data.opens)
        quality = data.quality_eligible
        funding = data.accounting_quality['funding_coverage_status'].unstack('instrument').reindex_like(quality)
        quarters = {}
        realized_vol = next(name for name in data.features if name.startswith('realized_vol_5m_daily'))
        for quarter in data.opens.index.to_period('Q').unique():
            mask = data.opens.index.to_period('Q') == quarter
            universe = eligible.loc[mask]
            valid = quality.loc[mask]
            finite_open = np.isfinite(data.opens.loc[mask]) & data.opens.loc[mask].gt(0)
            minute = data.features[realized_vol].reindex_like(valid).notna() & valid
            funding_status = funding.loc[mask].where(valid).stack().value_counts()
            known_funding = funding.loc[mask].isin(ACCEPTED_COVERAGE_STATUSES) & valid
            quarters[str(quarter)] = {
                'days': len(valid), 'pit_member_cells': int(universe.sum().sum()),
                'pit_members_min_per_day': int(universe.sum(axis=1).min()),
                'daily_quality_eligible_cells': int(valid.sum().sum()),
                'pit_cells_without_valid_open': int((universe & ~finite_open).sum().sum()),
                'minute_supported_cells': int(minute.sum().sum()),
                'minute_supported_days_at_min_pairs': int(minute.sum(axis=1).ge(config.min_pairs).sum()),
                'funding_status_counts_on_daily_quality_pool': {str(k): int(v) for k, v in funding_status.items()},
                'funding_unaccepted_or_missing_on_daily_quality_pool': int((valid & ~known_funding).sum().sum()),
            }
        coverage = complete_state_coverage(training_regime_context(data, config), data.opens.index,
                                           config, profile=cost_profile(config, 1))
        verify_inputs(inputs, snapshot_hash)
        if _inventory(ROOT) != frozen_runtime['files'] or verify_runtime_snapshot(runtime) != frozen_runtime:
            raise ValueError('runtime changed during input preflight')
        write_artifact(output / 'preflight.json', {
            'status': 'input_preflight_complete', 'training_only': True,
            'inputs': str(inputs), 'runtime': str(runtime),
            'snapshot_sha256': snapshot_hash, 'runtime_sha256': frozen_runtime['sha256'],
            'files': len(manifest['files']), 'bytes': sum(row['size'] for row in manifest['files']),
            'stage_start': str(stage.start), 'stage_end': str(stage.end), 'warmup_days': config.max_history,
            'feature_fingerprint': data.fingerprint, 'accounting_fingerprint': data.audit['accounting_fingerprint'],
            'quarters': quarters, 'minute_history_gate': 'passed', 'state_coverage': coverage,
            'funding_event_rows': len(data.funding_events), 'market_label_queries': 0,
            'physical_backtests': 0, 'market_searches': 0,
            'funding_scope': 'quality-qualified PIT cells; candidate holding interval coverage remains separate',
            'h5_scope': 'whole-file snapshot; reads bounded to training and warmup',
        }, immutable=True)
        print(f'Input preflight complete: {output / "preflight.json"}', flush=True)
    except Exception as error:
        write_artifact(output / 'failure.json', {'status': 'failed', 'error': str(error)}, immutable=True)
        raise


if __name__ == '__main__':
    main()
