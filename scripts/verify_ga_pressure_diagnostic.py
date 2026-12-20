"""Frozen-recipe synthetic verification; never load market data or labels."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.pressure_diagnostic import diagnose, CONTRACT_SHA256
from scripts.check_ga_pressure_support import diagnostic_contract


def synthetic_case(kind='supported', seed=77301):
    dates = pd.date_range('2024-07-01', '2025-06-26', name='date')
    columns = pd.Index([f'S{i:02d}' for i in range(50)], name='instrument')
    rng = np.random.default_rng(seed)
    x, m, r = [rng.normal(size=(len(dates), len(columns))) for _ in range(3)]
    aligned = np.tile(np.arange(50) < 25, (len(dates), 1))
    p = .5 * np.sign(r) * np.where(aligned, 1., -1.)
    if kind == 'supported':
        y = np.where(aligned, 1.5, -1.5) * x + .2 * m + .3 * rng.normal(size=x.shape)
    elif kind == 'less_negative':
        y = np.where(aligned, -.4, -2.) * x + .2 * m + .3 * rng.normal(size=x.shape)
    elif kind == 'reversed':
        y = np.where(aligned, -1., 1.) * x + .2 * m + .3 * rng.normal(size=x.shape)
    elif kind == 'no_interaction':
        y = .7 * x + .2 * m + .3 * rng.normal(size=x.shape)
    elif kind == 'momentum_only':
        x = .7 * m + .3 * x
        y = m + .3 * rng.normal(size=x.shape)
    else:
        raise ValueError(kind)
    def frame(v):
        return pd.DataFrame(v, index=dates, columns=columns)
    return {'pressure': frame(p), 'response': frame(r), 'response20': frame(x), 'momentum20': frame(m),
            'pit': frame(np.ones_like(x, dtype=bool)), 'quality': frame(np.ones_like(x, dtype=bool))}, frame(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference-evidence', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = ['Genetic_Algorithm/pressure_diagnostic.py', 'Genetic_Algorithm/pressure_support.py',
               'factor_common/research/evidence.py', 'scripts/verify_ga_pressure_diagnostic.py',
               'scripts/check_ga_pressure_support.py', 'tests/genetic_algorithm/test_pressure_diagnostic.py']
    hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources}
    kinds = ('supported', 'less_negative', 'reversed', 'no_interaction', 'momentum_only')
    write_artifact(output / 'plan.json', {'kind': 'pure_synthetic_pressure_diagnostic_verification_v1',
        'cases': kinds, 'seed': 77301, 'contract_sha256': CONTRACT_SHA256,
        'source_hashes': hashes, 'reference_evidence_sha256': hashlib.sha256(args.reference_evidence.read_bytes()).hexdigest(),
        'market_data_loaded': False, 'physical_backtest_calls': 0, 'market_label_queries': 0,
        'acceptance': 'positive interaction supported; less-negative/reversed contradicted; no-interaction/momentum-only not supported; legacy incremental output exact'}, immutable=True)
    rows = {}
    for name in kinds:
        result = diagnose(*synthetic_case(name), diagnostic_contract())
        status = result['summary']['status']
        if name == 'supported':
            assert status == 'SUPPORTED'
        elif name in ('less_negative', 'reversed'):
            assert status == 'CONTRADICTED'
        else:
            assert status != 'SUPPORTED'
        folder = output / name
        folder.mkdir()
        for key in ('daily_slopes', 'daily_losses', 'support', 'predictions'):
            result[key].to_parquet(folder / (key + '.parquet'))
        write_artifact(folder / 'fits.json', {'folds': result['folds']}, immutable=True)
        write_artifact(folder / 'summary.json', result['summary'], immutable=True)
        rows[name] = result['summary']
        print(name + ': ' + status, flush=True)
    spec = importlib.util.spec_from_file_location('pre_extract_research_evidence', args.reference_evidence)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    from factor_common.research.evidence import incremental_sequence
    panels, target = synthetic_case()
    arguments = ([panels['response20'], panels['momentum20']], panels['pressure'], target)
    kwargs = {'horizon': 3, 'validation_start': '2024-10-01'}
    before, before_folds = legacy.incremental_sequence(*arguments, **kwargs)
    after, after_folds = incremental_sequence(*arguments, **kwargs)
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert before_folds == after_folds
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in hashes.items())
    files = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in output.rglob('*') if p.is_file()}
    write_artifact(output / 'verification.json', {'status': 'passed', 'rows': rows,
        'source_hashes': hashes, 'artifact_hashes': files, 'contract_sha256': CONTRACT_SHA256,
        'legacy_incremental_output_exact': True, 'market_data_loaded': False,
        'market_label_queries': 0, 'physical_backtest_calls': 0,
        'scope': 'fixed deterministic counterexamples; not a market efficacy or general type-I calibration claim'}, immutable=True)


if __name__ == '__main__':
    main()
