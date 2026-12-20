"""Predeclared synthetic holdouts for final evidence; never load market data."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Genetic_Algorithm.artifacts import write_artifact
from Genetic_Algorithm.evidence import simultaneous_mean_gate


CASES = (
    ("iid", 90, 10, 0., "gaussian", False),
    ("six_accounts", 90, 6, .35, "gaussian", False),
    ("actual_width", 90, 10, .35, "gaussian", False),
    ("short_calendar", 88, 10, .35, "gaussian", False),
    ("wide_bank", 90, 20, .35, "gaussian", False),
    ("persistent", 90, 10, .6, "gaussian", False),
    ("heavy_tails", 90, 10, .35, "student5", False),
    ("heterogeneous", 90, 10, .35, "gaussian", True),
)


def validate(output, trials=400):
    if type(trials) is not int or trials < 100:
        raise ValueError('holdouts require at least 100 trials per case')
    alpha = .05
    rows = []
    for number, (name, days, width, rho, distribution, heterogeneous) in enumerate(CASES):
        seed = 2026103100 + number
        rng = np.random.default_rng(seed)
        counts = dict(null=0, legacy_null=0, partial_null=0, legacy_partial_null=0, signal=0)
        dates = pd.date_range('2025-01-01', periods=days)
        for trial in range(trials):
            shape = (days + 100, width)
            innovations = (rng.standard_t(5, size=shape) * np.sqrt(3/5)
                           if distribution == 'student5' else rng.normal(size=shape)) * .004
            innovations += rng.normal(size=(shape[0], 1)) * .002
            if heterogeneous:
                innovations *= np.linspace(.5, 2., shape[0])[:, None]
            noise = np.zeros_like(innovations)
            for day in range(1, len(noise)):
                noise[day] = rho * noise[day - 1] + innovations[day]
            matrix = noise[-days:]
            for signal in (False, True):
                values = matrix.copy()
                if signal:
                    values[:, 0] += .003
                gate = simultaneous_mean_gate({str(j): pd.Series(values[:, j], index=dates)
                    for j in range(width)}, seed=seed + 10000 + trial)
                records = [gate['records'][str(j)] for j in range(width)]
                true_nulls = records[1:] if signal else records
                key = 'partial_null' if signal else 'null'
                counts[key] += int(any(v['passed'] for v in true_nulls))
                counts['legacy_' + key] += int(any(v['bootstrap_tail_probability'] <= alpha
                    and v['daily_mean'] > 0 and not v['degenerate_account'] for v in true_nulls))
                if signal:
                    counts['signal'] += int(records[0]['passed'])
        rates = {k: v / trials for k, v in counts.items()}
        tolerance = alpha + 3 * np.sqrt(alpha * (1 - alpha) / trials)
        row = dict(case=name, days=days, accounts=width, ar=rho, distribution=distribution,
            heterogeneous=heterogeneous, seed=seed, trials=trials, counts=counts, rates=rates,
            null_tolerance=float(tolerance), passed=max(rates['null'], rates['partial_null']) <= tolerance)
        rows.append(row)
        print(name, rates, 'passed', row['passed'], flush=True)
    import Genetic_Algorithm.evidence as evidence
    result = dict(kind='synthetic_final_evidence_holdouts_v1', rows=rows,
        status='passed' if all(r['passed'] for r in rows) else 'failed',
        evidence_sha256=hashlib.sha256(Path(evidence.__file__).read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        settings=dict(alpha=alpha, repeats=999, block_days=10, hac_lags=10),
        uses_market_data=False, uses_2026=False, threshold_tuning_from_market_results=False,
        limitations='finite Monte Carlo checks of specified synthetic processes, not guaranteed size under arbitrary market dependence')
    return write_artifact(output, result, immutable=True), result['status']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--trials', type=int, default=400)
    args = parser.parse_args()
    path, status = validate(args.output, args.trials)
    print(path, status, flush=True)
    if status != 'passed':
        raise SystemExit(1)
