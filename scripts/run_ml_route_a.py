"""Run the Route-A within-group pairwise-ranking experiment on frozen inputs.

The live checkout no longer matches the sources that produced the frozen
2024-2026 panel, so the historical (hash-matched) ``factor_common`` stack is
restored into an isolated runtime inside the experiment directory. The
checkout itself is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/portfolio/quarterly_sharpe_oos_20260701_20261002'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_runtime(out):
    experiment = json.loads((SOURCE / 'experiment.json').read_text())
    runtime = out / 'runtime'
    receipt = out / 'runtime.json'
    if receipt.exists():
        recorded = json.loads(receipt.read_text())
        for path, expected in recorded['files'].items():
            if digest(path) != expected:
                raise ValueError(f'isolated runtime changed: {path}')
        return runtime
    if runtime.exists():
        raise ValueError('unregistered runtime directory already exists')
    shutil.copytree(ROOT / 'factor_common', runtime / 'factor_common',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    restored = []
    for name, expected in experiment['code_hashes'].items():
        live = Path(name)
        if not live.is_relative_to(ROOT / 'factor_common'):
            continue
        dest = runtime / live.relative_to(ROOT)
        if digest(dest) == expected:
            continue
        relative = str(live.relative_to(ROOT))
        commits = subprocess.check_output(['git', 'log', '-200', '--format=%H', '--', relative],
                                          cwd=ROOT, text=True).splitlines()
        for commit in commits:
            result = subprocess.run(['git', 'show', f'{commit}:{relative}'], cwd=ROOT, capture_output=True)
            if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == expected:
                dest.write_bytes(result.stdout)
                restored.append({'live_path': str(live), 'runtime_path': str(dest),
                                 'commit': commit, 'sha256': expected, 'live_sha256': digest(live)})
                break
        else:
            raise ValueError(f'cannot recover frozen source: {relative}')
    files = {str(path): digest(path) for path in sorted(runtime.rglob('*.py'))}
    receipt.write_text(json.dumps({'restored': restored, 'files': files}, indent=2) + '\n')
    return runtime


def assert_active_runtime(runtime):
    import factor_common.value_engine as engine
    if not Path(engine.__file__).resolve().is_relative_to(Path(runtime).resolve()):
        raise SystemExit(f'isolated runtime is not active: {engine.__file__}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / 'PLAN.md').is_file():
        raise ValueError('write PLAN.md before preparing the experiment')
    sys.path.insert(0, str(ROOT))
    runtime = prepare_runtime(out)
    sys.path.insert(0, str(runtime))
    assert_active_runtime(runtime)
    from ML_factor_mining.residual_comparison import run
    run(out, limit=args.limit, smoke=args.smoke, force=args.force)


if __name__ == '__main__':
    main()
