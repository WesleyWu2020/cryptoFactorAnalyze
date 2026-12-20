"""Recover byte-identical portfolio code for a saved rolling experiment audit.

Live source edits never invalidate or silently replace the captured algorithm:
the active audit modules must match the launching hashes before any replay.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(out, experiment):
    runtime = out / 'audit_runtime'
    record_path = out / 'source_recovery.json'
    if record_path.exists():
        record = json.loads(record_path.read_text())
        for path, expected in record['snapshot_hashes'].items():
            if digest(path) != expected:
                raise ValueError(f'audit snapshot changed: {path}')
        return record
    if runtime.exists():
        raise ValueError('unregistered audit runtime exists')
    shutil.copytree(ROOT / 'portfolio', runtime / 'portfolio',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'output'))
    mapping, recovered = {}, []
    for path, expected in experiment['source_hashes'].items():
        live = Path(path)
        if not live.is_relative_to(ROOT / 'portfolio'):
            if digest(live) != expected:
                raise ValueError(f'non-portfolio training dependency changed: {live}')
            continue
        target = runtime / live.relative_to(ROOT)
        mapping[path] = str(target)
        if digest(target) == expected:
            continue
        relative = str(live.relative_to(ROOT))
        commits = subprocess.check_output(['git', 'log', '-100', '--format=%H', '--', relative],
                                          cwd=ROOT, text=True).splitlines()
        for revision in commits:
            result = subprocess.run(['git', 'show', f'{revision}:{relative}'], cwd=ROOT, capture_output=True)
            if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == expected:
                target.write_bytes(result.stdout)
                recovered.append({'original': path, 'active': str(target), 'sha256': expected,
                                  'live_sha256': digest(live), 'revision': revision})
                break
        else:
            raise ValueError(f'cannot recover launching source {path}')
    record = {'reason': 'live portfolio sources changed after all models/accounts were computed',
        'scope': 'identical captured bytes; no fitting, screening, selection or trading changes',
        'mapping': mapping, 'recovered': recovered,
        'snapshot_hashes': {str(p): digest(p) for p in sorted(runtime.rglob('*.py'))}}
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    experiment = json.loads((out / 'experiment.json').read_text())
    recovery = prepare(out, experiment)
    for path, expected in experiment['input_hashes'].items():
        if digest(path) != expected:
            raise ValueError(f'original input changed: {path}')
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(out / 'runtime'))
    sys.path.insert(0, str(out / 'audit_runtime'))
    # Verify the actual imported modules, not merely copies on disk.
    for original, active in recovery['mapping'].items():
        name = '.'.join(Path(original).relative_to(ROOT).with_suffix('').parts)
        if name.endswith('.__init__'):
            name = name[:-9]
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != Path(active).resolve():
            raise ValueError(f'unexpected active audit module: {module.__file__}')
        if digest(active) != experiment['source_hashes'][original]:
            raise ValueError(f'active audit algorithm does not match training: {active}')
    from ML_factor_mining import rolling_comparison as runner
    if digest(runner.__file__) != experiment['source_hashes'][str(Path(runner.__file__))]:
        raise ValueError('rolling training algorithm changed')
    if digest(out / 'runner_source.py') != digest(runner.__file__):
        raise ValueError('training source snapshot mismatch')
    original_hash = runner.file_hash

    def active_hash(path):
        # Logical launching paths are verified against their active byte-identical
        # modules above. Data and all other sources retain their original checks.
        return original_hash(recovery['mapping'].get(str(Path(path)), path))

    runner.file_hash = active_hash
    runner.audit_saved(out)
    from ML_factor_mining.artifacts import write_json
    checked = json.loads((out / 'audit.json').read_text())
    checked['source_recovery'] = recovery
    checked['saved_auditor_sha256'] = digest(__file__)
    write_json(out / 'audit.json', checked)
    (out / 'auditor_source.py').write_text(Path(__file__).read_text())
    write_json(out / 'manifest.json', {'status': 'complete', 'artifact_hashes': {
        str(p.relative_to(out)): digest(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name != 'manifest.json' and p.suffix != '.log' and '__pycache__' not in p.parts}})


if __name__ == '__main__':
    main()
