"""Independent source copies for long-running chronological research jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def _inventory(root):
    root = Path(root)
    paths = set()
    for directory in ('Genetic_Algorithm', 'factor_common', 'data/crypto_quant', 'barra'):
        paths.update(path for path in (root / directory).rglob('*.py')
                     if 'runs' not in path.relative_to(root).parts)
    paths.update((root / 'Genetic_Algorithm/configs').glob('*.json'))
    # Package-level data (the GP admission registry) is runtime input too: a
    # frozen copy without it fails closed and refuses every released factor.
    paths.update((root / 'Genetic_Algorithm').glob('*.json'))
    paths.update(path for path in (root / 'factor_common/templates').rglob('*') if path.is_file())
    library = root / 'factor_analyse/factor_mining/GP_Factor'
    paths.update(library.glob('GP_*.py'))
    paths.update(library.glob('GP_*.export_manifest.json'))
    for name in ('data/__init__.py', 'barra/__init__.py'):
        if (root / name).is_file():
            paths.add(root / name)
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def create_runtime_snapshot(source_root, destination, config_path):
    """Freeze only runtime sources/resources; never copy data or the virtualenv.

    Inventory and hashes are checked again after copying. The caller then starts
    a fresh interpreter with this root as cwd, without the live repo on PYTHONPATH.
    Existing mathematical/runtime guards continue to check the copied sources.
    """
    from .artifacts import write_artifact

    source = Path(source_root).resolve()
    destination = Path(destination).resolve()
    config_path = Path(config_path).resolve()
    if destination == source or any(destination.is_relative_to(source / name)
            for name in ('factor_common', 'data', 'barra', 'factor_analyse')):
        raise ValueError('runtime snapshot destination overlaps source modules')
    if (destination.is_relative_to(source / 'Genetic_Algorithm')
            and not destination.is_relative_to(source / 'Genetic_Algorithm/runs')):
        raise ValueError('runtime snapshot destination overlaps source modules')
    before = _inventory(source)
    config_bytes = config_path.read_bytes()
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for relative, digest in before.items():
            path = source / relative
            if not path.resolve().is_relative_to(source):
                raise ValueError(f'runtime source points outside repository: {relative}')
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f'runtime source changed while copying: {relative}')
            target.chmod(0o444)
        if before != _inventory(source) or config_bytes != config_path.read_bytes():
            raise ValueError('runtime source/config changed during snapshot creation')
        if before != _inventory(destination):
            raise ValueError('runtime snapshot inventory differs from original')
        config = destination / 'launch_config.json'
        config.write_bytes(config_bytes)
        config.chmod(0o444)
        write_artifact(destination / 'runtime_snapshot.json', {
            'kind': 'chronological_private_runtime_snapshot',
            'source_root': str(source), 'runtime_root': str(destination),
            'files': before, 'config_source': str(config_path),
            'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
            'python_executable': sys.executable, 'python_version': sys.version,
            'policy': 'independent read-only source, config and reference-library copies; '
                      'fresh interpreter; original runtime guards retained; dependencies shared',
        }, immutable=True)
        (destination / 'runtime_snapshot.json').chmod(0o444)
        return destination
    except Exception as exc:
        (destination / 'failure.json').write_text(json.dumps({'status': 'failed', 'error': str(exc)}) + '\n')
        raise


def verify_runtime_snapshot(root):
    """Check a launcher's commitment, including resources and reference factors."""
    from .artifacts import read_verified_manifest

    root = Path(root).resolve()
    path = root / 'runtime_snapshot.json'
    if not path.is_file():
        return None
    manifest = read_verified_manifest(path)
    if (manifest['runtime_root'] != str(root)
            or manifest['files'] != _inventory(root)
            or manifest['config_sha256'] != hashlib.sha256((root / 'launch_config.json').read_bytes()).hexdigest()):
        raise ValueError('private runtime snapshot changed after creation')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    result = create_runtime_snapshot(args.source_root, args.destination, args.config)
    print(f'Runtime snapshot ready: {result}', flush=True)


if __name__ == '__main__':
    main()
