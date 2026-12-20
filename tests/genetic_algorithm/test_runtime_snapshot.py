"""Frozen jobs must survive source-repo edits while retaining tamper guards."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from Genetic_Algorithm import runtime_snapshot as rs
from Genetic_Algorithm.artifacts import read_verified_manifest


def fake_repo(tmp_path):
    root = tmp_path / 'live'
    for name, content in {
        'Genetic_Algorithm/__init__.py': '',
        'Genetic_Algorithm/example.py': 'VALUE = 1\n',
        'Genetic_Algorithm/configs/default.json': '{}',
        'factor_common/data_provider.py': 'VALUE = 1\n',
        'factor_common/templates/report.html': '<html>original</html>',
        'data/crypto_quant/reader.py': 'VALUE = 1\n',
        'barra/crypto_barra_exposure.py': 'VALUE = 1\n',
        'factor_analyse/factor_mining/GP_Factor/GP_example.py': 'VALUE = 1\n',
        'factor_analyse/factor_mining/GP_Factor/GP_example.export_manifest.json': '{}',
        'Genetic_Algorithm/runs/old/runtime.py': 'DO_NOT_COPY = True',
        'data/crypto_quant.h5': 'DO_NOT_COPY',
        '.venv/secret': 'DO_NOT_COPY',
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    config = tmp_path / 'external_config.json'
    config.write_text('{"seed":49}')
    return root, config


def test_package_level_registry_is_frozen_with_the_runtime(tmp_path):
    """A frozen copy without the GP registry fails closed on every released factor."""
    source, config = fake_repo(tmp_path)
    registry = source / 'Genetic_Algorithm/gp_factor_registry.json'
    registry.write_text('{"registry_version": "gp-factor-registry-v1", "factors": {}}')
    frozen = rs.create_runtime_snapshot(source, tmp_path / 'runtime', config)
    copied = frozen / 'Genetic_Algorithm/gp_factor_registry.json'
    assert copied.is_file()
    assert copied.read_bytes() == registry.read_bytes()


def test_independent_runtime_and_library_survive_live_edits(tmp_path):
    source, config = fake_repo(tmp_path)
    frozen = rs.create_runtime_snapshot(source, tmp_path / 'runtime', config)
    initial = rs.verify_runtime_snapshot(frozen)
    assert initial['config_sha256'] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert not (frozen / 'data/crypto_quant.h5').exists()
    assert not (frozen / '.venv').exists()
    assert not (frozen / 'Genetic_Algorithm/runs').exists()
    for relative in initial['files']:
        original, copied = source / relative, frozen / relative
        assert original.stat().st_ino != copied.stat().st_ino
        assert copied.stat().st_mode & 0o222 == 0
        original.write_text('live update')
    config.write_text('{"seed":999}')
    (source / 'Genetic_Algorithm/new.py').write_text('NEW = True')
    assert initial == rs.verify_runtime_snapshot(frozen)
    assert (frozen / 'launch_config.json').read_text() == '{"seed":49}'
    result = subprocess.run([sys.executable, '-B', '-c',
                             'from Genetic_Algorithm.example import VALUE; assert VALUE == 1'],
                            cwd=frozen, env={**os.environ, 'PYTHONPATH': str(frozen)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with pytest.raises(FileExistsError):
        rs.create_runtime_snapshot(source, frozen, config)


@pytest.mark.parametrize('change', ['during_copy', 'after_copy', 'config'])
def test_copy_rejects_concurrent_changes(tmp_path, monkeypatch, change):
    source, config = fake_repo(tmp_path)
    original = rs.shutil.copy2
    touched = False
    def copy(path, target):
        nonlocal touched
        if not touched and change == 'during_copy':
            Path(path).write_text('changed')
        result = original(path, target)
        if not touched and change == 'after_copy':
            Path(path).write_text('changed')
        if not touched and change == 'config':
            config.write_text('{"seed":0}')
        touched = True
        return result
    monkeypatch.setattr(rs.shutil, 'copy2', copy)
    with pytest.raises(ValueError, match='changed'):
        rs.create_runtime_snapshot(source, tmp_path / 'runtime', config)
    assert not (tmp_path / 'runtime/runtime_snapshot.json').exists()
    assert (tmp_path / 'runtime/failure.json').exists()


@pytest.mark.parametrize('change', ['code', 'library', 'resource', 'config', 'added', 'removed', 'manifest'])
def test_private_copy_tampering_is_still_rejected(tmp_path, change):
    source, config = fake_repo(tmp_path)
    frozen = rs.create_runtime_snapshot(source, tmp_path / 'runtime', config)
    names = {
        'code': 'factor_common/data_provider.py',
        'library': 'factor_analyse/factor_mining/GP_Factor/GP_example.py',
        'resource': 'factor_common/templates/report.html',
        'config': 'launch_config.json',
        'added': 'Genetic_Algorithm/new.py',
        'removed': 'Genetic_Algorithm/example.py',
        'manifest': 'runtime_snapshot.json',
    }
    path = frozen / names[change]
    if path.exists():
        path.chmod(0o644)
    if change == 'removed':
        path.unlink()
    elif change == 'manifest':
        document = json.loads(path.read_text())
        document['policy'] = 'changed'
        path.write_text(json.dumps(document))
    else:
        path.write_text('changed')
    with pytest.raises(ValueError):
        rs.verify_runtime_snapshot(frozen)


def test_real_runtime_imports_and_guards_use_only_frozen_sources(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    source_config = repo / 'Genetic_Algorithm/configs/daily_5m_chronological_3d_library.json'
    frozen = rs.create_runtime_snapshot(repo, tmp_path / 'runtime', source_config)
    from Genetic_Algorithm.walk_forward import _chronological_runtime_hashes
    from Genetic_Algorithm.incremental import reference_library_snapshot
    from Genetic_Algorithm.config import load_config
    expected = {'runtime': _chronological_runtime_hashes(),
                'library': reference_library_snapshot(load_config(source_config))}
    # A notebook/dev shell may set a live-repo path. Replace rather than append.
    env = {**os.environ, 'PYTHONPATH': str(repo)}
    env.update(PYTHONPATH=str(frozen), PYTHONDONTWRITEBYTECODE='1')
    code = '''
from pathlib import Path
import json,sys
from Genetic_Algorithm.walk_forward import _chronological_runtime_hashes
from Genetic_Algorithm.incremental import reference_library_snapshot
from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.runtime_snapshot import verify_runtime_snapshot
verify_runtime_snapshot(Path.cwd())
for name,module in tuple(sys.modules.items()):
    if name.split('.')[0] in {'Genetic_Algorithm','factor_common','barra','data'} and getattr(module,'__file__',None):
        assert Path(module.__file__).resolve().is_relative_to(Path.cwd()), (name,module.__file__)
print(json.dumps({'runtime':_chronological_runtime_hashes(),
                 'library':reference_library_snapshot(load_config('launch_config.json'))}))
'''
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=frozen, env=env,
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == expected
    assert read_verified_manifest(frozen / 'runtime_snapshot.json')['files'] == rs._inventory(frozen)


def test_launcher_freezes_before_inputs_and_runs_from_copy():
    repo = Path(__file__).resolve().parents[2]
    script = (repo / 'scripts/run_ga_chronological.sh').read_text()
    assert script.index('-m Genetic_Algorithm.runtime_snapshot') < script.index('cd "$ga_runtime"')
    assert script.index('cd "$ga_runtime"') < script.index('-m Genetic_Algorithm.source_snapshot')
    assert script.index('cd "$ga_runtime"') < script.index('-m Genetic_Algorithm walk-forward')
    assert 'export PYTHONPATH="$ga_runtime"' in script
    assert 'ga_config="$ga_runtime/resolved_config.json"' in script
