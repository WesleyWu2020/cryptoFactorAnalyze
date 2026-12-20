"""Audit isolation must preserve the checkout and reject changed snapshots."""
from pathlib import Path

import pytest

from scripts import audit_ml_rolling_comparison as audit


def fixture_runtime(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    package = repo / 'portfolio'
    package.mkdir(parents=True)
    source = package / '__init__.py'
    source.write_text('value = 1\n')
    out = tmp_path / 'report'
    out.mkdir()
    monkeypatch.setattr(audit, 'ROOT', repo)
    return source, out, {'source_hashes': {str(source): audit.digest(source)}}


def test_copy_is_verified_without_modifying_live_checkout(tmp_path, monkeypatch):
    source, out, experiment = fixture_runtime(tmp_path, monkeypatch)
    old = source.read_bytes()
    record = audit.prepare(out, experiment)
    copied = Path(record['mapping'][str(source)])
    assert copied.read_bytes() == old
    assert source.read_bytes() == old
    assert record['snapshot_hashes'][str(copied)] == experiment['source_hashes'][str(source)]


def test_changed_saved_runtime_is_rejected(tmp_path, monkeypatch):
    source, out, experiment = fixture_runtime(tmp_path, monkeypatch)
    record = audit.prepare(out, experiment)
    Path(record['mapping'][str(source)]).write_text('value = 2\n')
    with pytest.raises(ValueError, match='audit snapshot changed'):
        audit.prepare(out, experiment)
