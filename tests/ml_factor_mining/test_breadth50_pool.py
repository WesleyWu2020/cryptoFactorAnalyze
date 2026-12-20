"""Frozen-pool identity tests: exactly 50, signed once, sources real."""
from __future__ import annotations

import pandas as pd

from ML_factor_mining.breadth50_pool import (
    BASELINE, BASELINE_DIRECTION, REDUNDANCY_PROBES, load_pool, manifest, reconcile,
)


def test_pool_has_exactly_fifty_unique_ids():
    pool = load_pool()
    identifiers = [member.factor_id for member in pool]
    assert len(identifiers) == 50
    assert len(set(identifiers)) == 50


def test_pool_is_seven_baseline_plus_forty_three_additions():
    pool = load_pool()
    baseline = [member for member in pool if member.is_baseline]
    additions = [member for member in pool if not member.is_baseline]
    assert len(baseline) == 7
    assert len(additions) == 43
    assert [member.factor_id for member in baseline] == [name for name, _ in BASELINE]


def test_directions_are_signed_and_applied_once():
    pool = load_pool()
    assert {member.direction for member in pool} <= {-1, 1}
    for member in pool:
        if member.is_baseline:
            assert member.direction == BASELINE_DIRECTION[member.factor_id]


def test_every_source_path_exists_and_is_unique():
    pool = load_pool()
    paths = [str(member.path) for member in pool]
    assert len(set(paths)) == 50
    assert all(member.path.is_file() for member in pool)
    assert all(len(member.source_sha256()) == 64 for member in pool)


def test_manifest_carries_provenance_and_probe_flags():
    frame = manifest()
    assert len(frame) == 50
    assert list(frame.columns) == [
        "ordinal", "factor_id", "source_path", "relative_path", "source_sha256",
        "direction", "family", "is_baseline", "in67", "in19", "declared_inputs",
        "cache_start", "cache_end", "redundancy_probe",
    ]
    flagged = set(frame.loc[frame.redundancy_probe.eq(1), "factor_id"])
    assert flagged == set(REDUNDANCY_PROBES)
    assert frame.source_sha256.str.len().eq(64).all()


def test_reconciliation_records_both_sides_of_the_nine_differences():
    diff = reconcile()
    assert len(diff["plan_only"]) == 9
    assert len(diff["csv_only"]) == 9
    assert len(diff["shared"]) == 34
    assert all(row["reason"] for row in diff["plan_only"] + diff["csv_only"])
    # The reversed variant is listed as its own member, never merged silently.
    assert any("_rev" in row["factor"] for row in diff["csv_only"])


def test_families_cover_the_declared_quota():
    frame = manifest()
    counts = frame.loc[frame.is_baseline.eq(0)].family.value_counts().to_dict()
    assert sum(counts.values()) == 43
    assert counts["GP"] == 8
    assert counts["Alpha101"] == 9
