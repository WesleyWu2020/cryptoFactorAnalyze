"""Selection-rule contract for the non-GA increment pool.

The decisive property is causality: everything the rule sees must be at or
before 2024-12-31.  ``test_selection_is_invariant_to_post_cutoff_values``
perturbs every value after the cutoff and requires an identical pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ML_factor_mining.nonga_pool import (
    BASELINE, SIGN_WINDOW, SELECT_WINDOW, allocate_quota, candidates,
    forward_returns, select_pool,
)


def _fixture(n_names: int = 24, seed: int = 3, n_days: int = 370):
    index = pd.date_range("2024-01-01", periods=n_days, freq="D")
    columns = [f"C{number:02d}" for number in range(n_names)]
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.03, size=(n_days, n_names))
    opens = pd.DataFrame(100.0 * np.exp(np.cumsum(steps, axis=0)),
                         index=index, columns=columns)
    universe = pd.DataFrame(True, index=index, columns=columns)
    return index, columns, opens, universe


def _rows(*pairs):
    return pd.DataFrame([{"factor_id": name, "family": family} for name, family in pairs])


# ------------------------------------------------------------- quota arithmetic

def test_quota_sums_to_total():
    counts = {"alpha101": 41, "volatility": 21, "other": 16, "funding": 11,
              "orderflow": 8, "microstructure": 4, "momentum": 4, "behavioral": 3,
              "liquidity": 2, "volume": 2, "correlation": 1, "reversal": 1}
    quota = allocate_quota(counts, 43)
    assert sum(quota.values()) == 43
    assert quota["alpha101"] == 15
    assert quota["volatility"] == 8


def test_quota_is_deterministic_and_proportional():
    counts = {"b": 30, "a": 30, "c": 40}
    first = allocate_quota(counts, 10)
    second = allocate_quota(dict(reversed(list(counts.items()))), 10)
    assert first == second
    assert first["c"] == 4 and first["a"] == 3 and first["b"] == 3


# ------------------------------------------------------------- direction / score

def test_direction_comes_from_first_half_and_score_from_second():
    index, _columns, opens, universe = _fixture()
    forward = forward_returns(opens)
    factor = forward.copy()
    early = index <= pd.Timestamp("2024-06-30")
    factor.loc[early] = -forward.loc[early]
    values = {"Flip": factor}
    rows = _rows(("Flip", "momentum"))
    selected, rejected = select_pool(values, opens, universe, rows, total=1)
    assert len(selected) == 1
    row = selected.iloc[0]
    # H1 says "invert", H2 says "as is": direction follows H1, score follows H2.
    assert row.direction == -1
    assert row.score < -0.5
    assert rejected.empty


def test_selection_is_invariant_to_post_cutoff_values():
    index, _columns, opens, universe = _fixture()
    forward = forward_returns(opens)
    values = {"Inverse": -forward, "Direct": forward, "Noise": forward * 0.0}
    rows = _rows(("Inverse", "momentum"), ("Direct", "volatility"), ("Noise", "other"))
    baseline_selected, _ = select_pool(values, opens, universe, rows, total=2)

    perturbed = {name: matrix.copy() for name, matrix in values.items()}
    late = index > pd.Timestamp("2024-12-31")
    rng = np.random.default_rng(99)
    for name, matrix in perturbed.items():
        matrix.loc[late] = rng.normal(size=matrix.loc[late].shape)
    again, _ = select_pool(perturbed, opens, universe, rows, total=2)

    assert baseline_selected.factor_id.tolist() == again.factor_id.tolist()
    assert baseline_selected.score.tolist() == again.score.tolist()


# ------------------------------------------------------------- screens

def test_redundancy_cap_keeps_only_one_of_two_identical_factors():
    _index, _columns, opens, universe = _fixture()
    forward = forward_returns(opens)
    values = {"TwinA": forward, "TwinB": forward.copy()}
    rows = _rows(("TwinA", "momentum"), ("TwinB", "volatility"))
    selected, rejected = select_pool(values, opens, universe, rows, total=2)
    assert len(selected) == 1
    dropped = rejected.set_index("factor_id").reason.to_dict()
    assert sorted(dropped.values()) == ["corr_cap"]


def test_coverage_floor_rejects_sparse_factor():
    index, columns, opens, universe = _fixture(n_names=60)
    forward = forward_returns(opens)
    sparse = forward.copy()
    mask = pd.DataFrame(np.random.default_rng(5).random(sparse.shape) < 0.5,
                        index=index, columns=columns)
    sparse = sparse.where(mask)
    values = {"Sparse": sparse, "Dense": forward}
    rows = _rows(("Sparse", "momentum"), ("Dense", "volatility"))
    selected, rejected = select_pool(values, opens, universe, rows, total=2)
    assert selected.factor_id.tolist() == ["Dense"]
    assert rejected.set_index("factor_id").reason.to_dict()["Sparse"] == "coverage"


def test_selection_is_deterministic():
    _index, _columns, opens, universe = _fixture()
    forward = forward_returns(opens)
    values = {f"F{number}": forward * (number + 1) for number in range(6)}
    rows = _rows(*[(f"F{number}", "alpha101") for number in range(6)])
    first, _ = select_pool(values, opens, universe, rows, total=3)
    second, _ = select_pool(values, opens, universe, rows, total=3)
    assert first.factor_id.tolist() == second.factor_id.tolist()


# ------------------------------------------------------------- calendar / input

def test_forward_return_uses_next_open_and_three_day_exit():
    index = pd.date_range("2024-01-01", periods=6, freq="D")
    opens = pd.DataFrame({"A": [100.0, 101.0, 102.0, 103.0, 104.0, 110.0]}, index=index)
    forward = forward_returns(opens, 3)
    assert forward.loc[index[0], "A"] == pytest.approx(104.0 / 101.0 - 1.0)
    assert forward.loc[index[1], "A"] == pytest.approx(110.0 / 102.0 - 1.0)
    assert forward.loc[index[2], "A"] != forward.loc[index[2], "A"]  # NaN


def test_windows_do_not_overlap_and_respect_the_cutoff():
    assert SIGN_WINDOW[1] < SELECT_WINDOW[0]
    assert SELECT_WINDOW[1] == pd.Timestamp("2024-12-31")


def test_candidate_universe_excludes_gp_and_baseline():
    frame = candidates()
    assert len(frame) > 0
    assert not frame.family.eq("gp").any()
    assert not frame.factor_id.isin(BASELINE).any()
    assert frame.factor_id.is_unique
