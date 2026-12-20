from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.config import load_config
from Genetic_Algorithm.baselines import fixed_baselines
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import expression_hash, required_fields, history_days, validate_tree
from Genetic_Algorithm.daily_intraday.features import search_terminals, stage_fields, expression_families
from Genetic_Algorithm.export import export_factor, verify_export_runtime
from Genetic_Algorithm.evolution import _semantic_valid
from Genetic_Algorithm.incremental import neighboring_trees
from Genetic_Algorithm.pressure_response import research_bank
from factor_common.data_provider import INTRADAY_EVENT_FIELDS, INTRADAY_EVENT_VERSION
from factor_common.loader import load_factor
from test_frontier_decision_budget import cfg


def config(**changes):
    return replace(load_config('Genetic_Algorithm/configs/pressure_response_3d_study.json'), **changes)


def test_bank_is_opt_in_finite_and_parameter_neighborhood_is_frozen():
    standard = cfg()
    assert not set(INTRADAY_EVENT_FIELDS) & search_terminals(standard)
    c = config()
    assert len(fixed_baselines(c)) == 5
    assert len({expression_hash(t) for t in fixed_baselines(c)}) == 5
    assert set(INTRADAY_EVENT_FIELDS) <= set(stage_fields(c))
    for tree in research_bank().values():
        validate_tree(tree, c)
        _semantic_valid(tree, c)
        assert history_days(tree) == (20 if 'close' in required_fields(tree) else 19)
        assert sorted(t.window for t in neighboring_trees(tree, .2)) == [16, 24]
    with pytest.raises(ValueError, match='baseline-only'):
        replace(c, search_strategy='genetic')
    with pytest.raises(ValueError, match='baseline-only'):
        replace(c, intraday_aggregation_version='closed_utc_activity_v3')
    with pytest.raises(ValueError, match='unknown fixed'):
        replace(c, fixed_baseline_bank='unknown')
    from Genetic_Algorithm.daily_intraday.expression import Node
    with pytest.raises(ValueError, match='outside the frozen'):
        _semantic_valid(Node('close'), c)


def test_signal_export_loader_and_cutoff_have_identical_nan_masks(tmp_path):
    c = config()
    rng = np.random.default_rng(42001)
    dates = pd.date_range('2024-04-01', periods=40, name='date')
    columns = [f'ASSET{i}' for i in range(20)]
    frames = {f: pd.DataFrame(rng.normal(size=(40, 20)), index=dates, columns=columns)
              for f in stage_fields(c)}
    frames[INTRADAY_EVENT_FIELDS[0]] = np.tanh(frames[INTRADAY_EVENT_FIELDS[0]])
    frames[INTRADAY_EVENT_FIELDS[0]].iloc[12, 3] = np.nan
    eligible = pd.DataFrame(True, index=dates, columns=columns)
    eligible.iloc[18, 2] = False
    cutoff = dates[25]
    for tree in research_bank().values():
        full = evaluate_tree(tree, frames, eligible)
        short = evaluate_tree(tree, {k: v.loc[:cutoff] for k, v in frames.items()}, eligible.loc[:cutoff])
        pd.testing.assert_frame_equal(full.loc[:cutoff], short)
        exported = export_factor({'tree': tree}, tmp_path, direction=1)
        manifest = read_verified_manifest(exported.manifest_path)
        if required_fields(tree) & set(INTRADAY_EVENT_FIELDS):
            assert manifest['gp_semantics_version'] == 5
            assert manifest['intraday_aggregation_version'] == INTRADAY_EVENT_VERSION
            verify_export_runtime(5, manifest['runtime_module_hashes'])
            assert 'intraday_pressure_response' in expression_families(tree)
        actual = load_factor(exported.path).calc_factor({**frames, '__eligible__': eligible})
        pd.testing.assert_frame_equal(full, actual)
    interaction = evaluate_tree(research_bank()['interaction'], frames, eligible).rank(axis=1)
    response = evaluate_tree(research_bank()['response'], frames, eligible).rank(axis=1)
    assert ((interaction.iloc[20:] != response.iloc[20:]) & interaction.iloc[20:].notna()
            & response.iloc[20:].notna()).any(axis=None)
