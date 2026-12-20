"""External daily CMC100 fields: provider reads, opt-in search, exports."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.config import STAGES, SearchConfig
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.expression import Node
from Genetic_Algorithm.daily_intraday.features import (
    ALL_EXTERNAL_FIELDS,
    FEATURE_FAMILIES,
    search_terminals,
    stage_fields,
)
from Genetic_Algorithm.export import export_factor, verify_export_runtime
from factor_common.data_provider import (
    EXTERNAL_DAILY_FIELDS,
    EXTERNAL_DAILY_VERSION,
    DataProvider,
)
from factor_common.loader import _SUPPORTED_FIELDS, load_factor


def _write_external_panel(gp_h5, field="oi_chg_1d", *, symbols=None, dates=None,
                          values=None):
    symbols = list(symbols or [f"S{i:02d}USDT" for i in range(30)])
    dates = pd.DatetimeIndex(dates or pd.date_range("2023-12-01", "2024-02-15"))
    rng = np.random.default_rng(7)
    values = (np.arange(len(dates))[:, None] * 0.01 + np.arange(len(symbols))[None, :] * 0.001
              if values is None else values)
    values = np.asarray(values, dtype="float64")
    # Deliberate missing cells must stay NaN and never be imputed to zero.
    values[33, 3] = np.nan
    values[38, 10] = np.nan
    frame = pd.DataFrame(values, index=dates, columns=symbols)
    directory = gp_h5.parent / "external_daily_cmc100"
    directory.mkdir(exist_ok=True)
    frame.to_parquet(directory / f"{field}.parquet")
    return frame


def test_external_provider_reads_parquet_cutoff_and_missing_cells(gp_h5):
    written = _write_external_panel(gp_h5)
    provider = DataProvider(gp_h5)
    assert "oi_chg_1d" in provider.list_datas()
    panel = provider.get_single_data("oi_chg_1d", start="2024-01-01", end="2024-01-10")
    expected = written.reindex(pd.date_range("2024-01-01", "2024-01-10"), columns=panel.columns)
    expected.index.name = "date"
    pd.testing.assert_frame_equal(panel, expected)
    assert panel.isna().to_numpy().sum() == 2

    cutoff = "2024-01-05"
    bounded = DataProvider(gp_h5, as_of=cutoff)
    truncated = bounded.get_single_data(
        "oi_chg_1d", start="2023-12-01", end="2024-01-10")
    assert bounded._external_daily_cache["oi_chg_1d"].index.max() == pd.Timestamp(cutoff)
    assert truncated.index.max() == pd.Timestamp(cutoff)
    assert (truncated.index <= pd.Timestamp(cutoff)).all()
    full = DataProvider(gp_h5).get_single_data("oi_chg_1d", start="2023-12-01", end=cutoff)
    pd.testing.assert_frame_equal(truncated, full[truncated.columns])


def test_external_provider_without_directory_keeps_legacy_surface(gp_h5):
    provider = DataProvider(gp_h5)
    assert not (set(provider.list_datas()) & set(EXTERNAL_DAILY_FIELDS))
    with pytest.raises(FileNotFoundError, match="build_cmc100_external_daily"):
        provider.get_single_data("oi_chg_1d", start="2024-01-01", end="2024-01-10")


def test_external_field_search_config_opt_in_and_whitelist_validated():
    baseline = SearchConfig()
    assert not (search_terminals(baseline) & ALL_EXTERNAL_FIELDS)
    assert not (set(stage_fields(baseline)) & ALL_EXTERNAL_FIELDS)
    with pytest.raises(ValueError, match="require"):
        SearchConfig(intraday_tolerant_operators=True)

    config = SearchConfig(external_daily_features=True, intraday_tolerant_operators=True,
                          search_space="daily",
                          terminal_whitelist=["oi_chg_1d", "bybit_funding_mean_1d"])
    assert ALL_EXTERNAL_FIELDS <= search_terminals(config)
    assert ALL_EXTERNAL_FIELDS <= set(stage_fields(config))
    assert "oi_chg_1d" in FEATURE_FAMILIES["external_binance_derivatives"]
    assert "bybit_funding_mean_1d" in FEATURE_FAMILIES["external_bybit_funding"]
    with pytest.raises(ValueError, match="terminal_whitelist"):
        SearchConfig(external_daily_features=True, search_space="daily",
                     terminal_whitelist=["not_a_field"])
    with pytest.raises(ValueError, match="terminal_whitelist"):
        SearchConfig(search_space="daily", terminal_whitelist=["oi_chg_1d"])
    with pytest.raises(TypeError, match="external_daily_features"):
        SearchConfig(external_daily_features="yes")


def test_external_evaluator_is_causal_at_cutoff_and_matches_export(tmp_path):
    index = pd.date_range("2024-01-01", "2024-02-15", name="date")
    columns = ["A", "B", "C"]
    rng = np.random.default_rng(11)
    raw = rng.normal(size=(len(index), len(columns)))
    raw[10, 1] = np.nan
    raw[25, 0] = np.nan
    panel = pd.DataFrame(raw, index=index, columns=columns)
    eligible = pd.DataFrame(True, index=index, columns=columns)
    tree = Node("rank", (Node("rolling_mean_available", (Node("oi_chg_1d"),), window=10),))
    full = evaluate_tree(tree, {"oi_chg_1d": panel}, eligible)
    cutoff = pd.Timestamp("2024-02-01")
    truncated = evaluate_tree(tree, {"oi_chg_1d": panel.loc[:cutoff]}, eligible.loc[:cutoff])
    pd.testing.assert_frame_equal(full.loc[:cutoff], truncated, check_exact=True)
    assert full.notna().any().any()

    exported = export_factor({"tree": Node("rank", (Node("oi_chg_1d"),))},
                             tmp_path / "exports", direction=1)
    manifest = read_verified_manifest(exported.manifest_path)
    assert manifest["gp_semantics_version"] == 7
    assert manifest["external_daily_version"] == EXTERNAL_DAILY_VERSION
    assert manifest["intraday_aggregation_version"] == []
    assert manifest["input_frequency"] == "daily"
    assert manifest["signal_frequency"] == "daily"
    verify_export_runtime(7, manifest["runtime_module_hashes"])
    corrupted = dict(manifest["runtime_module_hashes"],
                     **{"factor_common/data_provider.py": "0" * 64})
    with pytest.raises(ValueError, match="mismatch"):
        verify_export_runtime(7, corrupted)
    assert "oi_chg_1d" in _SUPPORTED_FIELDS
    factor = load_factor(exported.path)
    computed = factor.calc_factor({"oi_chg_1d": panel, "__eligible__": eligible})
    expected = evaluate_tree(Node("rank", (Node("oi_chg_1d"),)), {"oi_chg_1d": panel}, eligible)
    pd.testing.assert_frame_equal(computed, expected)


def test_external_daily_stage_aliases():
    assert EXTERNAL_DAILY_VERSION == "external_daily_cmc100_v2_repaired"
    assert ALL_EXTERNAL_FIELDS == frozenset(EXTERNAL_DAILY_FIELDS)
    assert len(EXTERNAL_DAILY_FIELDS) == 23
    # The frozen stage calendar is not changed by new external inputs.
    assert STAGES["train"].start == pd.Timestamp("2024-01-01")
    assert STAGES["validation"].end == pd.Timestamp("2025-12-31")
    assert STAGES["test"].start == pd.Timestamp("2026-01-01")
    assert STAGES["test"].end == pd.Timestamp("2026-09-01")
