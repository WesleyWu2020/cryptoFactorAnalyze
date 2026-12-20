"""V3 search, export and 3-day ledger use the same daily minute-derived signals."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import SearchConfig, Stage
from Genetic_Algorithm.daily_intraday.expression import Node, history_days, required_fields, validate_tree
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.daily_intraday.features import PATH_FIELDS, stage_fields, search_terminals
from Genetic_Algorithm.evolution import _random_tree, _random_tree_raw, _semantic_valid, _structured_mutation, search
from Genetic_Algorithm.export import export_factor, verify_export_runtime
from Genetic_Algorithm.artifacts import read_verified_manifest
from Genetic_Algorithm.data import CLOSED_BAR_SIGNAL_ELIGIBILITY, load_stage
from Genetic_Algorithm.cost_fitness import evaluate_cost_window
from factor_common.loader import load_factor
from factor_common.value_engine import compute_factor
from factor_common.data_provider import DataProvider, INTRADAY_PATH_VERSION


def test_search_terminal_opt_in_and_required_feature_survives_mutation():
    baseline = SearchConfig(fitness_mode="all_costs_sharpe", semantic_generation=True, family_diversity=True)
    config = replace(baseline, intraday_daily_features=True, require_intraday_feature=True,
                     intraday_sampling_probability=.8)
    rng = np.random.default_rng(42)
    assert not (search_terminals(baseline) & PATH_FIELDS)
    with pytest.raises(ValueError, match="requires"):
        _semantic_valid(Node("rank", (Node("close"),)), config)
    for _ in range(100):
        tree = _random_tree(rng, config)
        _semantic_valid(tree, config)
        assert required_fields(tree) & PATH_FIELDS
        for kind in ("window", "field", "prune", "subtree"):
            mutated = _structured_mutation(tree, kind, rng, config)
            _semantic_valid(mutated, config)
            assert required_fields(mutated) & PATH_FIELDS
    assert set(stage_fields(config)) >= PATH_FIELDS
    with pytest.raises(ValueError, match="requires"):
        SearchConfig(require_intraday_feature=True)


def test_daily_window_metadata_signs_and_cache_export_parity(tmp_path):
    tree = Node("rank", (Node("rolling_mean", (Node("realized_vol_5m_daily"),), window=3),))
    assert history_days(tree) == 2
    dates = pd.date_range("2024-01-01", periods=8, name="date")
    frame = pd.DataFrame(np.arange(32).reshape(8, 4), index=dates, columns=list("ABCD"), dtype=float)
    eligible = frame.notna()
    eligible.iloc[4, 1] = False
    ctx = {"realized_vol_5m_daily": frame}
    cache = {}
    expected = evaluate_tree(tree, ctx, eligible, cache)
    pd.testing.assert_frame_equal(expected, evaluate_tree(tree, ctx, eligible, cache))
    exported = export_factor({"tree": tree}, tmp_path, direction=-1)
    manifest = read_verified_manifest(exported.manifest_path)
    assert manifest["gp_semantics_version"] == 3
    assert manifest["intraday_aggregation_version"] == INTRADAY_PATH_VERSION
    assert "factor_common/data_provider.py" in manifest["runtime_module_hashes"]
    verify_export_runtime(3, manifest["runtime_module_hashes"])
    corrupted = dict(manifest["runtime_module_hashes"], **{"factor_common/data_provider.py": "0" * 64})
    with pytest.raises(ValueError, match="mismatch"):
        verify_export_runtime(3, corrupted)
    pd.testing.assert_frame_equal(load_factor(exported.path).calc_factor({**ctx, "__eligible__": eligible}), expected)
    with pytest.raises(ValueError, match="degenerate"):
        validate_tree(Node("rolling_hit_rate", (Node("volume_concentration_5m_daily"),), window=3), SearchConfig())
    from Genetic_Algorithm.expression import Node as OldNode
    from Genetic_Algorithm.evaluator import evaluate_tree as old_evaluate
    old = OldNode("rank", (OldNode("close"),))
    pd.testing.assert_frame_equal(old_evaluate(old, {"close": frame}, eligible), evaluate_tree(old, {"close": frame}, eligible))


def test_stage_to_search_export_and_three_day_accounting(gp_h5, tmp_path):
    root = gp_h5.parent / "crypto_quant_5m"
    days = pd.date_range("2024-01-01", "2024-01-12")
    for number in range(29):
        pieces = []
        for day_number, day in enumerate(days):
            grid = pd.date_range(day, periods=288, freq="5min").as_unit("ns")
            r = .0001 + (.0002 + number * .00002) * np.sin(np.arange(288) * .3 + day_number)
            close = 100 * np.exp(np.cumsum(r))
            op = np.r_[100., close[:-1]]
            q = close * (1 + np.arange(288) / 288)
            pieces.append(pd.DataFrame(dict(date=grid, close_time=grid + pd.Timedelta(minutes=5, milliseconds=-1),
                open=op, close=close, high=np.maximum(op, close) * 1.01, low=np.minimum(op, close) * .99,
                volume=q / close, quote_volume=q, trade_count=10,
                taker_buy_quote_volume=q * (.5 + .1 * np.sin(np.arange(288) * .3)))))
        path = root / "klines" / f"S{number:02d}USDT" / "2024-01.parquet"
        path.parent.mkdir(parents=True)
        pd.concat(pieces).to_parquet(path, index=False)
    stage = Stage("validation", "2024-01-01", "2024-01-12")
    config = SearchConfig(intraday_daily_features=True, require_intraday_feature=True,
                          semantic_generation=True, population=4, generations=2, max_history=1,
                          evaluate_candidate=lambda *args: (1., 1., 1.))
    fields = stage_fields(config)
    data = load_stage(gp_h5, stage, 0, fields, include_accounting=True, bounded_intraday=True,
                      signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
    assert data.audit["intraday_daily"]["required_bars_per_day"] == 288
    # A small synthetic population checks formation/evaluation without pretending
    # a 12-day subset is the repository's fixed 2024 training stage.
    def score(tree, ctx, labels, cfg):
        return {"score": (1., 1., 1.), "direction": 1,
                "values": evaluate_tree(tree, ctx["features"], ctx["eligible"])}
    result = search({"features": data.features, "eligible": data.eligible, "opens": data.opens},
                    replace(config, evaluate_candidate=score))
    assert result.candidates
    assert all(required_fields(candidate.tree) & PATH_FIELDS for candidate in result.candidates)
    tree = Node("rank", (Node("realized_vol_5m_daily"),))
    exported = export_factor({"tree": tree}, tmp_path / "exports", direction=1)
    computed, _ = compute_factor(load_factor(exported.path), DataProvider(gp_h5, as_of=stage.end), start=stage.start, end=stage.end)
    expected = evaluate_tree(tree, data.features, data.eligible)
    pd.testing.assert_frame_equal(computed, expected)
    truncated, _ = compute_factor(load_factor(exported.path), DataProvider(gp_h5, as_of="2024-01-08"),
                                  start=stage.start, end="2024-01-08")
    pd.testing.assert_frame_equal(computed.loc[truncated.index, truncated.columns], truncated)
    shorter = load_stage(gp_h5, replace(stage, end=pd.Timestamp("2024-01-08")), 0, fields,
                         bounded_intraday=True, signal_eligibility=CLOSED_BAR_SIGNAL_ELIGIBILITY)
    short_values = evaluate_tree(tree, shorter.features, shorter.eligible)
    pd.testing.assert_frame_equal(expected.loc[:shorter.stage.end], short_values, check_exact=True)
    accounting = SearchConfig(fitness_mode="all_costs_sharpe", hold_days=3, n_groups=5)
    _, returns, positions = evaluate_cost_window(expected, data, accounting, 1,
                                                 stage.start, stage.end, include_positions=True)
    assert returns.index.freq is None or returns.index.freq == "D"
    assert len(returns) > 0
    assert (positions.iloc[-1] == 0).all()


def test_daily_search_loads_minute_fields_needed_by_a_future_mixed_reference_library(monkeypatch):
    from Genetic_Algorithm import incremental
    tree = Node("realized_vol_5m_daily")
    monkeypatch.setattr(incremental, "_gp_factor_library", lambda: [("reference", tree, 1, {})])
    config = SearchConfig(fitness_mode="all_costs_sharpe", reference_factor="GP_Factor")
    assert "realized_vol_5m_daily" in stage_fields(config)
    assert not (search_terminals(config) & PATH_FIELDS)


def test_intraday_sampling_bias_and_disabled_compatibility():
    rng = np.random.default_rng(49)
    config = SearchConfig(intraday_daily_features=True, intraday_sampling_probability=.8)
    # At the depth boundary this measures terminal proposals, without semantic
    # rejection or family requirements distorting the configured probability.
    draws = [_random_tree_raw(rng, config, depth=config.max_depth).op for _ in range(4000)]
    fraction = sum(field in PATH_FIELDS for field in draws) / len(draws)
    assert .77 < fraction < .83
    assert set(draws) >= PATH_FIELDS
    baseline = SearchConfig()
    default_rng = np.random.default_rng(7)
    zero_rng = np.random.default_rng(7)
    for _ in range(100):
        assert _random_tree_raw(default_rng, baseline) == _random_tree_raw(
            zero_rng, replace(baseline, intraday_sampling_probability=0.0))
    for probability in (-.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="intraday_sampling_probability"):
            SearchConfig(intraday_daily_features=True, intraday_sampling_probability=probability)
    with pytest.raises(ValueError, match="requires"):
        SearchConfig(intraday_sampling_probability=.8)


@pytest.mark.parametrize("op", ["rolling_mean_available", "rolling_std_available", "rolling_min_available",
                              "rolling_max_available", "rolling_median_available", "rolling_skew_available"])
def test_available_windows_calendar_gap_limits_cutoff_and_export(tmp_path, op):
    from Genetic_Algorithm.daily_intraday import operators
    dates = pd.date_range("2024-01-01", periods=100, name="date")
    frame = pd.DataFrame(np.sin(np.arange(100) / 4) + np.arange(100) / 100, index=dates, columns=["A"])
    frame.iloc[45] = np.nan
    tree = Node(op, (Node("volume_return_corr_5m_daily_v3"),), window=40)
    context = {"volume_return_corr_5m_daily_v3": frame}
    eligible = pd.DataFrame(True, index=dates, columns=frame.columns)
    result = evaluate_tree(tree, context, eligible)
    assert result.iloc[:39].isna().all().all()  # actual calendar warmup
    assert result.iloc[45].isna().all()  # no carrying yesterday's signal
    assert result.iloc[46].notna().all()  # one missing day does not erase a month
    truncated = evaluate_tree(tree, {k: v.iloc[:70] for k, v in context.items()}, eligible.iloc[:70])
    pd.testing.assert_frame_equal(result.iloc[:70], truncated)
    context["volume_return_corr_5m_daily_v3"] = frame.copy()
    context["volume_return_corr_5m_daily_v3"].iloc[46] = np.nan
    burst = evaluate_tree(tree, context, eligible)
    assert burst.iloc[47:85].isna().all().all()  # consecutive gap explicitly blocks window
    assert burst.iloc[85].notna().all()
    exported = export_factor({"tree": tree}, tmp_path / op, direction=-1)
    module = load_factor(exported.path)
    pd.testing.assert_frame_equal(module.calc_factor({**context, "__eligible__": eligible}), burst)
    manifest = read_verified_manifest(exported.manifest_path)
    assert manifest["gp_semantics_version"] == 4
    assert "Genetic_Algorithm/daily_intraday/operators.py" in manifest["runtime_module_hashes"]
    # Historical strict operator still loses every window containing the gap.
    assert operators.rolling_mean(frame, 40).iloc[46].isna().all()


def test_v3_terminals_operators_sampling_and_stage_fields_opt_in():
    from Genetic_Algorithm.daily_intraday.features import configured_path_fields
    from Genetic_Algorithm.daily_intraday.operators import AVAILABLE_OPERATORS
    from factor_common.data_provider import INTRADAY_PATH_FIELDS_V3
    cfg = SearchConfig(intraday_daily_features=True, require_intraday_feature=True,
                       intraday_aggregation_version="closed_utc_activity_v3", intraday_tolerant_operators=True,
                       semantic_generation=True)
    assert configured_path_fields(cfg) == frozenset(INTRADAY_PATH_FIELDS_V3)
    assert not (search_terminals(cfg) & PATH_FIELDS)
    assert set(stage_fields(cfg)) >= set(INTRADAY_PATH_FIELDS_V3)
    rng = np.random.default_rng(49)
    trees = [_random_tree(rng, cfg) for _ in range(200)]
    def ops(tree):
        return {tree.op} | set().union(*(ops(c) for c in tree.children))
    assert set().union(*(ops(t) for t in trees)) & AVAILABLE_OPERATORS.keys()
    assert all(required_fields(t) & set(INTRADAY_PATH_FIELDS_V3) for t in trees)
    with pytest.raises(ValueError, match="disabled"):
        _semantic_valid(Node("rolling_mean_available", (Node("close"),), window=20), SearchConfig())


@pytest.mark.parametrize("version", [3, 4])
def test_all_extended_exports_pin_operator_dependency(version):
    from Genetic_Algorithm.export import _runtime_hashes_for_semantics
    assert "Genetic_Algorithm/daily_intraday/operators.py" in _runtime_hashes_for_semantics(version)


def test_available_operator_on_daily_terminal_exports_correct_frequency(tmp_path):
    tree = Node("rolling_mean_available", (Node("close"),), window=10)
    exported = export_factor({"tree": tree}, tmp_path / "daily_available", direction=1)
    manifest = read_verified_manifest(exported.manifest_path)
    assert manifest["gp_semantics_version"] == 4
    assert manifest["input_frequency"] == "daily"
    assert manifest["intraday_aggregation_version"] == []
    assert manifest["available_window_policy"]["minimum_fraction"] == .9
