"""Closed five-minute paths aggregate to causal daily feature panels."""
import json

import numpy as np
import pandas as pd
import pytest

from factor_common.data_provider import DataProvider, INTRADAY_PATH_FIELDS


def test_intraday_paths_reload_without_creating_disk_cache(h5_fixture, tmp_path):
    root = tmp_path / "5m"
    write_full_days(root)
    kwargs = dict(start="2024-01-03", end="2024-01-04")
    field = "realized_vol_5m_daily"
    expected = DataProvider(h5_fixture, intraday_dir=root).get_single_data(field, **kwargs)
    assert expected["AUSDT"].notna().all()
    actual = DataProvider(h5_fixture, intraday_dir=root).get_single_data(field, **kwargs)
    pd.testing.assert_frame_equal(actual, expected)
    assert not (root.parent / f".cache_{root.name}").exists()


def write_full_days(root, days=("2024-01-03", "2024-01-04"), symbol="AUSDT"):
    rows = []
    for day in days:
        i = np.arange(288)
        r = .001 * np.sin(i * .31) + .0001
        c = 100 * np.exp(np.cumsum(r))
        o = np.r_[100., c[:-1]]
        v = 1 + i / 288
        q = c * v
        flow = .3 * np.sin(i * .31)
        # Match the nanosecond timestamps stored by the intraday pipeline.
        grid = pd.date_range(day, periods=288, freq="5min").as_unit("ns")
        rows.append(pd.DataFrame(dict(date=grid, symbol=symbol, open=o, close=c,
            high=np.maximum(o, c) * 1.01, low=np.minimum(o, c) * .99,
            volume=v, quote_volume=q, trade_count=10,
            taker_buy_quote_volume=q * (1 + flow) / 2,
            close_time=grid + pd.Timedelta(minutes=5, milliseconds=-1))))
    bars = pd.concat(rows, ignore_index=True)
    path = root / "klines" / symbol / "2024-01.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(path, index=False)
    return path


def test_daily_statistics_and_one_read_for_all_fields(h5_fixture, tmp_path, monkeypatch):
    root = tmp_path / "5m"
    write_full_days(root)
    dp = DataProvider(h5_fixture, intraday_dir=root)
    original = pd.read_parquet
    reads = []
    def read(*args, **kwargs):
        reads.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", read)
    outputs = {name: dp.get_single_data(name, start="2024-01-03", end="2024-01-04") for name in INTRADAY_PATH_FIELDS}
    assert len(reads) == 1
    r = .001 * np.sin(np.arange(288) * .31) + .0001
    assert outputs["realized_vol_5m_daily"].loc["2024-01-03", "AUSDT"] == pytest.approx(np.linalg.norm(r))
    assert outputs["downside_share_5m_daily"].loc["2024-01-03", "AUSDT"] == pytest.approx(np.sum(r[r < 0] ** 2) / np.sum(r ** 2))
    assert outputs["flow_price_corr_5m_daily"].loc["2024-01-03", "AUSDT"] == pytest.approx(1.)
    bars = original(root / "klines/AUSDT/2024-01.parquet").iloc[:288]
    q, v, buy = (bars[name].to_numpy() for name in ("quote_volume", "volume", "taker_buy_quote_volume"))
    flow = 2 * buy / q - 1
    large = q >= np.quantile(q, .75)
    manual = {
        "return_autocorr_5m_daily": np.corrcoef(r[:-1], r[1:])[0, 1],
        "large_volume_flow_5m_daily": 2 * buy[large].sum() / q[large].sum()
            - 2 * buy[~large].sum() / q[~large].sum(),
        "close_vwap_gap_5m_daily": bars.close.iloc[-1] / (q.sum() / v.sum()) - 1,
        "volume_return_corr_5m_daily": np.corrcoef(np.abs(r), q)[0, 1],
        "late_variance_share_5m_daily": np.sum(r[-12:] ** 2) / np.sum(r ** 2),
        "lag_flow_return_corr_5m_daily": np.corrcoef(flow[:-1], r[1:])[0, 1],
    }
    for field, expected in manual.items():
        assert outputs[field].loc["2024-01-03", "AUSDT"] == pytest.approx(expected)
    for field, frame in outputs.items():
        assert frame.index.equals(pd.date_range("2024-01-03", "2024-01-04", name="date"))
        assert frame["BUSDT"].isna().all()  # absent coin/day never becomes zero
        assert frame["AUSDT"].notna().all(), field
    assert -1 <= outputs["path_efficiency_5m_daily"].iloc[0, 0] <= 1
    assert 1 / 288 <= outputs["volume_concentration_5m_daily"].iloc[0, 0] <= 1


@pytest.mark.parametrize("fault", ["missing", "offgrid", "unfinished", "nonfinite", "placeholder", "taker", "vwap"])
def test_bad_symbol_days_stay_nan(h5_fixture, tmp_path, fault):
    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    if fault == "missing":
        bars = bars.drop(index=0)
    elif fault == "offgrid":
        bars.loc[0, "date"] += pd.Timedelta(seconds=1)
    elif fault == "unfinished":
        bars.loc[0, "close_time"] += pd.Timedelta(seconds=1)
    elif fault == "nonfinite":
        bars.loc[0, "close"] = np.nan
    elif fault == "placeholder":
        bars.loc[0, "volume"] = 0
    elif fault == "taker":
        bars.loc[0, "taker_buy_quote_volume"] = bars.loc[0, "quote_volume"] * 2
    elif fault == "vwap":
        bars.loc[0, "quote_volume"] *= 2
    bars.to_parquet(path, index=False)
    dp = DataProvider(h5_fixture, intraday_dir=root)
    for name in INTRADAY_PATH_FIELDS:
        frame = dp.get_single_data(name, start="2024-01-03", end="2024-01-04")
        assert pd.isna(frame.loc["2024-01-03", "AUSDT"]), (fault, name)
        assert pd.notna(frame.loc["2024-01-04", "AUSDT"])


def test_exclusion_and_cutoff_invariance(h5_fixture, tmp_path):
    root = tmp_path / "5m"
    write_full_days(root)
    full = DataProvider(h5_fixture, intraday_dir=root)
    prefix = DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-03")
    for name in INTRADAY_PATH_FIELDS:
        a = full.get_single_data(name, start="2024-01-03", end="2024-01-04")
        b = prefix.get_single_data(name, start="2024-01-03", end="2024-01-04")
        pd.testing.assert_frame_equal(a.loc[b.index, b.columns], b)
    (root / "quality_exclusions.json").write_text(json.dumps([{"symbol": "AUSDT", "date": "2024-01-03"}]))
    # Reusing the provider must invalidate its old daily cache after source changes.
    for name in INTRADAY_PATH_FIELDS:
        assert pd.isna(full.get_single_data(name, start="2024-01-03", end="2024-01-04").iloc[0, 0])


def test_flat_day_undefined_ratios_and_duplicate_rejection(h5_fixture, tmp_path):
    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    bars.loc[:, ["open", "close"]] = 100.
    bars["high"], bars["low"] = 101., 99.
    bars["quote_volume"] = 100 * bars.volume
    bars["taker_buy_quote_volume"] = bars.quote_volume / 2
    bars.to_parquet(path, index=False)
    dp = DataProvider(h5_fixture, intraday_dir=root)
    assert dp.get_single_data("realized_vol_5m_daily", start="2024-01-03", end="2024-01-04").iloc[0, 0] == 0
    for name in ("downside_share_5m_daily", "path_efficiency_5m_daily", "flow_price_corr_5m_daily",
                 "return_autocorr_5m_daily", "volume_return_corr_5m_daily",
                 "late_variance_share_5m_daily", "lag_flow_return_corr_5m_daily"):
        assert dp.get_single_data(name, start="2024-01-03", end="2024-01-04")["AUSDT"].isna().all()
    pd.concat([bars, bars.iloc[:1]]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        dp.get_single_data("realized_vol_5m_daily", start="2024-01-03", end="2024-01-04")


def test_constant_volume_has_no_large_volume_contrast(h5_fixture, tmp_path):
    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    bars["quote_volume"] = 100.
    bars["volume"] = 100. / bars.close
    bars["taker_buy_quote_volume"] = 50.
    bars.to_parquet(path, index=False)
    dp = DataProvider(h5_fixture, intraday_dir=root)
    for field in ("large_volume_flow_5m_daily", "volume_return_corr_5m_daily", "lag_flow_return_corr_5m_daily"):
        assert dp.get_single_data(field, start="2024-01-03", end="2024-01-04")["AUSDT"].isna().all()


def test_v3_idle_bars_preserve_price_volume_and_mask_flow_pairs(h5_fixture, tmp_path):
    from factor_common.data_provider import INTRADAY_PATH_FIELDS_V3
    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    idle = list(range(76, 79))
    for i in idle:
        bars.loc[i, ["open", "high", "low", "close"]] = bars.loc[i, "open"]
    bars.loc[idle, ["volume", "quote_volume", "trade_count", "taker_buy_quote_volume"]] = 0
    bars.to_parquet(path, index=False)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    for old, new in zip(INTRADAY_PATH_FIELDS, INTRADAY_PATH_FIELDS_V3):
        assert pd.isna(provider.get_single_data(old, start="2024-01-03", end="2024-01-03").iloc[0, 0])
        assert pd.notna(provider.get_single_data(new, start="2024-01-03", end="2024-01-03").iloc[0, 0])
    block = bars.iloc[:288]
    returns = np.log(block.close.to_numpy() / np.r_[block.open.iloc[0], block.close.to_numpy()[:-1]])
    expected = np.corrcoef(np.abs(returns), block.quote_volume)[0, 1]
    actual = provider.get_single_data("volume_return_corr_5m_daily_v3", start="2024-01-03", end="2024-01-03").iloc[0, 0]
    assert actual == pytest.approx(expected)
    prefix = DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-03")
    for field in INTRADAY_PATH_FIELDS_V3:
        full = provider.get_single_data(field, start="2024-01-03", end="2024-01-04")
        cut = prefix.get_single_data(field, start="2024-01-03", end="2024-01-03")
        pd.testing.assert_frame_equal(full.reindex_like(cut), cut)


@pytest.mark.parametrize("fault", ["missing", "mixed_activity", "idle_price", "negative", "offgrid", "unfinished", "nonfinite"])
def test_v3_invalid_data_still_rejected(h5_fixture, tmp_path, fault):
    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    if fault == "missing":
        bars = bars.drop(index=0)
    elif fault == "mixed_activity":
        bars.loc[0, "volume"] = 0
    elif fault == "idle_price":
        bars.loc[0, ["volume", "quote_volume", "trade_count", "taker_buy_quote_volume"]] = 0
    elif fault == "negative":
        bars.loc[0, "quote_volume"] = -1
    elif fault == "offgrid":
        bars.loc[0, "date"] += pd.Timedelta(seconds=1)
    elif fault == "unfinished":
        bars.loc[0, "close_time"] += pd.Timedelta(seconds=1)
    else:
        bars.loc[0, "close"] = np.nan
    bars.to_parquet(path, index=False)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    assert pd.isna(provider.get_single_data("realized_vol_5m_daily_v3", start="2024-01-03", end="2024-01-03").iloc[0, 0])


def test_v3_feature_specific_support_and_legacy_positive_day_parity(h5_fixture, tmp_path):
    root = tmp_path / "5m"
    path = write_full_days(root)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    for old in INTRADAY_PATH_FIELDS:
        pd.testing.assert_frame_equal(
            provider.get_single_data(old, start="2024-01-03", end="2024-01-04"),
            provider.get_single_data(old + "_v3", start="2024-01-03", end="2024-01-04"),
            rtol=1e-12, atol=1e-12)
    bars = pd.read_parquet(path)
    bars.loc[:39, ["volume", "quote_volume", "trade_count", "taker_buy_quote_volume"]] = 0
    for i in range(40):
        bars.loc[i, ["open", "high", "low", "close"]] = bars.loc[i, "open"]
    bars.to_parquet(path, index=False)
    assert provider.get_single_data("realized_vol_5m_daily_v3", start="2024-01-03", end="2024-01-03").notna().iloc[0, 0]
    assert provider.get_single_data("volume_return_corr_5m_daily_v3", start="2024-01-03", end="2024-01-03").notna().iloc[0, 0]
    assert pd.isna(provider.get_single_data("flow_price_corr_5m_daily_v3", start="2024-01-03", end="2024-01-03").iloc[0, 0])


def test_v5_realized_moments_formulas_and_cutoff(h5_fixture, tmp_path):
    from factor_common.data_provider import INTRADAY_MOMENT_FIELDS

    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path).iloc[:288]
    close = bars.close.to_numpy()
    returns = np.log(close / np.r_[bars.open.iloc[0], close[:-1]])
    variance = np.sum(returns ** 2)
    bipower = np.pi / 2 * 288 / 287 * np.sum(np.abs(returns[1:] * returns[:-1]))
    expected = {
        "bipower_variation_5m_daily_v5": bipower,
        "jump_variation_share_5m_daily_v5": max(variance - bipower, 0) / variance,
        "realized_quarticity_5m_daily_v5": 288 / 3 * np.sum(returns ** 4),
    }
    assert set(INTRADAY_MOMENT_FIELDS) == set(expected)
    full = DataProvider(h5_fixture, intraday_dir=root)
    cut = DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-03")
    for field, value in expected.items():
        actual = full.get_single_data(field, start="2024-01-03", end="2024-01-04")
        assert actual.loc["2024-01-03", "AUSDT"] == pytest.approx(value, rel=1e-11)
        prefix = cut.get_single_data(field, start="2024-01-03", end="2024-01-04")
        pd.testing.assert_frame_equal(actual.reindex_like(prefix), prefix)
    # Change the later day on disk, then rebuild a new provider; prefix values
    # and their NaN masks must stay identical rather than slicing a prior result.
    bars = pd.read_parquet(path)
    bars.loc[288:, "close"] = np.nan
    bars.to_parquet(path, index=False)
    mutated = DataProvider(h5_fixture, intraday_dir=root)
    for field in expected:
        actual = mutated.get_single_data(field, start="2024-01-03", end="2024-01-04")
        prefix = cut.get_single_data(field, start="2024-01-03", end="2024-01-03")
        pd.testing.assert_frame_equal(actual.reindex_like(prefix), prefix)
        assert pd.isna(actual.loc["2024-01-04", "AUSDT"])


def test_v5_flat_missing_and_invalid_days(h5_fixture, tmp_path):
    from factor_common.data_provider import INTRADAY_MOMENT_FIELDS

    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    bars.loc[:287, ["open", "close"]] = 100.
    bars.loc[:287, "high"], bars.loc[:287, "low"] = 101., 99.
    bars.loc[:287, "quote_volume"] = 100 * bars.loc[:287, "volume"]
    bars.loc[:287, "taker_buy_quote_volume"] = bars.loc[:287, "quote_volume"] / 2
    bars = bars.drop(index=300)
    bars.to_parquet(path, index=False)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    outputs = {field: provider.get_single_data(field, start="2024-01-03", end="2024-01-04")
               for field in INTRADAY_MOMENT_FIELDS}
    assert outputs["bipower_variation_5m_daily_v5"].loc["2024-01-03", "AUSDT"] == 0
    assert outputs["realized_quarticity_5m_daily_v5"].loc["2024-01-03", "AUSDT"] == 0
    assert pd.isna(outputs["jump_variation_share_5m_daily_v5"].loc["2024-01-03", "AUSDT"])
    assert all(pd.isna(value.loc["2024-01-04", "AUSDT"]) for value in outputs.values())


def test_v5_opt_in_search_stage_and_export(h5_fixture, tmp_path):
    from Genetic_Algorithm.config import SearchConfig, Stage
    from Genetic_Algorithm.data import load_stage
    from Genetic_Algorithm.daily_intraday.expression import Node, expression_value_domain, validate_tree
    from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
    from Genetic_Algorithm.daily_intraday.features import search_terminals
    from Genetic_Algorithm.export import export_factor
    from Genetic_Algorithm.artifacts import read_verified_manifest
    from factor_common.data_provider import INTRADAY_MOMENT_FIELDS, INTRADAY_MOMENT_VERSION
    from factor_common.loader import load_factor
    from factor_common.value_engine import compute_factor

    root = tmp_path / "crypto_quant_5m"
    write_full_days(root)
    config = SearchConfig(intraday_daily_features=True, intraday_aggregation_version=INTRADAY_MOMENT_VERSION)
    assert set(INTRADAY_MOMENT_FIELDS) <= search_terminals(config)
    assert not (set(INTRADAY_MOMENT_FIELDS) & search_terminals(SearchConfig(intraday_daily_features=True)))
    for field in INTRADAY_MOMENT_FIELDS:
        validate_tree(Node(field), config)
        assert expression_value_domain(Node(field)) == "nonnegative"
    stage = load_stage(h5_fixture, Stage("validation", "2024-01-03", "2024-01-04"), 0,
                       (*INTRADAY_MOMENT_FIELDS, "realized_vol_5m_daily_v3"), bounded_intraday=True)
    assert stage.features[INTRADAY_MOMENT_FIELDS[0]].loc["2024-01-03", "AUSDT"] > 0
    tree = Node("rank", (Node(INTRADAY_MOMENT_FIELDS[0]),))
    result = export_factor({"tree": tree}, tmp_path / "export", direction=1)
    manifest = read_verified_manifest(result.manifest_path)
    assert manifest["gp_semantics_version"] == 6
    assert manifest["intraday_aggregation_version"] == INTRADAY_MOMENT_VERSION
    expected = evaluate_tree(tree, stage.features, stage.eligible)
    spec = load_factor(result.path)
    actual = spec.calc_factor({**stage.features, "__eligible__": stage.eligible})
    pd.testing.assert_frame_equal(actual, expected)
    computed, _ = compute_factor(spec, DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-04"),
                                 start="2024-01-03", end="2024-01-04")
    prefix, _ = compute_factor(spec, DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-03"),
                               start="2024-01-03", end="2024-01-03")
    pd.testing.assert_frame_equal(computed, expected)
    pd.testing.assert_frame_equal(computed.reindex_like(prefix), prefix)


def test_v5_idle_bar_and_exclusion_policy(h5_fixture, tmp_path):
    from factor_common.data_provider import INTRADAY_MOMENT_FIELDS

    root = tmp_path / "5m"
    path = write_full_days(root)
    bars = pd.read_parquet(path)
    bars.loc[30, ["open", "high", "low", "close"]] = bars.loc[30, "open"]
    bars.loc[30, ["volume", "quote_volume", "trade_count", "taker_buy_quote_volume"]] = 0
    bars.to_parquet(path, index=False)
    provider = DataProvider(h5_fixture, intraday_dir=root)
    for field in INTRADAY_MOMENT_FIELDS:
        assert pd.notna(provider.get_single_data(field, start="2024-01-03", end="2024-01-03").loc["2024-01-03", "AUSDT"])
    (root / "quality_exclusions.json").write_text(json.dumps([{"symbol": "AUSDT", "date": "2024-01-03"}]))
    for field in INTRADAY_MOMENT_FIELDS:
        assert pd.isna(provider.get_single_data(field, start="2024-01-03", end="2024-01-03").loc["2024-01-03", "AUSDT"])
