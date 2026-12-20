"""Five-minute inputs retain the framework's daily UTC signal contract."""
import json
from pathlib import Path

import pandas as pd
import pytest

from factor_common.data_provider import DataProvider
from factor_common.loader import create_template, load_factor
from factor_common.manager import FactorManager
from factor_common.value_engine import compute_factor


FACTOR_PATH = Path(__file__).parents[2] / "factor_analyse/factor_mining/First_Hour_Momentum_Factor.py"


def test_intraday_raw_reloads_without_creating_disk_cache(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute")
    first = DataProvider(h5_fixture, intraday_dir=root)
    kwargs = dict(start="2024-01-03", end="2024-01-03", window_minutes=60)
    expected = first.get_intraday_data(["close"], **kwargs)
    assert expected["close"].loc["2024-01-03 00:55", "AUSDT"] == 102.
    assert first.get_intraday_data(["close"], **kwargs) is expected
    actual = DataProvider(h5_fixture, intraday_dir=root).get_intraday_data(["close"], **kwargs)
    pd.testing.assert_frame_equal(actual["close"], expected["close"])
    assert not (root.parent / f".cache_{root.name}").exists()


def write_bars(root, symbol="AUSDT", days=("2024-01-03",), *, missing=None):
    rows = []
    for day in days:
        for minute in range(0, 70, 5):
            stamp = pd.Timestamp(day) + pd.Timedelta(minutes=minute)
            if stamp == missing:
                continue
            rows.append({"date": stamp, "symbol": symbol, "open": 100.,
                         "close": 102. if minute == 55 else (999. if minute >= 60 else 100.),
                         "close_time": stamp + pd.Timedelta(minutes=5, milliseconds=-1)})
    frame = pd.DataFrame(rows)
    for month, piece in frame.groupby(frame.date.dt.strftime("%Y-%m")):
        path = root / "klines" / symbol / f"{month}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        piece.to_parquet(path, index=False)
    return root


def test_template_loads_five_minute_inputs_and_daily_output(tmp_path):
    path = create_template("first_hour", tmp_path, data_frequency="5m")
    spec = load_factor(path)
    assert spec.meta["level"] == "daily"
    assert spec.setting["data_frequency"] == "5m"
    assert spec.setting["intraday_window_minutes"] == 60
    with pytest.raises(FileExistsError):
        create_template("first_hour", tmp_path, data_frequency="5m")


def test_provider_utc_hour_boundaries_calendar_and_unfinished_bars(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute", missing=pd.Timestamp("2024-01-03 00:25"))
    path = root / "klines/AUSDT/2024-01.parquet"
    bars = pd.read_parquet(path)
    bars.loc[bars.date.eq(pd.Timestamp("2024-01-03 00:55")), "close_time"] = pd.Timestamp("2024-01-04")
    bars.to_parquet(path, index=False)
    dp = DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-03")
    ctx = dp.get_intraday_data(["open", "close"], start="2024-01-03", end="2024-01-04", window_minutes=60)
    assert len(ctx["open"]) == 12
    assert ctx["open"].index[-1] == pd.Timestamp("2024-01-03 00:55")
    assert pd.isna(ctx["open"].loc["2024-01-03 00:25", "AUSDT"])
    assert pd.isna(ctx["close"].loc["2024-01-03 00:55", "AUSDT"])
    assert ctx["close"]["BUSDT"].isna().all()
    assert "LUSDT" not in ctx["close"].columns  # membership decision is still in the future
    assert ctx["open"].index.tz is None
    assert not ctx["open"].index.has_duplicates


def test_provider_masks_quality_exclusion_on_utc_date(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute", days=("2024-01-03", "2024-01-04"))
    (root / "quality_exclusions.json").write_text(json.dumps([
        {"symbol": "AUSDT", "date": "2024-01-03", "reason": "unresolved_daily_mismatch"}
    ]))
    dp = DataProvider(h5_fixture, intraday_dir=root)
    ctx = dp.get_intraday_data(["close"], start="2024-01-03", end="2024-01-04", window_minutes=60)
    assert ctx["close"].loc["2024-01-03", "AUSDT"].isna().all()
    assert ctx["close"].loc["2024-01-04 00:55", "AUSDT"] == 102.


def test_first_hour_uses_exact_twelve_bars_without_shifting_date(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute", days=("2024-01-02", "2024-01-03", "2024-01-04"),
                      missing=pd.Timestamp("2024-01-03 00:25"))
    dp = DataProvider(h5_fixture, intraday_dir=root)
    values, diag = compute_factor(load_factor(FACTOR_PATH), dp, start="2024-01-02", end="2024-01-04")
    assert values.loc["2024-01-02", "AUSDT"] == pytest.approx(.02)
    assert pd.isna(values.loc["2024-01-03", "AUSDT"])
    assert values.loc["2024-01-04", "AUSDT"] == pytest.approx(.02)
    assert values.index.equals(pd.date_range("2024-01-02", "2024-01-04", name="date"))
    assert diag["valid_count"] == 2


def test_first_hour_membership_effective_date_and_cutoff(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute", symbol="GUSDT", days=("2024-01-06", "2024-01-07", "2024-01-08"))
    spec = load_factor(FACTOR_PATH)
    full, _ = compute_factor(spec, DataProvider(h5_fixture, intraday_dir=root), start="2024-01-06", end="2024-01-08")
    prefix, _ = compute_factor(spec, DataProvider(h5_fixture, intraday_dir=root, as_of="2024-01-07"), start="2024-01-06", end="2024-01-07")
    assert pd.isna(full.loc["2024-01-06", "GUSDT"])
    assert full.loc["2024-01-07", "GUSDT"] == pytest.approx(.02)
    pd.testing.assert_frame_equal(full.loc[:"2024-01-07", prefix.columns], prefix)


def test_manager_cache_reloads_changed_parquet_and_exclusions(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute", days=("2024-01-03", "2024-01-04"))
    manager = FactorManager(h5_path=h5_fixture, intraday_dir=root,
                            base_dir=tmp_path / "values", reports_dir=tmp_path / "reports")
    params = {"start": "2024-01-03", "end": "2024-01-04", "n_groups": 3, "include_funding": False}
    first = manager.evaluate(FACTOR_PATH, params=params, plot=False)
    assert first["diagnostics"]["validation"]["cutoff"]["status"] == "verified"
    assert first["factor_value"].loc["2024-01-03", "AUSDT"] == pytest.approx(.02)
    path = root / "klines/AUSDT/2024-01.parquet"
    bars = pd.read_parquet(path)
    bars.loc[bars.date.eq(pd.Timestamp("2024-01-03 00:55")), "close"] = 103.
    bars.to_parquet(path, index=False)
    second = manager.evaluate(FACTOR_PATH, params=params, plot=False)
    assert first["run_id"] != second["run_id"]
    assert second["factor_value"].loc["2024-01-03", "AUSDT"] == pytest.approx(.03)
    (root / "quality_exclusions.json").write_text(json.dumps([
        {"symbol": "AUSDT", "date": "2024-01-03", "reason": "unresolved_daily_mismatch"}
    ]))
    third = manager.evaluate(FACTOR_PATH, params=params, plot=False)
    assert third["run_id"] != second["run_id"]
    assert pd.isna(third["factor_value"].loc["2024-01-03", "AUSDT"])


def test_intraday_formula_must_still_output_daily_axes(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute")
    path = create_template("wrong_output", tmp_path, data_frequency="5m")
    text = path.read_text()
    text = text[:text.index("def calc_factor")] + 'def calc_factor(data_ctx):\n    return data_ctx["close"]\n'
    path.write_text(text)
    with pytest.raises(ValueError, match="daily"):
        compute_factor(load_factor(path), DataProvider(h5_fixture, intraday_dir=root), start="2024-01-03", end="2024-01-03")


def test_funding_daily_field_broadcasts_onto_five_minute_grid(h5_fixture, tmp_path):
    root = write_bars(tmp_path / "five_minute", days=("2024-01-03", "2024-01-04"))
    path = create_template("funding_probe", tmp_path, data_frequency="5m")
    text = path.read_text()
    text = text.replace('"data_needed": ["open", "close"]', '"data_needed": ["close", "funding"]')
    text = text[:text.index("def calc_factor")] + (
        "def calc_factor(data_ctx):\n"
        "    close, funding = data_ctx[\"close\"], data_ctx[\"funding\"]\n"
        "    assert close.index.equals(funding.index) and close.columns.equals(funding.columns)\n"
        "    days = pd.DatetimeIndex(close.index.normalize().unique(), name=\"date\")\n"
        "    daily = funding.groupby(funding.index.normalize()).first()\n"
        "    factor = daily.reindex(days)\n"
        "    factor.index.name, factor.columns.name = \"date\", None\n"
        "    return factor\n"
    )
    path.write_text(text)
    dp = DataProvider(h5_fixture, intraday_dir=root)
    values, _ = compute_factor(load_factor(path), dp, start="2024-01-03", end="2024-01-04")
    daily = dp.get_single_data("funding", start="2024-01-03", end="2024-01-04")
    expected = daily["AUSDT"].where(dp.get_universe(start="2024-01-03", end="2024-01-04")["AUSDT"])
    observed = values["AUSDT"]
    assert values.index.equals(daily.index)
    assert observed.isna().tolist() == expected.isna().tolist()
    delta = (observed.dropna() - expected.dropna()).abs()
    assert (delta <= 1e-12).all() and len(delta) > 0


@pytest.mark.parametrize("setting", [
    {"data_frequency": "15m"},
    {"data_frequency": "5m", "intraday_window_minutes": 61},
    {"data_frequency": "5m", "intraday_window_minutes": True},
    {"data_frequency": "5m", "data_needed": ["funding"]},
])
def test_loader_rejects_invalid_intraday_contract(tmp_path, setting):
    path = create_template("invalid_input", tmp_path, data_frequency="5m")
    path.write_text(path.read_text() + f"\nSETTING.update({setting!r})\n")
    with pytest.raises(ValueError):
        load_factor(path)


def test_source_guard_covers_new_files_and_exclusion_list(h5_fixture, tmp_path):
    from factor_common.storage import snapshot_source_stats

    root = write_bars(tmp_path / "five_minute")
    dp = DataProvider(h5_fixture, intraday_dir=root)
    before = snapshot_source_stats(dp.intraday_source_paths(start="2024-01-03", end="2024-01-03"))
    # Creating a new quality list must be observable even when it was absent
    # at the initial snapshot, rather than just tracking existing files.
    (root / "quality_exclusions.json").write_text("[]")
    assert snapshot_source_stats(list(before)) != before
