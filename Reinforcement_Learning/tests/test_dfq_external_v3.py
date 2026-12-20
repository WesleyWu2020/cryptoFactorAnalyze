import numpy as np
import pandas as pd
import pytest

from factor_common.loader import load_factor
from Reinforcement_Learning.grammar import (
    ALL_EXT_FEATURES, EXT_FEATURES, EXT_V2_FEATURES, EXTERNAL_FEATURES, FEATURE_SETS, FEATURES,
    Evaluator, Grammar, RAW_FIELDS, feature_set_version,
)
from Reinforcement_Learning.market import aggregate_values
from Reinforcement_Learning.mining import external_panels as ep
from Reinforcement_Learning.mining.snapshot_ext import frozen_feature_context
from Reinforcement_Learning.runner import _export_source, digest, make_grammar, read_config

ROOT = ep.ROOT


def _panel(rows, columns=None, start="2024-02-01"):
    return pd.DataFrame(rows, index=pd.date_range(start, periods=len(rows), name="date"),
                        columns=columns or list("ABCD"))


def test_ext_v3_vocabulary_is_a_superset_and_preserves_historical_sets():
    assert FEATURE_SETS["ext_v2"] == FEATURES + EXT_FEATURES + EXT_V2_FEATURES
    assert len(FEATURE_SETS["ext_v2"]) == 31
    assert FEATURE_SETS["ext_v3"] == FEATURE_SETS["ext_v2"] + EXTERNAL_FEATURES
    assert ALL_EXT_FEATURES == EXT_FEATURES + EXT_V2_FEATURES + EXTERNAL_FEATURES
    assert EXTERNAL_FEATURES and not (set(EXTERNAL_FEATURES) & set(FEATURE_SETS["ext_v2"]))
    assert feature_set_version("ext_v1") == feature_set_version("ext_v2") == "dfq-features-ext-v1"
    assert feature_set_version("ext_v3") == "dfq-features-external-v1"

    old = Grammar(20, 10, "ext_v2")
    new = Grammar(20, 10, "ext_v3")
    assert new.feature_names == FEATURE_SETS["ext_v3"]
    assert list(new.feature_names[:len(FEATURE_SETS["ext_v2"])]) == list(old.feature_names)
    for name in EXTERNAL_FEATURES:
        assert name not in old.feature_names
        formula = f"Rank(TsMean({name}, 10))"
        assert new.parse_formula(formula).formula() == formula


def test_external_daily_config_extends_a2_with_ext_v3():
    config = read_config(ROOT / "Reinforcement_Learning/configs/dfq_external_v1_a2.json")
    assert config["feature_set"] == "ext_v3"
    assert config["pool"]["construction"] == "anchor_zero"
    assert make_grammar(config).feature_names == FEATURE_SETS["ext_v3"]


def test_external_panel_cleans_inf_and_aligns_on_the_grid(tmp_path):
    dates = pd.date_range("2024-01-01", periods=3, name="date")
    raw = pd.DataFrame([[1.0, np.inf, -np.inf], [np.nan, 2.0, 3.0], [4.0, 5.0, 6.0]],
                       index=dates, columns=["A", "B", "C"])
    raw.to_parquet(tmp_path / "oi_chg_1d.parquet")
    panel = ep.external_panel("oi_chg_1d", dates, ["A", "B", "D"], start=dates[0],
                              end=dates[-1], source=tmp_path)
    assert list(panel.columns) == ["A", "B", "D"]
    assert np.isfinite(panel.loc[dates[0], "A"])
    assert np.isnan(panel.loc[dates[0], "B"])
    assert np.isnan(panel.loc[dates[1], "A"]) and panel.loc[dates[1], "B"] == 2.0
    assert panel["D"].isna().all()
    assert not np.isinf(panel.to_numpy()).any()


def test_clean_bars_drops_incomplete_excluded_and_off_grid_days():
    opens = pd.date_range("2024-02-01", periods=3 * 288, freq="5min")
    frame = pd.DataFrame({
        "date": opens,
        "close_time": opens + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1),
        "quote_volume": 100.0,
        "taker_buy_quote_volume": 40.0,
    })
    # day 2 loses one bar -> incomplete; day 3 excluded by source quality file
    broken = frame.drop(index=288 + 17)
    clean = ep._clean_bars(broken, {pd.Timestamp("2024-02-03")},
                           pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-03"))
    days = pd.to_datetime(clean["date"]).dt.normalize().unique()
    assert [pd.Timestamp(day) for day in days] == [pd.Timestamp("2024-02-01")]


def test_evaluator_serves_ext_v3_panels_masked_by_eligible():
    rng = np.random.default_rng(7)
    fields = {name: _panel(rng.uniform(1, 10, (20, 4))) for name in RAW_FIELDS}
    eligible = fields["open"] > 2
    eligible.iloc[:3, 0] = False
    feature = _panel(np.arange(20, dtype=float)[:, None] * np.ones((1, 4)))
    context = {**fields, EXTERNAL_FEATURES[0]: feature}
    with pytest.raises(ValueError):
        Evaluator(context, eligible, features=FEATURE_SETS["ext_v2"])
    evaluator = Evaluator(context, eligible, features=FEATURE_SETS["legacy"] + (EXTERNAL_FEATURES[0],))
    values = evaluator(Grammar(20, 10, "ext_v3").parse_formula(EXTERNAL_FEATURES[0]))
    assert values.where(eligible).equals(feature.where(eligible))
    assert values.isna().to_numpy().sum() == int((~eligible).to_numpy().sum())


def test_ext_v3_export_reuses_panels_and_rejects_changed_snapshot(tmp_path):
    name = EXTERNAL_FEATURES[0]
    config = {"max_tokens": 20, "window_copies": 10, "feature_set": "ext_v3",
              "completion_mask": False, "history_start": "2024-02-01"}
    grammar = make_grammar(config)
    node = grammar.parse_formula(f"Neg({name})")
    members = [[{"ast": node.record(), "rpn": node.rpn(), "formula": node.formula(), "weight": 0.3}]]
    base = _panel([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]], columns=list("ABC"))
    context = {**dict.fromkeys(RAW_FIELDS, base), "__eligible__": base.notna()}
    panels = {key: base for key in ALL_EXT_FEATURES}
    snapshot = tmp_path / "ext_features.h5"
    with pd.HDFStore(snapshot, "w") as store:
        for key, frame in panels.items():
            store.put(f"/ext_features/{key}", frame)
    directory = tmp_path / "export"
    directory.mkdir()
    exported = directory / "crypto_dfq_frozen.py"
    exported.write_text(_export_source(config, members, digest(snapshot)))
    spec = load_factor(exported)
    evaluator = Evaluator({**context, **panels}, context["__eligible__"], features=grammar.feature_names)
    pd.testing.assert_frame_equal(spec.calc_factor(context),
                                  aggregate_values(evaluator, members, grammar))
    changed = {key: frame + 1 for key, frame in panels.items()}
    with pd.HDFStore(snapshot, "w") as store:
        for key, frame in changed.items():
            store.put(f"/ext_features/{key}", frame)
    with pytest.raises(ValueError, match="snapshot fingerprint"):
        frozen_feature_context(context, grammar, snapshot, digest(snapshot) + "0")
