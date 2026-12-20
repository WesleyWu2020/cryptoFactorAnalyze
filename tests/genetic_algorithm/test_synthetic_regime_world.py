"""Risk-state support from actual causal synthetic prices, never fitted masks."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from Genetic_Algorithm.config import Stage, load_config
from Genetic_Algorithm.cost_fitness import (
    complete_state_coverage, cost_profile, training_regime_context,
)
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree
from Genetic_Algorithm.data import StageData
from Genetic_Algorithm.diagnostic_controls import (
    CONTROL_LEVELS, CONTROL_SEEDS, CONTROL_VERSION, REGIME_CONTROL_VERSION,
    SyntheticControlSpec, control_version, cutoff_consistency,
    make_synthetic_stage, oracle_tree, _symmetric_log_compensation,
)


def configured():
    return load_config("Genetic_Algorithm/configs/explicit_calendar_progress_3d_library.json")


def template(stage=None):
    cfg = configured()
    stage = stage or cfg.research_stage_plan.training_stage
    dates = pd.date_range(stage.start - pd.Timedelta(days=cfg.max_history), stage.end, name="date")
    columns = pd.Index([f"CONTROL{i:02d}USDT" for i in range(50)], name="instrument")
    unused = pd.DataFrame(np.nan, index=dates, columns=columns)
    return StageData(stage, {"close": unused}, unused, unused,
                     unused.loc[stage.start:], "axes-only", {})


@pytest.mark.parametrize("seed", CONTROL_SEEDS)
@pytest.mark.parametrize("strength", CONTROL_LEVELS)
def test_all_predeclared_controls_have_real_full_state_support(seed, strength):
    cfg = configured()
    data = make_synthetic_stage(template(), SyntheticControlSpec(
        seed, strength, state_schedule="independent_periodic_v1"))
    context = training_regime_context(data, cfg)
    coverage = complete_state_coverage(context,
        data.opens.loc[cfg.research_stage_plan.scoring_start:].index,
        cfg, profile=cost_profile(cfg, 1))
    assert coverage["certification_feasible"], coverage["blocking_reasons"]
    assert coverage["returns_used"] is False
    assert coverage["bootstrap_performed"] is False
    assert coverage["minimum_days"] == 45
    assert coverage["minimum_quarter_days"] == 30
    assert coverage["minimum_supported_quarters"] == 2
    assert len(coverage["groups"]) == 6
    assert all(count >= 2 for count in coverage["supported_blocks"].values())
    assert context["calibration"] == {"start": "2024-04-01", "end": "2024-06-30"}
    assert data.audit["control_version"] == REGIME_CONTROL_VERSION
    assert data.audit["cache_identity"]["operator_version"] == REGIME_CONTROL_VERSION
    assert data.audit["state_schedule"]["thresholds_overridden"] is False
    assert data.audit["state_schedule"]["minimum_samples_overridden"] is False


@pytest.mark.parametrize("seed", CONTROL_SEEDS)
def test_exogenous_schedule_is_identical_across_oracle_strengths(seed):
    zero = make_synthetic_stage(template(), SyntheticControlSpec(
        seed, 0., state_schedule="independent_periodic_v1"))
    strong = make_synthetic_stage(template(), SyntheticControlSpec(
        seed, .01, state_schedule="independent_periodic_v1"))
    assert zero.audit["state_schedule"] == strong.audit["state_schedule"]
    assert zero.audit["state_schedule"]["conditional_common_gross_return_mean"] == 1.
    assert zero.audit["state_schedule"]["design"]["common_log_compensation"] == (
        "log_cosh(market_volatility * instrument_beta_loading)")
    # Actual measured beta/volatility can legitimately change after alpha
    # enters prices; the exogenous schedule and liquidity cannot depend on it.
    pd.testing.assert_frame_equal(zero.features["quote_volume"], strong.features["quote_volume"], check_exact=True)
    pd.testing.assert_frame_equal(zero.funding_events[["funding_time", "instrument", "funding_rate"]],
                                  strong.funding_events[["funding_time", "instrument", "funding_rate"]], check_exact=True)
    # No signal has affected an open on the first 19+window dates.
    count = 19 + 10 + 1
    # Views start after the fixed origin, so compare an origin-started view.
    early_stage = Stage("causality", "2023-09-01", "2023-10-01")
    early_template = template(early_stage)
    early_template = replace(early_template, features={
        "close": early_template.features["close"].reindex(
            pd.date_range("2023-01-01", early_stage.end, name="date"))})
    a = make_synthetic_stage(early_template, SyntheticControlSpec(seed, 0., state_schedule="independent_periodic_v1"))
    b = make_synthetic_stage(early_template, SyntheticControlSpec(seed, .01, state_schedule="independent_periodic_v1"))
    pd.testing.assert_frame_equal(a.features["open"].iloc[:count], b.features["open"].iloc[:count], check_exact=True)
    assert not a.features["open"].iloc[count:].equals(b.features["open"].iloc[count:])


@pytest.mark.parametrize("kind", ["simple", "interaction"])
def test_periodic_world_all_features_oracle_and_accounting_are_prefix_consistent(kind):
    source = template()
    spec = SyntheticControlSpec(73, .01, signal_kind=kind, state_schedule="independent_periodic_v1")
    result = cutoff_consistency(source, spec, "2025-03-31")
    assert result["passed"] and result["max_abs_diff"] == 0
    assert result["oracle_max_abs_diff"] == 0
    assert all(value == 0 for value in result["feature_max_abs_diff"].values())
    full = make_synthetic_stage(source, spec)
    cutoff = pd.Timestamp("2025-03-31")
    shorter = replace(source, stage=Stage(source.stage.name, source.stage.start, cutoff),
        features={name: frame.loc[:cutoff] for name, frame in source.features.items()})
    bounded = make_synthetic_stage(shorter, spec)
    expected = full.funding_events.loc[
        full.funding_events.funding_time < pd.Timestamp("2025-04-01", tz="UTC")].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, bounded.funding_events.reset_index(drop=True), check_exact=True)
    pd.testing.assert_frame_equal(full.accounting_quality.loc[:cutoff], bounded.accounting_quality, check_exact=True)


def test_independent_views_share_raw_features_and_mature_oracle_values():
    spec = SyntheticControlSpec(101, .003, state_schedule="independent_periodic_v1")
    full = make_synthetic_stage(template(), spec)
    shorter = make_synthetic_stage(template(Stage("walk_forward_train", "2025-04-01", "2025-06-30")), spec)
    for name in full.features:
        pd.testing.assert_frame_equal(full.features[name].loc[shorter.features[name].index],
                                      shorter.features[name], check_exact=True)
    a = evaluate_tree(oracle_tree(spec), full.features, full.eligible).loc[shorter.opens.index]
    b = evaluate_tree(oracle_tree(spec), shorter.features, shorter.eligible).loc[shorter.opens.index]
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_default_world_keeps_v2_numerical_and_accounting_identity():
    # Golden values checked against the untouched 2026-10-24 frozen runtime.
    spec = SyntheticControlSpec(49, .003)
    data = make_synthetic_stage(template(), spec)
    assert spec.state_schedule == "none"
    assert control_version(spec) == CONTROL_VERSION == "causal-daily-world-v2"
    assert "state_schedule" not in data.audit
    assert data.fingerprint == "348257fc865b88b48eeeac5054ff526ef70d40cc7ec1f348156373bd4773ecbf"
    assert data.audit["accounting_fingerprint"] == "b88715eb2896d3ca3970a836da2e8628406c35c765b28d67f354dad2e5075f9a"
    assert data.audit["control_spec"]["state_schedule"] == "none"


@pytest.mark.parametrize("value", ["adaptive", True, None, []])
def test_unknown_schedules_are_rejected(value):
    with pytest.raises(ValueError, match="state schedule"):
        SyntheticControlSpec(49, .003, state_schedule=value)


def test_new_exchange_world_preserves_ohlcv_turnover_and_oracle_delay_contract():
    data = make_synthetic_stage(template(), SyntheticControlSpec(
        49, .003, state_schedule="independent_periodic_v1"))
    f = data.features
    assert ((f["low"] <= f["open"]) & (f["low"] <= f["close"])).all().all()
    assert ((f["high"] >= f["open"]) & (f["high"] >= f["close"])).all().all()
    np.testing.assert_allclose(f["quote_volume"], f["volume"] * (f["open"] + f["close"]) / 2)
    assert (f["trade_count"] % 1 == 0).all().all()
    assert (f["taker_buy_base_volume"] < f["volume"]).all().all()
    assert data.audit["causality"]["first_signal_effect"] == "open[t+2]"
    assert data.audit["oracle_seeded"] is False and data.audit["synthetic_only"]


def test_common_risk_component_is_a_conditional_gross_return_martingale():
    # Test all declared phases and instrument betas, including negative beta.
    phase = 2 * np.pi * np.arange(90) / 90
    scale = .02 + .008 * np.sin(phase)
    dispersion = .8 + .6 * np.sin(phase + 2 * np.pi / 3)
    loadings = np.linspace(-1., 1., 50)
    loadings /= loadings.std()
    amplitude = scale[:, None] * (1 + dispersion[:, None] * loadings)
    compensation = _symmetric_log_compensation(amplitude)
    expected_gross = (np.exp(amplitude - compensation)
                      + np.exp(-amplitude - compensation)) / 2
    np.testing.assert_allclose(expected_gross, 1., rtol=0, atol=3e-16)
