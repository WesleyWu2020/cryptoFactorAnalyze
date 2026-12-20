import numpy as np
import pandas as pd

from factor_common.labels import make_labels
from Genetic_Algorithm.diagnostic_controls import SyntheticControlSpec, make_synthetic_stage
from Genetic_Algorithm.selection_ledger import interval_from_stage
from scripts.ga_pilot_correction import ACCEPTANCE, ORACLE, PROMOTION, TRAIN, template
from Genetic_Algorithm.daily_intraday.evaluator import evaluate_tree


def test_signal_shutdown_uses_return_date_and_preserves_bounded_labels():
    window = ("2024-01-03", "2024-12-31")
    spec = SyntheticControlSpec(17, .01, signal_kind="simple", signal_open_window=window)
    null = SyntheticControlSpec(17, 0, signal_kind="simple")

    def generate(stage, config):
        return make_synthetic_stage(template(stage), config)

    train = generate(TRAIN, spec)
    train_noise = generate(TRAIN, null)
    promotion = generate(PROMOTION, spec)
    validation = generate(ACCEPTANCE, spec)
    # Compare realized log innovations across the T/P edge, including P's
    # first open relative to T's last open, and both sides of switch-on.
    def innovations(t, p):
        return np.log(pd.concat([t.opens, p.opens])).diff()

    delta = innovations(train, promotion) - innovations(train_noise, generate(PROMOTION, null))
    np.testing.assert_allclose(delta.loc["2024-01-02"], 0, atol=2e-15)
    assert delta.loc["2024-01-03"].abs().max() > .001
    assert delta.loc["2024-12-31"].abs().max() > .001
    np.testing.assert_allclose(delta.loc[PROMOTION.start:], 0, atol=2e-15)
    np.testing.assert_allclose(np.log(validation.features["open"]).diff().iloc[1:],
                               np.log(generate(ACCEPTANCE, null).features["open"]).diff().iloc[1:],
                               rtol=0, atol=3e-15)
    for view in (promotion, validation):
        noise = generate(view.stage, null)
        pd.testing.assert_series_equal(view.funding_events.funding_rate, noise.funding_events.funding_rate)
        for field in ("quote_volume", "trade_count"):
            pd.testing.assert_frame_equal(view.features[field], noise.features[field])
        labels = make_labels(view.opens, 3)
        np.testing.assert_allclose(labels, make_labels(noise.opens, 3), rtol=0, atol=3e-15)
    for view in (train, promotion, validation):
        labels = make_labels(view.opens, 3)
        interval = interval_from_stage(view.stage, 3, purpose="test", source="test")
        assert labels.dropna().index[-1] == pd.Timestamp(interval.signal_end)
        assert (labels.index[-4:] > pd.Timestamp(interval.signal_end)).all()
        assert labels.iloc[-4:].isna().all().all()

    # P's warmup is a longer-origin view of the identical pre-boundary data.
    common = promotion.features["open"].index.intersection(train.features["open"].index)
    pd.testing.assert_frame_equal(promotion.features["open"].loc[common],
                                  train.features["open"].loc[common])
    longer = evaluate_tree(ORACLE, promotion.features, promotion.eligible)
    cutoff = evaluate_tree(ORACLE, train.features, train.eligible)
    pd.testing.assert_frame_equal(longer.loc[common[9:]], cutoff.loc[common[9:]])


def test_accounting_liquidates_each_window_and_starts_flat():
    from Genetic_Algorithm.cost_fitness import evaluate_dual_window
    from scripts.ga_pilot_correction import search_config

    config = search_config(17)
    spec = SyntheticControlSpec(17, .003, signal_kind="simple",
                                signal_open_window=("2024-01-03", "2024-12-31"))
    for stage in (TRAIN, PROMOTION, ACCEPTANCE):
        view = make_synthetic_stage(template(stage), spec)
        values = evaluate_tree(ORACLE, view.features, view.eligible).loc[view.opens.index]
        dual = evaluate_dual_window(values, view, config, 1, stage.start, stage.end,
                                    include_positions=True)
        for outcome in dual.values():
            positions = outcome["positions"]
            assert positions.index.min() >= stage.start
            assert positions.index.max() <= stage.end
            assert (positions.iloc[-1] == 0).all()
            assert (positions.loc[:stage.start] == 0).all().all()
            active = positions.ne(0).any(axis=1)
            assert active.any()
            assert active[active].index.min() >= stage.start + pd.Timedelta(days=1)
            assert active[active].index.max() < stage.end


def test_world_denominators_and_paired_counts_use_worlds():
    from scripts.ga_conditional_null_diagnostic import summarize_rounds

    def world(seed, qualified, overlap_entered, overlap_accepts, isolated_entered, isolated_accepts):
        def arm(entered, accepts):
            return {"entered_validation": entered, "promoted": ["a", "b"] if entered else [],
                    "accepted": ["a", "b"] if accepts else [], "formal_exports": []}
        return {"scenario": "B", "seed": seed, "status": "complete", "training_eligible": qualified,
                "unique_expressions_evaluated": 4, "duration_s": 1.,
                "arms": {"overlap": arm(overlap_entered, overlap_accepts),
                         "isolated": arm(isolated_entered, isolated_accepts)}}

    summary = summarize_rounds([
        world(1, 2, True, True, False, False),
        world(2, 1, False, False, False, False),
        world(3, 0, False, False, False, False),
        {"scenario": "B", "seed": 4, "status": "failed"},
    ])["B"]
    assert summary["overlap"]["entire_round_acceptance"]["denominator"] == 3
    assert summary["overlap"]["conditional_on_T"]["denominator"] == 2
    assert summary["isolated"]["conditional_on_T"]["denominator"] == 2
    assert summary["overlap"]["conditional_on_V"]["numerator"] == 1
    assert summary["overlap"]["conditional_on_V"]["denominator"] == 1
    assert summary["isolated"]["conditional_on_V"]["wilson95"] is None
    assert summary["paired_T_qualified"] == dict(both=0, overlap_only=1, isolated_only=0, neither=1)
    assert len(summary["infrastructure_failures"]) == 1
