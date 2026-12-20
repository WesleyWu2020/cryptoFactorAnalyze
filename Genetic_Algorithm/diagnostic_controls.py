"""Causal synthetic controls for the real daily-feature GP/accounting path.

These worlds start at the daily (or already aggregated feature) boundary. They
do not validate raw five-minute aggregation and are never real factor evidence.
Only a template's calendar, instrument axes and Stage are used; no market values
or future labels are copied. The oracle is returned separately, never seeded.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
import pandas as pd

from .config import Stage
from .data import StageData, _fingerprint
from .daily_intraday.expression import Node, expression_hash, node_count
from .daily_intraday.evaluator import evaluate_tree
from .features import RAW_FIELDS


CONTROL_LEVELS = (0.0, .001, .003, .01)
CONTROL_SEEDS = (49, 73, 101)
CONTROL_VERSION = "causal-daily-world-v2"
PURE_CONTROL_VERSION = "causal-feature-world-v4-orthogonal-path"
PURE_FIELDS = ("volume_concentration_5m_daily_v3", "volume_return_corr_5m_daily_v3")

REGIME_CONTROL_VERSION = "causal-daily-world-v3-independent-periodic"
WINDOWED_CONTROL_VERSION = "causal-daily-world-v3-windowed-signal"

# Predeclared exchange-world dynamics, not fitted states or candidate rewards.
# A 90-day cycle revisits both sides within each ordinary calendar quarter.
# State thresholds and rolling estimators remain the real production ones.
_STATE_SCHEDULE = {
    "period_days": 90,
    "market_volatility_base": .02,
    "market_volatility_amplitude": .008,
    "beta_dispersion_base": .8,
    "beta_dispersion_amplitude": .6,
    "beta_phase_cycles": 1 / 3,
    "liquidity_log_amplitude": 1.1,
    "liquidity_phase_cycles": 2 / 3,
    "rng_stream": 20261025,
    "normal_draws_per_day": 1,
    "common_innovation": "rademacher_from_normal_sign",
    "common_log_compensation": "log_cosh(market_volatility * instrument_beta_loading)",
}


@dataclass(frozen=True)
class SyntheticControlSpec:
    seed: int
    strength: float
    noise_std: float = .015
    ar_coefficient: float = .85
    signal_kind: str = "interaction"
    origin: str = "2023-01-01"
    window: int = 10
    state_schedule: str = "none"
    signal_open_window: tuple[str, str] | None = None

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("synthetic seed must be a nonnegative integer")
        for name in ("strength", "noise_std", "ar_coefficient"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"synthetic {name} must be finite")
        if not 0 <= self.strength <= .05 or not 0 < self.noise_std <= .1:
            raise ValueError("synthetic strength/noise outside predeclared bounds")
        if not 0 <= self.ar_coefficient < 1:
            raise ValueError("synthetic AR coefficient must be in [0, 1)")
        if self.signal_kind not in {"simple", "interaction", "path_simple", "pure_path_interaction"}:
            raise ValueError("unknown synthetic signal kind")
        if not isinstance(self.state_schedule, str) or self.state_schedule not in {"none", "independent_periodic_v1"}:
            raise ValueError("unknown synthetic state schedule")
        if type(self.window) is not int or self.window < 10:
            raise ValueError("synthetic window must be an integer >= 10")
        day = pd.Timestamp(self.origin)
        if day.tzinfo is not None or day != day.normalize():
            raise ValueError("synthetic origin must be a naive daily date")
        if self.signal_open_window is not None:
            start, end = map(pd.Timestamp, self.signal_open_window)
            if (self.signal_kind != "simple" or self.state_schedule != "none"
                    or not day <= start <= end
                    or any(date.tzinfo is not None or date != date.normalize()
                           for date in (start, end))):
                raise ValueError("windowed injection requires simple daily dynamics and ordered dates")


def control_version(spec: SyntheticControlSpec) -> str:
    if spec.signal_open_window is not None:
        return WINDOWED_CONTROL_VERSION
    if spec.signal_kind in {"path_simple", "pure_path_interaction"}:
        return PURE_CONTROL_VERSION
    return CONTROL_VERSION if spec.state_schedule == "none" else REGIME_CONTROL_VERSION


def _identity_spec(spec: SyntheticControlSpec) -> dict:
    """Preserve existing accounting identities when optional dynamics are disabled."""
    payload = asdict(spec)
    if spec.state_schedule == "none":
        payload.pop("state_schedule")
    if spec.signal_open_window is None:
        payload.pop("signal_open_window")
    return payload


def _symmetric_log_compensation(log_shock_amplitude):
    """Make the conditional mean gross return of a +/- log shock exactly one."""
    x = np.asarray(log_shock_amplitude)
    return np.logaddexp(x, -x) - np.log(2.)


def oracle_tree(spec: SyntheticControlSpec) -> Node:
    """A legal activity-family template, excluded from fixed baseline seeds."""
    if spec.signal_kind in {"path_simple", "pure_path_interaction"}:
        x, y = [Node("centered_rank", (Node(field),)) for field in PURE_FIELDS]
        return x if spec.signal_kind == "path_simple" else Node("multiply", (x, y))
    activity = Node("rolling_mean_available", (Node("quote_per_trade"),), window=spec.window)
    if spec.signal_kind == "simple":
        return activity
    volume = Node("rolling_mean_available", (Node("volume_relative_20"),), window=spec.window)
    return Node("subtract", (Node("rank", (activity,)), Node("rank", (volume,))))


def _axes(template):
    if not isinstance(template, StageData) or not template.features:
        raise TypeError("synthetic controls require a StageData calendar template")
    frame = next(iter(template.features.values()))
    dates, columns = frame.index, frame.columns
    if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None or dates.empty
            or not dates.equals(pd.date_range(dates[0], dates[-1], name=dates.name))
            or columns.has_duplicates or len(columns) < 20):
        raise ValueError("synthetic template needs complete daily axes and >=20 symbols")
    if dates[-1] != template.stage.end or dates[0] > template.stage.start:
        raise ValueError("synthetic feature calendar must cover its bounded stage")
    return dates, columns


def make_synthetic_stage(template: StageData, spec: SyntheticControlSpec) -> StageData:
    """Generate one bounded view of a common world with forward-only recursion.

    At the close of t all OHLCV features and signal[t] are available. Open[t+2]
    is the first open affected by signal[t], so next-open execution cannot earn
    a return preceding its entry. Rank/scale use only the current cross section.
    A fixed origin and fixed per-day RNG width give prefix consistency across
    training/promotion/cutoff views, regardless of the requested history start.
    """
    dates, columns = _axes(template)
    origin = pd.Timestamp(spec.origin)
    if origin > dates[0]:
        raise ValueError("synthetic origin must precede every requested warmup row")
    world_dates = pd.date_range(origin, dates[-1], name=dates.name)
    n, count = len(world_dates), len(columns)
    strength = None
    if spec.signal_open_window is not None:
        strength = np.full(n, spec.strength)
        first_open, last_open = map(pd.Timestamp, spec.signal_open_window)
        strength[(world_dates < first_open) | (world_dates > last_open)] = 0.
    rng = np.random.default_rng(spec.seed)
    schedule_enabled = spec.state_schedule != "none"
    # Independent, daily-width stream: neither oracle strength, latent draws,
    # view boundaries nor a requested end date can change a day's risk shock.
    schedule_rng = np.random.default_rng(np.random.SeedSequence(
        [spec.seed, _STATE_SCHEDULE["rng_stream"]])) if schedule_enabled else None
    loadings = np.linspace(-1., 1., count)
    loadings /= loadings.std()
    schedule_hash = hashlib.sha256()
    if schedule_enabled:
        schedule_hash.update(loadings.astype("<f8").tobytes())
    raw = {field: np.empty((n, count), dtype=float) for field in RAW_FIELDS}
    signals = np.zeros((n, count))
    qpt = np.empty((n, count))
    relative = np.full((n, count), np.nan)
    latent = np.zeros((3, count))
    funding_rates = np.empty((n, count))
    path_world = spec.signal_kind in {"path_simple", "pure_path_interaction"}
    if path_world:
        from .daily_intraday.features import ALL_PATH_FIELDS
        path_names = sorted(ALL_PATH_FIELDS)
        # A distinct fixed-width stream keeps old worlds bit-for-bit unchanged.
        path_rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 20261028]))
        paths = {field: np.empty((n, count)) for field in path_names}
        grid = (2 * np.arange(1, count + 1) - count - 1) / count
        signal_compensation = np.zeros((n, count))
    innovation_scale = np.sqrt(1 - spec.ar_coefficient ** 2)
    for t in range(n):
        # Always draw the same number per date. No full-horizon normalization,
        # rank, membership rule or random-sequence reseeding uses future rows.
        draws = rng.normal(size=(7, count))
        latent = spec.ar_coefficient * latent + innovation_scale * draws[:3]
        previous = raw["open"][t - 1] if t else np.full(count, 100.)
        known_signal = signals[t - 2] if t >= 2 else np.zeros(count)
        coefficient = spec.strength if strength is None else strength[t]
        overnight = .0001 + spec.noise_std * draws[3] + coefficient * known_signal
        if path_world and t >= 2:
            overnight -= signal_compensation[t - 2]
        liquidity_log_shift = 0.
        if schedule_enabled:
            phase = 2 * np.pi * (t % _STATE_SCHEDULE["period_days"]) / _STATE_SCHEDULE["period_days"]
            market_volatility = (_STATE_SCHEDULE["market_volatility_base"]
                + _STATE_SCHEDULE["market_volatility_amplitude"] * np.sin(phase))
            dispersion = (_STATE_SCHEDULE["beta_dispersion_base"]
                + _STATE_SCHEDULE["beta_dispersion_amplitude"] * np.sin(
                    phase + 2 * np.pi * _STATE_SCHEDULE["beta_phase_cycles"]))
            liquidity_log_shift = _STATE_SCHEDULE["liquidity_log_amplitude"] * np.sin(
                phase + 2 * np.pi * _STATE_SCHEDULE["liquidity_phase_cycles"])
            common_return = market_volatility * (1. if schedule_rng.normal() >= 0 else -1.)
            instrument_beta = 1 + dispersion * loadings
            # Remove the predictable arithmetic return from exp(+/- x): the
            # exchange's common-risk cycle must not inject alpha into the null.
            overnight += (common_return * instrument_beta
                          - _symmetric_log_compensation(market_volatility * instrument_beta))
            schedule_hash.update(np.asarray([common_return, dispersion, liquidity_log_shift],
                                           dtype="<f8").tobytes())
        raw["open"][t] = previous * np.exp(overnight)
        raw["close"][t] = raw["open"][t] * np.exp(.015 * np.tanh(latent[0]))
        envelope = np.exp(.005 + .004 * np.abs(draws[4]))
        raw["high"][t] = np.maximum(raw["open"][t], raw["close"][t]) * envelope
        raw["low"][t] = np.minimum(raw["open"][t], raw["close"][t]) / envelope
        vwap = (raw["open"][t] + raw["close"][t]) / 2
        # Complete internally consistent daily turnover and integer trades.
        target_qpt = 1000 * np.exp(.8 * np.tanh(latent[1]))
        raw["quote_volume"][t] = 2e6 * np.exp(.3 * latent[2] + liquidity_log_shift)
        raw["volume"][t] = raw["quote_volume"][t] / vwap
        raw["trade_count"][t] = np.maximum(100, np.rint(raw["quote_volume"][t] / target_qpt))
        fraction = .5 + .2 * np.tanh(latent[0])
        raw["taker_buy_base_volume"][t] = raw["volume"][t] * fraction
        raw["taker_buy_quote_volume"][t] = raw["quote_volume"][t] * fraction
        qpt[t] = raw["quote_volume"][t] / raw["trade_count"][t]
        if t >= 19:
            relative[t] = raw["volume"][t] / raw["volume"][t - 19:t + 1].mean(axis=0)
        # The recursion begins only once both strict histories are complete.
        if t >= 19 + spec.window - 1:
            activity = qpt[t - spec.window + 1:t + 1].mean(axis=0)
            if spec.signal_kind == "interaction":
                volume = relative[t - spec.window + 1:t + 1].mean(axis=0)
                values = (pd.Series(activity).rank(pct=True).to_numpy()
                          - pd.Series(volume).rank(pct=True).to_numpy())
            else:
                values = activity
            scale = values.std()
            signals[t] = np.tanh((values - values.mean()) / max(scale, 1e-12))
        if path_world:
            # Current x/y are independent permutations of a symmetric grid.
            # Raw OHLCV and all other path terminals are independent of them.
            for field in path_names:
                paths[field][t] = path_rng.uniform(.1, .9, count)
            x, y = path_rng.permutation(grid), path_rng.permutation(grid)
            paths[PURE_FIELDS[0]][t] = .5 + .4 * x
            paths[PURE_FIELDS[1]][t] = .8 * y
            signals[t] = 3 * x if spec.signal_kind == "path_simple" else 3 * x * y
            # E[exp(a*x*y-logcosh(a*x*y)) | x] == 1, and likewise y.
            # This removes nonlinear single-variable Jensen proxies too.
            signal_compensation[t] = _symmetric_log_compensation(spec.strength * signals[t])
        funding_rates[t] = .00001 + .00002 * draws[5]
    features = {name: pd.DataFrame(values, index=world_dates, columns=columns).loc[dates]
                for name, values in raw.items()}
    if path_world:
        features.update({field: pd.DataFrame(values, index=world_dates, columns=columns).loc[dates]
                         for field, values in paths.items()})
    eligible = pd.DataFrame(True, index=dates, columns=columns)
    stage_dates = pd.date_range(template.stage.start, template.stage.end, name=dates.name)
    # Match load_stage: feature membership includes warmup, whereas the
    # quality pool used as the fitness coverage denominator is stage-only.
    quality_eligible = eligible.loc[stage_dates].copy()
    opens = features["open"].loc[stage_dates].copy()
    quality_index = pd.MultiIndex.from_product([dates, columns], names=["date", "instrument"])
    quality = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                            "has_complete_funding": True, "funding_coverage_status": "complete",
                            "funding_invalid_price_count": 0}, index=quality_index)
    world_rates = pd.DataFrame(funding_rates, index=world_dates, columns=columns)
    events = pd.DataFrame({
        "funding_time": np.repeat(stage_dates.to_numpy(), count),
        "instrument": np.tile(columns.to_numpy(), len(stage_dates)),
        "funding_rate": world_rates.loc[stage_dates].to_numpy().ravel(),
        "mark_price": opens.to_numpy().ravel(),
    })
    # One declared daily event is complete in this synthetic exchange world.
    events["funding_time"] = pd.to_datetime(events["funding_time"], utc=True) + pd.Timedelta(hours=8)
    fingerprint = _fingerprint(features, eligible, quality_eligible, opens, stage=template.stage)
    accounting = hashlib.sha256((fingerprint + events.to_json(date_format="iso")
                                 + json.dumps(_identity_spec(spec), sort_keys=True)).encode()).hexdigest()
    version = control_version(spec)
    audit = {"synthetic_only": True, "export_to_real_library": False,
             "scope": "daily/already-aggregated feature search, ledger and selection; excludes raw-5m aggregation",
             "control_version": version,
             "control_spec": {**_identity_spec(spec), "state_schedule": spec.state_schedule},
             "oracle_expression_id": expression_hash(oracle_tree(spec)),
             "oracle_seeded": False, "accounting_included": True,
             "accounting_fingerprint": accounting,
             "causality": {"first_signal_effect": "open[t+2]", "signal_known_at": "close[t]",
                           "fixed_origin": spec.origin, "normalization": "same-date cross section",
                           "raw_market_values_copied": False},
             "cache_identity": {"content_fingerprint": fingerprint,
                                "operator_version": version}}
    if path_world:
        audit["identifiability"] = {
            "inputs": list(PURE_FIELDS), "independent_symmetric_permutations": True,
            "conditional_signal_gross_mean_given_either_component": 1. if spec.signal_kind == "pure_path_interaction" else None,
            "compensation": "log_cosh(strength * signal)",
            "signal_scale": 3., "raw_5m_aggregation_validated": False,
            "other_current_features_depend_on_components": False,
            "scope": "current component main effects; lagged price proxies require empirical baseline diagnosis"}
    if schedule_enabled:
        audit["state_schedule"] = {"name": spec.state_schedule, "design": dict(_STATE_SCHEDULE),
            "origin": spec.origin, "seed": spec.seed,
            "instrument_count": count, "beta_loading": "fixed centered standardized instrument-axis linspace",
            "conditional_common_gross_return_mean": 1.,
            "schedule_fingerprint": schedule_hash.hexdigest(),
            "independent_of": ["oracle_strength", "candidate_values", "account_returns", "search_results"],
            "state_evidence_source": "actual close/quote_volume through training_regime_context",
            "thresholds_overridden": False, "minimum_samples_overridden": False}
    return StageData(template.stage, features, eligible, quality_eligible, opens,
                     fingerprint, audit, funding_events=events, accounting_quality=quality)


def cutoff_consistency(template: StageData, spec: SyntheticControlSpec, cutoff) -> dict:
    """Regenerate a shorter world and check every raw feature and oracle prefix."""
    cutoff = pd.Timestamp(cutoff)
    dates, _ = _axes(template)
    if not template.stage.start <= cutoff < template.stage.end:
        raise ValueError("synthetic cutoff must be inside the requested stage")
    full = make_synthetic_stage(template, spec)
    shorter = replace(template, stage=Stage(template.stage.name, template.stage.start, cutoff),
                      features={name: frame.loc[:cutoff] for name, frame in template.features.items()})
    truncated = make_synthetic_stage(shorter, spec)
    differences = {}
    for name in sorted(full.features):
        a, b = full.features[name].loc[:cutoff], truncated.features[name]
        differences[name] = float(np.max(np.abs(a.to_numpy() - b.to_numpy())))
    a = evaluate_tree(oracle_tree(spec), full.features, full.eligible).loc[:cutoff]
    b = evaluate_tree(oracle_tree(spec), truncated.features, truncated.eligible)
    if not a.isna().equals(b.isna()):
        raise AssertionError("synthetic oracle prefix missingness changed")
    finite = a.notna().to_numpy()
    oracle_diff = float(np.max(np.abs(a.to_numpy()[finite] - b.to_numpy()[finite])))
    return {"passed": max(*differences.values(), oracle_diff) <= 1e-12,
            "max_abs_diff": max(*differences.values(), oracle_diff),
            "oracle_max_abs_diff": oracle_diff, "feature_max_abs_diff": differences,
            "cutoff": str(cutoff.date()), "finite_oracle_cells": int(finite.sum()),
            "full_last_date": str(dates[-1].date()), "synthetic_only": True}


def evaluate_oracle(data: StageData, config, spec: SyntheticControlSpec | None = None) -> dict:
    """Side-channel real fitness, parameter and dual ledgers after the search.

    A baseline-guided config requires the main search's already frozen baseline
    bank; missing comparison evidence never silently becomes a passing oracle.
    This function cannot append an oracle to the GA population or real bank.
    """
    from factor_common.labels import make_labels
    from .cost_fitness import (evaluate_dual_window, score_all_costs, training_parameter_stability,
                              parameter_admission, training_regime_check, training_regime_context,
                              cross_regime_evidence, regime_coverage, cost_profile)
    from .evolution import _semantic_valid
    from .search_budget import accounting_budget, backtest_category
    if data.audit.get("synthetic_only") is not True:
        raise ValueError("oracle evaluation is restricted to synthetic controls")
    recorded_spec = SyntheticControlSpec(**data.audit["control_spec"])
    if spec is not None and spec != recorded_spec:
        raise ValueError("oracle spec differs from the generated synthetic world")
    spec = recorded_spec
    # The side channel cannot change later GA/gate caches or candidate records.
    data = replace(data, fitness_diagnostics=deepcopy(data.fitness_diagnostics),
                   baseline_evidence=deepcopy(data.baseline_evidence),
                   selection_evidence=deepcopy(data.selection_evidence),
                   reference_evidence=deepcopy(data.reference_evidence))
    tree = oracle_tree(spec)
    _semantic_valid(tree, config)
    if config.baseline_guided_search and not data.baseline_evidence.get("ready"):
        raise ValueError("oracle comparison requires the search's frozen baseline bank")
    values = evaluate_tree(tree, data.features, data.eligible).loc[data.opens.index]
    labels = make_labels(data.opens, config.hold_days)
    # Charge the isolated data identity itself: an enclosing budget bound to
    # the main search StageData cannot see backtests against this clone.
    with accounting_budget(data, None, enabled=True) as budget:
        with backtest_category("oracle_fitness"):
            score, eligible, reasons, direction, diagnostics = score_all_costs(
                values, labels, data, config, node_count(tree), baseline_tree=tree)
        identifier = expression_hash(tree)
        data.fitness_diagnostics[identifier] = diagnostics
        start = (data.stage.start.to_period("Q") + 1).start_time
        with backtest_category("oracle_dual_ledger"):
            dual = evaluate_dual_window(values, data, config, direction, start, data.stage.end,
                                        include_positions=config.cross_regime_elites)
        with backtest_category("oracle_parameter_neighbors"):
            parameter = training_parameter_stability(tree, direction, data, config,
                                                    dual["all_costs"]["metrics"])
        base_score = score
        adjusted, parameter_eligible, parameter_reasons = parameter_admission(
            score, eligible, reasons, parameter, config) if config.training_parameter_stability else (score, eligible, reasons)
        diagnostics["training_parameter_stability"] = parameter
        state = {"passed": True, "status": "not_applicable", "reasons": []}
        coverage = None
        if config.cross_regime_elites:
            context = training_regime_context(data, config)
            coverage = regime_coverage(context, data.opens.loc[start:].index,
                config.training_min_state_days if config.state_evidence_selection else config.min_quarter_days,
                profile=cost_profile(config, direction))
            try:
                if config.state_evidence_selection:
                    state = training_regime_check(values, data, config, direction, context, dual=dual)
                else:
                    regime = cross_regime_evidence(dual, data, config, context, start=start)
                    state = {"passed": regime["passed"], "status": "passed" if regime["passed"] else "failed",
                             "training_regimes": regime, "reasons": [] if regime["passed"] else ["training market-state performance fails"]}
            except ValueError as exc:
                state = {"passed": False, "status": "unverified", "reasons": [str(exc)]}
            diagnostics["cross_regime_selection"] = state
        training_passed = bool(parameter_eligible and state["passed"])
        from .temporal import pending_state_evidence, pending_regime_evidence
        pending = (not training_passed and pending_state_evidence(diagnostics, parameter_reasons, adjusted, config)
                   and pending_regime_evidence(state))
        backtest_budget = budget.report()
    return {"synthetic_only": True, "oracle_seeded": False,
            "expression_id": identifier, "ast": asdict(tree), "score": list(adjusted),
            "base_score": list(base_score),
            "base_eligible": bool(eligible), "reasons": list(reasons),
            "direction": direction, "diagnostics": diagnostics,
            "additional_training_backtest_calls": backtest_budget["used"],
            "backtest_budget": backtest_budget,
            "training_parameter_stability": parameter,
            "cross_regime_selection": state, "coverage_preflight": coverage,
            "training_admission_passed": training_passed,
            "pending_state_validation": pending,
            "admission_checks": {"base_passed": bool(eligible),
                "parameter_stage_passed": bool(parameter_eligible),
                "parameter_reasons": list(parameter_reasons),
                "regime_status": state["status"], "regime_passed": state["passed"],
                "training_admission_passed": training_passed},
            "accounts": {name: {"metrics": item["metrics"], "days": len(item["returns"]),
                                 "start": str(item["returns"].index[0].date()),
                                 "end": str(item["returns"].index[-1].date())}
                         for name, item in dual.items()},
            "final_admission": "not_evaluated_here; oracle is a diagnostic side channel"}
