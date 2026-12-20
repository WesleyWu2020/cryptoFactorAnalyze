"""Frozen stages and validated configuration for daily cross-sectional GP."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

from .daily_intraday.expression import Node


@dataclass(frozen=True)
class Stage:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        start = pd.Timestamp(self.start)
        end = pd.Timestamp(self.end)
        if start > end:
            raise ValueError("stage start must be on or before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def signal_end(self) -> pd.Timestamp:
        """Legacy one-day-hold boundary; other holds must use their exit date."""
        return self.end - pd.Timedelta(days=2)


STAGES = MappingProxyType({
    "train": Stage("train", "2024-01-01", "2024-12-31"),
    "validation": Stage("validation", "2025-01-01", "2025-12-31"),
    "test": Stage("test", "2026-01-01", "2026-09-01"),
})


@dataclass(frozen=True)
class ExplicitStagePlan:
    """One frozen calibration quarter, four scoring quarters and two holdouts.

    Dates stay JSON-native so ``asdict(SearchConfig(...))`` is reloadable.
    The final quarter is independent joint evidence, not an additional outer
    test after promotion. Legacy walk-forward runners must reject this plan.
    """

    calibration_start: str
    calibration_end: str
    scoring_start: str
    scoring_end: str
    screening_start: str
    screening_end: str
    independent_start: str
    independent_end: str

    def __post_init__(self) -> None:
        stages = []
        for role, quarter_count in (("calibration", 1), ("scoring", 4),
                                    ("screening", 1), ("independent", 1)):
            dates = []
            for boundary in ("start", "end"):
                name = f"{role}_{boundary}"
                try:
                    value = pd.Timestamp(getattr(self, name))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name} must be a calendar date") from exc
                if pd.isna(value) or value.tz is not None or value != value.normalize():
                    raise ValueError(f"{name} must be a timezone-free calendar date")
                object.__setattr__(self, name, value.date().isoformat())
                dates.append(value)
            start, end = dates
            first = start.to_period("Q")
            if (start != first.start_time
                    or end != (first + quarter_count - 1).end_time.normalize()):
                raise ValueError(f"{role} requires {quarter_count} complete consecutive quarter(s)")
            if stages and start != stages[-1][1] + pd.Timedelta(days=1):
                raise ValueError("explicit research stages must be consecutive and non-overlapping")
            stages.append((start, end))
        if stages[-1][1] >= STAGES["test"].start:
            raise ValueError("explicit research stages cannot access 2026")

    @property
    def calibration_stage(self) -> Stage:
        return Stage("walk_forward_calibration", self.calibration_start, self.calibration_end)

    @property
    def scoring_stage(self) -> Stage:
        return Stage("walk_forward_scoring", self.scoring_start, self.scoring_end)

    @property
    def training_stage(self) -> Stage:
        return Stage("walk_forward_train", self.calibration_start, self.scoring_end)

    @property
    def screening_stage(self) -> Stage:
        return Stage("walk_forward_validation", self.screening_start, self.screening_end)

    @property
    def independent_stage(self) -> Stage:
        # Existing quarterly execution/parameter checks recognize this name.
        # Its exclusive independent role is committed by the explicit runner.
        return Stage("walk_forward_promotion", self.independent_start, self.independent_end)

    def asdict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, init=False)
class SearchConfig:
    search_strategy: str = "genetic"
    seed: int = 42
    population: int = 200
    generations: int = 20
    max_depth: int = 4
    max_nodes: int = 15
    max_history: int = 180
    windows: tuple[int, ...] = (3, 5, 10, 20, 40, 60)
    lags: tuple[int, ...] = (1, 3, 5, 10)
    crossover_probability: float = 0.6
    mutation_probability: float = 0.3
    copy_probability: float = 0.1
    min_pairs: int = 20
    min_quarter_days: int = 45
    min_day_coverage: float = 0.8
    min_cell_coverage: float = 0.8
    min_all_costs_sharpe: float = 1.0
    correlation_limit: float = 0.9
    return_correlation_limit: float = 0.8
    position_overlap_limit: float = 0.7
    min_overlap_days: int = 120
    validation_limit: int = 20
    frozen_limit: int = 5
    n_groups: int = 10
    render_reports: bool = True
    cache_bytes: int = 268435456
    enable_funding_features: bool = False
    max_attempts: int = 10000
    tournament_size: int = 2
    parent_block_rank: bool = False
    initial_trees: tuple[Node, ...] = ()
    evaluate_candidate: Any = None
    hold_days: int = 1
    fitness_mode: str = "legacy_ic"
    stability_penalty: float = 0.5
    worst_quarter_penalty: float = 1.0
    complexity_penalty: float = 0.001
    drawdown_penalty: float = 1.0
    family_diversity: bool = False
    family_candidate_limit: int = 2
    validation_stability: bool = False
    validation_min_positive_quarters: int = 3
    validation_max_quarter_loss: float = 0.10
    validation_max_profit_concentration: float = 0.60
    validation_cost_multiplier: float = 1.5
    reference_factor: str | None = None
    reference_similarity_penalty: float = 1.0
    training_reference_objective: str = "similarity_penalty"
    validation_parameter_stability: bool = False
    exposure_residual_mode: str = "off"
    horizon_diagnostics: bool = False
    prediction_horizons: tuple[int, ...] = (1, 3, 7, 14)
    execution_intervals: tuple[int, ...] = (1, 3, 7)
    parameter_perturbation: float = 0.20
    parameter_min_positive_fraction: float = 0.75
    training_parameter_stability: bool = False
    training_parameter_stability_top_k: int = 5
    training_parameter_stability_penalty: float = 1.0
    validation_min_incremental_sharpe: float = 0.0
    stability_mode: str = "legacy_quarters"
    concentration_penalty: float = 0.5
    leave_best_out_penalty: float = 0.5
    # Optional soft penalty on cross-quarter net Sharpe dispersion. It is
    # subtracted from the time-series training objective (absolute robust
    # score and, for portfolio_incremental_sharpe, from the incremental
    # Sharpe delta) without adding a new hard rejection gate. Default 0.0
    # keeps every historical configuration fingerprint unchanged.
    quarter_dispersion_penalty: float = 0.0
    # Opt-in research controls (defaults preserve every historical config).
    # rank_ic_objective: rank the training population by the signed daily
    # cross-sectional rank-IC HAC t-statistic instead of the ledger Sharpe.
    # training_gate_mode="soft": convert the ledger admission gates in
    # aggregate_cost_score into a bounded soft penalty on the objective.
    rank_ic_objective: bool = False
    residual_ic_weight: float = 0.0
    residual_input_scale: str = "raw"
    economic_templates: bool = False
    enumerate_simple: bool = False
    nominate_checked_archive: bool = False
    training_gate_mode: str = "hard"
    training_gate_penalty: float = 0.05
    # Coverage-style diversity caps (0 = disabled). They bound how many
    # candidates sharing one terminal field / structural skeleton may reach
    # the training shortlist and the frozen set.
    terminal_field_candidate_limit: int = 0
    skeleton_candidate_limit: int = 0
    # Explicit external-signal x legacy-state conditional templates inside
    # constrained_templates generation (requires constrained_templates).
    external_state_templates: bool = False
    validation_min_remaining_return: float = 0.0
    validation_min_remaining_sharpe: float = 0.0
    structured_mutation: bool = False
    mutation_weights: tuple[float, ...] = (0.35, 0.25, 0.15, 0.25)
    semantic_generation: bool = False
    dimensionless_probability: float = 0.75
    behavior_diversity: bool = False
    behavior_cell_capacity: int = 2
    layered_elites: bool = False
    quality_diversity_elites: bool = False
    exploration_fraction: float = 0.30
    dsr_diagnostics: bool = False
    dsr_effective_trials: tuple[int, ...] = (1, 10, 100)
    robust_net_objective: bool = False
    net_lcb_z: float = 1.0
    net_hac_lags: int = 10
    parameter_plateau_fitness: bool = False
    adaptive_variation: bool = False
    stagnation_patience: int = 3
    early_stop_patience: int = 8
    signal_breadth_gate: bool = False
    max_dominant_tie_fraction: float = 0.4
    min_signal_breadth_day_fraction: float = 0.8
    min_net_side_multiple: float = 0.5
    max_net_side_multiple: float = 1.5
    min_net_gross_fraction: float = 0.8
    required_execution_interval: int | None = None
    cross_regime_elites: bool = False
    state_evidence_selection: bool = False
    training_min_state_days: int = 45
    state_evidence_exploration_capacity: int = 2
    separate_parameter_evidence: bool = False
    route_aware_variation_feedback: bool = False
    variation_decision_credit: bool = False
    behavior_account_search: bool = False
    raw_account_reuse: bool = False
    min_regime_positive_fraction: float = 0.5
    max_regime_state_loss: float = 0.10
    min_trading_net_sharpe: float = 0.0
    max_adverse_funding_loss: float = 0.10
    intraday_daily_features: bool = False
    require_intraday_feature: bool = False
    intraday_sampling_probability: float = 0.0
    # Archived closed-UTC-day external panels (Binance derivatives, Bybit
    # funding/OI, spot-perp ratios). Opt-in so historical configs keep their
    # feature space, fingerprints and search behaviour byte-for-byte.
    external_daily_features: bool = False
    # When enabled every candidate tree must contain at least one external
    # daily terminal, so daily price/volume fields can only act as
    # conditioning variables instead of reproducing legacy factors alone.
    require_external_feature: bool = False
    chronological_search: bool = False
    screening_min_state_days: int = 15
    screening_allow_unobserved_states: bool = False
    chronological_promotion: bool = False
    intraday_aggregation_version: str = "closed_utc_288_v2"
    intraday_tolerant_operators: bool = False
    search_space: str = "mixed"
    terminal_whitelist: tuple[str, ...] | None = None
    constrained_templates: bool = False
    baseline_guided_search: bool = False
    fixed_baseline_bank: str = "standard"
    baseline_min_daily_improvement: float = 0.0
    evidence_bootstrap_repeats: int = 999
    evidence_block_days: int = 10
    evidence_alpha: float = 0.05
    evidence_seed: int = 1049
    baseline_comparison_mode: str = "qualified"
    mechanism_context_templates: bool = False
    temporal_state_selection: bool = False
    temporal_robust_objective: bool = False
    state_risk_separation: bool = False
    graded_exploration_feedback: bool = False
    bounded_pareto_progress: bool = False
    complete_state_coverage_preflight: bool = False
    research_stage_plan: ExplicitStagePlan | None = None
    pending_state_validation_limit: int = 0
    state_coverage_policy: str = "require_complete"
    separate_research_parent_pools: bool = False
    research_parent_repair_capacity: int = 1
    temporal_state_min_days: int = 30
    temporal_state_min_blocks: int = 2
    temporal_quality_tolerance: float = 0.05
    legal_variation: bool = False
    exploration_niches: bool = False
    exploration_niche_capacity: int = 2
    exploration_candidate_lifetime: int = 2
    exploration_parent_use_limit: int = 4
    exploration_incremental_pareto: bool = False
    exploration_opportunity_protection: bool = False
    exploration_min_effective_offspring: int = 2
    exploration_max_age: int = 4
    search_evaluation_budget: int | None = None
    exploration_robust_selection: bool = False
    exploration_parameter_check_top_k: int = 2
    exploration_parameter_backtest_budget: int = 96
    exploration_repair_capacity: int = 2
    diagnostic_variation: bool = False
    diagnostic_variation_floor: float = 0.20
    diagnostic_variation_min_trials: int = 4
    incremental_variation_feedback: bool = False
    mechanism_local_variation: bool = False
    search_backtest_budget: int | None = None
    feedback_batch_size: int | None = None
    feedback_completion_reserve: int = 24
    demand_feedback_reserve: bool = False
    semantic_local_variation: bool = False
    mechanism_discovery_fraction: float = 0.20
    fresh_edit_parent_selection: bool = False
    decision_value_parameter_checks: bool = False
    parameter_learning_fraction: float = 0.25
    research_cycle_budget_fraction: float = 0.0
    symmetric_interaction_templates: bool = False
    scheduled_discovery_continuation: bool = False
    pair_discovery_budget_fraction: float = 0.0
    route_aware_parent_budget: bool = False
    matched_template_prior: bool = False

    def __init__(self, **overrides: Any) -> None:
        unknown = set(overrides) - set(self.__dataclass_fields__)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise TypeError(f"Unknown configuration keys: {names}")
        for name, field in self.__dataclass_fields__.items():
            value = overrides.get(name, field.default)
            if name == "research_stage_plan" and value is not None:
                if isinstance(value, dict):
                    value = ExplicitStagePlan(**value)
                elif not isinstance(value, ExplicitStagePlan):
                    raise TypeError("research_stage_plan must be a stage-plan object or None")
            if name in {"windows", "lags", "initial_trees", "mutation_weights", "dsr_effective_trials",
                        "prediction_horizons", "execution_intervals"}:
                if not isinstance(value, (list, tuple)):
                    raise TypeError(f"{name} must be a list or tuple")
                value = tuple(value)
            if name == "terminal_whitelist" and value is not None:
                if not isinstance(value, (list, tuple)):
                    raise TypeError("terminal_whitelist must be a list, tuple or None")
                value = tuple(value)
            object.__setattr__(self, name, value)
        self._validate()

    def _validate(self) -> None:
        if type(self.parent_block_rank) is not bool:
            raise TypeError("parent_block_rank must be boolean")
        if self.parent_block_rank and not (
                self.layered_elites and self.fitness_mode == "all_costs_sharpe"
                and self.stability_mode == "continuous_leave_best_out"
                and self.search_strategy == "genetic"
                and (not self.cross_regime_elites or self.chronological_search)):
            raise ValueError("parent_block_rank requires continuous training-only cost elites")
        for name in ("state_evidence_selection", "separate_parameter_evidence",
                     "route_aware_variation_feedback", "behavior_account_search", "raw_account_reuse",
                     "demand_feedback_reserve"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        for name in ("training_min_state_days", "state_evidence_exploration_capacity"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.state_evidence_selection and not (self.cross_regime_elites and self.chronological_search):
            raise ValueError("state evidence selection requires chronological cross-regime elites")
        if self.separate_parameter_evidence and not (self.baseline_guided_search
                and self.baseline_comparison_mode == "valid_accounts" and self.exploration_incremental_pareto):
            raise ValueError("separate parameter evidence requires dual-ledger valid-account baseline search")
        if self.route_aware_variation_feedback and not (self.separate_parameter_evidence
                and self.incremental_variation_feedback and self.decision_value_parameter_checks):
            raise ValueError("route-aware feedback requires frozen routes and decision-value feedback")
        if self.behavior_account_search and not (self.separate_parameter_evidence
                and self.chronological_search and self.search_backtest_budget is not None):
            raise ValueError("behavior-account search requires bounded chronological route qualification")
        if self.raw_account_reuse and (self.fitness_mode != "all_costs_sharpe" or self.search_backtest_budget is None):
            raise ValueError("raw-account reuse requires cost fitness and a bounded backtest budget")
        if self.search_strategy not in {"genetic", "random", "baseline"}:
            raise ValueError("search_strategy must be genetic, random or baseline")
        if self.fixed_baseline_bank not in {"standard", "pressure_response_v1"}:
            raise ValueError("unknown fixed baseline bank")
        if self.fixed_baseline_bank == "pressure_response_v1" and not (
                self.intraday_daily_features and self.intraday_aggregation_version == "closed_utc_event_response_v4"
                and self.search_strategy == "baseline" and self.baseline_guided_search):
            raise ValueError("pressure-response bank requires opt-in v4 baseline-only research")
        if self.search_strategy != "genetic":
            if not (self.chronological_search and self.baseline_guided_search
                    and self.search_backtest_budget is not None and self.layered_elites):
                raise ValueError("search controls require bounded chronological baseline search with checked elites")
            if self.initial_trees:
                raise ValueError("search controls cannot receive initial winner seeds")
        for name in ("legal_variation", "exploration_niches", "exploration_incremental_pareto",
                     "exploration_opportunity_protection", "exploration_robust_selection",
                     "diagnostic_variation", "incremental_variation_feedback", "mechanism_local_variation",
                     "semantic_local_variation", "fresh_edit_parent_selection", "decision_value_parameter_checks"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        for name in ("exploration_niche_capacity", "exploration_candidate_lifetime",
                     "exploration_parent_use_limit", "exploration_min_effective_offspring",
                     "exploration_max_age", "exploration_parameter_check_top_k",
                     "exploration_parameter_backtest_budget", "exploration_repair_capacity",
                     "diagnostic_variation_min_trials"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.legal_variation and not (self.structured_mutation and self.semantic_generation
                                        and self.constrained_templates):
            raise ValueError("legal_variation requires semantic structured constrained search")
        if self.exploration_niches and not (self.legal_variation and self.layered_elites
                                          and self.quality_diversity_elites):
            raise ValueError("exploration_niches requires legal variation and checked layered elites")
        if self.exploration_incremental_pareto and not (self.exploration_niches
                and self.baseline_guided_search and self.baseline_comparison_mode == "valid_accounts"):
            raise ValueError("exploration_incremental_pareto requires niches and valid dual comparison accounts")
        if self.exploration_opportunity_protection and not self.exploration_incremental_pareto:
            raise ValueError("exploration_opportunity_protection requires incremental Pareto selection")
        if self.exploration_robust_selection and not (self.exploration_incremental_pareto
                and self.training_parameter_stability and self.parameter_plateau_fitness):
            raise ValueError("exploration_robust_selection requires incremental Pareto and parameter plateau checks")
        if self.diagnostic_variation and not self.exploration_robust_selection:
            raise ValueError("diagnostic_variation requires robust exploration selection")
        if (self.incremental_variation_feedback or self.mechanism_local_variation) and not self.diagnostic_variation:
            raise ValueError("incremental/local variation requires diagnostic variation")
        if self.incremental_variation_feedback and not self.chronological_search:
            raise ValueError("incremental feedback requires training-only chronological search")
        if self.semantic_local_variation and not self.mechanism_local_variation:
            raise ValueError("semantic local variation requires mechanism local variation")
        if self.fresh_edit_parent_selection and not (self.semantic_local_variation and self.exploration_niches
                                                     and self.feedback_batch_size is not None):
            raise ValueError("fresh edit parent selection requires semantic niches and feedback batches")
        if self.decision_value_parameter_checks and self.feedback_batch_size is None:
            raise ValueError("decision value parameter checks require feedback batches")
        if self.demand_feedback_reserve and not (self.decision_value_parameter_checks
                and self.feedback_batch_size is not None and self.search_backtest_budget is not None
                and self.fitness_mode == "all_costs_sharpe"):
            raise ValueError("demand feedback reserve requires bounded cost fitness and decision-value feedback batches")
        if (type(self.parameter_learning_fraction) not in (int, float)
                or not math.isfinite(self.parameter_learning_fraction)
                or not 0 < self.parameter_learning_fraction < 1):
            raise ValueError("parameter_learning_fraction must be in (0, 1)")
        if (type(self.mechanism_discovery_fraction) not in (int, float)
                or not math.isfinite(self.mechanism_discovery_fraction)
                or not 0 < self.mechanism_discovery_fraction < 1):
            raise ValueError("mechanism_discovery_fraction must be in (0, 1)")
        if type(self.feedback_completion_reserve) is not int or self.feedback_completion_reserve < 1:
            raise ValueError("feedback_completion_reserve must be a positive integer")
        if self.feedback_batch_size is not None:
            if type(self.feedback_batch_size) is not int or self.feedback_batch_size < 1:
                raise ValueError("feedback_batch_size must be a positive integer or None")
            if not (self.incremental_variation_feedback and self.layered_elites
                    and self.search_backtest_budget is not None):
                raise ValueError("feedback batches require incremental feedback and a real backtest budget")
            if self.feedback_completion_reserve >= self.search_backtest_budget:
                raise ValueError("feedback reserve must be smaller than the total backtest budget")
        if self.search_backtest_budget is not None:
            if type(self.search_backtest_budget) is not int or self.search_backtest_budget < 1:
                raise ValueError("search_backtest_budget must be a positive integer or None")
            if not (self.chronological_search and self.baseline_guided_search
                    and self.stability_mode == "continuous_leave_best_out"):
                raise ValueError("backtest budget requires bounded chronological baseline search")
        if (isinstance(self.diagnostic_variation_floor, bool)
                or not isinstance(self.diagnostic_variation_floor, (int, float))
                or not math.isfinite(self.diagnostic_variation_floor)
                or not 0 < self.diagnostic_variation_floor <= 1):
            raise ValueError("diagnostic_variation_floor must be in (0, 1]")
        if self.exploration_opportunity_protection and self.exploration_max_age < self.exploration_candidate_lifetime:
            raise ValueError("exploration_max_age cannot be shorter than the base lifetime")
        if self.search_evaluation_budget is not None and (
                type(self.search_evaluation_budget) is not int or self.search_evaluation_budget < 1):
            raise ValueError("search_evaluation_budget must be a positive integer or None")
        if self.baseline_comparison_mode not in {"qualified", "valid_accounts"}:
            raise ValueError("invalid baseline_comparison_mode")
        for name in ("mechanism_context_templates", "temporal_state_selection",
                     "temporal_robust_objective", "variation_decision_credit",
                     "state_risk_separation", "graded_exploration_feedback",
                     "bounded_pareto_progress",
                     "complete_state_coverage_preflight", "separate_research_parent_pools"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if self.temporal_robust_objective and not (
                self.temporal_state_selection and self.robust_net_objective
                and self.state_evidence_selection and self.cross_regime_elites
                and self.required_execution_interval is None):
            raise ValueError("temporal_robust_objective requires robust temporal/state training "
                             "on the primary execution ledger")
        if self.variation_decision_credit and not self.route_aware_variation_feedback:
            raise ValueError("variation_decision_credit requires route_aware_variation_feedback")
        if self.state_risk_separation and not (self.temporal_robust_objective
                and self.separate_parameter_evidence and self.exploration_niches):
            raise ValueError("state_risk_separation requires temporal risk, separate parameters and research niches")
        if self.graded_exploration_feedback and not (self.state_risk_separation
                and self.variation_decision_credit and self.exploration_robust_selection):
            raise ValueError("graded_exploration_feedback requires separated state risk, "
                             "frozen decisions and checked exploration platforms")
        if self.bounded_pareto_progress and not (self.graded_exploration_feedback
                and self.incremental_variation_feedback and self.reference_factor
                and self.training_reference_objective == "similarity_only"):
            raise ValueError("bounded_pareto_progress requires graded incremental feedback "
                             "and an explicit similarity-only reference library")
        if self.complete_state_coverage_preflight and not (self.temporal_state_selection
                and self.state_evidence_selection and self.chronological_search):
            raise ValueError("complete state preflight requires chronological temporal/state evidence")
        if self.state_coverage_policy not in {"require_complete", "research_only"}:
            raise ValueError("state_coverage_policy must be require_complete or research_only")
        if self.state_coverage_policy == "research_only" and not self.complete_state_coverage_preflight:
            raise ValueError("research-only coverage policy requires complete preflight")
        if self.research_stage_plan is not None and not (self.chronological_search
                and self.chronological_promotion and self.temporal_state_selection
                and self.complete_state_coverage_preflight):
            raise ValueError("research_stage_plan requires chronological promotion, "
                             "temporal states and complete coverage preflight")
        if type(self.symmetric_interaction_templates) is not bool:
            raise TypeError("symmetric_interaction_templates must be boolean")
        if self.symmetric_interaction_templates and not self.legal_variation:
            raise ValueError("symmetric interactions require legal variation")
        if type(self.scheduled_discovery_continuation) is not bool:
            raise TypeError("scheduled_discovery_continuation must be boolean")
        if self.scheduled_discovery_continuation and not (self.fresh_edit_parent_selection
                and self.layered_elites and self.feedback_batch_size and self.search_backtest_budget):
            raise ValueError("scheduled discovery continuation requires bounded fresh-edit batches")
        if (type(self.pair_discovery_budget_fraction) not in (int, float)
                or not math.isfinite(self.pair_discovery_budget_fraction)
                or not 0 <= self.pair_discovery_budget_fraction <= .3):
            raise ValueError("pair_discovery_budget_fraction must be finite in [0, .3]")
        if type(self.matched_template_prior) is not bool:
            raise TypeError("matched_template_prior must be boolean")
        if self.matched_template_prior and not (
                self.search_strategy in {"genetic", "random"} and self.behavior_account_search
                and self.feedback_batch_size and self.pair_discovery_budget_fraction
                and not self.initial_trees and not self.adaptive_variation):
            raise ValueError("matched template prior requires bounded baseline research with a pair budget")
        pair_schedule = (self.scheduled_discovery_continuation and self.search_strategy == "genetic")
        if self.pair_discovery_budget_fraction and not (
                self.symmetric_interaction_templates and (pair_schedule or self.matched_template_prior)):
            raise ValueError("pair discovery requires scheduled continuation, symmetric grammar and genetic search")
        if type(self.route_aware_parent_budget) is not bool:
            raise TypeError("route_aware_parent_budget must be boolean")
        if self.route_aware_parent_budget and not (self.separate_research_parent_pools
                and self.route_aware_variation_feedback and self.separate_parameter_evidence
                and self.graded_exploration_feedback and self.scheduled_discovery_continuation
                and self.search_strategy == "genetic"):
            raise ValueError("route-aware parent budget requires measured routes, separate pools and continuing genetic discovery")
        if (type(self.research_cycle_budget_fraction) not in (int, float)
                or not math.isfinite(self.research_cycle_budget_fraction)
                or not 0 <= self.research_cycle_budget_fraction <= .6):
            raise ValueError("research_cycle_budget_fraction must be finite in [0, .6]")
        if self.research_cycle_budget_fraction and not (self.search_backtest_budget
                and self.fresh_edit_parent_selection and self.decision_value_parameter_checks
                and self.separate_research_parent_pools and self.feedback_batch_size
                and self.graded_exploration_feedback):
            raise ValueError("research cycle budget requires measured research parents, fresh edits and bounded feedback")
        if type(self.pending_state_validation_limit) is not int or self.pending_state_validation_limit < 0:
            raise ValueError("pending_state_validation_limit must be a nonnegative integer")
        if self.pending_state_validation_limit and not (self.research_stage_plan is not None
                and self.state_risk_separation and self.separate_parameter_evidence
                and self.cross_regime_elites and self.training_parameter_stability
                and self.state_coverage_policy == "require_complete"):
            raise ValueError("pending state validation requires explicit calendar, separate risk/parameter evidence and complete coverage")
        if self.pending_state_validation_limit > self.validation_limit:
            raise ValueError("pending state validation limit exceeds validation capacity")
        if self.separate_research_parent_pools and not (self.graded_exploration_feedback
                and self.exploration_niches and self.exploration_opportunity_protection):
            raise ValueError("separate research parent pools require graded checked research niches")
        if type(self.research_parent_repair_capacity) is not int or self.research_parent_repair_capacity < 1:
            raise ValueError("research_parent_repair_capacity must be a positive integer")
        if self.separate_research_parent_pools and self.research_parent_repair_capacity > self.exploration_repair_capacity:
            raise ValueError("research repair capacity exceeds the existing repair limit")
        for name in ("temporal_state_min_days", "temporal_state_min_blocks"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        scoring_quarters = 4 if self.research_stage_plan is not None else 3
        if self.temporal_state_min_blocks > scoring_quarters:
            raise ValueError(f"temporal_state_min_blocks exceeds {scoring_quarters} scoring quarters")
        if (type(self.temporal_quality_tolerance) is not float or not math.isfinite(self.temporal_quality_tolerance)
                or self.temporal_quality_tolerance < 0):
            raise ValueError("temporal_quality_tolerance must be finite and nonnegative")
        if (self.baseline_comparison_mode != "qualified" or self.mechanism_context_templates
                or self.temporal_state_selection) and not self.baseline_guided_search:
            raise ValueError("mechanism/temporal search requires baseline_guided_search")
        if type(self.baseline_guided_search) is not bool:
            raise TypeError("baseline_guided_search must be boolean")
        for name in ("evidence_bootstrap_repeats", "evidence_block_days"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.evidence_seed) is not int or self.evidence_seed < 0:
            raise ValueError("evidence_seed must be a nonnegative integer")
        if (not isinstance(self.evidence_alpha, float) or not math.isfinite(self.evidence_alpha)
                or not 0 < self.evidence_alpha < 1):
            raise ValueError("evidence_alpha must be a finite probability")
        if (not isinstance(self.baseline_min_daily_improvement, float)
                or not math.isfinite(self.baseline_min_daily_improvement)
                or self.baseline_min_daily_improvement < 0):
            raise ValueError("baseline_min_daily_improvement must be finite and nonnegative")
        if self.baseline_guided_search and (
                not self.chronological_promotion or not self.constrained_templates
                or not self.quality_diversity_elites or not self.parameter_plateau_fitness
                or not self.cross_regime_elites or self.adaptive_variation or self.initial_trees
                or self.training_reference_objective != "similarity_only"):
            raise ValueError("baseline_guided_search requires constrained chronological promotion, "
                             "fully checked elites, fixed budgets and no external winner seeds")
        if self.baseline_guided_search and 1 / (self.evidence_bootstrap_repeats + 1) > self.evidence_alpha:
            raise ValueError("insufficient bootstrap resolution for evidence_alpha")
        if self.search_space not in {"daily", "intraday", "mixed"}:
            raise ValueError("search_space must be daily, intraday or mixed")
        if type(self.constrained_templates) is not bool:
            raise TypeError("constrained_templates must be boolean")
        if self.search_space == "intraday" and not self.intraday_daily_features:
            raise ValueError("intraday search_space requires intraday_daily_features")
        if self.search_space == "daily" and self.require_intraday_feature:
            raise ValueError("daily search_space cannot require intraday features")
        if self.terminal_whitelist is not None:
            from .daily_intraday.features import search_terminals, ALL_PATH_FIELDS, ALL_EXTERNAL_FIELDS
            names = self.terminal_whitelist
            allowed = search_terminals(self)
            allowed = (allowed - ALL_PATH_FIELDS if self.search_space == "daily" else
                       allowed & ALL_PATH_FIELDS if self.search_space == "intraday" else allowed)
            if (not names or any(not isinstance(x, str) for x in names)
                    or len(names) != len(set(names)) or not set(names) <= allowed
                    or (self.require_intraday_feature and not set(names) & ALL_PATH_FIELDS)
                    or (self.require_external_feature and not set(names) & ALL_EXTERNAL_FIELDS)):
                raise ValueError("terminal_whitelist must contain unique enabled search terminals")
        for name in ("chronological_promotion", "screening_allow_unobserved_states", "intraday_tolerant_operators"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if self.chronological_promotion and not self.chronological_search:
            raise ValueError("chronological_promotion requires chronological_search")
        if self.screening_allow_unobserved_states and not self.chronological_search:
            raise ValueError("screening_allow_unobserved_states requires chronological_search")
        if self.intraday_aggregation_version not in {"closed_utc_288_v2", "closed_utc_activity_v3", "closed_utc_event_response_v4", "closed_utc_realized_moments_v5"}:
            raise ValueError("unknown intraday_aggregation_version")
        if ((self.intraday_tolerant_operators and not (
                self.intraday_daily_features or self.external_daily_features))
                or (self.intraday_aggregation_version != "closed_utc_288_v2"
                    and not self.intraday_daily_features)):
            raise ValueError("new intraday semantics require intraday_daily_features or external_daily_features")
        if type(self.chronological_search) is not bool:
            raise TypeError("chronological_search must be boolean")
        if type(self.screening_min_state_days) is not int or self.screening_min_state_days < 1:
            raise ValueError("screening_min_state_days must be a positive integer")
        if self.chronological_search and (self.fitness_mode != "all_costs_sharpe"
                                          or self.hold_days != 3
                                          or self.stability_mode != "continuous_leave_best_out"):
            raise ValueError("chronological_search requires continuous 3-day all_costs fitness")
        for name in ("intraday_daily_features", "require_intraday_feature", "external_daily_features",
                     "require_external_feature"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if self.require_intraday_feature and not self.intraday_daily_features:
            raise ValueError("require_intraday_feature requires intraday_daily_features")
        if self.require_external_feature and not self.external_daily_features:
            raise ValueError("require_external_feature requires external_daily_features")
        if (isinstance(self.intraday_sampling_probability, bool)
                or not isinstance(self.intraday_sampling_probability, (int, float))
                or not math.isfinite(self.intraday_sampling_probability)
                or not 0 <= self.intraday_sampling_probability <= 1):
            raise ValueError("intraday_sampling_probability must be finite in [0, 1]")
        if self.intraday_sampling_probability > 0 and not self.intraday_daily_features:
            raise ValueError("intraday_sampling_probability requires intraday_daily_features")
        for name in ("robust_net_objective", "parameter_plateau_fitness", "adaptive_variation",
                     "signal_breadth_gate", "cross_regime_elites"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        for name in ("net_hac_lags", "stagnation_patience", "early_stop_patience"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.net_lcb_z) is not float or not math.isfinite(self.net_lcb_z) or self.net_lcb_z <= 0:
            raise ValueError("net_lcb_z must be a positive finite float")
        if self.robust_net_objective and (self.fitness_mode != "all_costs_sharpe"
                                         or self.stability_mode != "continuous_leave_best_out"):
            raise ValueError("robust_net_objective requires continuous all_costs fitness")
        if self.parameter_plateau_fitness and (not self.robust_net_objective
                                              or not self.quality_diversity_elites):
            raise ValueError("parameter_plateau_fitness requires robust checked quality-diversity elites")
        if self.adaptive_variation and (not self.layered_elites or not self.structured_mutation
                                       or not self.semantic_generation
                                       or self.early_stop_patience <= self.stagnation_patience):
            raise ValueError("adaptive_variation requires semantic structured layered search and early_stop_patience > stagnation_patience")
        for name in ("structured_mutation", "semantic_generation", "behavior_diversity",
                     "layered_elites", "quality_diversity_elites", "dsr_diagnostics", "horizon_diagnostics"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if len(self.mutation_weights) != 4 or any(
            type(v) is not float or not math.isfinite(v) or v < 0
            for v in self.mutation_weights
        ) or not math.isclose(sum(self.mutation_weights), 1.0):
            raise ValueError("mutation_weights must be four nonnegative floats summing to 1")
        for name in ("dimensionless_probability", "exploration_fraction"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite probability")
        if type(self.behavior_cell_capacity) is not int or self.behavior_cell_capacity < 1:
            raise ValueError("behavior_cell_capacity must be a positive integer")
        if not self.dsr_effective_trials or any(type(n) is not int or n < 1 for n in self.dsr_effective_trials):
            raise ValueError("dsr_effective_trials must contain positive integers")
        if (self.behavior_diversity or self.layered_elites or self.dsr_diagnostics) and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("research search options require all_costs_sharpe")
        if self.layered_elites and (not self.training_parameter_stability
                                   or not 0 < self.exploration_fraction < 1
                                   or self.population < 2):
            raise ValueError("layered_elites requires stability checks, population >= 2 and exploration_fraction in (0, 1)")
        if self.quality_diversity_elites and (
            not self.layered_elites
            or self.stability_mode != "continuous_leave_best_out"
            or (self.training_reference_objective != "similarity_only"
                and not self.reference_factor)
        ):
            raise ValueError(
                "quality_diversity_elites requires layered_elites, continuous_leave_best_out "
                "and a reference library for non-similarity objectives")
        if self.reference_factor not in (None, "064185107a8f267e",
                                         "064185107a8f267e+a37c60cf4492e9f1",
                                         "064185107a8f267e+a37c60cf4492e9f1+0006a47b612eaf9b",
                                         "GP_Factor"):
            raise ValueError("unsupported reference_factor")
        required_reference_history = (166 if self.reference_factor and (
            "a37c60cf4492e9f1" in self.reference_factor or self.reference_factor == "GP_Factor"
        ) else 116)
        if self.reference_factor and (type(self.max_history) is not int or self.max_history < required_reference_history):
            raise ValueError(f"reference_factor requires max_history >= {required_reference_history}")
        for name in ("validation_parameter_stability", "training_parameter_stability"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if (self.reference_factor or self.validation_parameter_stability) and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("incremental research requires all_costs_sharpe")
        if self.training_parameter_stability and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("training parameter stability requires all_costs_sharpe")
        if self.training_reference_objective not in {
            "similarity_penalty", "similarity_only", "portfolio_incremental_sharpe"
        }:
            raise ValueError(
                "training_reference_objective must be similarity_penalty, similarity_only or "
                "portfolio_incremental_sharpe"
            )
        if self.stability_mode not in {"legacy_quarters", "continuous_leave_best_out"}:
            raise ValueError(
                "stability_mode must be legacy_quarters or continuous_leave_best_out"
            )
        if self.exposure_residual_mode not in {"off", "diagnostic", "gate"}:
            raise ValueError("exposure_residual_mode must be off, diagnostic or gate")
        if self.exposure_residual_mode != "off" and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("Barra residual validation requires all_costs_sharpe")
        if self.horizon_diagnostics and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("horizon diagnostics require all_costs_sharpe")
        if self.signal_breadth_gate and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("signal breadth gate requires all_costs_sharpe")
        for name in ("max_dominant_tie_fraction", "min_signal_breadth_day_fraction",
                     "min_net_gross_fraction"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be a finite float in (0, 1]")
        if (type(self.min_net_side_multiple) is not float or
                type(self.max_net_side_multiple) is not float or
                not 0 < self.min_net_side_multiple <= 1 <= self.max_net_side_multiple or
                not math.isfinite(self.max_net_side_multiple)):
            raise ValueError("net side breadth multiples must straddle 1")
        for name in ("prediction_horizons", "execution_intervals"):
            horizons = getattr(self, name)
            if (not horizons or len(horizons) > 8 or horizons[0] != 1
                    or any(type(day) is not int or not 1 <= day <= 30 for day in horizons)
                    or tuple(sorted(set(horizons))) != horizons):
                raise ValueError(f"{name} must be sorted unique days in [1, 30], starting at 1")
        if self.required_execution_interval is not None and (
            type(self.required_execution_interval) is not int
            or not self.horizon_diagnostics
            or self.stability_mode != "continuous_leave_best_out"
            or self.required_execution_interval not in self.execution_intervals
        ):
            raise ValueError("required_execution_interval needs continuous fitness and a configured execution interval")
        if (
            self.training_reference_objective == "portfolio_incremental_sharpe"
            and not self.reference_factor
        ):
            raise ValueError(
                "training_reference_objective=portfolio_incremental_sharpe requires "
                "reference_factor"
            )
        for name in (
            "reference_similarity_penalty", "validation_min_incremental_sharpe",
            "concentration_penalty", "leave_best_out_penalty",
            "training_parameter_stability_penalty",
        ):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("validation_min_remaining_return", "validation_min_remaining_sharpe"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite float")
        for name in ("parameter_perturbation", "parameter_min_positive_fraction"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be in (0, 1)")
        for name in ("family_diversity", "validation_stability"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if type(self.family_candidate_limit) is not int or self.family_candidate_limit < 1:
            raise ValueError("family_candidate_limit must be a positive integer")
        if type(self.validation_min_positive_quarters) is not int or not 1 <= self.validation_min_positive_quarters <= 4:
            raise ValueError("validation_min_positive_quarters must be between 1 and 4")
        for name in ("validation_max_quarter_loss", "validation_max_profit_concentration"):
            v = getattr(self, name)
            if type(v) is not float or not math.isfinite(v) or not 0 < v <= 1:
                raise ValueError(f"{name} must be a finite float in (0, 1]")
        if type(self.validation_cost_multiplier) is not float or not math.isfinite(self.validation_cost_multiplier) or self.validation_cost_multiplier < 1:
            raise ValueError("validation_cost_multiplier must be a finite float >= 1")
        if (self.family_diversity or self.validation_stability) and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("family diversity and validation stability require all_costs_sharpe")
        if self.fitness_mode not in {"legacy_ic", "robust_ic", "all_costs_sharpe"}:
            raise ValueError("fitness_mode must be legacy_ic, robust_ic or all_costs_sharpe")
        if self.cross_regime_elites and (self.fitness_mode != "all_costs_sharpe"
                                         or not self.layered_elites or self.hold_days != 3):
            raise ValueError("cross_regime_elites requires layered 3-day all_costs search")
        for name in ("min_trading_net_sharpe", "max_adverse_funding_loss", "min_regime_positive_fraction",
                     "max_regime_state_loss"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite float")
        if (not 0 < self.min_regime_positive_fraction <= 1
                or not 0 <= self.max_adverse_funding_loss < 1
                or not 0 <= self.max_regime_state_loss < 1):
            raise ValueError("invalid regime/funding limits")
        for name in ("stability_penalty", "worst_quarter_penalty", "complexity_penalty", "drawdown_penalty",
                     "quarter_dispersion_penalty"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative float")
        weight = self.residual_ic_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
            raise ValueError("residual_ic_weight must be in [0, 1]")
        if weight and (not self.rank_ic_objective or self.stability_mode != "continuous_leave_best_out"):
            raise ValueError("residual_ic_weight requires continuous rank_ic_objective")
        if self.nominate_checked_archive and not self.layered_elites:
            raise ValueError("nominate_checked_archive requires layered_elites")
        if self.residual_input_scale not in ("raw", "percentile"):
            raise ValueError("unknown residual_input_scale")
        if self.economic_templates or self.enumerate_simple:
            if not (self.external_state_templates and self.intraday_tolerant_operators
                    and self.external_daily_features and self.search_strategy == "genetic"
                    and not self.initial_trees and not self.baseline_guided_search):
                raise ValueError("economic templates and enumeration require the daily external search")
            if self.enumerate_simple and (self.generations != 1 or self.economic_templates):
                raise ValueError("enumerate_simple requires a single exhaustive generation")
        for name in ("rank_ic_objective", "external_state_templates", "nominate_checked_archive",
                     "economic_templates", "enumerate_simple"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if self.training_gate_mode not in {"hard", "soft"}:
            raise ValueError("training_gate_mode must be hard or soft")
        if (type(self.training_gate_penalty) is not float
                or not math.isfinite(self.training_gate_penalty)
                or self.training_gate_penalty < 0):
            raise ValueError("training_gate_penalty must be a finite non-negative float")
        for name in ("terminal_field_candidate_limit", "skeleton_candidate_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.rank_ic_objective and self.fitness_mode != "all_costs_sharpe":
            raise ValueError("rank_ic_objective requires all_costs_sharpe")
        if self.external_state_templates and not self.constrained_templates:
            raise ValueError("external_state_templates requires constrained_templates")
        integer_fields = {
            "seed", "population", "generations", "max_depth", "max_nodes",
            "max_history", "min_pairs", "min_quarter_days", "min_overlap_days",
            "validation_limit", "frozen_limit", "n_groups", "cache_bytes", "max_attempts",
            "tournament_size", "hold_days",
            "training_parameter_stability_top_k",
        }
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")

        positive_fields = {
            "population", "generations", "max_nodes", "max_history", "min_pairs",
            "min_quarter_days", "min_overlap_days", "validation_limit", "frozen_limit", "n_groups",
            "cache_bytes", "max_attempts", "tournament_size", "hold_days",
            "training_parameter_stability_top_k",
        }
        for name in positive_fields:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_groups < 2:
            raise ValueError("n_groups must be at least 2")
        if self.seed < 0 or self.max_depth < 0:
            raise ValueError("seed and max_depth must be non-negative")

        for name in ("windows", "lags"):
            values = getattr(self, name)
            if not values or any(type(value) is not int or value <= 0 for value in values):
                raise ValueError(f"{name} must contain positive integers")
        if any(not isinstance(tree, Node) for tree in self.initial_trees):
            raise TypeError("initial_trees must contain Node instances")
        if self.evaluate_candidate is not None and not callable(self.evaluate_candidate):
            raise TypeError("evaluate_candidate must be callable or None")

        probability_fields = (
            "crossover_probability", "mutation_probability", "copy_probability",
        )
        for name in probability_fields:
            value = getattr(self, name)
            if type(value) is not float:
                raise TypeError(f"{name} must be a float")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        probability_sum = sum(getattr(self, name) for name in probability_fields)
        if not math.isclose(probability_sum, 1.0, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("probabilities must sum to 1")

        for name in ("min_day_coverage", "min_cell_coverage", "correlation_limit", "return_correlation_limit", "position_overlap_limit"):
            value = getattr(self, name)
            if type(value) is not float:
                raise TypeError(f"{name} must be a float")
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if type(self.min_all_costs_sharpe) is not float:
            raise TypeError("min_all_costs_sharpe must be a float")
        if not math.isfinite(self.min_all_costs_sharpe):
            raise ValueError("min_all_costs_sharpe must be finite")
        if type(self.enable_funding_features) is not bool:
            raise TypeError("enable_funding_features must be a boolean")
        if type(self.render_reports) is not bool:
            raise TypeError("render_reports must be a boolean")
        if self.enable_funding_features:
            raise ValueError("Funding features are unsupported until their data contract is validated")


def explicit_research_stage_plan(config: SearchConfig) -> ExplicitStagePlan | None:
    """Return the immutable plan shared by all training and evidence loaders."""
    return getattr(config, "research_stage_plan", None)


def require_research_training(stage: Stage, config: SearchConfig) -> None:
    """Authorize only the legacy training year or the exact explicit calendar."""
    plan = explicit_research_stage_plan(config)
    if plan is not None:
        if stage != plan.training_stage:
            raise ValueError("research training stage does not match the frozen explicit stage plan")
        return
    if not config.chronological_search:
        if stage != STAGES["train"]:
            raise ValueError("research search requires fixed 2024 training stage")
        return
    if stage.name != "walk_forward_train":
        raise ValueError("chronological search requires a bounded walk_forward_train stage")
    first = stage.start.to_period("Q")
    if (stage.start != first.start_time
            or stage.end != (first + 3).end_time.normalize()):
        raise ValueError("chronological training requires four complete consecutive quarters")


def load_config(path: str | Path) -> SearchConfig:
    """Load and validate a search configuration from a JSON object."""
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError("configuration JSON must contain an object")
    return SearchConfig(**payload)
