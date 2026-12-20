"""One validation-evidence and acceptance path for the CLI and synthetic pilots.

The first synthetic pilot re-implemented part of ``cli._validate`` by hand and
omitted the ``three_day_accounts`` block that ``select_validation`` requires
whenever ``cross_regime_elites`` is on. A candidate that cleared every gate it
was shown was then rejected as a *performance* failure. This module is the
single implementation both entry points use, so a missing block is reported as
missing evidence instead of silently becoming a policy rejection.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .config import Stage
from .selection import ValidationSelectionResult, select_validation

# Evidence blocks that only exist when the corresponding configuration switch is
# on. Their absence from an outcome is an experiment error, never a failed gate.
# Base scalars (direction, coverage, Sharpe) are produced unconditionally by
# ``validation_evidence_document``; if one is absent the historical gate
# semantics still apply, so they are not part of the completeness contract.
_FLAG_EVIDENCE = {
    "cross_regime_elites": ("three_day_accounts",),
    "signal_breadth_gate": ("signal_breadth",),
    "exposure_residual_mode": ("exposure_residual",),
    "validation_stability": ("cost_stability",),
}

_BASE_EVIDENCE = (
    "direction", "day_coverage", "cell_coverage", "quarter_valid_days",
    "all_costs_cumulative_return", "net_sharpe",
)


class EvidenceIncomplete(ValueError):
    """Required validation evidence is absent; this is an experiment error."""


def required_evidence(config: Any) -> tuple[str, ...]:
    """Every *configuration-dependent* evidence block the gates will read.

    A missing block means the harness never computed what the configured gate
    asks for. That is an experiment error, not a candidate that failed a gate.
    """
    keys: list[str] = []
    if _value(config, "cross_regime_elites", False):
        keys.append("three_day_accounts")
    if _value(config, "signal_breadth_gate", False):
        keys.append("signal_breadth")
    if _value(config, "exposure_residual_mode", "off") == "gate":
        keys.append("exposure_residual")
    if _value(config, "validation_stability", False):
        keys.append("cost_stability")
    if _value(config, "reference_factor", False):
        keys.append("incremental" if _value(config, "training_reference_objective",
                                            "similarity_penalty") != "similarity_only"
                    else "reference_similarity")
    if _value(config, "validation_parameter_stability", False):
        keys.append("parameter_stability")
    if _value(config, "required_execution_interval", None) is not None:
        keys.append("horizon_execution")
    return tuple(dict.fromkeys(keys))


def assert_evidence_complete(outcomes: Mapping[str, Mapping[str, Any]], config: Any) -> None:
    """Refuse to score acceptance when a configured evidence block is absent."""
    required = required_evidence(config)
    missing = {
        candidate_id: [key for key in required if key not in result]
        for candidate_id, result in outcomes.items()
    }
    missing = {key: value for key, value in missing.items() if value}
    if missing:
        detail = "; ".join(
            f"{candidate_id}: {', '.join(keys)}" for candidate_id, keys in sorted(missing.items()))
        raise EvidenceIncomplete(
            f"required validation evidence is missing ({detail}); "
            "this is an experiment error, not a failed gate")


def _value(config: Any, name: str, default: Any) -> Any:
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def _field(candidate: Any, name: str) -> Any:
    """Read a candidate field whether it is a mapping or a dataclass."""
    return candidate.get(name) if isinstance(candidate, Mapping) else getattr(candidate, name)


def validation_evidence(candidate: Any, stage_data: Any, config: Any) -> dict[str, Any]:
    """Compute gate evidence from the bounded validation panel, never defaults."""
    from factor_common.labels import make_labels
    from factor_common.metrics import _daily_ic
    from .daily_intraday.evaluator import evaluate_tree

    tree = _field(candidate, "tree")
    direction = _field(candidate, "direction")
    values = evaluate_tree(tree, stage_data.features, stage_data.eligible)
    values = values.loc[stage_data.opens.index]
    labels = make_labels(stage_data.opens, config.hold_days)
    quality = stage_data.quality_eligible.fillna(False).astype(bool)
    daily = _daily_ic(values.where(quality), labels.where(quality))
    daily = daily.loc[(daily["n_pairs"] >= config.min_pairs)
                      & pd.to_numeric(daily["rank_ic"], errors="coerce").notna()].copy()
    daily["directed_ic"] = daily["rank_ic"] * direction
    eligible_days = int(quality.any(axis=1).sum())
    valid_days = int(len(daily))
    denominator = int(quality.to_numpy(dtype=bool).sum())
    observed = int(values.where(quality).notna().to_numpy().sum())
    quarters = pd.to_datetime(daily["date"]).dt.quarter if valid_days else pd.Series(dtype="int64")
    evidence = {
        "direction": direction,
        "day_coverage": valid_days / eligible_days if eligible_days else 0.0,
        "cell_coverage": observed / denominator if denominator else 0.0,
        "quarter_valid_days": {f"Q{quarter}": int((quarters == quarter).sum())
                               for quarter in range(1, 5)},
        "mean_ic": float(daily["directed_ic"].mean()) if valid_days else None,
        "quarter_means": {f"Q{quarter}": (float(daily.loc[quarters == quarter, "directed_ic"].mean())
                                          if bool((quarters == quarter).any()) else None)
                          for quarter in range(1, 5)},
        "values_fingerprint": stage_data.fingerprint,
    }
    if config.signal_breadth_gate:
        from .cost_fitness import signal_breadth_evidence
        evidence["signal_breadth"] = signal_breadth_evidence(
            values.where(quality), config, direction)
    return evidence


def all_costs_validation_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Map the certified full-ledger metric names into validation gates."""
    return {
        "all_costs_cumulative_return": metrics.get("total_return"),
        "net_sharpe": metrics.get("sharpe"),
        "turnover": metrics.get("turnover", 0.0),
    }


def validation_evidence_document(
    candidate: Any, stage_data: Any, config: Any, metrics: dict[str, Any], *,
    replay_artifact: str | None = None,
) -> dict[str, Any]:
    """Build every evidence block the configured acceptance gates will read."""
    from .cost_fitness import evaluate_dual_window, evaluate_cost_window, funding_adverse_evidence

    evidence = validation_evidence(candidate, stage_data, config)
    direction = _field(candidate, "direction")
    tree = _field(candidate, "tree")
    values = None

    def _values():
        nonlocal values
        if values is None:
            from .daily_intraday.evaluator import evaluate_tree
            values = evaluate_tree(tree, stage_data.features, stage_data.eligible
                                   ).loc[stage_data.opens.index]
        return values

    if config.cross_regime_elites:
        dual = evaluate_dual_window(
            _values(), stage_data, config, direction,
            stage_data.stage.start, stage_data.stage.end)
        evidence["three_day_accounts"] = {
            "trading_net": dual["trading_net"]["metrics"],
            "all_costs": dual["all_costs"]["metrics"],
            "adverse_funding": funding_adverse_evidence(dual, config),
        }
    if config.validation_stability:
        from .cost_fitness import validation_cost_stability
        evidence["cost_stability"] = validation_cost_stability(
            _values(), stage_data, config, direction)
    if config.horizon_diagnostics:
        from .horizon import assess_horizon_execution
        evidence["horizon_execution"] = assess_horizon_execution(
            _values(), stage_data, config, direction)
    if config.reference_factor or config.validation_parameter_stability:
        from .incremental import incremental_evidence, parameter_stability, similarity_evidence
        if config.reference_factor:
            _, returns, positions = evaluate_cost_window(
                _values(), stage_data, config, direction,
                stage_data.stage.start, stage_data.stage.end, include_positions=True)
            best_quarter = (evidence.get("cost_stability") or {}).get("best_quarter")
            if config.training_reference_objective == "similarity_only":
                evidence["reference_similarity"] = similarity_evidence(
                    returns, positions, stage_data, config,
                    start=stage_data.stage.start, end=stage_data.stage.end)
            else:
                evidence["incremental"] = incremental_evidence(
                    returns, positions, stage_data, config,
                    start=stage_data.stage.start, end=stage_data.stage.end,
                    exclude_period=best_quarter)
        if config.validation_parameter_stability:
            evidence["parameter_stability"] = parameter_stability(
                candidate["tree"], direction, stage_data, config)
    evidence.update(all_costs_validation_metrics(metrics))
    if replay_artifact is not None:
        evidence["replay"] = replay_artifact
    return evidence


def build_validation_outcomes(
    candidates: Iterable[Any], stage_data: Any, config: Any, *,
    metrics_by_id: Mapping[str, dict[str, Any]],
    replay_by_id: Mapping[str, str] | None = None,
    styles: Any = None,
) -> dict[str, dict[str, Any]]:
    """Evidence for every candidate, including the blocks the gates require."""
    from .daily_intraday.features import expression_families

    outcomes: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        identifier = _field(candidate, "expression_id")
        metrics = metrics_by_id.get(identifier)
        if metrics is None:
            raise EvidenceIncomplete(
                f"missing cost-window metrics for candidate {identifier}")
        evidence = validation_evidence_document(
            candidate, stage_data, config, metrics,
            replay_artifact=(replay_by_id or {}).get(identifier))
        if styles is not None:
            from .exposure import assess_exposure_residual
            from .daily_intraday.evaluator import evaluate_tree
            values = evaluate_tree(_field(candidate, "tree"), stage_data.features,
                                   stage_data.eligible).loc[stage_data.opens.index]
            evidence["exposure_residual"] = assess_exposure_residual(
                values, stage_data, config, _field(candidate, "direction"), styles)
        evidence["feature_families"] = sorted(expression_families(_field(candidate, "tree")))
        outcomes[identifier] = evidence
    return outcomes


def evaluate_acceptance(
    candidates: Iterable[Any],
    outcomes: Mapping[str, Mapping[str, Any]],
    config: Any,
    *,
    trading_evidence: Any = None,
    window: Stage | None = None,
) -> ValidationSelectionResult:
    """Score acceptance from validation evidence only.

    The signature never sees the promotion window, so identical candidates,
    directions, training deduplication evidence and acceptance returns must
    produce identical decisions regardless of which window promoted them.
    """
    assert_evidence_complete(outcomes, config)
    return select_validation(candidates, outcomes, config, trading_evidence=trading_evidence,
                             window=window)


def acceptance_decision(
    candidate: Any, outcome: Mapping[str, Any], config: Any, *, window: Stage | None = None,
) -> dict[str, Any]:
    """One candidate's acceptance verdict with the gates that produced it."""
    identifier = (candidate.get("expression_id") if isinstance(candidate, Mapping)
                  else candidate.expression_id)
    selection = evaluate_acceptance([candidate], {identifier: outcome}, config, window=window)
    accepted = [item.get("expression_id") if isinstance(item, Mapping) else item.expression_id
                for item in selection.accepted]
    return {
        "candidate_id": identifier,
        "direction": (candidate.get("direction") if isinstance(candidate, Mapping)
                      else getattr(candidate, "direction", None)),
        "accepted": bool(accepted),
        "reasons": list(selection.rejection_reasons.get(identifier, ())),
        "evidence": dict(outcome),
    }


__all__ = [
    "EvidenceIncomplete",
    "acceptance_decision",
    "all_costs_validation_metrics",
    "assert_evidence_complete",
    "build_validation_outcomes",
    "evaluate_acceptance",
    "required_evidence",
    "validation_evidence",
    "validation_evidence_document",
]
