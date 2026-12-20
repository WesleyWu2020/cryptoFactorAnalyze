"""Training-only behavior niches and explicitly conditional DSR diagnostics.

Neither descriptors nor DSR are factor inputs. Bin edges are fixed before
search, never fitted on validation/test performance.
"""
from collections import defaultdict
from copy import deepcopy
import math
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


BEHAVIOR_BINS = {
    "turnover": (0.05, 0.15, 0.30),
    "reference_correlation": (-0.2, 0.2, 0.6),
    "position_overlap": (0.2, 0.5, 0.8),
    "market_beta": (-0.5, 0.0, 0.5),
}


def return_moments(returns):
    values = np.asarray(returns, dtype=float)
    if len(values) < 4 or not np.isfinite(values).all():
        return {"status": "unavailable", "reason": "short or nonfinite returns"}
    std = float(np.std(values, ddof=1))
    if std <= 1e-12:
        return {"status": "unavailable", "reason": "constant returns"}
    return {
        "status": "complete", "n": len(values),
        "daily_sharpe": float(np.mean(values) / std),
        "skew": float(skew(values, bias=False)),
        "kurtosis": float(kurtosis(values, fisher=False, bias=False)),
    }


def behavior_evidence(metrics, returns, data, comparisons):
    # Point-in-time equal-weight open-to-open market proxy. Missing prices
    # stay missing; membership comes from the preceding observation.
    membership = getattr(data, "market_membership", None)
    if membership is None:
        membership = data.eligible
    market = data.opens.pct_change(fill_method=None).where(
        membership.reindex_like(data.opens).shift(1).eq(True)
    ).mean(axis=1)
    pair = pd.concat([returns.rename("candidate"), market.rename("market")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    beta = correlation = None
    if len(pair) >= 4 and pair.market.var() > 1e-16:
        beta = float(pair.candidate.cov(pair.market) / pair.market.var())
        if pair.candidate.std() > 1e-12:
            correlation = float(pair.candidate.corr(pair.market))
    def maximum(name):
        values = [float(c[name]) for c in comparisons if c.get(name) is not None and math.isfinite(c[name])]
        return max(values) if values else None
    return {
        "turnover": metrics.get("turnover"), "market_beta": beta,
        "market_correlation": correlation,
        "reference_correlation": maximum("return_correlation"),
        "position_overlap": maximum("position_overlap"),
        "market_proxy": "point-in-time equal-weight open-to-open",
        "period_start": str(returns.index.min().date()),
        "period_end": str(returns.index.max().date()),
    }


def behavior_cell(evidence):
    return tuple(
        -1 if evidence.get(name) is None or not math.isfinite(evidence[name])
        else int(np.searchsorted(edges, evidence[name], side="right"))
        for name, edges in BEHAVIOR_BINS.items()
    )


def behavior_buckets(candidates, diagnostics, key):
    buckets = defaultdict(list)
    for candidate in sorted(candidates, key=key):
        evidence = diagnostics.get(candidate.expression_id, {}).get("behavior")
        # Coverage-invalid candidates can explore, but never masquerade as
        # a measured zero-exposure strategy.
        cell = behavior_cell(evidence) if evidence else (-1,) * len(BEHAVIOR_BINS)
        buckets[cell].append(candidate)
    return buckets


def select_behavior(candidates, limit, diagnostics, key, capacity):
    if limit <= 0:
        return []
    buckets = behavior_buckets(candidates, diagnostics, key)
    cells = sorted(buckets, key=lambda cell: (key(buckets[cell][0]), cell))
    selected = []
    for depth in range(capacity):
        for cell in cells:
            if depth < len(buckets[cell]):
                selected.append(buckets[cell][depth])
                if len(selected) == limit:
                    return selected
    return selected


def training_order(candidates, diagnostics, config):
    """One training-only order for parent selection and frozen shortlists."""
    from .evolution import _cost_key, nondominated_sort, crowding_distance
    from .temporal import selection_time_score
    items = list(candidates)
    if not config.temporal_state_selection:
        return sorted(items, key=_cost_key)
    original = {c.expression_id: c for c in items}
    vectors = [replace(c, score=(c.score[0], selection_time_score(diagnostics.get(c.expression_id, {})),
                                diagnostics.get(c.expression_id, {}).get("selection_novelty", 0.0))) for c in items]
    result = []
    # Eligible and exploratory candidates cannot compete for the same slots.
    for eligibility in (True, False):
        for supported in (True, False):
            group = [c for c in vectors if c.eligible == eligibility and np.isfinite(c.score[1]) == supported]
            for front in nondominated_sort(group):
                distances = crowding_distance(front)
                ordered = sorted(front, key=lambda c: (-distances[c.expression_id], -c.score[1],
                                                        *_cost_key(original[c.expression_id])))
                result.extend(original[c.expression_id] for c in ordered)
    return result


def exploration_key(candidate, diagnostics):
    """Legacy lexicographic order, also a deterministic fallback for missing evidence."""
    from .evolution import _objective_value
    from .daily_intraday.expression import node_count
    from .temporal import selection_time_score
    record = diagnostics.get(candidate.expression_id, {})
    score = record.get("exploration_score", candidate.score)
    delta = record.get("baseline_incremental", {}).get("lower_bound")
    return (-_objective_value(score[0]), -selection_time_score(record),
            -_objective_value(delta), node_count(candidate.tree), candidate.expression_id)


def exploration_comparison(candidate, diagnostics):
    record = diagnostics.get(candidate.expression_id, {}).get("baseline_incremental", {})
    kind = record.get("kind")
    return kind if kind in {"fixed_baseline", "incremental_child", "independent_discovery"} else "unverified"


def exploration_delta(record):
    """No cash surrogate or single-ledger fallback for a paired dual objective."""
    incremental = record.get("baseline_incremental", {})
    if incremental.get("kind") != "incremental_child":
        return None
    accounts = incremental.get("accounts", {})
    values = [accounts.get(k, {}).get("lower_bound") for k in ("all_costs", "trading_net")]
    return min(float(v) for v in values) if all(v is not None and np.isfinite(v) for v in values) else None


def absolute_training_quality(record, config, fallback=()):
    """Explicit global account quality; no mixed-score fallback in graded mode."""
    raw = record.get("exploration_score", fallback)
    value = record.get("absolute_quality") if config.graded_exploration_feedback else (raw[0] if raw else None)
    return float(value) if value is not None and np.isfinite(value) else None


def _research_accounts_allowed(record, config):
    """Known account and risk failures cannot receive an exploration slot."""
    dual = record.get("three_day_accounts", {})
    returns = [dual.get(a, {}).get("total_return") for a in ("all_costs", "trading_net")]
    sharpe = dual.get("trading_net", {}).get("sharpe")
    return (record.get("exploration_validity_passed") is True
        and all(r is not None and np.isfinite(r) and r > 0 for r in returns)
        and sharpe is not None and np.isfinite(sharpe) and sharpe > config.min_trading_net_sharpe
        and dual.get("adverse_funding", {}).get("passed") is True
        and exploration_state_evidence(record, config).get("status") not in {"failed", "invalid"})


def graded_research_allowed(record, config):
    quality = absolute_training_quality(record, config)
    return quality is not None and quality > 0 and _research_accounts_allowed(record, config)


def parent_budget_evidence(record, config):
    """Training-only main-budget eligibility; independent of certification.

    Absolute parameter stability remains separate from paired increment.
    Known library duplicates and uncertain/weak replacements use repair
    opportunities rather than the main research or reserved-cycle budget.
    """
    from .baselines import feedback_route
    route = feedback_route(record, config)
    comparisons = record.get("reference_comparison", {}).get("comparisons", [])
    measured = bool(comparisons) and all(isinstance(c.get("too_similar"), (bool, np.bool_)) for c in comparisons)
    library = ("duplicate" if measured and any(c["too_similar"] for c in comparisons) else
               "low_similarity" if measured else "not_required" if not config.reference_factor else "unverified")
    reasons = []
    if library not in {"low_similarity", "not_required"}:
        reasons.append("library_" + library)
    lower_bounds = {}
    increment = "not_required"
    if route == "replacement":
        accounts = record.get("baseline_incremental", {}).get("accounts", {})
        for name in ("all_costs", "trading_net"):
            value = accounts.get(name, {}).get("lower_bound")
            if value is not None and not isinstance(value, (bool, np.bool_)) and np.isfinite(value):
                lower_bounds[name] = float(value)
        increment = ("unverified" if len(lower_bounds) != 2 else "passed" if
            min(lower_bounds.values()) > config.baseline_min_daily_improvement
            and record.get("baseline_incremental", {}).get("passed") is True else "insufficient")
        if increment != "passed":
            reasons.append("replacement_increment_" + increment)
    elif route not in {"independent", "fixed_baseline"}:
        reasons.append("qualification_unverified")
    return {"main_budget_eligible": not reasons, "route": route, "library_status": library,
        "increment_status": increment, "dual_base_lower_bounds": lower_bounds, "reasons": reasons,
        "training_only": True, "changes_parameter_stability": False, "certification": False}


def research_parent_class(candidate, diagnostics, config):
    """Separate measured research parents from bounded structural repairs.

    A nonpositive uncertainty-adjusted quality can receive one repair slot
    only when the actual dual accounts, funding and observed risks remain
    acceptable. Missing measurements never become research evidence.
    """
    record = diagnostics.get(candidate.expression_id, {})
    state = exploration_state_evidence(record, config)
    if (state.get("status") in {"failed", "invalid"}
            or (state.get("status") == "unverified" and not state.get("research_only"))
            or not _research_accounts_allowed(record, config)):
        return "excluded"
    quality = absolute_training_quality(record, config)
    kind = exploration_comparison(candidate, diagnostics)
    if (quality is None or kind == "unverified"
            or (kind == "incremental_child" and exploration_delta(record) is None)):
        return "excluded"
    if config.route_aware_variation_feedback:
        from .baselines import feedback_route
        if feedback_route(record, config) == "unverified":
            return "excluded"
    platform = exploration_platform(record, config, candidate.score)
    if graded_research_allowed(record, config) and platform["status"] in {"passed", "not_applicable"}:
        if config.route_aware_parent_budget and not parent_budget_evidence(record, config)["main_budget_eligible"]:
            return "repair"
        return "research"
    return "repair"


def breeding_parent_class(candidate, diagnostics, config, elite_ids=()):
    if candidate.expression_id in elite_ids and not config.route_aware_parent_budget:
        return "elite"
    kind = research_parent_class(candidate, diagnostics, config)
    return "elite" if candidate.expression_id in elite_ids and kind == "research" else kind


def exploration_platform(record, config, fallback=()):
    """Measured parameter-platform evidence, separate from admission clipping."""
    quality = absolute_training_quality(record, config, fallback)
    delta = exploration_delta(record)
    if config.graded_exploration_feedback and not graded_research_allowed(record, config):
        return {"status": "failed", "quality": quality, "delta": delta}
    evidence = record.get("training_parameter_stability")
    if evidence is None:
        return {"status": "pending", "quality": quality, "delta": delta}
    if not evidence.get("applicable", True):
        return {"status": "not_applicable", "quality": quality, "delta": delta}
    neighbor = evidence.get("neighbor_absolute_objective_q25")
    complete = (evidence.get("all_absolute_neighbors_valid") is True
                and neighbor is not None and np.isfinite(neighbor) and quality is not None)
    quality = min(quality, float(neighbor)) if complete else None
    if record.get("baseline_incremental", {}).get("kind") == "incremental_child":
        neighbor_delta = evidence.get("neighbor_increment_lower_bound_q25")
        delta = (min(delta, float(neighbor_delta)) if delta is not None
                 and evidence.get("all_neighbor_increments_valid") is True
                 and neighbor_delta is not None and np.isfinite(neighbor_delta) else None)
    fraction = evidence.get("absolute_positive_fraction")
    passed = (complete and quality > 0 and fraction is not None
              and fraction >= config.parameter_min_positive_fraction)
    return {"status": "passed" if passed else "failed", "quality": quality, "delta": delta}


def exploration_vector(candidate, diagnostics, config):
    """Return comparison class, support tier and only measured objectives."""
    from .evolution import _objective_value
    from .temporal import selection_time_score
    record = diagnostics.get(candidate.expression_id, {})
    quality = _objective_value(record.get("exploration_score", candidate.score)[0])
    platform = exploration_platform(record, config, candidate.score) if config.exploration_robust_selection else None
    if platform is not None:
        quality = _objective_value(platform["quality"])
    kind = exploration_comparison(candidate, diagnostics)
    time = selection_time_score(record) if config.temporal_state_selection else None
    vector = [quality]
    tier = 0
    if kind == "incremental_child":
        delta = platform["delta"] if platform is not None else exploration_delta(record)
        if delta is None:
            tier = 2
        else:
            vector.append(delta)
    if config.temporal_state_selection:
        if np.isfinite(time):
            vector.append(time)
        else:
            tier = max(tier, 1)
    if kind == "unverified":
        tier = 2
    if platform is not None:
        tier += {"passed": 0, "not_applicable": 0, "failed": 3, "pending": 6}[platform["status"]]
    return kind, tier, tuple(vector)


def exploration_pareto_ranks(candidates, diagnostics, config):
    """NSGA-II ranks within comparison/support classes; unknown values never crowd."""
    from .evolution import nondominated_sort, crowding_distance
    from .daily_intraday.expression import node_count
    groups = defaultdict(list)
    originals = {c.expression_id: c for c in candidates}
    for candidate in originals.values():
        kind, tier, vector = exploration_vector(candidate, diagnostics, config)
        # A partially measured child's vector can differ in length. Missing
        # delta is a separate tier, not -inf at a crowding-distance boundary.
        groups[kind, tier, len(vector)].append(replace(candidate, score=vector))
    ranks = {}
    for (_, tier, _), group in groups.items():
        for depth, front in enumerate(nondominated_sort(group)):
            distances = crowding_distance(front)
            for candidate in front:
                ranks[candidate.expression_id] = (tier, depth, -distances[candidate.expression_id],
                                                   node_count(candidate.tree), candidate.expression_id)
    return ranks


def exploration_order(candidates, diagnostics, config):
    """Round-robin separate comparison classes, with Pareto selection inside each."""
    items = list({c.expression_id: c for c in candidates}.values())
    if not config.exploration_incremental_pareto:
        return sorted(items, key=lambda c: exploration_key(c, diagnostics))
    ranks = exploration_pareto_ranks(items, diagnostics, config)
    buckets = defaultdict(list)
    for candidate in items:
        buckets[exploration_comparison(candidate, diagnostics)].append(candidate)
    for bucket in buckets.values():
        bucket.sort(key=lambda c: ranks[c.expression_id])
    # Fixed baselines and cash discoveries have no fabricated delta. Uniform
    # class coverage, rather than comparing a two- and three-objective vector.
    classes = [k for k in sorted(buckets) if k != "unverified"]
    ordered = [buckets[k][depth] for depth in range(max((len(buckets[k]) for k in classes), default=0))
               for k in classes if depth < len(buckets[k])]
    return ordered + buckets.get("unverified", [])


def supported_exploration(candidates, diagnostics, config):
    """Resolve missing-evidence fallback before opportunity priority."""
    buckets = defaultdict(list)
    for candidate in candidates:
        buckets[exploration_comparison(candidate, diagnostics)].append(candidate)
    if not buckets:
        return []
    classes = sorted(k for k in buckets if k != "unverified") or ["unverified"]
    supported = []
    for kind in classes:
        bucket = buckets[kind]
        best = min(exploration_vector(c, diagnostics, config)[1] for c in bucket)
        supported.extend(c for c in bucket if exploration_vector(c, diagnostics, config)[1] == best)
    return supported


def exploration_parent(candidates, diagnostics, config, rng, *, archive=None, generation=0, pending=None):
    """Choose a comparison class before a full-bucket Pareto tournament."""
    items = list(candidates)
    if not items:
        return None
    if not config.exploration_incremental_pareto:
        contenders = [items[int(i)] for i in rng.integers(0, len(items), size=max(2, config.tournament_size))]
        return min(contenders, key=lambda c: exploration_key(c, diagnostics))
    items = supported_exploration(items, diagnostics, config)
    if archive is not None and not config.exploration_robust_selection:
        priorities = {c.expression_id: archive.opportunity_priority(c, generation, pending) for c in items}
        measured = [v for v in priorities.values() if v is not None]
        if measured:
            best = min(measured)
            items = [c for c in items if priorities[c.expression_id] == best]
    buckets = defaultdict(list)
    for candidate in items:
        buckets[exploration_comparison(candidate, diagnostics)].append(candidate)
    classes = sorted(k for k in buckets if k != "unverified") or ["unverified"]
    bucket = buckets[classes[int(rng.integers(len(classes)))]]
    ranks = exploration_pareto_ranks(bucket, diagnostics, config)
    best_tier = min(ranks[c.expression_id][0] for c in bucket)
    bucket = [c for c in bucket if ranks[c.expression_id][0] == best_tier]
    if config.exploration_robust_selection:
        front = min(ranks[c.expression_id][1] for c in bucket)
        bucket = [c for c in bucket if ranks[c.expression_id][1] == front]
        if archive is not None:
            priorities = {c.expression_id: archive.opportunity_priority(c, generation, pending) for c in bucket}
            measured = [v for v in priorities.values() if v is not None]
            if measured:
                bucket = [c for c in bucket if priorities[c.expression_id] == min(measured)]
    contenders = [bucket[int(i)] for i in rng.integers(0, len(bucket), size=max(2, config.tournament_size))]
    return min(contenders, key=lambda c: ranks[c.expression_id])


def exploration_niche(candidate, diagnostics):
    from .evolution import context_roles, temporal_roles, terminal_fields
    from .daily_intraday.features import expression_families
    if context_roles(candidate.tree):
        mechanism = "context:" + "+".join(sorted(terminal_fields(candidate.tree)))
    elif temporal_roles(candidate.tree):
        mechanism = "temporal:" + "+".join(sorted(terminal_fields(candidate.tree)))
    else:
        mechanism = "ordinary:" + "+".join(sorted(expression_families(candidate.tree)))
    # Final check failures are diagnostics; they do not create elite eligibility.
    record = diagnostics.get(candidate.expression_id, {})
    reasons = record.get("reasons", candidate.reasons)
    if record.get("elite_selection", {}).get("rejected") or any(
            "too similar" in reason or "duplicate" in reason for reason in reasons):
        failure = "redundancy"
    elif any("paired net improvement" in reason or "compatible baseline" in reason for reason in reasons):
        failure = "incremental"
    elif any("neighbor" in reason or "stability-adjusted" in reason for reason in reasons):
        failure = "parameter"
    elif any("market states" in reason for reason in reasons):
        failure = "regime"
    else:
        failure = "pending" if candidate.eligible else "quality"
    return mechanism, failure


def parent_family(candidate, diagnostics):
    """Actual measured membership, falling back to formula identity, not zero."""
    return diagnostics.get(candidate.expression_id, {}).get("position_membership_id") or candidate.expression_id


def parameter_decision(identifier, parents, diagnostics, common, config, *, base_eligible=False):
    """Prioritize evidence that can change a training decision, without a replay.

    Base bounds are upper bounds of our min(base, neighbor-q25) platform.
    Learning credit is never an admission pass or an independent test.
    """
    record = diagnostics.get(identifier, {})
    quality = absolute_training_quality(record, config)
    if (record.get("exploration_validity_passed") is not True
            or quality is None or quality <= 0):
        return {"purpose": "skip", "reason": "invalid_or_nonpositive_absolute_upper_bound"}
    time_gain = 0.
    state_credit = 0.
    if config.graded_exploration_feedback:
        if not graded_research_allowed(record, config):
            return {"purpose": "skip", "reason": "research_net_or_state_risk_failed"}
        from .temporal import selection_time_score
        times = [selection_time_score(diagnostics.get(k, {})) for k in [identifier, *parents]]
        if parents and all(np.isfinite(t) for t in times):
            time_gain = times[0] - max(times[1:])
            state_credit = min(1., max(0., time_gain) / max(abs(times[0]), abs(max(times[1:])), 1e-12))
        base_eligible = base_eligible and record.get("temporal_state", {}).get("admission_status") == "passed"
    if base_eligible:
        return {"purpose": "admission", "quality": quality}
    from .baselines import feedback_route
    route = feedback_route(record, config)
    if route == "unverified":
        return {"purpose": "skip", "reason": "missing_frozen_qualification"}
    if route in {"independent", "fixed_baseline"}:
        if common.get("status") != "absolute_measured" or identifier not in common.get("platforms", {}):
            return {"purpose": "skip", "reason": "unmeasured_absolute_accounts"}
        own = common["platforms"][identifier]
        previous = [common["platforms"].get(p) for p in parents]
        if any(p is None for p in previous):
            return {"purpose": "skip", "reason": "unmeasured_parent_absolute_accounts"}
        gain = own["absolute_lower_bound"] - max((p["absolute_lower_bound"] for p in previous),
                                                 default=own["absolute_lower_bound"])
        dual = bool(previous) and all(own["accounts"][a] >= max(p["accounts"][a] for p in previous)
                                      for a in ("all_costs", "trading_net"))
        progress = dual and (gain > 0 or (config.graded_exploration_feedback and gain >= 0 and time_gain > 0))
        return {"purpose": "learning_progress" if progress else "learning_probe",
                "quality": quality, "qualification_route": route, "state_gain": time_gain,
                "state_progress_credit": state_credit,
                "absolute_lower_bound": own["absolute_lower_bound"], "absolute_gain": gain,
                "evidence_scale": max(own["scale"], abs(own["absolute_lower_bound"]), 1e-12)}
    kind = record.get("baseline_incremental", {}).get("kind")
    if kind == "incremental_child":
        if common.get("status") != "measured" or identifier not in common.get("platforms", {}):
            return {"purpose": "skip", "reason": "unmeasured_common_base_accounts"}
        own = common["platforms"][identifier]
        predecessors = [common["platforms"].get(p) for p in parents]
        if any(p is None for p in predecessors):
            return {"purpose": "skip", "reason": "unmeasured_parent_base_accounts"}
        gain = own["delta"] - max((p["delta"] for p in predecessors), default=own["delta"])
        dual = bool(predecessors) and all(own["accounts"][a] >= max(p["accounts"][a] for p in predecessors)
                                         for a in ("all_costs", "trading_net"))
        progress = dual and (gain > 0 or (config.graded_exploration_feedback and gain >= 0 and time_gain > 0))
        result = {"purpose": "learning_progress" if progress else "learning_probe",
                  "quality": quality, "state_gain": time_gain, "state_progress_credit": state_credit,
                  "base_delta": own["delta"], "base_delta_gain": gain,
                  "evidence_scale": max(own["scale"], abs(own["delta"]), 1e-12),
                  "admission_possible_from_base_delta": own["delta"] > config.baseline_min_daily_improvement}
        # Probes provide bounded coverage; positive absolute quality alone is
        # not sufficient to consume the whole learning budget.
        return result
    if kind in {"fixed_baseline", "independent_discovery"}:
        return {"purpose": "learning_probe", "quality": quality, "comparison_class": kind}
    return {"purpose": "skip", "reason": "unverified_comparison_class"}


def _bounded_redundancy_evidence(records, config):
    """Measure both frozen library constraints; no relative-parent penalty.

    The feasible region is fixed by the existing library limits. Relative
    changes remain visible for auditing but do not create a new threshold.
    """
    evidence, reasons, identities = [], [], []
    for index, record in enumerate(records):
        label = "child" if index == 0 else f"parent_{index}"
        rows = record.get("reference_comparison", {}).get("comparisons", [])
        measured = bool(rows) and all(
            isinstance(row, dict)
            and all(isinstance(row.get(k), (int, float)) and np.isfinite(row[k])
                    for k in ("return_correlation", "position_overlap"))
            and abs(row["return_correlation"]) <= 1 and 0 <= row["position_overlap"] <= 1
            for row in rows)
        if not measured:
            reasons.append(f"{label}_missing_or_nonfinite_library_comparison")
            evidence.append({"status": "unverified"})
            identities.append(None)
            continue
        correlation = max(abs(row["return_correlation"]) for row in rows)
        overlap = max(row["position_overlap"] for row in rows)
        ids = [row.get("reference_id") for row in rows]
        identified = all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids)
        identities.append(tuple(sorted(ids)) if identified else None)
        if not identified:
            reasons.append(f"{label}_missing_or_duplicate_library_identity")
        evidence.append({"status": "measured", "return_correlation": correlation,
            "position_overlap": overlap,
            "return_correlation_slack": config.return_correlation_limit - correlation,
            "position_overlap_slack": config.position_overlap_limit - overlap})
    known_ids = [value for value in identities if value is not None]
    if len(known_ids) != len(records) or len(set(known_ids)) != 1:
        reasons.append("incomparable_library_identities")
    if evidence[0].get("status") == "measured":
        child = evidence[0]
        if child["return_correlation_slack"] <= 0:
            reasons.append("library_return_correlation_limit")
        if child["position_overlap_slack"] <= 0:
            reasons.append("library_position_overlap_limit")
        if any(row.get("too_similar") is not False for row in records[0]["reference_comparison"]["comparisons"]):
            reasons.append("library_similarity_gate")
        if records[0].get("elite_selection", {}).get("rejected"):
            reasons.append("elite_duplicate_rejected")
    return {"constraints": {"return_correlation_limit": config.return_correlation_limit,
                            "position_overlap_limit": config.position_overlap_limit},
            "measurements": evidence, "rejection_reasons": reasons,
            "feasible": not reasons}


def _bounded_progress(record, parents, config, platform, parent_quality,
                      quality_ok, time_ok, time_gain, own, predecessors, objective):
    """Bounded research credit, distinct from qualification or discovery.

    Keep measured account/time non-regression and the existing quality
    tolerance. At least one of quality, the dual account bound or time must
    improve; redundant but still feasible edits are not automatically losses.
    """
    audit = _bounded_redundancy_evidence([record, *parents], config)
    reasons = audit["rejection_reasons"]
    if not quality_ok:
        reasons.append("quality_floor_or_tolerance")
    if not time_ok:
        reasons.append("time_regression_or_missing_evidence")
    if not _research_accounts_allowed(record, config):
        reasons.append("net_accounts_or_state_risk")
    values = [own, *predecessors]
    finite = bool(predecessors) and all(isinstance(value, dict)
        and all(isinstance(value.get(k), (int, float)) and np.isfinite(value[k])
                for k in (objective, "scale")) and value["scale"] >= 0
        and all(isinstance(value.get("accounts", {}).get(a), (int, float))
                and np.isfinite(value["accounts"][a]) for a in ("all_costs", "trading_net"))
        for value in values)
    audit.update(objective=objective, quality=platform["quality"], parent_quality=parent_quality,
                 time_gain=time_gain, quality_tolerance=config.temporal_quality_tolerance)
    if not finite:
        reasons.append("missing_or_nonfinite_dual_platform")
        audit.update(feasible=False, pareto_improved=False, credit_components={})
        return False, 0., audit
    parent_bound = max(p[objective] for p in predecessors)
    gain = own[objective] - parent_bound
    account_gains = {a: own["accounts"][a] - max(p["accounts"][a] for p in predecessors)
                     for a in ("all_costs", "trading_net")}
    if gain < 0 or any(value < 0 for value in account_gains.values()):
        reasons.append("dual_account_regression")
    quality_gain = platform["quality"] - parent_quality
    improved = quality_gain > 0 or gain > 0 or time_gain > 0
    if not improved:
        reasons.append("no_objective_improvement")
    components = {
        "quality": min(1., max(0., quality_gain) / max(abs(platform["quality"]), abs(parent_quality), 1e-12)),
        "dual_bound": min(1., max(0., gain) / max(own["scale"], abs(parent_bound), 1e-12)),
    }
    from .temporal import selection_time_score
    times = [selection_time_score(r) for r in [record, *parents]]
    components["time"] = (min(1., max(0., time_gain) / max(abs(times[0]), abs(max(times[1:])), 1e-12))
                          if all(np.isfinite(t) for t in times) else 0.)
    audit.update(feasible=not reasons, pareto_improved=bool(improved),
                 objective_gain=gain, account_gains=account_gains,
                 quality_gain=quality_gain, credit_components=components)
    return not reasons, max(components.values()) if not reasons else 0., audit


def variation_failure_detail(record, lineage, outcome, config, diagnostics):
    """Describe existing evidence only; never supplies selection or reward inputs."""
    child = lineage.get("child", outcome.get("child"))
    parents = lineage.get("parents", [])
    pattern = record.get("position_membership_id")
    matching = [p for p in parents if pattern and
                diagnostics.get(p, {}).get("position_membership_id") == pattern]
    alias = record.get("rank_alias_of")
    validity = record.get("exploration_validity_passed")
    evaluation = ("exact_rank_alias" if alias else "valid" if validity is True else
                  "invalid" if validity is False else "unknown")
    offspring = ("exact_rank_alias" if alias else "same_as_parent" if matching else
                 "effective_new_position" if lineage.get("effective_offspring") is True else
                 "known_position_pattern" if lineage.get("position_novel") is False else
                 "ineffective_unknown" if lineage.get("effective_offspring") is False else "unknown")
    quality = absolute_training_quality(record, config)
    parameter = record.get("training_parameter_stability") or {}
    parameter_status = ("not_applicable" if parameter.get("applicable") is False else
                        parameter.get("absolute_stability_status", "unknown"))
    route = ((record.get("qualification") or {}).get("route", "unknown")
             if config.route_aware_variation_feedback else "legacy")
    incremental = record.get("baseline_incremental") or {}
    increment_status = ("not_required" if route in {"fixed_baseline", "independent"} else
                        "passed" if route == "replacement" and incremental.get("passed") is True else
                        "failed" if route == "replacement" and incremental.get("passed") is False else "unknown")
    state = record.get("temporal_state") or {}
    decision = lineage.get("decision_context") or {}
    return {"schema_version": 1, "observation_only": True, "child_id": child,
            "evidence_scope": "feedback observation; later candidate evidence may advance",
            "feedback_status": outcome.get("status", "pending"),
            "evaluation_status": evaluation, "rank_alias_of": alias,
            "offspring_status": offspring, "matching_parent_ids": matching,
            "absolute_quality": quality,
            "base_quality_status": "unavailable" if quality is None else "positive" if quality > 0 else "nonpositive",
            "absolute_parameter_status": parameter_status,
            "increment_status": increment_status, "qualification_route": route,
            "state_status": state.get("admission_status", "unknown"),
            "confirmed_loss_cells": list(state.get("confirmed_loss_cells", [])),
            "neighbor_state_status": parameter.get("neighbor_state_stability_status", "unknown"),
            "candidate_recorded_backtest_calls": record.get("training_backtest_calls"),
            "proposal": {"parent_ids": list(parents), "operation": lineage.get("operation"),
                         "generation": decision.get("generation"),
                         "batch_index": lineage.get("batch_index", decision.get("batch_index")),
                         **{k: lineage.get(k) for k in ("proposal_index", "first_evaluation",
                             "cached_before_proposal", "ast_changed", "position_changed",
                             "position_novel", "effective_offspring")}},
            "evidence_refs": {"fitness": f"/fitness/{child}",
                              "parameter": f"/fitness/{child}/training_parameter_stability",
                              "state": f"/fitness/{child}/temporal_state",
                              "increment": f"/fitness/{child}/baseline_incremental"},
            "reasons": list(record.get("reasons", []))}


class VariationFeedback:
    """Fold-local feedback from measured training outcomes; unknowns stay pending."""
    PRIORS = {
        "parameter": {"window": .25, "prune": 2., "ordinary_subtree": 2., "smoothing_change": 2., "signal_restore": 2.},
        "redundancy": {"window": .1, "field": 2., "ordinary_subtree": 2., "context_add": 2., "context_gate": 2.},
        "incremental": {"window": .5, "ordinary_subtree": 2., "context_add": 2., "context_gate": 2., "signal_pair": 2., "temporal_pair": 2.},
    }

    def __init__(self, config):
        self.config = config
        self.counts = defaultdict(lambda: defaultdict(int))
        self.pending, self.completed = {}, set()
        self.outcomes = {}
        self._observation_lineage, self._failure_details = {}, {}

    def multipliers(self, failure, operations, *, route=None):
        result = {}
        for op in operations:
            group = failure + "|" + (route or "unverified") if self.config.route_aware_variation_feedback else failure
            counts = self.counts[group, op]
            if self.config.incremental_variation_feedback:
                # Borrow evidence only within this search/fold. Four local
                # observations smoothly replace the operation-level prior.
                pooled = [v for (f, operation), v in self.counts.items() if operation == op
                          and (not self.config.route_aware_variation_feedback or f.endswith("|" + (route or "unverified")))]
                n = sum(v.get("measured", 0) for v in pooled)
                credit = sum(v.get("productive", 0) + .25 * v.get("progress_credit", 0.) for v in pooled)
                prior = (credit + 1.) / (n + 2.)
                strength = self.config.diagnostic_variation_min_trials
                rate = (counts.get("productive", 0) + .25 * counts.get("progress_credit", 0.)
                        + strength * prior) / (counts.get("measured", 0) + strength)
                # Prefer measured output per backtest call; unknown cost has
                # a neutral prior, never a fabricated zero-cost advantage.
                local = [v for (f, _), v in self.counts.items() if not self.config.route_aware_variation_feedback
                         or f.endswith("|" + (route or "unverified"))]
                total_n = sum(v.get("measured", 0) for v in local)
                cost_prior = (sum(v.get("backtest_calls", 0) for v in local) / total_n) if total_n else 1.
                cost = (sum(v.get("backtest_calls", 0) for v in pooled) / n) if n else cost_prior
                result[op] = self.PRIORS.get(failure, {}).get(op, 1.) * 2. * rate / max(1., cost)
                continue
            rate = ((counts["productive"] + 1.) / (counts["measured"] + 2.)
                    if counts["measured"] >= self.config.diagnostic_variation_min_trials else .5)
            result[op] = self.PRIORS.get(failure, {}).get(op, 1.) * 2. * rate
        return result

    def observe(self, lineage, diagnostics):
        refreshed = set(self.pending)
        self._observe(lineage, diagnostics)
        for row in lineage:
            if row.get("first_evaluation"):
                self._observation_lineage.setdefault(row["child"], deepcopy(row))
                refreshed.add(row["child"])
        for child in refreshed:
            row = self._observation_lineage[child]
            self._failure_details[child] = variation_failure_detail(
                diagnostics.get(child, {}), row, self.outcomes.get(child, {}), self.config, diagnostics)

    def _observe(self, lineage, diagnostics):
        if self.config.incremental_variation_feedback:
            return self._observe_incremental(lineage, diagnostics)
        for row in lineage:
            if row.get("first_evaluation") and row["child"] not in self.completed:
                self.pending.setdefault(row["child"], dict(row))
        for child, row in list(self.pending.items()):
            record = diagnostics.get(child, {})
            counts = self.counts[row.get("failure_type", "quality"), row["operation"]]
            if record.get("exploration_validity_passed") is not True or not row.get("effective_offspring"):
                counts["evaluated"] += 1
                counts["measured"] += 1
                counts["productive"] += 0
                counts["invalid_or_position_alias"] += 1
                self.outcomes[child] = {"child": child, "status": "invalid_or_position_alias", "productive": False}
                self.completed.add(child)
                del self.pending[child]
                continue
            platform = exploration_platform(record, self.config, record.get("score", ()))
            parents = [diagnostics.get(p, {}) for p in row["parents"]]
            measured_parents = [exploration_platform(p, self.config, p.get("score", ())) for p in parents]
            # min(base, neighborhood) can never rescue nonpositive base
            # quality. This is a known upper-bound failure, not a fabricated
            # neighborhood score, so it needs no expensive replay.
            raw = record.get("exploration_score", ())
            if raw and raw[0] is not None and np.isfinite(raw[0]) and raw[0] <= 0:
                counts["evaluated"] += 1
                counts["measured"] += 1
                counts["productive"] += 0
                counts["base_quality_failed"] += 1
                self.outcomes[child] = {"child": child, "status": "nonpositive_base_upper_bound", "productive": False}
                self.completed.add(child)
                del self.pending[child]
                continue
            if platform["status"] == "pending":
                continue
            if platform["status"] == "failed":
                counts["evaluated"] += 1
                counts["measured"] += 1
                counts["productive"] += 0
                counts["parameter_platform_failed"] += 1
                self.outcomes[child] = {"child": child, "status": "parameter_platform_failed", "productive": False}
                self.completed.add(child)
                del self.pending[child]
                continue
            parent_basis = "measured_platforms"
            if any(p["status"] == "pending" for p in measured_parents):
                upper = [p.get("exploration_score", ()) for p in parents]
                proven = (platform["status"] in {"passed", "not_applicable"}
                          and platform["quality"] is not None and platform["quality"] > 0
                          and all(q and q[0] is not None and np.isfinite(q[0]) for q in upper)
                          and platform["quality"] > max(q[0] for q in upper))
                if not proven:
                    continue
                measured_parents = [{"quality": float(q[0])} for q in upper]
                parent_basis = "conservative_base_upper_bounds"
            counts["evaluated"] += 1
            # Invalid computations and aliases are observed failures, not
            # novel, productive edits. Repeated cache hits never enter here.
            counts["new_positions"] += bool(row.get("effective_offspring"))
            comparable = bool(parents and platform["quality"] is not None
                              and all(p["quality"] is not None for p in measured_parents))
            if comparable:
                comparable = bool(record.get("profile") and record.get("exploration_accounting_period")
                                  and record.get("accounting_fingerprint")) and all(
                                 record.get("profile") == p.get("profile")
                                 and record.get("exploration_accounting_period") == p.get("exploration_accounting_period")
                                 and record.get("accounting_fingerprint") == p.get("accounting_fingerprint")
                                 for p in parents)
            if comparable:
                counts["measured"] += 1
                improvement = (platform["status"] in {"passed", "not_applicable"}
                               and platform["quality"] > 0
                               and platform["quality"] > max(p["quality"] for p in measured_parents))
                counts["robust_improvements"] += improvement
                comparisons = record.get("reference_comparison", {}).get("comparisons", [])
                novelty = (not self.config.reference_factor or bool(comparisons)) and not any(
                    p.get("too_similar", True) for p in comparisons)
                novelty = novelty and not record.get("elite_selection", {}).get("rejected")
                spec = record.get("baseline_incremental", {}).get("comparison_spec")
                same_anchor = bool(spec) and all(spec == p.get("baseline_incremental", {}).get("comparison_spec") for p in parents)
                increment = (platform["delta"] is not None and same_anchor
                             and platform["delta"] > self.config.baseline_min_daily_improvement)
                success = (platform["status"] in {"passed", "not_applicable"}
                           and platform["quality"] > 0 and increment and novelty)
                counts["incremental_novel_successes"] += success
                quality_credit = improvement and (novelty or row.get("failure_type") != "redundancy")
                productive = bool(row.get("effective_offspring") and (quality_credit or success))
                counts["productive"] += productive
                self.outcomes[child] = {"child": child, "status": "measured",
                    "parameter_status": platform["status"], "robust_quality": platform["quality"],
                    "parent_quality_basis": parent_basis,
                    "parent_robust_quality": max(p["quality"] for p in measured_parents),
                    "robust_improved": bool(improvement), "same_frozen_anchor": same_anchor,
                    "incremental_novel_success": bool(success), "productive": productive}
            else:
                counts["incomparable"] += 1
                self.outcomes[child] = {"child": child, "status": "incomparable", "productive": False}
            self.completed.add(child)
            del self.pending[child]

    def _observe_incremental(self, lineage, diagnostics):
        for row in lineage:
            if row.get("first_evaluation") and row["child"] not in self.completed:
                self.pending.setdefault(row["child"], deepcopy(row))
        for child, row in list(self.pending.items()):
            decision = row.get("decision_context") or {}
            if self.config.variation_decision_credit:
                valid = (isinstance(decision, dict) and decision.get("version") == 1
                    and decision.get("route") in {"replacement", "independent", "fixed_baseline", "unverified"}
                    and decision.get("failure_type") == row.get("failure_type")
                    and decision.get("operation") == row.get("operation")
                    and bool(row.get("parents")) and decision.get("parent_ids") == row["parents"]
                    and type(decision.get("generation")) is int and decision["generation"] >= 0
                    and type(decision.get("batch_index")) is int and decision["batch_index"] >= 0)
                if not valid:
                    # Historic/incomplete lineage cannot reconstruct the original
                    # policy from a child's later classification. Do not train it.
                    self.outcomes[child] = {"child": child, "status": "unattributed_decision",
                                            "productive": False, "feedback_applied": False}
                    self.completed.add(child)
                    del self.pending[child]
                    continue
            record = diagnostics.get(child, {})
            platform = exploration_platform(record, self.config, record.get("score", ()))
            parents = [diagnostics.get(p, {}) for p in row["parents"]]
            pplatforms = [exploration_platform(p, self.config, p.get("score", ())) for p in parents]
            raw = record.get("exploration_score", ())
            status = None
            if record.get("exploration_validity_passed") is not True or not row.get("effective_offspring"):
                status = "invalid_or_position_alias"
            elif (self.config.graded_exploration_feedback and (
                    absolute_training_quality(record, self.config) is None or
                    absolute_training_quality(record, self.config) <= 0)) or (
                    not self.config.graded_exploration_feedback and raw and raw[0] is not None
                    and np.isfinite(raw[0]) and raw[0] <= 0):
                status = "nonpositive_base_upper_bound"
            elif platform["status"] == "failed":
                status = "parameter_platform_failed"
            elif platform["status"] == "pending" or any(p["status"] == "pending" for p in pplatforms):
                continue
            if (status is None and self.config.feedback_batch_size is not None
                    and self.config.cross_regime_elites and not record.get("reasons")
                    and "cross_regime_selection" not in record):
                # Batch closure precedes elite selection. A promising child
                # must wait for its normal regime gate before success is learnt.
                record["variation_feedback_waiting_for"] = "training_regime_check"
                continue
            record.pop("variation_feedback_waiting_for", None)
            outcome = {"child": child, "productive": False, "progress": False, "progress_credit": 0.}
            if status is None:
                evidence = record.get("variation_common_evidence", {})
                if evidence.get("status") == "pending" or not evidence:
                    continue
                status = evidence["status"]
                comparable = bool(parents and record.get("profile") and record.get("exploration_accounting_period")
                                  and record.get("accounting_fingerprint")) and all(
                    record[k] == p.get(k) for p in parents
                    for k in ("profile", "exploration_accounting_period", "accounting_fingerprint"))
                comparable = comparable and platform["quality"] is not None and all(p["quality"] is not None for p in pplatforms)
                if self.config.bounded_pareto_progress and status in {"measured", "absolute_measured"}:
                    key = "absolute_lower_bound" if status == "absolute_measured" else "delta"
                    measured = evidence.get("platforms", {})
                    complete = all(isinstance(measured.get(identifier), dict)
                        and all(isinstance(measured[identifier].get(k), (int, float))
                                and np.isfinite(measured[identifier][k]) for k in (key, "scale"))
                        and measured[identifier]["scale"] >= 0
                        and all(isinstance(measured[identifier].get("accounts", {}).get(a), (int, float))
                                and np.isfinite(measured[identifier]["accounts"][a])
                                for a in ("all_costs", "trading_net"))
                        for identifier in [child, *row["parents"]])
                    comparable = comparable and complete
                    if not complete:
                        outcome["bounded_progress"] = {"feasible": False,
                            "rejection_reasons": ["missing_or_nonfinite_dual_platform"]}
                if not comparable:
                    status = "incomparable"
                elif status in {"measured", "absolute_measured", "independent_discovery"}:
                    parent_q = max(p["quality"] for p in pplatforms)
                    quality_ok = (platform["quality"] > 0 and platform["quality"] >=
                                  parent_q - self.config.temporal_quality_tolerance * max(abs(parent_q), 1e-12))
                    from .temporal import selection_time_score
                    times = [selection_time_score(p) for p in [record, *parents]]
                    time_ok = (all(np.isfinite(t) for t in times) and times[0] >= max(times[1:])) if self.config.temporal_state_selection else True
                    time_gain = times[0] - max(times[1:]) if all(np.isfinite(t) for t in times) else 0.
                    time_credit = (min(1., time_gain / max(abs(times[0]), abs(max(times[1:])), 1e-12))
                                   if time_gain > 0 else 0.)
                    def redundancy(p):
                        if not self.config.reference_factor:
                            return 0.
                        comparisons = p.get("reference_comparison", {}).get("comparisons", [])
                        if not all(isinstance(v.get(k), (int, float)) and np.isfinite(v[k])
                                   for v in comparisons for k in ("return_correlation", "position_overlap")):
                            return None
                        values = [max(abs(v.get("return_correlation", np.nan)), v.get("position_overlap", np.nan))
                                  for v in comparisons]
                        return max(values) if values and all(np.isfinite(v) for v in values) else None
                    duplicate_levels = [redundancy(p) for p in [record, *parents]]
                    novelty_ok = (all(v is not None for v in duplicate_levels)
                                  and duplicate_levels[0] <= max(duplicate_levels[1:]))
                    comparisons = record.get("reference_comparison", {}).get("comparisons", [])
                    low_redundancy = ((not self.config.reference_factor or bool(comparisons))
                                     and not any(c.get("too_similar", True) for c in comparisons)
                                     and not record.get("elite_selection", {}).get("rejected"))
                    improved_q = platform["quality"] > parent_q
                    outcome.update(robust_quality=platform["quality"], parent_robust_quality=parent_q,
                                   robust_improved=bool(improved_q), quality_not_degraded=bool(quality_ok),
                                   time_not_degraded=bool(time_ok), redundancy_not_degraded=bool(novelty_ok))
                    if status == "absolute_measured":
                        values = evidence["platforms"]
                        own = values[child]
                        parent_bound = max(values[p]["absolute_lower_bound"] for p in row["parents"])
                        gain = own["absolute_lower_bound"] - parent_bound
                        dual_progress = all(own["accounts"][a] >= max(values[p]["accounts"][a] for p in row["parents"])
                                            for a in ("all_costs", "trading_net"))
                        progress = quality_ok and time_ok and novelty_ok and dual_progress and (
                            gain > 0 or (self.config.graded_exploration_feedback and gain >= 0 and time_gain > 0))
                        certified = (not record.get("reasons")
                                     and record.get("cross_regime_selection", {}).get("passed") is True)
                        if self.config.graded_exploration_feedback:
                            parameter = record.get("training_parameter_stability", {})
                            certified = (certified and record.get("temporal_state", {}).get("admission_status") == "passed"
                                and (not parameter.get("applicable", True)
                                     or parameter.get("neighbor_state_stability_status") == "passed"))
                        success = (platform["quality"] > 0 and low_redundancy and certified
                                   and own["absolute_lower_bound"] > 0)
                        credit = min(1., gain / max(own["scale"], abs(parent_bound), 1e-12)) if progress else 0.
                        if self.config.graded_exploration_feedback and progress:
                            credit = max(credit, time_credit)
                        if self.config.bounded_pareto_progress:
                            progress, credit, audit = _bounded_progress(record, parents, self.config,
                                platform, parent_q, quality_ok, time_ok, time_gain, own,
                                [values[p] for p in row["parents"]], "absolute_lower_bound")
                            outcome["bounded_progress"] = audit
                        outcome.update(progress=bool(progress), progress_credit=float(credit) if not success else 0.,
                                       productive=bool(success), independent_novel_success=bool(success),
                                       incremental_novel_success=False, qualification_route=evidence["qualification_route"],
                                       absolute_lower_bound=own["absolute_lower_bound"], absolute_gain=gain)
                    elif status == "measured":
                        values = evidence["platforms"]
                        own = values[child]
                        parent_delta = max(values[p]["delta"] for p in row["parents"])
                        change = own["delta"] - parent_delta
                        # Require improvement in each account, preventing a
                        # change of the weaker account from hiding regression.
                        dual_progress = all(own["accounts"][a] >= max(values[p]["accounts"][a] for p in row["parents"])
                                            for a in ("all_costs", "trading_net"))
                        progress = quality_ok and time_ok and novelty_ok and dual_progress and (
                            change > 0 or (self.config.graded_exploration_feedback and change >= 0 and time_gain > 0))
                        success = (quality_ok and time_ok and low_redundancy
                                   and not record.get("reasons")
                                   and record.get("cross_regime_selection", {}).get("passed", True)
                                   and own["delta"] > self.config.baseline_min_daily_improvement)
                        if self.config.graded_exploration_feedback:
                            parameter = record.get("training_parameter_stability", {})
                            success = (success and record.get("temporal_state", {}).get("admission_status") == "passed"
                                and (not parameter.get("applicable", True)
                                     or parameter.get("neighbor_state_stability_status") == "passed"))
                        credit = min(1., change / max(own["scale"], abs(parent_delta), 1e-12)) if progress else 0.
                        if self.config.graded_exploration_feedback and progress:
                            credit = max(credit, time_credit)
                        if self.config.bounded_pareto_progress:
                            progress, credit, audit = _bounded_progress(record, parents, self.config,
                                platform, parent_q, quality_ok, time_ok, time_gain, own,
                                [values[p] for p in row["parents"]], "delta")
                            outcome["bounded_progress"] = audit
                        outcome.update(progress=bool(progress), progress_credit=float(credit) if not success else 0., productive=bool(success),
                                       incremental_novel_success=bool(success), paired_delta=own["delta"],
                                       parent_paired_delta=parent_delta, paired_delta_change=change,
                                       common_anchor=evidence["comparison_spec"]["anchor_id"])
                    else:
                        # Discoveries have no synthetic paired increment.
                        progress = quality_ok and time_ok and novelty_ok and improved_q
                        if self.config.bounded_pareto_progress:
                            progress = False
                            outcome["bounded_progress"] = {"feasible": False,
                                "rejection_reasons": ["missing_measured_dual_platform"]}
                        outcome.update(progress=bool(progress), progress_credit=float(progress),
                                       incremental_novel_success=False)
            from .baselines import feedback_route
            child_route = feedback_route(record, self.config)
            route = decision["route"] if self.config.variation_decision_credit else child_route
            failure = decision["failure_type"] if self.config.variation_decision_credit else row.get("failure_type", "quality")
            group = failure + "|" + route if self.config.route_aware_variation_feedback else failure
            counts = self.counts[group, row["operation"]]
            counts["evaluated"] += 1
            counts["measured"] += 1
            counts["backtest_calls"] += record.get("training_backtest_calls", 0)
            counts["productive"] += int(outcome["productive"])
            counts["progress"] += int(outcome["progress"])
            counts["progress_credit"] += outcome["progress_credit"]
            counts["robust_improvements"] += int(outcome.get("robust_improved", False))
            counts["incremental_novel_successes"] += int(outcome.get("incremental_novel_success", False))
            if self.config.route_aware_variation_feedback:
                counts["independent_novel_successes"] += int(outcome.get("independent_novel_success", False))
                outcome["qualification_route"] = child_route
            if self.config.variation_decision_credit:
                outcome.update(decision_context=deepcopy(decision), decision_route=route,
                               child_qualification_route=child_route, feedback_applied=True)
            if self.config.graded_exploration_feedback:
                outcome.update(quality_scope="global_net_account", research_credit_is_certification=False)
                if status in {"measured", "absolute_measured"}:
                    outcome.update(state_gain=float(time_gain), state_progress_credit=float(time_credit))
            if status not in {"measured", "absolute_measured"}:
                counts[status] += 1
            outcome["status"] = status
            self.outcomes[child] = outcome
            self.completed.add(child)
            del self.pending[child]

    def report(self):
        return {"training_only": True, "pending_outcomes": len(self.pending),
                "records": [{"failure_type": failure, "operation": op, **dict(counts)}
                            for (failure, op), counts in sorted(self.counts.items()) if counts],
                "outcomes": [{**deepcopy(self.outcomes[k]),
                              "failure_detail": deepcopy(self._failure_details.get(k, {}))}
                             for k in sorted(self.outcomes)],
                "pending_details": [deepcopy(self._failure_details[k]) for k in sorted(self.pending)
                                    if k in self._failure_details],
                "random_operation_floor": self.config.diagnostic_variation_floor,
                **({"credit_assignment": "frozen_variation_decision_v1",
                    "unattributed_outcomes": sum(o.get("status") == "unattributed_decision"
                                                 for o in self.outcomes.values())}
                   if self.config.variation_decision_credit else {}),
                **({"research_progress_rule": "bounded_pareto_v1",
                    "research_progress_constraints": {"return_correlation_limit": self.config.return_correlation_limit,
                        "position_overlap_limit": self.config.position_overlap_limit,
                        "quality_tolerance": self.config.temporal_quality_tolerance},
                    "research_progress_credit_cap": 1., "research_credit_is_certification": False}
                   if self.config.bounded_pareto_progress else {}),
                **({"reward_target": "frozen_qualification_route" if self.config.route_aware_variation_feedback else "common_anchor_dual_platform",
                    "success_requires_positive_increment": "replacement_only" if self.config.route_aware_variation_feedback else True,
                    "progress_credit_weight": .25, "pooling": "within_search_operation_then_failure",
                    "cost_adjusted": True} if self.config.incremental_variation_feedback else {})}


def exploration_state_evidence(record, config):
    """Do not let a pending pooled check erase known time/state risk."""
    state = record.get("cross_regime_selection", {})
    if not config.temporal_robust_objective:
        return state
    temporal_status = record.get("temporal_state", {}).get("admission_status", "unverified")
    if config.state_risk_separation:
        neighbor = record.get("training_parameter_stability", {}).get("neighbor_state_stability_status")
        if neighbor == "failed":
            temporal_status = "failed"
        elif neighbor == "unverified" and temporal_status == "passed":
            temporal_status = "unverified"
    if state.get("status") in {"failed", "invalid"}:
        return state
    if temporal_status == "failed":
        return {"status": "failed", "research_only": False}
    if temporal_status == "unverified" or not state:
        return {"status": "unverified", "research_only": bool(
            not state or state.get("passed") or state.get("research_only"))}
    return state


class ExplorationArchive:
    """Bounded niches, with optional nonrenewable opportunity protection."""
    def __init__(self, config, diagnostics):
        self.config, self.diagnostics = config, diagnostics
        self.entries, self.born = {}, {}
        self.contributions = defaultdict(int)
        self.new_children = defaultdict(set)
        self.effective_children = defaultdict(set)
        self.last_exits = {}

    def _protection_evidence(self, candidate):
        from .evolution import _objective_value
        if self.config.route_aware_parent_budget and research_parent_class(candidate, self.diagnostics, self.config) != "research":
            return False
        record = self.diagnostics.get(candidate.expression_id, {})
        if self.config.temporal_robust_objective and exploration_state_evidence(
                record, self.config).get("status") in {"failed", "invalid"}:
            return False
        quality = _objective_value(record.get("exploration_score", candidate.score)[0])
        if self.config.graded_exploration_feedback:
            quality = _objective_value(absolute_training_quality(record, self.config))
        delta = exploration_delta(record)
        kind = exploration_comparison(candidate, self.diagnostics)
        if self.config.exploration_robust_selection:
            platform = exploration_platform(record, self.config, candidate.score)
            if platform["status"] not in {"passed", "not_applicable"}:
                return False
            quality, delta = platform["quality"], platform["delta"]
            if quality is None:
                return False
        if self.config.route_aware_variation_feedback:
            from .baselines import feedback_route
            route = feedback_route(record, self.config)
            if route in {"independent", "fixed_baseline"}:
                return (record.get("exploration_validity_passed") is True
                        and np.isfinite(quality) and quality > 0)
            if route == "unverified":
                return False
        return (record.get("exploration_validity_passed") is True and np.isfinite(quality)
                and kind != "unverified" and (kind != "incremental_child" or delta is not None)
                and (quality > 0 or (delta is not None and delta > self.config.baseline_min_daily_improvement)))

    def _dominated(self, candidate, generation):
        from .evolution import _dominates
        kind, tier, vector = exploration_vector(candidate, self.diagnostics, self.config)
        niche = exploration_niche(candidate, self.diagnostics)
        for other in self.entries.values():
            if other.expression_id == candidate.expression_id or exploration_niche(other, self.diagnostics) != niche:
                continue
            if self.config.route_aware_parent_budget and research_parent_class(other, self.diagnostics, self.config) != research_parent_class(candidate, self.diagnostics, self.config):
                continue
            age = generation - self.born[other.expression_id]
            if age >= self.config.exploration_candidate_lifetime and not (
                    age < self.config.exploration_max_age and self._protection_evidence(other)
                    and len(self.effective_children[other.expression_id]) < self.config.exploration_min_effective_offspring):
                continue
            okind, otier, ov = exploration_vector(other, self.diagnostics, self.config)
            if okind == kind and otier == tier and len(ov) == len(vector) and _dominates(ov, vector):
                return True
        return False

    def needs_opportunity(self, candidate, generation):
        key = candidate.expression_id
        return (self.config.exploration_opportunity_protection
                and generation - self.born[key] < self.config.exploration_max_age
                and len(self.effective_children[key]) < self.config.exploration_min_effective_offspring
                and self._protection_evidence(candidate) and not self._dominated(candidate, generation))

    def active(self, generation):
        return [c for key, c in self.entries.items()
                if generation - self.born[key] < self.config.exploration_candidate_lifetime
                or self.needs_opportunity(c, generation)]

    def opportunity_priority(self, candidate, generation, pending=None):
        if not self.needs_opportunity(candidate, generation):
            return None
        key = candidate.expression_id
        return (len(self.effective_children[key]), self.contributions[key] + (pending or {}).get(key, 0),
                -(generation - self.born[key]))

    def record_lineage(self, lineage):
        for row in lineage:
            if not row["ast_changed"]:
                continue
            for key in set(row["parents"]) & self.entries.keys():
                self.contributions[key] += 1
                if row["first_evaluation"]:
                    self.new_children[key].add(row["child"])
                if row.get("effective_offspring"):
                    self.effective_children[key].add(row["child"])

    def _select(self, candidates, limit, generation):
        if limit <= 0:
            return []
        if self.config.separate_research_parent_pools:
            return self._select_parent_pools(candidates, limit, generation)
        if self.config.state_evidence_selection:
            usable = []
            for candidate in candidates:
                state = exploration_state_evidence(self.diagnostics.get(candidate.expression_id, {}), self.config)
                if state.get("status") in {"failed", "invalid"}:
                    continue
                if state.get("status") == "unverified" and not state.get("research_only"):
                    continue
                usable.append(candidate)
            candidates = usable
        buckets = defaultdict(list)
        ordered = exploration_order(candidates, self.diagnostics, self.config)
        order = {c.expression_id: i for i, c in enumerate(ordered)}
        ranks = exploration_pareto_ranks(candidates, self.diagnostics, self.config) if self.config.exploration_robust_selection else {}
        for candidate in ordered:
            key = exploration_niche(candidate, self.diagnostics)
            buckets[key].append(candidate)
        for cell, bucket in buckets.items():
            if self.config.exploration_opportunity_protection:
                bucket.sort(key=lambda c: (exploration_vector(c, self.diagnostics, self.config)[1],
                                           ranks[c.expression_id][1] if ranks else 0,
                                           self.opportunity_priority(c, generation) is None,
                                           self.opportunity_priority(c, generation) or (), order[c.expression_id]))
            buckets[cell] = bucket[:self.config.exploration_niche_capacity]
        cells = sorted(buckets, key=lambda k: (order[buckets[k][0].expression_id], k))
        selected, families = [], set()
        repairs = 0
        unverified_states = 0
        for depth in range(self.config.exploration_niche_capacity):
            for cell in cells:
                if depth >= len(buckets[cell]):
                    continue
                candidate = buckets[cell][depth]
                if self.config.state_evidence_selection:
                    state = exploration_state_evidence(self.diagnostics.get(candidate.expression_id, {}), self.config)
                    if state.get("status") in {"failed", "invalid"}:
                        continue
                    if state.get("status") == "unverified":
                        if (not state.get("research_only") or
                                unverified_states >= self.config.state_evidence_exploration_capacity):
                            continue
                family = parent_family(candidate, self.diagnostics)
                if family in families:
                    continue
                if self.config.exploration_robust_selection:
                    platform = exploration_platform(self.diagnostics.get(candidate.expression_id, {}), self.config, candidate.score)
                    if platform["status"] in {"pending", "failed"}:
                        if repairs >= self.config.exploration_repair_capacity:
                            continue
                        repairs += 1
                selected.append(candidate)
                if self.config.state_evidence_selection and state.get("status") == "unverified":
                    unverified_states += 1
                families.add(family)
                if len(selected) >= limit:
                    return selected
        return selected

    def _select_parent_pools(self, candidates, limit, generation):
        """Reserve measured research first; repairs do not consume its state cap.

        Both stages still share the total, niche and holding-family limits.
        Repair slots therefore cannot displace a robust research parent, or
        use a new name to duplicate its positions.
        """
        pools = defaultdict(list)
        for candidate in candidates:
            parent_class = research_parent_class(candidate, self.diagnostics, self.config)
            if parent_class != "excluded":
                pools[parent_class].append(candidate)
        selected, families = [], set()
        niche_counts = defaultdict(int)
        unverified_research = 0
        repair_capacity = min(self.config.research_parent_repair_capacity,
                              self.config.exploration_repair_capacity)
        for parent_class in ("research", "repair"):
            ordered = exploration_order(pools[parent_class], self.diagnostics, self.config)
            order = {c.expression_id: i for i, c in enumerate(ordered)}
            ranks = (exploration_pareto_ranks(ordered, self.diagnostics, self.config)
                     if self.config.exploration_robust_selection else {})
            buckets = defaultdict(list)
            for candidate in ordered:
                buckets[exploration_niche(candidate, self.diagnostics)].append(candidate)
            if self.config.exploration_opportunity_protection:
                for bucket in buckets.values():
                    bucket.sort(key=lambda c: (
                        exploration_vector(c, self.diagnostics, self.config)[1],
                        ranks[c.expression_id][1] if ranks else 0,
                        self.opportunity_priority(c, generation) is None,
                        self.opportunity_priority(c, generation) or (), order[c.expression_id]))
            cells = sorted(buckets, key=lambda k: (order[buckets[k][0].expression_id], k))
            used = 0
            # Do not truncate a bucket before family filtering: an alias must
            # not hide a different-position representative behind it.
            for depth in range(max((len(v) for v in buckets.values()), default=0)):
                for cell in cells:
                    if depth >= len(buckets[cell]) or niche_counts[cell] >= self.config.exploration_niche_capacity:
                        continue
                    candidate = buckets[cell][depth]
                    family = parent_family(candidate, self.diagnostics)
                    if family in families or (parent_class == "repair" and used >= repair_capacity):
                        continue
                    state = exploration_state_evidence(self.diagnostics.get(candidate.expression_id, {}), self.config)
                    if (parent_class == "research" and self.config.state_evidence_selection
                            and state.get("status") == "unverified"
                            and unverified_research >= self.config.state_evidence_exploration_capacity):
                        continue
                    selected.append(candidate)
                    families.add(family)
                    niche_counts[cell] += 1
                    used += 1
                    if parent_class == "research" and state.get("status") == "unverified":
                        unverified_research += 1
                    if len(selected) >= limit:
                        return selected
        return selected

    def update(self, candidates, generation, elite_ids, limit):
        from .evolution import _objective_value
        previous = dict(self.entries)
        for candidate in candidates:
            key = candidate.expression_id
            self.born.setdefault(key, max(0, generation))
            score = self.diagnostics.get(key, {}).get("exploration_score", candidate.score)
            if key not in elite_ids and np.isfinite(_objective_value(score[0])):
                self.entries[key] = candidate
        active = [c for c in self.active(max(0, generation)) if c.expression_id not in elite_ids]
        # Capacity applies both to the saved archive and the current parent pool.
        retained = self._select(active, max(1, self.config.population), max(0, generation))
        retained_ids = {c.expression_id for c in retained}
        active_ids = {c.expression_id for c in active}
        self.last_exits = {}
        for key, candidate in previous.items():
            if key in retained_ids:
                continue
            age = max(0, generation) - self.born[key]
            if key in elite_ids:
                reason = "checked_elite"
            elif key in active_ids:
                reason = "niche_capacity_or_stronger_representative"
            elif self.config.exploration_opportunity_protection and age >= self.config.exploration_max_age:
                reason = "maximum_age"
            elif self.config.exploration_opportunity_protection and self._dominated(candidate, max(0, generation)):
                reason = "dominated_in_niche"
            elif self.config.exploration_opportunity_protection and len(self.effective_children[key]) >= self.config.exploration_min_effective_offspring:
                reason = "effective_offspring_quota_met"
            else:
                reason = "base_lifetime_without_protection_evidence"
            self.last_exits[key] = reason
        self.entries = {c.expression_id: c for c in retained}
        return self._select(retained, limit, max(0, generation)) if limit > 0 else []

    def report(self, generation):
        return [{"expression_id": c.expression_id,
                 "mechanism": exploration_niche(c, self.diagnostics)[0],
                 "failure_type": exploration_niche(c, self.diagnostics)[1],
                 "born_generation": self.born[c.expression_id],
                 "base_expires_before_generation": self.born[c.expression_id] + self.config.exploration_candidate_lifetime,
                 "expires_before_generation": self.born[c.expression_id] + (
                     self.config.exploration_max_age if self.needs_opportunity(c, max(0, generation))
                     else self.config.exploration_candidate_lifetime),
                 "maximum_expires_before_generation": self.born[c.expression_id] + (
                     self.config.exploration_max_age if self.config.exploration_opportunity_protection
                     else self.config.exploration_candidate_lifetime),
                 "age": max(0, generation) - self.born[c.expression_id],
                 "actual_contributions": self.contributions[c.expression_id],
                 "new_evaluated_children": len(self.new_children[c.expression_id]),
                 "effective_offspring": len(self.effective_children[c.expression_id]),
                 "opportunity_protected": self.needs_opportunity(c, max(0, generation)),
                 "comparison_class": exploration_comparison(c, self.diagnostics),
                 "state_status": exploration_state_evidence(self.diagnostics.get(c.expression_id, {}), self.config).get("status", "unchecked"),
                 **({"parent_pool": research_parent_class(c, self.diagnostics, self.config)}
                    if self.config.separate_research_parent_pools else {}),
                 **({"parameter_platform": exploration_platform(
                     self.diagnostics.get(c.expression_id, {}), self.config, c.score)}
                    if self.config.exploration_robust_selection else {}),
                 "paired_increment_lower_bound": exploration_delta(self.diagnostics.get(c.expression_id, {})),
                 "base_eligible": c.eligible}
                for c in sorted(self.active(max(0, generation)), key=lambda c: c.expression_id)]


def select_quality_diverse(candidates, limit, evidence, references, config, *, comparison_cache=None,
                          diagnostics=None):
    """Keep robust representatives, then Pareto-select quality and return novelty.

    Callers supply ONLY bounded training ledgers. Fixed-library duplicates are
    excluded; among current candidates the strongest adjusted quality wins.
    Negative return correlation is complementary, not an absolute-correlation
    penalty. Holding overlap remains a separate duplicate check.
    """
    from .evolution import _cost_key, select_population
    from .selection import trading_similarity

    cache = comparison_cache if comparison_cache is not None else {}
    diagnostics = diagnostics if diagnostics is not None else {}
    records = {}
    representatives = []

    def compare(left, right, *, library=False):
        key = ("library", left, right) if library else ("candidate", *sorted((left, right)))
        if key not in cache:
            left_returns, left_positions = evidence[left]
            right_returns, right_positions = (references if library else evidence)[right]
            cache[key] = trading_similarity(
                left_returns, right_returns, left_positions, right_positions, config,
            )
        return cache[key]

    items = sorted({c.expression_id: c for c in candidates if c.eligible}.values(), key=_cost_key)
    if config.temporal_state_selection:
        from .temporal import selection_time_score
        # Close-quality duplicate representatives prefer temporal robustness.
        remaining, items = items, []
        while remaining:
            best = max(float(c.score[0]) for c in remaining)
            group = [c for c in remaining if float(c.score[0]) >= best - config.temporal_quality_tolerance]
            items.extend(sorted(group, key=lambda c: (-selection_time_score(diagnostics.get(c.expression_id, {})), *_cost_key(c))))
            identifiers = {c.expression_id for c in group}
            remaining = [c for c in remaining if c.expression_id not in identifiers]
    for candidate in items:
        identifier = candidate.expression_id
        if identifier not in evidence:
            raise ValueError(f"missing training selection ledger: {identifier}")
        row = records[identifier] = {"quality": float(candidate.score[0]), "selected": False}
        duplicate = next((ref for ref in sorted(references)
                          if compare(identifier, ref, library=True)["too_similar"]), None)
        if duplicate is not None:
            row.update(rejected="library duplicate", reference_id=duplicate)
            continue
        duplicate = next((ref.expression_id for ref in representatives
                          if compare(identifier, ref.expression_id)["too_similar"]), None)
        if duplicate is not None:
            row.update(rejected="stronger representative retained", reference_id=duplicate)
            continue
        representatives.append(candidate)

    objectives = []
    for candidate in representatives:
        identifier = candidate.expression_id
        correlations = [compare(identifier, ref, library=True)["return_correlation"]
                        for ref in sorted(references)]
        correlations.extend(compare(identifier, other.expression_id)["return_correlation"]
                            for other in representatives if other.expression_id != identifier)
        novelty = 1.0 - max([0.0, *correlations])
        records[identifier]["novelty"] = novelty
        if config.temporal_state_selection:
            temporal = selection_time_score(diagnostics.get(identifier, {}))
            records[identifier]["temporal_score"] = temporal if np.isfinite(temporal) else None
            diagnostics.setdefault(identifier, {})["selection_novelty"] = novelty
            objectives.append(replace(candidate, score=(candidate.score[0], temporal, novelty)))
        else:
            objectives.append(replace(candidate, score=(candidate.score[0], novelty)))
    if config.temporal_state_selection:
        # An unknown objective must not gain an infinite crowding-distance
        # boundary reward. Preserve unverified candidates as capacity fallback.
        known = [c for c in objectives if np.isfinite(c.score[1])]
        unknown = [c for c in objectives if not np.isfinite(c.score[1])]
        selected = (*select_population(known, limit), *select_population(unknown, max(0, limit-len(known))))
    else:
        selected = select_population(objectives, limit)
    chosen_ids = {c.expression_id for c in selected}
    chosen = [c for c in representatives if c.expression_id in chosen_ids]
    for candidate in chosen:
        records[candidate.expression_id]["selected"] = True
    return chosen, records


def dsr_report(diagnostics, effective_trials, attempted_evaluations):
    """Sensitivity analysis, not an estimate of the independent trial count.

    Uses per-observation Sharpe/moments, a zero-mean null and the dispersion
    of ALL available trial Sharpes (including rejected trials). Serial
    dependence and adaptive GP selection are NOT fully corrected here.
    """
    records = {
        key: value["return_moments"] for key, value in diagnostics.items()
        if value.get("return_moments", {}).get("status") == "complete"
    }
    sharpes = [record["daily_sharpe"] for record in records.values()]
    dispersion = float(np.std(sharpes, ddof=1)) if len(sharpes) > 1 else None
    scenarios = []
    gamma = 0.5772156649015329
    for trials in effective_trials:
        row = {"assumed_effective_trials": trials}
        if trials > len(records) or (trials > 1 and (dispersion is None or dispersion <= 1e-12)):
            row.update(status="unavailable", reason="insufficient usable trials or undefined trial Sharpe dispersion")
            scenarios.append(row)
            continue
        benchmark = 0.0 if trials == 1 else dispersion * (
            (1 - gamma) * norm.ppf(1 - 1 / trials)
            + gamma * norm.ppf(1 - 1 / (trials * math.e))
        )
        probabilities = {}
        for identifier, record in records.items():
            sr = record["daily_sharpe"]
            variance = 1 - record["skew"] * sr + (record["kurtosis"] - 1) * sr * sr / 4
            probabilities[identifier] = (
                float(norm.cdf((sr - benchmark) * math.sqrt((record["n"] - 1) / variance)))
                if math.isfinite(variance) and variance > 0 else None
            )
        row.update(status="complete", benchmark_daily_sharpe=float(benchmark),
                   conditional_dsr=probabilities)
        scenarios.append(row)
    return {
        "diagnostic_only": True, "selection_gate": False,
        "attempted_evaluations": attempted_evaluations, "usable_trials": len(records),
        "daily_sharpe_dispersion": dispersion, "scenarios": scenarios,
        "limitations": [
            "Effective trial counts are user assumptions, not formula counts or estimated independence.",
            "Zero-mean null; dispersion from observed, adaptively selected trial Sharpes.",
            "Coverage-invalid trials lack returns and are excluded; survivor bias remains.",
            "Serial dependence and the complete adaptive GP search are not corrected.",
            "Not a probability of future profitability and not unseen holdout evidence.",
        ],
    }
