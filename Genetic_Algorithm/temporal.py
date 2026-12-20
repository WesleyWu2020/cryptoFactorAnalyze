"""Training-only time/state regularization on unchanged continuous ledgers.

These lower bounds guide adaptive search, not independent significance tests.
State influence functions retain calendar gaps instead of compressing dates.
"""
import numpy as np
import pandas as pd

from .baselines import mean_evidence


def state_calendar_support(context, dates, config):
    """Count state support on a shared account calendar without using returns.

    The same masks and quarter-length rule feed both the preflight and actual
    temporal evidence. Missing state observations are never assigned a side.
    """
    dates = pd.DatetimeIndex(dates)
    quarters = dates.to_period("Q")
    cells, groups, masks, supported = {}, {}, {}, {}
    minimum_calendar = 2 * config.net_hac_lags + 1
    for axis, state in context.get("states", {}).items():
        aligned = state.reindex(dates)
        threshold = context.get("thresholds", {}).get(axis)
        known = aligned.notna() & np.isfinite(aligned)
        threshold_known = threshold is not None and np.isfinite(threshold)
        for side in ("low", "high"):
            name = axis + "_" + side
            mask = ((aligned <= threshold if side == "low" else aligned > threshold)
                    if threshold_known else pd.Series(False, index=dates))
            mask = (mask & known).fillna(False)
            masks[name] = mask
            groups[name] = {"days": int(mask.sum()),
                "required_days": config.training_min_state_days,
                "missing_state_days": int((~known).sum()),
                "threshold_available": bool(threshold_known),
                "status": "supported" if int(mask.sum()) >= config.training_min_state_days else "unverified"}
            blocks = 0
            for quarter in quarters.unique().sort_values():
                within = quarters == quarter
                count, calendar_days = int(mask.loc[within].sum()), int(within.sum())
                sufficient = count >= config.temporal_state_min_days and calendar_days >= minimum_calendar
                cells[f"{quarter}:{name}"] = {"days": count, "calendar_days": calendar_days,
                    "required_days": config.temporal_state_min_days,
                    "required_calendar_days": minimum_calendar,
                    "missing_state_days": int((~known.loc[within]).sum()),
                    "blocking_reasons": (["state_days_insufficient"] if count < config.temporal_state_min_days else [])
                        + (["hac_calendar_days_insufficient"] if calendar_days < minimum_calendar else []),
                    "status": "supported" if sufficient else "unverified"}
                blocks += int(sufficient)
            supported[name] = blocks
    complete = bool(groups) and all(group["status"] == "supported"
        and group["threshold_available"] and not group["missing_state_days"]
        for group in groups.values()) and all(
            count >= config.temporal_state_min_blocks for count in supported.values())
    return {"groups": groups, "cells": cells, "masks": masks,
            "supported_blocks": supported, "full_state_coverage": complete}


def _joint_state_losses(cells, config):
    """Joint negative-mean evidence, kept separate from the final bank gate."""
    from .evidence import simultaneous_conditional_loss_gate
    result = simultaneous_conditional_loss_gate(cells, repeats=config.evidence_bootstrap_repeats,
        block_days=config.evidence_block_days, lags=config.net_hac_lags,
        alpha=config.evidence_alpha, seed=config.evidence_seed, min_days=config.temporal_state_min_days)
    result.update(training_only=True, independent_test=False,
        multiple_comparisons_scope="supported cells and both ledgers within one training candidate; not across GA searches",
        input_kind="quarter-stratified joint return/mask blocks; conditional means and HAC recomputed",
        threshold_tuning_from_market_results=False)
    return result


def temporal_state_evidence(dual, context, config):
    funded = dual["all_costs"]["returns"]
    trading = dual["trading_net"]["returns"]
    if (funded.empty or not isinstance(funded.index, pd.DatetimeIndex)
            or not funded.index.equals(trading.index) or funded.index.has_duplicates
            or not funded.index.equals(pd.date_range(funded.index[0], funded.index[-1]))):
        raise ValueError("temporal accounts need identical continuous daily calendars")
    support = state_calendar_support(context, funded.index, config)
    cells, supported, scenario_scores, sharpe_scores = {}, {}, [], []
    confirmed_losses, uncertain_cells, scales = [], [], {}
    cell_inputs, degradation_scores = {}, []
    for scenario, series in (("all_costs", funded), ("trading_net", trading)):
        if not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError("temporal account contains nonfinite returns")
        # A single account-wide scale preserves between-quarter differences.
        # Per-cell volatility would make a quiet losing cell look innocuous.
        volatility = float(series.std(ddof=0))
        scale = float(np.sqrt(365.) / volatility) if volatility > 1e-12 else None
        if config.temporal_robust_objective and scale is None:
            raise ValueError("temporal robust objective requires nonzero account volatility")
        scales[scenario] = {"daily_volatility": volatility, "annualization": 365,
                            "daily_mean_to_sharpe": scale}
        scores = []
        scenario_degradations = []
        for axis, state in context["states"].items():
            for side in ("low", "high"):
                state_name = axis + "_" + side
                mask = support["masks"][state_name]
                bounds = []
                degradations = []
                for quarter in series.index.to_period("Q").unique().sort_values():
                    dates = series.index.to_period("Q") == quarter
                    r = series.loc[dates].to_numpy(dtype=float)
                    w = mask.loc[dates].to_numpy(dtype=float)
                    calendar_cell = support["cells"][f"{quarter}:{state_name}"]
                    count = calendar_cell["days"]
                    key = f"{scenario}:{quarter}:{state_name}"
                    record = {"days": count, "calendar_days": len(r), "status": "unverified"}
                    if config.state_risk_separation and count:
                        # A realized loss limit is an accounting fact, even if
                        # this cell is too small for a statistical mean claim.
                        actual_return = float(np.prod(1. + r[w.astype(bool)]) - 1.)
                        record.update(total_return=actual_return,
                                      material_loss=actual_return < -config.max_regime_state_loss)
                    if calendar_cell["status"] == "supported":
                        mean = float(np.dot(w, r) / count)
                        influence = w * (r - mean) / (count / len(r))
                        se = mean_evidence(influence, lags=config.net_hac_lags,
                                           z=config.net_lcb_z)["standard_error"]
                        lower = mean - config.net_lcb_z * se
                        upper = mean + config.net_lcb_z * se
                        state_return = float(np.prod(1. + r[w.astype(bool)]) - 1.)
                        record.update(status="supported", daily_mean=mean, standard_error=se,
                                      lower_bound=lower, upper_bound=upper,
                                      total_return=state_return,
                                      sharpe_lower_bound=lower * scale if scale is not None else None)
                        if config.state_risk_separation:
                            # Conditional performance relative to the same
                            # quarter, without subtracting small-cell uncertainty
                            # a second time from global account quality.
                            degradation = (mean - float(r.mean())) * scale
                            record["relative_quarter_sharpe"] = degradation
                            degradations.append(degradation)
                            cell_inputs[key] = {'returns': series.loc[dates],
                                                'weights': pd.Series(w, index=series.index[dates])}
                            record["material_loss"] = state_return < -config.max_regime_state_loss
                        # Negative point estimates alone do not prove a loss.
                        # A supported loss limit breach or negative upper bound
                        # is a failure even when other cells lack coverage.
                        failed = upper < 0 or state_return < -config.max_regime_state_loss
                        record["performance_status"] = ("failed" if failed else
                            "uncertain" if lower <= 0 else "positive")
                        if failed:
                            confirmed_losses.append(key)
                        elif lower <= 0:
                            uncertain_cells.append(key)
                        bounds.append(lower)
                    cells[key] = record
                supported[f"{scenario}:{state_name}"] = len(bounds)
                if len(bounds) >= config.temporal_state_min_blocks:
                    scores.append(float(np.quantile(bounds, .25)))
                    if config.state_risk_separation:
                        scenario_degradations.append(float(np.quantile(degradations, .25)))
        if scores:
            scenario_scores.append(float(np.quantile(scores, .25)))
            if scale is not None:
                sharpe_scores.append(float(np.quantile(scores, .25)) * scale)
        if scenario_degradations:
            degradation_scores.append(float(np.quantile(scenario_degradations, .25)))
    score = min(scenario_scores) if len(scenario_scores) == 2 else None
    sharpe_score = min(sharpe_scores) if len(sharpe_scores) == 2 else None
    full_coverage = bool(supported) and all(n >= config.temporal_state_min_blocks for n in supported.values())
    if config.complete_state_coverage_preflight:
        # Missing state dates cannot become complete certification merely
        # because the remaining observations reach the quarterly minimums.
        # Both ledgers were already required to retain the identical calendar.
        full_coverage = full_coverage and support["full_state_coverage"]
    joint = None
    if config.state_risk_separation:
        joint = _joint_state_losses(cell_inputs, config)
        confirmed_losses, uncertain_cells = [], []
        for key, record in cells.items():
            if record["status"] != "supported":
                if record.get("material_loss"):
                    record["performance_status"] = "failed"
                    confirmed_losses.append(key)
                continue
            statistical_loss = joint["records"].get(key, {}).get("passed", False)
            failed = record["material_loss"] or statistical_loss
            record.update(joint_negative_mean_passed=statistical_loss,
                          performance_status="failed" if failed else
                          "uncertain" if record["lower_bound"] <= 0 or key in joint["unverified_cells"] else "positive")
            if failed:
                confirmed_losses.append(key)
            elif record["performance_status"] == "uncertain":
                uncertain_cells.append(key)
        full_coverage = full_coverage and not joint["unverified_cells"]
    admission_status = ("failed" if confirmed_losses else "unverified" if not full_coverage
                        or sharpe_score is None or sharpe_score <= 0 else "passed")
    return {"status": "supported" if score is not None else "unverified", "score": score,
            "robust_sharpe_lower_bound": sharpe_score, "score_units": "daily_mean_return",
            "robust_score_units": "annualized_sharpe", "normalization": scales,
            "admission_status": admission_status,
            "risk_status": "failed" if confirmed_losses else "no_confirmed_loss" if full_coverage else "unverified",
            "profit_evidence_status": "positive" if sharpe_score is not None and sharpe_score > 0 else "uncertain",
            "coverage_status": "complete" if full_coverage else "insufficient",
            "confirmed_loss_cells": confirmed_losses,
            "uncertain_cells": uncertain_cells,
            "coverage_insufficient": not full_coverage,
            "cells": cells, "supported_blocks": supported, "thresholds": context["thresholds"],
            "calibration": context.get("calibration"), "continuous_account": True,
            "calendar_hac": True, "independent_test": False, "multiple_testing_adjusted": False,
            "full_state_coverage": full_coverage,
            **({"risk_method": "joint_conditional_ratio_max_t",
                "joint_loss_evidence": joint,
                "state_degradation_score": min(degradation_scores) if len(degradation_scores) == 2 else None,
                "selection_score_units": "annualized_sharpe_relative_to_same_quarter",
                "certification_unchanged": "full coverage, positive absolute time lower bound, no material or joint loss"}
               if config.state_risk_separation else {})}


def temporal_training_admission(evidence):
    """Training-only risk certificate; not an independent significance test."""
    status = evidence["admission_status"]
    reason = ("training time/state cells show confirmed losses" if status == "failed" else
              "training time/state coverage is insufficient" if evidence["coverage_insufficient"] else
              "training time/state lower bound remains uncertain")
    return {"status": status, "passed": status == "passed",
            "risk_status": evidence.get("risk_status", "unverified"),
            "profit_evidence_status": evidence.get("profit_evidence_status", "uncertain"),
            "coverage_status": evidence.get("coverage_status", "insufficient"),
            "research_only": status == "unverified",
            "reasons": [] if status == "passed" else [reason]}


def selection_time_score(record):
    evidence = record.get("temporal_state", {})
    score = evidence.get("selection_score", evidence.get("state_degradation_score", evidence.get("score")))
    # Missing support cannot become the best objective or be called a pass.
    return float(score) if score is not None and np.isfinite(score) else float("-inf")


def calibrate_state_risk(config, *, trials=100):
    """Precommitted loss-detector calibration, separate from alpha recovery.

    Paired ledgers share serial noise and overlapping deterministic state masks.
    Only synthetic returns are used; a failure must not change market thresholds.
    """
    if not config.state_risk_separation or type(trials) is not int or trials < 20:
        raise ValueError("state calibration requires separated risk and at least 20 trials")
    dates = pd.date_range("2024-04-01", "2024-12-31")
    t = np.arange(len(dates))
    states = {name: pd.Series((t // width) % 2, index=dates)
              for name, width in (("volatility", 2), ("beta", 7), ("liquidity", 11))}
    context = {"states": states, "thresholds": {name: .5 for name in states}}
    target = "all_costs:2024Q2:volatility_low"
    mask = ((dates.to_period("Q") == pd.Period("2024Q2")) & (states["volatility"].to_numpy() <= .5))
    levels = (0., .0002, .0005, .003)
    detected = dict.fromkeys(levels, 0)
    rng = np.random.default_rng(config.evidence_seed + 22000)
    for trial in range(trials):
        innovations = rng.normal(0, .002, (len(dates) + 40, 2))
        innovations += rng.normal(0, .001, (len(dates) + 40, 1))
        noise = np.zeros_like(innovations)
        for i in range(1, len(noise)):
            noise[i] = .35 * noise[i - 1] + innovations[i]
        for level in levels:
            values = noise[-len(dates):].copy()
            values[mask] -= level
            dual = {name: {"returns": pd.Series(values[:, j], index=dates)}
                    for j, name in enumerate(("all_costs", "trading_net"))}
            evidence = temporal_state_evidence(dual, context, config)["joint_loss_evidence"]
            records = evidence["records"]
            detected[level] += (any(r["passed"] for r in records.values()) if level == 0 else
                                records.get(target, {}).get("passed", False))
    rates = {level: count / trials for level, count in detected.items()}
    tolerance = config.evidence_alpha + 3 * np.sqrt(
        config.evidence_alpha * (1 - config.evidence_alpha) / trials)
    return {"status": "passed" if rates[0.] <= tolerance and rates[.003] >= .8 else "failed",
            "training_only": True, "synthetic_only": True, "trials": trials,
            "familywise_null_loss_rate": rates[0.], "null_tolerance": float(tolerance),
            "strong_loss_required_power": .8,
            "power_curve": [{"injected_cell_daily_loss": level, "detection_rate": rates[level]} for level in levels],
            "scope": "joint statistical loss evidence, excludes deterministic material-loss limits; not factor recovery",
            "threshold_tuning_from_market_results": False,
            "settings": {"repeats": config.evidence_bootstrap_repeats, "block_days": config.evidence_block_days,
                         "alpha": config.evidence_alpha, "seed": config.evidence_seed + 22000}}


def pending_state_evidence(record, reasons, score, config):
    """Training-only eligibility for a capped validation queue, NEVER an elite pass.

    Only the explicit uncertainty veto may be deferred. Missing/failed evidence,
    economic, redundancy and replacement-increment vetoes remain binding.
    """
    allowed = {"training neighboring time/state evidence unverified",
               "training time/state lower bound remains uncertain"}
    temporal = record.get("temporal_state", {})
    parameter = record.get("training_parameter_stability", {})
    quality = record.get("absolute_quality")
    def positive(x):
        return x is not None and np.isfinite(x) and x > 0
    if not config.pending_state_validation_limit:
        return False
    if (not positive(quality) or not score or not positive(score[0])
            or record.get("exploration_validity_passed") is not True
            or any(reason not in allowed for reason in reasons)):
        return False
    if (temporal.get("full_state_coverage") is not True
            or temporal.get("coverage_insufficient") is not False
            or temporal.get("confirmed_loss_cells") != []
            or temporal.get("admission_status") not in {"passed", "unverified"}):
        return False
    if parameter.get("absolute_stability_status") not in {"passed", "not_applicable"}:
        return False
    if parameter.get("applicable"):
        variants = parameter.get("variants", [])
        if not variants or len(variants) != parameter.get("variant_count"):
            return False
        for variant in variants:
            state = variant.get("temporal_state", {})
            if (state.get("full_state_coverage") is not True
                    or state.get("coverage_insufficient") is not False
                    or state.get("confirmed_loss_cells") != []
                    or state.get("admission_status") not in {"passed", "unverified"}):
                return False
    elif parameter.get("applicable") is not False:
        return False
    return (temporal.get("admission_status") == "unverified"
            or parameter.get("neighbor_state_stability_status") == "unverified")


def pending_regime_evidence(detail):
    """The full-window state-risk gate must pass; only temporal profit is deferred."""
    return (detail.get("training_regimes", {}).get("status") == "passed"
            and detail.get("temporal_state", {}).get("full_state_coverage") is True
            and detail.get("temporal_state", {}).get("confirmed_loss_cells") == []
            and detail.get("status") in {"passed", "unverified"})
