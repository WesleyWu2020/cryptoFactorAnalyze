"""Training-only objectives from the same certified ledger used by replay.

Funding is evaluation evidence, never a feature. Continuous mode scores Q2-Q4
on one ledger; direction is calibrated in the first quarter.
"""
from dataclasses import asdict
import math

import numpy as np
import pandas as pd

from factor_common.backtest import run_backtest
from factor_common.metrics import _daily_ic, _ledger_summary, summarize_returns
from factor_common.profiles import resolve_profile
from .replay import _REPLAY_OVERRIDES


def signal_breadth_evidence(signal, config, direction):
    """Measure ties and the executable net sides under fractional grouping."""
    if direction not in (-1, 1):
        raise ValueError("signal breadth requires a frozen direction")
    valid_days = 0
    passing_days = 0
    tie_fractions = []
    long_counts = []
    short_counts = []
    gross_fractions = []
    for row in signal.to_numpy(dtype=float):
        ordered = np.sort(row[np.isfinite(row)])
        count = len(ordered)
        if count < config.n_groups:
            continue
        valid_days += 1
        _, starts, sizes = np.unique(ordered, return_index=True, return_counts=True)
        tie_fraction = float(sizes.max() / count)
        tie_fractions.append(tie_fraction)
        expected = count / config.n_groups
        if len(sizes) == count:
            slots = np.arange(count) * config.n_groups // count
            preferred = config.n_groups - 1 if direction == 1 else 0
            opposite = 0 if direction == 1 else config.n_groups - 1
            long_count = int(np.sum(slots == preferred))
            short_count = int(np.sum(slots == opposite))
            gross_fraction = 1.0
        else:
            slots = np.arange(count) * config.n_groups // count
            slot_sizes = np.bincount(slots, minlength=config.n_groups)
            block_membership = np.add.reduceat(
                np.eye(config.n_groups, dtype=float)[slots].T, starts, axis=1,
            )
            preferred = config.n_groups - 1 if direction == 1 else 0
            opposite = 0 if direction == 1 else config.n_groups - 1
            net_per_name = (
                block_membership[preferred] / slot_sizes[preferred]
                - block_membership[opposite] / slot_sizes[opposite]
            ) / sizes
            long_count = int(sizes[net_per_name > 1e-12].sum())
            short_count = int(sizes[net_per_name < -1e-12].sum())
            gross_fraction = float(np.dot(sizes, np.abs(net_per_name)) / 2)
        long_counts.append(long_count)
        short_counts.append(short_count)
        gross_fractions.append(gross_fraction)
        if (tie_fraction <= config.max_dominant_tie_fraction
                and config.min_net_side_multiple * expected <= long_count <= config.max_net_side_multiple * expected
                and config.min_net_side_multiple * expected <= short_count <= config.max_net_side_multiple * expected
                and gross_fraction >= config.min_net_gross_fraction):
            passing_days += 1
    fraction = passing_days / valid_days if valid_days else 0.0
    return {
        "passed": fraction >= config.min_signal_breadth_day_fraction,
        "valid_days": valid_days, "passing_days": passing_days,
        "passing_day_fraction": fraction,
        "median_dominant_tie_fraction": float(np.median(tie_fractions)) if valid_days else None,
        "median_net_long_count": float(np.median(long_counts)) if valid_days else None,
        "median_net_short_count": float(np.median(short_counts)) if valid_days else None,
        "median_net_gross_fraction": float(np.median(gross_fractions)) if valid_days else None,
    }


def cost_profile(config, direction, *, cost_multiplier=1.0, rebalance_days=None):
    if not math.isfinite(cost_multiplier) or cost_multiplier < 1:
        raise ValueError("cost multiplier must be finite and >= 1")
    rebalance_days = config.hold_days if rebalance_days is None else rebalance_days
    if type(rebalance_days) is not int or rebalance_days < 1:
        raise ValueError("rebalance_days must be a positive integer")
    return resolve_profile("perp_1d", {
        **_REPLAY_OVERRIDES, "n_groups": config.n_groups,
        "rebalance_days": rebalance_days,
        "factor_direction": direction,
        "fee_rate": _REPLAY_OVERRIDES["fee_rate"] * cost_multiplier,
        "slippage": _REPLAY_OVERRIDES["slippage"] * cost_multiplier,
    })


def evaluate_cost_window(values, data, config, direction, start, end, *, include_positions=False, cost_multiplier=1.0, rebalance_days=None):
    """Return certified metrics/returns; reject partial or unliquidated ledgers."""
    rebalance_days = config.hold_days if rebalance_days is None else rebalance_days
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < data.stage.start or end > data.stage.end or start > end:
        raise ValueError("accounting window exceeds its bounded stage")
    if data.funding_events is None or data.accounting_quality is None:
        raise ValueError("all_costs fitness requires bounded funding and quality data")
    panel = values.loc[start:end].copy()
    signal_end = end - pd.Timedelta(days=1 + rebalance_days)
    panel.loc[panel.index > signal_end] = np.nan
    result = run_backtest(
        panel, data.opens.loc[panel.index], data.funding_events,
        data.accounting_quality, cost_profile(config, direction, cost_multiplier=cost_multiplier,
                                              rebalance_days=rebalance_days),
        signal_start=start, signal_end=signal_end,
    )["scenarios"]["all_costs"]
    diag = result["diagnostics"]
    if (result["status"] != "complete" or result["ledger"].empty
            or not diag.get("liquidation_reached") or diag.get("final_quantities")
            or pd.Timestamp(diag["liquidation_date"]) > end):
        raise ValueError(f"uncertified all_costs accounting: {diag.get('halt_reason')}")
    if not result["positions"].empty and (result["positions"].iloc[-1] != 0).any():
        raise ValueError("all_costs accounting retains positions")
    metrics = _ledger_summary(result["ledger"], periods_per_year=365)
    if include_positions:
        return metrics, result["ledger"]["return"], result["positions"]
    return metrics, result["ledger"]["return"]


def evaluate_dual_window(values, data, config, direction, start, end, *, include_positions=False):
    """Certify matching three-day trading-net and funded account ledgers."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < data.stage.start or end > data.stage.end or start > end:
        raise ValueError("accounting window exceeds its bounded stage")
    if data.funding_events is None or data.accounting_quality is None:
        raise ValueError("dual accounting requires bounded funding and quality data")
    panel = values.loc[start:end].copy()
    signal_end = end - pd.Timedelta(days=1 + config.hold_days)
    panel.loc[panel.index > signal_end] = np.nan
    scenarios = run_backtest(
        panel, data.opens.loc[panel.index], data.funding_events,
        data.accounting_quality, cost_profile(config, direction),
        signal_start=start, signal_end=signal_end,
    )["scenarios"]
    out = {}
    for name in ("trading_net", "all_costs"):
        result = scenarios[name]
        diag = result["diagnostics"]
        if (result["status"] != "complete" or result["ledger"].empty
                or not diag.get("liquidation_reached") or diag.get("final_quantities")
                or pd.Timestamp(diag["liquidation_date"]) > end):
            raise ValueError(f"uncertified {name} accounting: {diag.get('halt_reason')}")
        out[name] = {"metrics": _ledger_summary(result["ledger"], periods_per_year=365),
                     "returns": result["ledger"]["return"],
                     "positions": result["positions"] if include_positions else None,
                     "ledger": result["ledger"]}
    if not out["trading_net"]["returns"].index.equals(out["all_costs"]["returns"].index):
        raise ValueError("trading and funded ledgers have different dates")
    return out


def funding_adverse_evidence(dual, config):
    """Check funded performance on dates when funding is a realized drag."""
    trading = dual["trading_net"]["returns"]
    funded = dual["all_costs"]["returns"]
    adverse = funded < trading - 1e-12
    selected = funded.loc[adverse]
    total = float((1 + selected).prod() - 1) if len(selected) else 0.0
    return {"days": int(adverse.sum()), "funded_return": total,
            "passed": total >= -config.max_adverse_funding_loss}


def regime_context(data, *, thresholds=None):
    """Lagged, point-in-time market states and instrument style panels."""
    from barra.crypto_barra_exposure import _rolling_beta
    close = data.features["close"].where(data.eligible).replace(0, np.nan)
    returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = returns.mean(axis=1)
    beta = _rolling_beta(returns, market, 60)
    volatility = returns.rolling(20, min_periods=10).std(ddof=0)
    liquidity = np.log(data.features["quote_volume"].where(data.eligible).clip(lower=1).rolling(
        20, min_periods=10).mean())
    styles = {"beta": beta.shift(1), "volatility": volatility.shift(1),
              "liquidity": liquidity.shift(1)}
    states = {"volatility": market.rolling(20, min_periods=10).std(ddof=0).shift(1),
              "beta": beta.std(axis=1).shift(1),
              "liquidity": liquidity.median(axis=1).shift(1)}
    if thresholds is None:
        scoring_start = (data.stage.start.to_period("Q") + 1).start_time
        thresholds = {name: float(series.loc[scoring_start:data.stage.end].median())
                      for name, series in states.items()}
    if not all(math.isfinite(value) for value in thresholds.values()):
        raise ValueError("market regime thresholds are unavailable")
    return {"states": states, "styles": styles, "thresholds": thresholds}


def cross_regime_evidence(dual, data, config, context, *, start):
    """Score three-day funded returns by six predeclared market states."""
    returns = dual["all_costs"]["returns"].loc[start:]
    positions = dual["all_costs"]["positions"]
    groups = {}
    for name, state in context["states"].items():
        aligned = state.reindex(returns.index)
        threshold = context["thresholds"][name]
        for side, mask in (("low", aligned <= threshold), ("high", aligned > threshold)):
            sample = returns.loc[mask.fillna(False)]
            if len(sample) < config.min_quarter_days:
                raise ValueError(f"insufficient {name}/{side} state days")
            metrics = summarize_returns(sample, periods_per_year=365)
            groups[f"{name}_{side}"] = {"days": len(sample),
                "total_return": float(metrics["total_return"]), "sharpe": float(metrics["sharpe"])}
    positive = sum(row["total_return"] > 0 for row in groups.values())
    exposures = {}
    if positions is not None:
        notionals = positions.reindex(index=data.opens.index, columns=data.opens.columns).fillna(0).mul(data.opens)
        for name, style in context["styles"].items():
            matched = style.reindex_like(notionals)
            centered = matched.sub(matched.mean(axis=1), axis=0).div(
                matched.std(axis=1, ddof=0).replace(0, np.nan), axis=0)
            long = notionals.clip(lower=0)
            short = -notionals.clip(upper=0)
            spread = long.mul(centered).sum(axis=1).div(long.sum(axis=1).replace(0, np.nan)) - \
                     short.mul(centered).sum(axis=1).div(short.sum(axis=1).replace(0, np.nan))
            spread = spread.loc[start:data.stage.end].replace([np.inf, -np.inf], np.nan)
            exposures[name] = {"mean_long_minus_short_z": float(spread.mean()) if spread.notna().any() else None,
                               "first_half": float(spread.iloc[:len(spread)//2].mean()) if spread.notna().any() else None,
                               "second_half": float(spread.iloc[len(spread)//2:].mean()) if spread.notna().any() else None}
    worst = min(row["total_return"] for row in groups.values())
    return {"groups": groups, "positive_fraction": positive / len(groups),
            "worst_state_return": worst,
            "passed": (positive / len(groups) >= config.min_regime_positive_fraction
                       and worst >= -config.max_regime_state_loss),
            "style_exposure": exposures, "thresholds": context["thresholds"]}


def summarize_net_stability(returns, *, min_quarter_days):
    """Summarize one continuous net-return ledger and remove its best quarter.

    Quarter profit contribution is measured in wealth units, so the four
    contributions reconcile exactly to the full-period wealth change.
    """
    series = pd.Series(returns, copy=True).astype(float)
    if series.empty or not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("continuous stability requires dated net returns")
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("continuous stability returns must have a unique sorted calendar")
    if not np.isfinite(series.to_numpy()).all() or (series <= -1).any():
        raise ValueError("continuous stability returns are invalid")
    wealth = (1.0 + series).cumprod()
    start_wealth = wealth.shift(1, fill_value=1.0)
    periods = series.index.to_period("Q")
    quarters = {}
    contributions = {}
    for quarter in periods.unique().sort_values():
        mask = periods == quarter
        quarter_returns = series.loc[mask]
        if len(quarter_returns) < min_quarter_days:
            raise ValueError("insufficient continuous stability quarter days")
        metrics = summarize_returns(quarter_returns, periods_per_year=365)
        if not all(metrics.get(key) is not None and math.isfinite(metrics[key])
                   for key in ("total_return", "sharpe")):
            raise ValueError("non-finite continuous stability quarter metrics")
        name = str(quarter)
        quarters[name] = metrics
        contributions[name] = float(wealth.loc[mask].iloc[-1] - start_wealth.loc[mask].iloc[0])
    positive_sum = sum(max(0.0, value) for value in contributions.values())
    best_quarter = max(contributions, key=lambda name: (contributions[name], name))
    concentration = (
        max(0.0, contributions[best_quarter]) / positive_sum if positive_sum > 0 else None
    )
    remaining = series.loc[periods != pd.Period(best_quarter, freq="Q")]
    if len(remaining) < 2:
        raise ValueError("insufficient returns after removing best quarter")
    remaining_metrics = summarize_returns(remaining, periods_per_year=365)
    if not all(remaining_metrics.get(key) is not None and math.isfinite(remaining_metrics[key])
               for key in ("total_return", "sharpe")):
        raise ValueError("non-finite leave-best-quarter-out metrics")
    return {
        "quarters": quarters,
        "quarter_profit_contributions": contributions,
        "profit_contribution_reconciliation": float(
            sum(contributions.values()) - (wealth.iloc[-1] - 1.0)
        ),
        "positive_quarters": sum(value > 0 for value in contributions.values()),
        "worst_quarter_return": min(item["total_return"] for item in quarters.values()),
        "positive_quarter_profit_concentration": concentration,
        "best_quarter": best_quarter,
        "leave_best_quarter_out": remaining_metrics,
        "leave_best_quarter_out_days": int(len(remaining)),
    }


def net_sharpe_uncertainty(returns, *, lags, z):
    """HAC delta-method Sharpe uncertainty; a regularizer, not a search p-value.

    The influence function includes estimated volatility, skew and kurtosis.
    Bartlett HAC handles short serial dependence. Negative autocovariance is
    not allowed to reduce uncertainty below the independent-day estimate.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or len(x) < max(30, 2 * lags + 1) or not np.isfinite(x).all():
        raise ValueError("insufficient finite returns for net Sharpe uncertainty")
    mean, variance = float(x.mean()), float(x.var())
    if variance <= 1e-24:
        raise ValueError("net Sharpe uncertainty requires nonzero volatility")
    std = math.sqrt(variance)
    centered = x - mean
    influence = centered / std - mean * (centered ** 2 - variance) / (2 * std ** 3)
    influence -= influence.mean()
    iid_variance = float(np.mean(influence ** 2))
    long_run_variance = iid_variance
    for lag in range(1, lags + 1):
        covariance = float(np.dot(influence[lag:], influence[:-lag]) / len(x))
        long_run_variance += 2 * (1 - lag / (lags + 1)) * covariance
    standard_error = math.sqrt(365 * max(iid_variance, long_run_variance) / len(x))
    estimate = math.sqrt(365) * mean / std
    return {"sharpe_estimate": estimate, "standard_error": standard_error,
            "lower_bound": estimate - z * standard_error, "z": z,
            "hac_lags": lags, "days": len(x), "multiple_testing_adjusted": False}


def training_net_stability(returns, config):
    evidence = summarize_net_stability(returns, min_quarter_days=config.min_quarter_days)
    if config.robust_net_objective:
        evidence["net_uncertainty"] = net_sharpe_uncertainty(
            returns, lags=config.net_hac_lags, z=config.net_lcb_z,
        )
    return evidence


def validation_cost_stability(values, data, config, direction):
    """Four separately liquidated validation quarters and a stressed full year.

    Funding is unchanged; only fees and slippage are stressed. Quarter returns
    are diagnostics of independent flat-to-flat windows, not annual attribution.
    """
    from .config import STAGES
    if data.stage != STAGES["validation"]:
        raise ValueError("cost stability must use the fixed 2025 validation stage")
    reasons = []
    if config.stability_mode == "continuous_leave_best_out":
        _, base_returns = evaluate_cost_window(
            values, data, config, direction, data.stage.start, data.stage.end,
        )
        stability = summarize_net_stability(
            base_returns, min_quarter_days=config.min_quarter_days,
        )
        quarters = stability["quarters"]
        positive = stability["positive_quarters"]
        worst = stability["worst_quarter_return"]
        concentration = stability["positive_quarter_profit_concentration"]
        remaining = stability["leave_best_quarter_out"]
        if positive < config.validation_min_positive_quarters:
            reasons.append("insufficient positive net validation quarters")
        if worst < -config.validation_max_quarter_loss:
            reasons.append("worst validation quarter loss exceeds limit")
        if remaining["total_return"] <= config.validation_min_remaining_return:
            reasons.append("leave-best-quarter-out net return does not exceed threshold")
        if remaining["sharpe"] <= config.validation_min_remaining_sharpe:
            reasons.append("leave-best-quarter-out Sharpe does not exceed threshold")
    else:
        quarters = {}
        stability = {}
        for q in pd.period_range(data.stage.start, data.stage.end, freq="Q"):
            metrics, returns = evaluate_cost_window(values, data, config, direction,
                                                  q.start_time, q.end_time.normalize())
            if len(returns) < config.min_quarter_days:
                raise ValueError("insufficient validation quarter accounting days")
            if not all(metrics.get(k) is not None and math.isfinite(metrics[k]) for k in ("total_return", "sharpe")):
                raise ValueError("non-finite validation quarter metrics")
            quarters[str(q)] = metrics
        profits = [m["total_return"] for m in quarters.values()]
        positive = sum(r > 0 for r in profits)
        worst = min(profits)
        positive_sum = sum(max(0, r) for r in profits)
        concentration = max(profits) / positive_sum if positive_sum > 0 else None
        if positive < config.validation_min_positive_quarters:
            reasons.append("insufficient positive net validation quarters")
        if worst < -config.validation_max_quarter_loss:
            reasons.append("worst validation quarter loss exceeds limit")
        if concentration is None or concentration > config.validation_max_profit_concentration:
            reasons.append("validation profit too concentrated in one quarter")
    stressed, returns = evaluate_cost_window(
        values, data, config, direction, data.stage.start, data.stage.end,
        cost_multiplier=config.validation_cost_multiplier,
    )
    if len(returns) < config.min_quarter_days or not all(
        stressed.get(k) is not None and math.isfinite(stressed[k]) for k in ("total_return", "sharpe")
    ):
        raise ValueError("invalid stressed validation accounting")
    if stressed["total_return"] <= 0 or stressed["sharpe"] <= 0:
        reasons.append("validation net advantage disappears under cost stress")
    return {"passed": not reasons, "reasons": reasons, "quarters": quarters,
            "positive_quarters": positive, "worst_quarter_return": worst,
            "positive_quarter_profit_concentration": concentration,
            "stability_mode": config.stability_mode, **stability,
            "cost_multiplier": config.validation_cost_multiplier,
            "stressed_full_year": stressed,
            "accounting_fingerprint": data.audit["accounting_fingerprint"]}


def training_parameter_stability(tree, direction, data, config, baseline_metrics):
    """Score ±window perturbations on the same bounded scoring window as baseline.

    Direction is frozen to the original candidate calibration. Neighboring
    parameters may lower, but never improve, the candidate's base fitness.
    """
    from .config import STAGES
    from .evaluator import evaluate_tree
    from .expression import history_days, expression_hash, node_count
    from .incremental import neighboring_trees

    if data.stage != STAGES["train"]:
        raise ValueError("training parameter stability only permits fixed 2024 training")
    if direction not in (-1, 1):
        raise ValueError("training parameter stability requires a fixed direction")
    start = (data.stage.start.to_period("Q") + 1).start_time if (
        config.stability_mode == "continuous_leave_best_out"
    ) else data.stage.start
    end = data.stage.end
    base_return = baseline_metrics.get("total_return")
    base_sharpe = baseline_metrics.get("sharpe")
    if not all(value is not None and math.isfinite(float(value))
               for value in (base_return, base_sharpe)):
        raise ValueError("training parameter stability requires finite baseline metrics")

    records = []
    backtests = 0
    for variant in neighboring_trees(tree, config.parameter_perturbation):
        record = {"expression_id": expression_hash(variant), "passed": False}
        try:
            if history_days(variant) > config.max_history:
                raise ValueError("neighbor exceeds available warmup budget")
            values = evaluate_tree(
                variant, data.features, data.eligible,
                cache=getattr(config, "cache", None), cache_bytes=config.cache_bytes,
            ).loc[data.opens.index]
            backtests += 1
            metrics, returns = evaluate_cost_window(
                values, data, config, direction, start, end,
            )
            if len(returns) < config.min_overlap_days:
                raise ValueError("insufficient neighbor accounting days")
            passed = bool(all(
                metrics.get(name) is not None
                and math.isfinite(float(metrics[name]))
                and float(metrics[name]) > 0
                for name in ("total_return", "sharpe")
            ))
            record.update(metrics=metrics, passed=passed)
            if config.parameter_plateau_fitness:
                stability = training_net_stability(returns, config)
                score, reasons = aggregate_cost_score(
                    list(stability["quarters"].values()), metrics, config,
                    node_count(variant), stability=stability,
                )
                record.update(robust_score=score[0], robust_reasons=list(reasons),
                              passed=passed and not reasons)
            if config.required_execution_interval is not None:
                interval = config.required_execution_interval
                backtests += 1
                execution_metrics, execution_returns = evaluate_cost_window(
                    values, data, config, direction, start, end,
                    rebalance_days=interval,
                )
                execution_stability = training_net_stability(execution_returns, config)
                execution_score, execution_reasons = aggregate_cost_score(
                    list(execution_stability["quarters"].values()),
                    execution_metrics, config, node_count(variant),
                    stability=execution_stability,
                )
                record["required_execution"] = {
                    "interval": interval, "metrics": execution_metrics,
                    "score": execution_score[0], "reasons": list(execution_reasons),
                }
                record["passed"] = record["passed"] and not execution_reasons
                if config.parameter_plateau_fitness:
                    record["robust_score"] = min(record["robust_score"], execution_score[0])
                    record["robust_reasons"].extend(execution_reasons)
        except ValueError as exc:
            record["error"] = str(exc)
            record["passed"] = False
        records.append(record)

    valid_metrics = [record["metrics"] for record in records if "metrics" in record]
    if not records:
        return {
            "applicable": False, "variants": [], "variant_count": 0,
            "backtest_count": 0, "positive_fraction": None,
            "median_neighbor_return": None, "median_neighbor_sharpe": None,
            "return_degradation": 0.0, "sharpe_degradation": 0.0,
            "positive_fraction_shortfall": 0.0, "penalty_units": 0.0,
            "perturbation": config.parameter_perturbation,
            "period_start": start.date().isoformat(), "period_end": end.date().isoformat(),
        }

    positive_fraction = sum(record["passed"] for record in records) / len(records)
    if valid_metrics:
        median_return = float(np.median([item["total_return"] for item in valid_metrics]))
        median_sharpe = float(np.median([item["sharpe"] for item in valid_metrics]))
    else:
        median_return = float("-inf")
        median_sharpe = float("-inf")
    return_degradation = (
        max(0.0, float(base_return) - median_return)
        if math.isfinite(median_return) else max(1.0, abs(float(base_return)))
    )
    sharpe_degradation = (
        max(0.0, float(base_sharpe) - median_sharpe)
        if math.isfinite(median_sharpe) else max(1.0, abs(float(base_sharpe)))
    )
    fraction_shortfall = max(
        0.0, config.parameter_min_positive_fraction - positive_fraction,
    )
    plateau = {}
    if config.parameter_plateau_fitness:
        # Invalid neighbors must not disappear from the lower-tail estimate.
        scores = [r["robust_score"] for r in records if "robust_score" in r]
        plateau = {
            "neighbor_objective_q25": float(np.quantile(scores, .25)) if len(scores) == len(records) else None,
            "all_neighbors_valid": len(scores) == len(records),
        }
    return {
        "applicable": True, "variants": records, "variant_count": len(records),
        **plateau,
        "backtest_count": backtests, "positive_fraction": positive_fraction,
        "median_neighbor_return": median_return if math.isfinite(median_return) else None,
        "median_neighbor_sharpe": median_sharpe if math.isfinite(median_sharpe) else None,
        "return_degradation": return_degradation,
        "sharpe_degradation": sharpe_degradation,
        "positive_fraction_shortfall": fraction_shortfall,
        "penalty_units": return_degradation + sharpe_degradation + fraction_shortfall,
        "perturbation": config.parameter_perturbation,
        "period_start": start.date().isoformat(), "period_end": end.date().isoformat(),
    }


def aggregate_cost_score(segments, full, config, nodes, *, stability=None):
    """Rank either legacy regularized Sharpe or a conservative net envelope."""
    for metrics in [full, *segments]:
        for name in ("sharpe", "total_return", "max_drawdown"):
            value = metrics.get(name)
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"non-finite all_costs metric: {name}")
    sharpes = [m["sharpe"] for m in segments]
    worst = min(sharpes)
    primary = float(
        np.median(sharpes) - config.stability_penalty * np.std(sharpes)
        - config.worst_quarter_penalty * max(0.0, -worst)
        - config.drawdown_penalty * max(m["max_drawdown"] for m in segments)
        - config.complexity_penalty * nodes
    )
    if config.stability_mode == "continuous_leave_best_out":
        if not isinstance(stability, dict):
            raise ValueError("continuous stability evidence is missing")
        concentration = stability.get("positive_quarter_profit_concentration")
        remaining = stability.get("leave_best_quarter_out", {})
        if concentration is None or not math.isfinite(float(concentration)):
            raise ValueError("continuous profit concentration is undefined")
        remaining_sharpe = remaining.get("sharpe")
        if remaining_sharpe is None or not math.isfinite(float(remaining_sharpe)):
            raise ValueError("leave-best-quarter-out Sharpe is undefined")
        primary -= config.concentration_penalty * max(
            0.0, float(concentration) - config.validation_max_profit_concentration
        )
        primary -= config.leave_best_out_penalty * max(0.0, -float(remaining_sharpe))
    if config.robust_net_objective:
        uncertainty = stability.get("net_uncertainty", {})
        lower_bound = uncertainty.get("lower_bound")
        if lower_bound is None or not math.isfinite(float(lower_bound)):
            raise ValueError("net Sharpe uncertainty evidence is missing")
        # All components have Sharpe units. One strong regime cannot compensate
        # for a weak lower tail or for excessive estimation uncertainty.
        primary = float(min(lower_bound, np.quantile(sharpes, .25), remaining_sharpe)
                        - config.drawdown_penalty * max(full["max_drawdown"], *(m["max_drawdown"] for m in segments))
                        - config.complexity_penalty * nodes)
    reasons = []
    if full["total_return"] <= 0:
        reasons.append("training all_costs return is not positive")
    if full["sharpe"] <= config.min_all_costs_sharpe:
        reasons.append("training all_costs Sharpe does not exceed threshold")
    if sum(m["total_return"] > 0 for m in segments) <= len(segments) / 2:
        reasons.append("not a majority of positive all_costs quarters")
    if primary <= 0:
        reasons.append("risk-adjusted all_costs objective is not positive")
    if config.quality_diversity_elites:
        if stability["worst_quarter_return"] < -config.validation_max_quarter_loss:
            reasons.append("training worst quarter loss exceeds limit")
        remaining = stability["leave_best_quarter_out"]
        if (remaining["total_return"] <= config.validation_min_remaining_return
                or remaining["sharpe"] <= config.validation_min_remaining_sharpe):
            reasons.append("training leave-best-quarter-out performance is not positive")
    return (primary, float(worst), -nodes), tuple(reasons)


def _training_reference_score(objective, similarities, incremental, config, nodes):
    """Apply the selectable training objective while preserving legacy behavior."""
    reasons = []
    if any(item["too_similar"] for item in similarities):
        reasons.append("training candidate too similar to fixed reference")
    if config.training_reference_objective == "similarity_only":
        return objective, tuple(reasons)
    if config.training_reference_objective == "similarity_penalty":
        penalty = config.reference_similarity_penalty * max(
            max(0.0, item["return_correlation"], item["position_overlap"])
            for item in similarities
        )
        score = (objective[0] - penalty, *objective[1:])
        if score[0] <= 0:
            reasons.append("reference-adjusted objective is not positive")
        return score, tuple(reasons)
    if incremental is None:
        raise ValueError("portfolio incremental training evidence is missing")
    delta = incremental.get("sharpe_increment")
    if delta is None or not math.isfinite(float(delta)):
        raise ValueError("portfolio incremental training Sharpe is undefined")
    score = (float(delta) - config.complexity_penalty * nodes, *objective[1:])
    if float(delta) <= 0:
        reasons.append(
            "training fixed equal-weight portfolio Sharpe does not improve reference"
        )
    return score, tuple(reasons)


def score_all_costs(values, labels, data, config, nodes, *, selection_key=None):
    """IC screens coverage/calibrates direction only; cost Sharpe ranks trees."""
    if config.behavior_diversity or config.dsr_diagnostics or config.layered_elites:
        from .config import STAGES
        if data.stage != STAGES["train"]:
            raise ValueError("research search evidence requires fixed 2024 training data")
    periods = data.opens.index.to_period("Q")
    quarters = periods.unique().sort_values()
    if len(quarters) != 4 or any(
        data.stage.start > q.start_time or data.stage.end < q.end_time.normalize()
        for q in quarters
    ):
        raise ValueError("all_costs fitness requires four complete consecutive quarters")
    usable = data.opens.index + pd.Timedelta(days=1 + config.hold_days) <= periods.end_time.normalize()
    purged = labels.copy()
    purged.loc[~usable] = np.nan
    quality = data.quality_eligible.fillna(False).astype(bool)
    signal = values.replace([np.inf, -np.inf], np.nan).where(quality)
    daily = _daily_ic(signal, purged)
    daily = daily.loc[(daily.n_pairs >= config.min_pairs) & daily.rank_ic.notna()]
    daily_periods = pd.to_datetime(daily.date).dt.to_period("Q")
    counts = {str(q): int((daily_periods == q).sum()) for q in quarters}
    calibration = daily.loc[daily_periods == quarters[0], "rank_ic"].mean()
    direction = 1 if calibration > 0 else -1
    reasons = []
    if not np.isfinite(calibration) or calibration == 0:
        reasons.append("direction calibration unavailable")
    if any(n < config.min_quarter_days for n in counts.values()):
        reasons.append("insufficient quarterly IC coverage")
    day_coverage = len(daily) / max(1, int(quality.any(axis=1).sum()))
    cell_coverage = int(signal.notna().to_numpy().sum()) / max(1, int(quality.to_numpy().sum()))
    if day_coverage < config.min_day_coverage or cell_coverage < config.min_cell_coverage:
        reasons.append("insufficient signal coverage")
    diagnostics = {
        "objective": "all_costs_sharpe", "direction": direction,
        "signal_semantics": {
            "median_unique_values": float(signal.nunique(axis=1).median()),
            "informative_days": int(signal.nunique(axis=1).ge(2).sum()),
            "constant_days": int(signal.nunique(axis=1).eq(1).sum()),
            "group_tie_policy": cost_profile(config, direction).group_tie_policy,
        },
        "calibration_quarter": str(quarters[0]), "quarter_valid_days": counts,
        "day_coverage": day_coverage, "cell_coverage": cell_coverage,
        "accounting_fingerprint": data.audit.get("accounting_fingerprint"),
        "profile": asdict(cost_profile(config, direction)),
    }
    if config.signal_breadth_gate:
        breadth = signal_breadth_evidence(signal.loc[quarters[1].start_time:], config, direction)
        diagnostics["signal_breadth"] = breadth
        if not breadth["passed"]:
            reasons.append("training signal tie concentration or net-side breadth fails")
    if reasons:
        diagnostics["reasons"] = reasons
        return (None, None, -nodes), False, tuple(reasons), direction, diagnostics
    try:
        segments = {}
        continuous_stability = None
        if config.stability_mode == "continuous_leave_best_out":
            scoring_start = quarters[1].start_time
            scoring_result = evaluate_cost_window(
                values, data, config, direction, scoring_start, data.stage.end,
                **({"include_positions": True} if (config.reference_factor or config.quality_diversity_elites) else {}),
            )
            scoring_metrics, scoring_returns = scoring_result[:2]
            continuous_stability = training_net_stability(scoring_returns, config)
            segments = continuous_stability["quarters"]
            scoring_full = scoring_metrics
        else:
            for q in quarters[1:]:
                metrics, returns = evaluate_cost_window(
                    values, data, config, direction, q.start_time, q.end_time.normalize(),
                )
                if len(returns) < config.min_quarter_days:
                    raise ValueError("insufficient all_costs accounting days")
                segments[str(q)] = metrics
            scoring_full = None
        full_result = evaluate_cost_window(
            values, data, config, direction, data.stage.start, data.stage.end,
            **({"include_positions": True} if config.reference_factor else {}),
        )
        full = full_result[0]
        objective, reasons = aggregate_cost_score(
            list(segments.values()), scoring_full or full, config, nodes,
            stability=continuous_stability,
        )
        if config.cross_regime_elites:
            dual = evaluate_dual_window(values, data, config, direction, scoring_start, data.stage.end)
            trading = dual["trading_net"]["metrics"]
            adverse = funding_adverse_evidence(dual, config)
            diagnostics["three_day_accounts"] = {"trading_net": trading,
                                                 "all_costs": dual["all_costs"]["metrics"],
                                                 "adverse_funding": adverse}
            if trading["total_return"] <= 0 or trading["sharpe"] <= config.min_trading_net_sharpe:
                reasons += ("3-day trading-net edge is insufficient",)
            if not adverse["passed"]:
                reasons += ("3-day funded return fails adverse-funding limit",)
        research_result = scoring_result if config.stability_mode == "continuous_leave_best_out" else full_result
        if config.dsr_diagnostics:
            from .research import return_moments
            diagnostics["return_moments"] = return_moments(research_result[1])
        similarities = []
        if config.reference_factor:
            from .incremental import incremental_evidence, reference_evidence
            reference_result = (
                scoring_result
                if config.stability_mode == "continuous_leave_best_out"
                else full_result
            )
            _, returns, positions = reference_result
            incremental = None
            if config.training_reference_objective == "portfolio_incremental_sharpe":
                incremental = incremental_evidence(
                    returns, positions, data, config,
                    start=(scoring_start if config.stability_mode == "continuous_leave_best_out" else data.stage.start),
                    end=data.stage.end,
                )
                similarities = incremental["comparisons"]
            else:
                from .selection import trading_similarity
                similarities = [{"reference_id": record["reference_id"], **trading_similarity(
                    returns, record["returns"], positions, record["positions"], config)}
                    for record in reference_evidence(
                        data, config,
                        start=(scoring_start if config.stability_mode == "continuous_leave_best_out" else data.stage.start),
                        end=data.stage.end,
                    )]
            objective, reference_reasons = _training_reference_score(
                objective, similarities, incremental, config, nodes
            )
            reasons += reference_reasons
            diagnostics["reference_comparison"] = {"comparisons": similarities,
                "penalty": (
                    config.reference_similarity_penalty * max(
                        max(0.0, item["return_correlation"], item["position_overlap"])
                        for item in similarities
                    ) if config.training_reference_objective == "similarity_penalty" else 0.0
                ),
                "reference_id": config.reference_factor,
                "training_objective": config.training_reference_objective}
            if incremental is not None:
                diagnostics["training_incremental"] = incremental
        if config.required_execution_interval is not None and not reasons:
            interval = config.required_execution_interval
            execution_metrics, execution_returns = evaluate_cost_window(
                values, data, config, direction, scoring_start, data.stage.end,
                rebalance_days=interval,
            )
            execution_stability = training_net_stability(execution_returns, config)
            execution_score, execution_reasons = aggregate_cost_score(
                list(execution_stability["quarters"].values()),
                execution_metrics, config, nodes, stability=execution_stability,
            )
            diagnostics["required_execution_training"] = {
                "interval": interval, "scoring_period": execution_metrics,
                "stability": execution_stability, "score": list(execution_score),
                "reasons": list(execution_reasons),
            }
            objective = (min(objective[0], execution_score[0]),
                         min(objective[1], execution_score[1]), objective[2])
            reasons += tuple(f"{interval}-day training execution: {reason}"
                             for reason in execution_reasons)
        if config.behavior_diversity:
            from .research import behavior_evidence
            diagnostics["behavior"] = behavior_evidence(
                research_result[0], research_result[1], data, similarities,
            )
        diagnostics.update(
            segments=segments, full_training_period=full,
            scoring_period=(scoring_full or full),
            continuous_stability=continuous_stability,
            score=list(objective), reasons=list(reasons),
        )
        if config.quality_diversity_elites and not reasons:
            # Bound to Q2-Q4, just like quality, novelty and parameter checks.
            # Cache only eligible strategies; never serialize pandas ledgers in JSON.
            if selection_key is not None:
                data.selection_evidence[selection_key] = (scoring_returns, scoring_result[2])
            diagnostics["selection_period"] = {
                "start": scoring_start.date().isoformat(),
                "end": data.stage.end.date().isoformat(),
            }
        return objective, not reasons, reasons, direction, diagnostics
    except ValueError as exc:
        diagnostics["reasons"] = [str(exc)]
        return (None, None, -nodes), False, (str(exc),), direction, diagnostics
