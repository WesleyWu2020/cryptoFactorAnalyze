"""Retrain, commit, then evaluate the next quarter with explicit test access."""
from dataclasses import asdict
import math
from pathlib import Path

import pandas as pd

from factor_common.metrics import summarize_returns
from .artifacts import read_verified_manifest, write_artifact
from .config import Stage, STAGES, explicit_research_stage_plan
from .cost_fitness import evaluate_cost_window
from .data import load_stage
from .daily_intraday.evaluator import evaluate_tree
from .evolution import search
from .daily_intraday.features import RAW_FIELDS, stage_fields
from .selection import deduplicate_training, trading_similarity


def fold_schedule(first_test_start, last_test_end, *, allow_2026_test=False):
    """Four train quarters, one independent validation quarter, then test."""
    start, end = pd.Timestamp(first_test_start), pd.Timestamp(last_test_end)
    if start != start.to_period("Q").start_time or end != end.to_period("Q").end_time.normalize():
        raise ValueError("walk-forward boundaries must be complete calendar quarters")
    if start > end:
        raise ValueError("walk-forward windows must be ordered")
    if end >= STAGES["test"].start:
        if not allow_2026_test:
            raise ValueError("walk-forward research must end before 2026 unless explicit test access is enabled")
        # The configured 2026 test stage ends Sep 1, so Q3 is incomplete.
        if end > pd.Timestamp("2026-06-30"):
            raise ValueError("only complete 2026 Q1 and Q2 test quarters are available")
    folds = []
    for quarter in pd.period_range(start, end, freq="Q"):
        test_start = quarter.start_time
        folds.append((
            Stage("walk_forward_train", (quarter - 5).start_time, (quarter - 1).start_time - pd.Timedelta(days=1)),
            Stage("walk_forward_validation", (quarter - 1).start_time, test_start - pd.Timedelta(days=1)),
            Stage("walk_forward_test", test_start, quarter.end_time.normalize()),
        ))
    return folds


def configured_research_folds(config, first_outer, last_outer):
    """Declare one exclusive independent quarter for an explicit stage plan."""
    plan = explicit_research_stage_plan(config)
    if plan is None:
        return fold_schedule(first_outer, last_outer)
    if (pd.Timestamp(first_outer) != plan.independent_stage.start
            or pd.Timestamp(last_outer) != plan.independent_stage.end):
        raise ValueError("outer boundaries must equal the explicit independent evidence quarter")
    return [(plan.training_stage, plan.screening_stage, plan.independent_stage)]


def runtime_hashes():
    from .cli import _runtime_hashes
    return _runtime_hashes()


def run_walk_forward(h5_path, run_dir, config, *, first_test_start="2025-01-01", last_test_end="2025-12-31", allow_2026_test=False):
    if config.chronological_search:
        if allow_2026_test:
            raise ValueError("chronological development cannot use 2026 test data")
        return run_chronological_walk_forward(
            h5_path, run_dir, config, first_test_start=first_test_start,
            last_test_end=last_test_end,
        )
    if config.validation_stability or config.family_diversity or config.reference_factor or config.validation_parameter_stability:
        raise ValueError("family/stability selection currently requires the fixed-year search/validate/freeze/test workflow")
    if config.fitness_mode != "all_costs_sharpe":
        raise ValueError("walk-forward requires fitness_mode=all_costs_sharpe")
    folds = fold_schedule(first_test_start, last_test_end, allow_2026_test=allow_2026_test)
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=False)
    source_hashes = runtime_hashes()
    uses_2026 = any(test.start >= STAGES["test"].start for _, _, test in folds)
    if uses_2026 != bool(allow_2026_test):
        raise ValueError("2026 test access flag does not match requested walk-forward windows")
    experiment = write_artifact(root / "experiment.json", {
        "kind": "walk_forward_research", "config": asdict(config),
        "first_test_start": str(first_test_start), "last_test_end": str(last_test_end),
        "runtime_source_hashes": source_hashes,
        "selection": "freeze shortlist before independent validation; strict net gates; training return/holding diversity; at most frozen_limit equal capital sleeves",
        "holdout_access": {
            "uses_2026": uses_2026,
            "explicit": bool(allow_2026_test),
            "disclosure": "2026 was previously inspected; this is repeat research evidence, not unseen holdout evidence" if uses_2026 else "no 2026 access",
        },
    }, immutable=True)
    experiment_hash = read_verified_manifest(experiment)["sha256"]
    # This immutable commitment is written before the first 2026 data read.
    if uses_2026:
        write_artifact(root / "holdout_access_commitment.json", {
            "experiment_sha256": experiment_hash,
            "test_stage": {"start": "2026-01-01", "end": "2026-06-30"},
            "purpose": "one explicit walk-forward repeat evaluation",
            "unseen_claim_permitted": False,
        }, immutable=True)
    outcomes, portfolio_periods = [], []
    for number, (train, validation, test) in enumerate(folds, 1):
        folder = root / f"fold_{number:02d}"
        folder.mkdir()
        print(f"fold {number}/{len(folds)}: train {train.start.date()}..{train.end.date()}", flush=True)
        # No test loader is invoked until the selected trees are committed.
        training = load_stage(h5_path, train, config.max_history, stage_fields(config), include_accounting=True)
        result = search(training, config)
        training_values = {
            identifier: {**value, "training_fingerprint": training.fingerprint,
                         "operator_version": source_hashes["Genetic_Algorithm/operators.py"]}
            for identifier, value in result.values_by_id.items()
        }
        selection = deduplicate_training(result.candidates, training_values, (), config)
        shortlist = tuple(selection)[:config.validation_limit]
        write_artifact(folder / "training.json", {
            "stage": asdict(train), "audit": training.audit,
            "generations": result.generation_log, "evaluations": result.evaluations,
            "cost_fitness": result.fitness_diagnostics,
            "selected": [c.expression_id for c in shortlist],
            "deduplication_reasons": getattr(selection, "rejection_reasons", {}),
        }, immutable=True)
        shortlist_path = write_artifact(folder / "shortlist.json", {
            "experiment_sha256": experiment_hash,
            "train": asdict(train), "validation": asdict(validation),
            "candidates": [{"expression_id": c.expression_id, "ast": asdict(c.tree),
                            "direction": c.direction, "score": list(c.score)} for c in shortlist],
        }, immutable=True)
        shortlist_hash = read_verified_manifest(shortlist_path)["sha256"]
        # Training evidence is fixed before validation access. No validation
        # score feeds evolution, direction, or ranking.
        evidence, evidence_errors = {}, {}
        for candidate in shortlist:
            try:
                values = evaluate_tree(candidate.tree, training.features, training.eligible).loc[training.opens.index]
                _, returns, positions = evaluate_cost_window(
                    values, training, config, candidate.direction, train.start, train.end,
                    include_positions=True,
                )
                evidence[candidate.expression_id] = (returns, positions)
            except (ValueError, KeyError) as exc:
                evidence_errors[candidate.expression_id] = str(exc)
        print(f"fold {number}: validate {len(shortlist)} frozen candidates {validation.start.date()}..{validation.end.date()}", flush=True)
        validating = load_stage(h5_path, validation, config.max_history, stage_fields(config), include_accounting=True)
        selected, validation_results = [], []
        for candidate in shortlist:
            record = {"expression_id": candidate.expression_id, "comparisons": []}
            try:
                values = evaluate_tree(candidate.tree, validating.features, validating.eligible).loc[validating.opens.index]
                metrics, returns = evaluate_cost_window(values, validating, config, candidate.direction, validation.start, validation.end)
                record["metrics"] = metrics
                if len(returns) < config.min_quarter_days:
                    raise ValueError("insufficient validation accounting days")
                if not all(metrics.get(k) is not None and math.isfinite(metrics[k]) for k in ("total_return", "sharpe")):
                    raise ValueError("non-finite validation metrics")
                if not (metrics["total_return"] > 0 and metrics["sharpe"] is not None
                        and metrics["sharpe"] > config.min_all_costs_sharpe):
                    record.update(status="rejected", reason="validation net return/Sharpe gate")
                else:
                    if candidate.expression_id in evidence_errors:
                        raise ValueError(evidence_errors[candidate.expression_id])
                    r, p = evidence[candidate.expression_id]
                    for reference in selected:
                        rr, pp = evidence[reference.expression_id]
                        comparison = trading_similarity(r, rr, p, pp, config)
                        record["comparisons"].append({"reference_id": reference.expression_id, **comparison})
                    if any(c["too_similar"] for c in record["comparisons"]):
                        record.update(status="rejected", reason="training trading similarity")
                    elif len(selected) >= config.frozen_limit:
                        record.update(status="rejected", reason="portfolio capacity")
                    else:
                        selected.append(candidate)
                        record["status"] = "accepted"
            except (ValueError, KeyError, TypeError) as exc:
                record.update(status="failed", reason=str(exc))
            validation_results.append(record)
        validation_failed = any(r["status"] == "failed" for r in validation_results)
        validation_path = write_artifact(folder / "validation.json", {
            "stage": asdict(validation), "shortlist_sha256": shortlist_hash,
            "fingerprint": validating.fingerprint, "audit": validating.audit,
            "candidates": validation_results,
            "status": "failed" if validation_failed else "complete",
        }, immutable=True)
        del validating, evidence
        manifest_path = write_artifact(folder / "frozen.json", {
            "kind": "walk_forward_fold", "experiment_sha256": experiment_hash,
            "train": asdict(train), "validation": asdict(validation), "test": asdict(test),
            "validation_sha256": read_verified_manifest(validation_path)["sha256"],
            "training_fingerprint": training.fingerprint,
            "accounting_fingerprint": training.audit["accounting_fingerprint"],
            "candidates": [{"expression_id": c.expression_id, "ast": asdict(c.tree),
                            "direction": c.direction, "score": list(c.score)} for c in selected],
        }, immutable=True)
        committed = read_verified_manifest(manifest_path)
        del training, result, training_values
        print(f"fold {number}: frozen {len(selected)}; test {test.start.date()}..{test.end.date()}", flush=True)
        evaluation = load_stage(h5_path, test, config.max_history, stage_fields(config), include_accounting=True)
        daily_index = evaluation.opens.index
        sleeves, results = [], []
        for candidate in selected:
            try:
                values = evaluate_tree(candidate.tree, evaluation.features, evaluation.eligible).loc[daily_index]
                metrics, returns = evaluate_cost_window(values, evaluation, config, candidate.direction, test.start, test.end)
                if len(returns) < config.min_quarter_days:
                    raise ValueError("insufficient out-of-sample accounting days")
                sleeves.append(returns.reindex(daily_index, fill_value=0.0))
                results.append({"expression_id": candidate.expression_id, "status": "complete", "metrics": metrics})
            except (ValueError, KeyError) as exc:
                results.append({"expression_id": candidate.expression_id, "status": "failed", "error": str(exc)})
        failed = validation_failed or any(r["status"] == "failed" for r in results)
        # Equal initial capital per frozen sleeve; no daily capital rebalancing.
        portfolio = None
        if not failed:
            if sleeves:
                nav = pd.concat([(1 + s).cumprod() for s in sleeves], axis=1).mean(axis=1)
                portfolio = nav.pct_change()
                portfolio.iloc[0] = nav.iloc[0] - 1
            else:
                portfolio = pd.Series(0.0, index=daily_index)  # no candidate = cash, recorded
            portfolio_periods.append(portfolio)
        outcome = {
            "fold": number, "train": asdict(train), "validation": asdict(validation), "test": asdict(test),
            "validation_failed": validation_failed,
            "manifest_sha256": committed["sha256"], "status": "failed" if failed else ("complete" if selected else "no_candidates"),
            "test_fingerprint": evaluation.fingerprint,
            "accounting_fingerprint": evaluation.audit["accounting_fingerprint"],
            "candidates": results,
            "portfolio_metrics": None if portfolio is None else summarize_returns(portfolio),
            "daily_returns": None if portfolio is None else {str(k.date()): float(v) for k, v in portfolio.items()},
        }
        write_artifact(folder / "test.json", outcome, immutable=True)
        outcomes.append(outcome)
    failures = sum(o["status"] == "failed" for o in outcomes)
    positive = sum(o["portfolio_metrics"] is not None and o["portfolio_metrics"]["total_return"] > 0 for o in outcomes)
    combined = None if failures else summarize_returns(pd.concat(portfolio_periods).sort_index())
    summary = {
        "status": "partial" if failures else "complete", "experiment_sha256": experiment_hash,
        "fold_count": len(folds), "failed_fold_count": failures,
        "cash_fold_count": sum(o["status"] == "no_candidates" for o in outcomes),
        "positive_fold_count": positive, "positive_fold_fraction": positive / len(folds),
        "all_costs_portfolio": combined,
        "passed": bool(combined and combined["sharpe"] is not None
                       and combined["sharpe"] > config.min_all_costs_sharpe
                       and combined["total_return"] > 0 and positive > len(folds) / 2),
        "worst_fold_return": min((o["portfolio_metrics"]["total_return"] for o in outcomes if o["portfolio_metrics"] is not None), default=None),
        "folds": [{k: v for k, v in o.items() if k != "daily_returns"} for o in outcomes],
    }
    write_artifact(root / "summary.json", summary, immutable=True)
    return {"status": summary["status"], "artifact": str(root / "summary.json"), "passed": summary["passed"]}


def _chronological_runtime_hashes():
    """Pin the full minute/daily runtime, including nested extensions."""
    return runtime_hashes()


def training_source_folds(config, folds):
    """Bound input inventory to training, without changing the research calendar."""
    return [(chronological_training_stages(train, config)[0],) * 3 for train, _, _ in folds]


def _chronological_source_snapshot(h5_path, config, folds):
    """Inspect source metadata only; no later price or funding rows are loaded."""
    from factor_common.data_provider import DataProvider
    from factor_common.storage import snapshot_source_stats
    paths = [Path(h5_path).resolve()]
    if config.intraday_daily_features:
        provider = DataProvider(h5_path, as_of=folds[-1][2].end)
        search_stage, _ = chronological_training_stages(folds[0][0], config)
        paths.extend(provider.intraday_source_paths(
            start=search_stage.start - pd.Timedelta(days=config.max_history),
            end=folds[-1][2].end,
        ))
    return snapshot_source_stats(paths)


def chronological_training_stages(train, config):
    """Resolve the explicit calendar or legacy four-quarter search/promotion."""
    plan = explicit_research_stage_plan(config)
    if plan is not None:
        if train != plan.training_stage:
            raise ValueError("training stage does not match the frozen explicit stage plan")
        return plan.training_stage, plan.independent_stage
    if not config.chronological_promotion:
        return train, None
    final_quarter = train.end.to_period("Q")
    search = Stage("walk_forward_train", (train.start.to_period("Q") - 1).start_time,
                   final_quarter.start_time - pd.Timedelta(days=1))
    return search, Stage("walk_forward_promotion", final_quarter.start_time, train.end)


def _require_search_history(data, config):
    """Fail before search if the extra historical quarter lacks minute evidence."""
    if not (config.chronological_promotion and config.intraday_daily_features):
        return
    from .daily_intraday.features import configured_path_fields
    # Realized volatility is defined for every valid observed day, including
    # completely idle days; it tests raw-day support rather than alpha quality.
    field = next(name for name in configured_path_fields(config) if name.startswith("realized_vol_"))
    for quarter in data.opens.index.to_period("Q").unique():
        mask = data.opens.index.to_period("Q") == quarter
        available = data.quality_eligible.loc[mask]
        finite = data.features[field].reindex_like(available).notna() & available
        cells = int(available.to_numpy().sum())
        cell_ratio = int(finite.to_numpy().sum()) / max(1, cells)
        days = available.any(axis=1)
        day_ratio = int(finite.sum(axis=1).ge(config.min_pairs).sum()) / max(1, int(days.sum()))
        if not cells or cell_ratio < config.min_cell_coverage or day_ratio < config.min_day_coverage:
            raise ValueError(f"insufficient historical minute data for search quarter {quarter}; "
                             f"cell_coverage={cell_ratio:.3f}, day_coverage={day_ratio:.3f}; "
                             "do not substitute promotion/screen/test data")


def _candidate_commitment(candidate):
    return {"expression_id": candidate.expression_id, "ast": asdict(candidate.tree),
            "direction": candidate.direction, "score": list(candidate.score)}


def _screen_chronological_candidate(candidate, data, config, train_context, *, styles=None):
    """Pass/reject a frozen formula; never rank, retune or recalibrate it here."""
    from .cost_fitness import (cross_regime_evidence, evaluate_dual_window,
                              funding_adverse_evidence, regime_context,
                              signal_breadth_evidence)
    from .incremental import parameter_stability
    values = evaluate_tree(candidate.tree, data.features, data.eligible,
                           cache_bytes=config.cache_bytes).loc[data.opens.index]
    signal = values.where(data.quality_eligible)
    available = data.quality_eligible.fillna(False)
    cell_coverage = int(signal.notna().to_numpy().sum()) / max(1, int(available.to_numpy().sum()))
    day_coverage = int(signal.notna().sum(axis=1).ge(config.min_pairs).sum()) / max(
        1, int(available.any(axis=1).sum()))
    reasons = []
    if cell_coverage < config.min_cell_coverage or day_coverage < config.min_day_coverage:
        return {"expression_id": candidate.expression_id, "direction": candidate.direction,
                "status": "insufficient_data", "rejection_category": "data_insufficient",
                "failure_categories": ["data_insufficient"],
                "day_coverage": day_coverage, "cell_coverage": cell_coverage,
                "performance_assessed": False, "reasons": ["screening signal coverage fails"],
                "phase": data.stage.name}
    dual = evaluate_dual_window(values, data, config, candidate.direction,
                                data.stage.start, data.stage.end)
    funded, trading = dual["all_costs"], dual["trading_net"]
    metrics = funded["metrics"]
    for account in (funded, trading):
        if (len(account["returns"]) < config.min_quarter_days
                or not all(account["metrics"].get(k) is not None
                           and math.isfinite(account["metrics"][k])
                           for k in ("total_return", "sharpe"))):
            raise ValueError("insufficient or nonfinite screening accounting")
    if metrics["total_return"] <= 0 or metrics["sharpe"] <= config.min_all_costs_sharpe:
        reasons.append("screening funded net edge fails")
    if trading["metrics"]["total_return"] <= 0 or trading["metrics"]["sharpe"] <= config.min_trading_net_sharpe:
        reasons.append("screening trading-net edge fails")
    adverse = funding_adverse_evidence(dual, config)
    if not adverse["passed"]:
        reasons.extend(adverse.get('reasons') or ["screening adverse-funding limit fails"])
    evidence = {"expression_id": candidate.expression_id, "direction": candidate.direction,
                "metrics": metrics, "trading_net": trading["metrics"], "adverse_funding": adverse,
                "day_coverage": day_coverage, "cell_coverage": cell_coverage,
                "annual_stability": "not_applicable_to_single_quarter; assessed_in_training"}
    if config.signal_breadth_gate:
        evidence["signal_breadth"] = signal_breadth_evidence(signal, config, candidate.direction)
        if not evidence["signal_breadth"]["passed"]:
            reasons.append("screening tie concentration or side breadth fails")
    if config.cross_regime_elites:
        context = regime_context(data, thresholds=train_context["thresholds"])
        try:
            evidence["regimes"] = cross_regime_evidence(
                dual, data, config, context, start=data.stage.start,
                min_days=config.screening_min_state_days,
                allow_unobserved=config.screening_allow_unobserved_states,
            )
        except ValueError as exc:
            evidence["regimes"] = {"passed": False, "evidence_insufficient": True,
                                   "reasons": [str(exc)]}
        if not evidence["regimes"]["passed"]:
            reasons.append("screening market-state evidence is insufficient" if evidence["regimes"].get("evidence_insufficient")
                           else "screening observed market-state performance fails")
    if config.validation_parameter_stability:
        evidence["parameter_stability"] = parameter_stability(
            candidate.tree, candidate.direction, data, config)
        parameter = evidence['parameter_stability']
        if (parameter['passed'] is not True
                and not (parameter.get('status') == 'not_applicable' and parameter.get('applicable') is False)):
            reasons.append("screening neighboring parameters lack stability")
    if config.validation_stability:
        stressed, _ = evaluate_cost_window(values, data, config, candidate.direction,
                                           data.stage.start, data.stage.end,
                                           cost_multiplier=config.validation_cost_multiplier)
        evidence["cost_stress"] = stressed
        if (stressed.get("total_return") is None or stressed.get("sharpe") is None
                or not math.isfinite(stressed["total_return"]) or not math.isfinite(stressed["sharpe"])):
            raise ValueError("nonfinite stressed screening accounting")
        if stressed["total_return"] <= 0 or stressed["sharpe"] <= 0:
            reasons.append("screening net advantage disappears under cost stress")
    if styles is not None:
        from .exposure import assess_exposure_residual
        evidence["exposure_residual"] = assess_exposure_residual(
            values, data, config, candidate.direction, styles)
        evidence["exposure_residual"]["gate_applied"] = False
    if config.horizon_diagnostics:
        from .horizon import assess_horizon_execution
        evidence["horizon_execution"] = assess_horizon_execution(values, data, config, candidate.direction)
    insufficient = evidence.get("regimes", {}).get("evidence_insufficient", False)
    performance_failed = any(reason != "screening market-state evidence is insufficient" for reason in reasons)
    categories = (["performance_failed"] if performance_failed else []) + (["state_insufficient"] if insufficient else [])
    evidence.update(status=("insufficient_state_evidence" if insufficient else "rejected") if reasons else "accepted",
                    rejection_category=("state_insufficient" if insufficient else "performance_failed") if reasons else None,
                    failure_categories=categories,
                    performance_assessed=True, phase=data.stage.name, reasons=reasons,
                    requires_additional_state_validation=bool(evidence.get("regimes", {}).get("unverified_states")))
    return evidence


def run_chronological_walk_forward(h5_path, run_dir, config, *, first_test_start, last_test_end,
                                   search_runner=None, research_commitment=None, promotion_assessor=None):
    """Historical audit: search -> optional promotion -> screen -> outer quarter.

    Every shortlist and rank is committed before the next price loader runs.
    No outer outcome is an input to evolution or hyperparameter selection.
    Current factor libraries make this a conditional retrospective experiment,
    not an assertion of historically deployable or unseen performance.
    """
    from .cost_fitness import regime_context, training_regime_context
    from .cost_fitness import cost_profile
    from .evolution import _cost_key
    from .incremental import reference_library_snapshot
    if explicit_research_stage_plan(config) is not None:
        raise ValueError("explicit research_stage_plan requires the dedicated screening/joint-evidence "
                         "runner; legacy promotion/screen/outer execution would reuse the final quarter")
    if not config.chronological_search:
        raise ValueError("chronological runner requires chronological_search=true")
    if config.exposure_residual_mode not in {"off", "diagnostic"}:
        raise ValueError("chronological screening supports Barra diagnostics, not a residual hard gate")
    if config.required_execution_interval not in (None, 3):
        raise ValueError("chronological audit requires the same 3-day execution interval")
    if config.training_reference_objective == "portfolio_incremental_sharpe":
        raise ValueError("chronological factor search uses library novelty, not portfolio Sharpe optimization")
    if config.baseline_guided_search and promotion_assessor is None:
        raise ValueError("baseline-guided search requires the independent frozen-bank promotion assessor")
    folds = fold_schedule(first_test_start, last_test_end)
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=False)
    runtime = _chronological_runtime_hashes()
    from .runtime_snapshot import verify_runtime_snapshot
    runtime_root = Path(__file__).resolve().parent.parent
    runtime_snapshot = verify_runtime_snapshot(runtime_root)
    sources = _chronological_source_snapshot(h5_path, config, folds)
    library = reference_library_snapshot(config)
    if (search_runner is not None or promotion_assessor is not None) and research_commitment is None:
        raise ValueError("custom training search requires an immutable research commitment")
    research = read_verified_manifest(research_commitment) if research_commitment is not None else None
    snapshot_manifest = Path(h5_path).resolve().parent / 'snapshot.json'
    input_snapshot = read_verified_manifest(snapshot_manifest) if snapshot_manifest.is_file() else None
    if input_snapshot is not None and input_snapshot['snapshot_stats'] != sources:
        raise ValueError('private input snapshot changed before experiment commitment')
    experiment = write_artifact(root / "experiment.json", {
        "kind": "chronological_search_procedure_audit", "config": asdict(config),
        "folds": [{"train": asdict(chronological_training_stages(t, config)[0]),
                   "promotion": asdict(chronological_training_stages(t, config)[1]) if config.chronological_promotion else None,
                   "screen": asdict(v), "outer": asdict(o)} for t, v, o in folds],
        "runtime_source_hashes": runtime, "source_stats": sources, "reference_library": library,
        "runtime_snapshot_sha256": runtime_snapshot['sha256'] if runtime_snapshot else None,
        "research_commitment_sha256": research['sha256'] if research else None,
        "independent_promotion_evidence": promotion_assessor is not None,
        "input_snapshot_sha256": input_snapshot['sha256'] if input_snapshot else None,
        "backtest_profiles": {str(d): asdict(cost_profile(config, d)) for d in (-1, 1)},
        "ranking": "frozen training order; screen pass/reject only",
        "accounting": "independent liquidated accounts; fixed calendar rebalance anchor",
        "screening_policy": {"quarter_min_days": config.min_quarter_days,
                             "state_min_days": config.screening_min_state_days,
                             "allow_unobserved_states": config.screening_allow_unobserved_states,
                             "annual_stability": "training only; not applied to one quarter"},
        "promotion_policy": {"enabled": config.chronological_promotion,
                             "search_quarters": 4, "untouched_quarters": 1 if config.chronological_promotion else 0,
                             "feedback_to_search": False, "rerun_on_failure": False,
                             "order": "frozen training order; pass/reject only"},
        "holdout_access": {"uses_2026": False, "unseen_claim_permitted": False,
                           "disclosure": "previously researched historical periods; conditional on current fixed library"},
    }, immutable=True)
    experiment_hash = read_verified_manifest(experiment)["sha256"]

    def guard():
        current_runtime = _chronological_runtime_hashes()
        if runtime != current_runtime:
            changed = sorted(name for name in runtime.keys() | current_runtime.keys()
                             if runtime.get(name) != current_runtime.get(name))
            raise ValueError("chronological runtime changed after commitment: " + ', '.join(changed))
        if runtime_snapshot is not None:
            current_snapshot = verify_runtime_snapshot(runtime_root)
            if current_snapshot is None or current_snapshot['sha256'] != runtime_snapshot['sha256']:
                raise ValueError('private runtime snapshot commitment changed')
        if sources != _chronological_source_snapshot(h5_path, config, folds):
            raise ValueError("chronological source data changed after commitment")
        if library != reference_library_snapshot(config):
            raise ValueError("chronological factor library changed after commitment")
        if research is not None and read_verified_manifest(research_commitment)['sha256'] != research['sha256']:
            raise ValueError("research commitment changed")

    def load(stage):
        guard()
        data = load_stage(h5_path, stage, config.max_history, stage_fields(config),
                          include_accounting=True, bounded_intraday=True)
        guard()
        return data

    def verify_stage(data):
        current = load(data.stage)
        if (current.fingerprint != data.fingerprint
                or current.audit["accounting_fingerprint"] != data.audit["accounting_fingerprint"]):
            raise ValueError("bounded historical data changed between phases")

    outcomes, outer_returns = [], []
    (root / "status.txt").write_text("running\n")
    try:
        for number, (train, screening, outer) in enumerate(folds, 1):
            train, promotion = chronological_training_stages(train, config)
            folder = root / f"fold_{number:02d}"
            folder.mkdir()
            print(f"fold {number}/{len(folds)}: search {train.start.date()}..{train.end.date()}", flush=True)
            training = load(train)
            _require_search_history(training, config)
            # Never pass screening/outer panels or a candidate from a later fold.
            result = (search_runner(training, config) if search_runner is not None else search(training, config))
            verify_stage(training)
            values = {identifier: {**entry, "training_fingerprint": training.fingerprint,
                                  "operator_version": "daily-gp-search-v2"}
                      for identifier, entry in result.values_by_id.items()}
            dedup = deduplicate_training(result.candidates, values, (), config)
            from .research import training_order
            shortlist = tuple(training_order(tuple(dedup), result.fitness_diagnostics, config))[:config.validation_limit]
            write_artifact(folder / "training.json", {
                "stage": asdict(train), "audit": training.audit,
                "fingerprint": training.fingerprint, "generations": result.generation_log,
                "evaluations": result.evaluations, "cost_fitness": result.fitness_diagnostics,
                "research": result.research_diagnostics,
                "deduplication_reasons": getattr(dedup, "rejection_reasons", {}),
            }, immutable=True)
            short_path = write_artifact(folder / "shortlist.json", {
                "experiment_sha256": experiment_hash, "train": asdict(train),
                "promotion": asdict(promotion) if promotion else None,
                "screen": asdict(screening), "candidates": [_candidate_commitment(c) for c in shortlist],
                "ranking": "training only", "training_fingerprint": training.fingerprint,
            }, immutable=True)
            short_hash = read_verified_manifest(short_path)["sha256"]
            # Deduplication uses only the training account, never the screen account.
            evidence = {}
            start = (train.start.to_period("Q") + 1).start_time
            for candidate in shortlist:
                panel = evaluate_tree(candidate.tree, training.features, training.eligible).loc[training.opens.index]
                _, returns, positions = evaluate_cost_window(
                    panel, training, config, candidate.direction, start, train.end, include_positions=True)
                evidence[candidate.expression_id] = (returns, positions)
            train_context = training_regime_context(training, config) if config.cross_regime_elites else None
            promoted, promotion_records, promotion_hash = list(shortlist), [], None
            if promotion is not None:
                print(f"fold {number}: promote {len(shortlist)} frozen candidates "
                      f"{promotion.start.date()}..{promotion.end.date()}", flush=True)
                promoting = load(promotion)
                promoted = []
                for candidate in shortlist:
                    record = (promotion_assessor(candidate, promoting, config, train_context)
                              if promotion_assessor is not None else
                              _screen_chronological_candidate(candidate, promoting, config, train_context))
                    record["promotion_passed"] = record["status"] == "accepted"
                    if record["promotion_passed"]:
                        promoted.append(candidate)
                    promotion_records.append(record)
                verify_stage(promoting)
                if read_verified_manifest(short_path)["sha256"] != short_hash:
                    raise ValueError("shortlist commitment changed during promotion")
                promotion_path = write_artifact(folder / "promotion.json", {
                    "shortlist_sha256": short_hash, "stage": asdict(promotion),
                    "audit": promoting.audit, "fingerprint": promoting.fingerprint,
                    "candidates": promotion_records,
                    "promoted_candidates": [_candidate_commitment(c) for c in promoted],
                    "ranking_feedback_to_search": False, "status": "complete",
                }, immutable=True)
                promotion_hash = read_verified_manifest(promotion_path)["sha256"]
                del promoting
            print(f"fold {number}: screen {len(promoted)} promoted candidates", flush=True)
            validating = load(screening)
            styles = None
            if promoted and config.exposure_residual_mode == "diagnostic":
                from barra.crypto_barra_exposure import BarraConfig, build_barra_exposures
                styles = build_barra_exposures(
                    validating.opens, h5_path=h5_path, as_of=screening.end,
                    cfg=BarraConfig(min_count=max(2, config.min_pairs)))
            selected, records = [], []
            for candidate in promoted:
                record = _screen_chronological_candidate(candidate, validating, config, train_context, styles=styles)
                record["screen_passed"] = record["status"] == "accepted"
                if record["status"] == "accepted":
                    r, p = evidence[candidate.expression_id]
                    comparisons = [{"reference_id": other.expression_id, **trading_similarity(
                        r, evidence[other.expression_id][0], p, evidence[other.expression_id][1], config)}
                        for other in selected]
                    record["training_comparisons"] = comparisons
                    if any(c["too_similar"] for c in comparisons):
                        record.update(status="rejected", reasons=["training trading similarity"])
                    elif len(selected) >= config.frozen_limit:
                        record.update(status="rejected", reasons=["frozen training-order capacity"])
                    else:
                        selected.append(candidate)
                records.append(record)
            verify_stage(training)
            verify_stage(validating)
            if read_verified_manifest(short_path)["sha256"] != short_hash:
                raise ValueError("shortlist commitment changed during screening")
            if promotion_hash is not None and read_verified_manifest(promotion_path)["sha256"] != promotion_hash:
                raise ValueError("promotion commitment changed during screening")
            validation_path = write_artifact(folder / "validation.json", {
                "shortlist_sha256": short_hash, "stage": asdict(screening), "audit": validating.audit,
                "promotion_sha256": promotion_hash,
                "fingerprint": validating.fingerprint, "candidates": records, "status": "complete",
                "ranking_feedback_to_search": False,
            }, immutable=True)
            frozen_path = write_artifact(folder / "frozen.json", {
                "experiment_sha256": experiment_hash, "shortlist_sha256": short_hash,
                "validation_sha256": read_verified_manifest(validation_path)["sha256"],
                "promotion_sha256": promotion_hash,
                "promotion": asdict(promotion) if promotion else None,
                "train": asdict(train), "screen": asdict(screening), "outer": asdict(outer),
                "training_fingerprint": training.fingerprint, "screening_fingerprint": validating.fingerprint,
                "candidates": [_candidate_commitment(c) for c in selected],
            }, immutable=True)
            frozen_hash = read_verified_manifest(frozen_path)["sha256"]
            del training, validating, evidence, result
            print(f"fold {number}: outer test {len(selected)} committed candidates", flush=True)
            evaluating = load(outer)
            accounts, candidate_results = [], []
            from .cost_fitness import evaluate_dual_window
            for candidate in selected:
                panel = evaluate_tree(candidate.tree, evaluating.features, evaluating.eligible).loc[evaluating.opens.index]
                dual = evaluate_dual_window(panel, evaluating, config, candidate.direction, outer.start, outer.end)
                if len(dual["all_costs"]["returns"]) < config.min_quarter_days:
                    raise ValueError("insufficient outer accounting days")
                for name, account in dual.items():
                    account["ledger"].to_csv(folder / f"{candidate.expression_id}_{name}_ledger.csv")
                accounts.append(dual["all_costs"]["returns"].reindex(evaluating.opens.index, fill_value=0.0))
                candidate_results.append({**_candidate_commitment(candidate), "status": "complete",
                                          "metrics": {name: account["metrics"] for name, account in dual.items()}})
            verify_stage(evaluating)
            if read_verified_manifest(frozen_path)["sha256"] != frozen_hash:
                raise ValueError("frozen commitment changed during outer test")
            if accounts:
                nav = pd.concat([(1 + r).cumprod() for r in accounts], axis=1).mean(axis=1)
                account_return = nav.pct_change(fill_method=None)
                account_return.iloc[0] = nav.iloc[0] - 1
            else:
                account_return = pd.Series(0.0, index=evaluating.opens.index)
            account_return.to_csv(folder / "outer_returns.csv", header=["return"])
            outer_returns.append(account_return)
            outcome = {"fold": number, "train": asdict(train), "screen": asdict(screening), "outer": asdict(outer),
                       "manifest_sha256": frozen_hash, "status": "complete" if selected else "no_candidates",
                       "shortlist_count": len(shortlist), "selected_count": len(selected),
                       "promotion_count": len(promoted),
                       "promotion_rejections": [{"expression_id": r["expression_id"], "status": r["status"], "reasons": r["reasons"]}
                                                for r in promotion_records if not r["promotion_passed"]],
                       "screening_pass_fraction": sum(r["screen_passed"] for r in records) / len(promoted) if promoted else 0.0,
                       "screening_rejections": [{"expression_id": r["expression_id"], "reasons": r["reasons"]}
                                                 for r in records if r["status"] != "accepted"],
                       "audit": evaluating.audit, "fingerprint": evaluating.fingerprint,
                       "candidates": candidate_results, "portfolio_metrics": summarize_returns(account_return, periods_per_year=365)}
            write_artifact(folder / "test.json", outcome, immutable=True)
            outcomes.append(outcome)
            del evaluating
        guard()
    except Exception as exc:
        write_artifact(root / "failure.json", {"status": "failed", "error": str(exc),
                       "completed_folds": len(outcomes)}, immutable=True)
        (root / "status.txt").write_text("failed\n")
        raise
    combined_returns = pd.concat(outer_returns).sort_index()
    combined_returns.to_csv(root / "outer_returns.csv", header=["return"])
    combined = summarize_returns(combined_returns, periods_per_year=365)
    positive = sum(o["portfolio_metrics"]["total_return"] > 0 for o in outcomes)
    from collections import Counter
    from .daily_intraday.features import expression_families
    from .cli import _tree
    family_counts = Counter()
    for outcome in outcomes:
        for candidate in outcome["candidates"]:
            family_counts["+".join(sorted(expression_families(_tree(candidate["ast"]))))] += 1
    changes = []
    for previous, current in zip(outcomes, outcomes[1:]):
        before = {c["expression_id"] for c in previous["candidates"]}
        after = {c["expression_id"] for c in current["candidates"]}
        changes.append({"from_fold": previous["fold"], "to_fold": current["fold"],
                        "added": sorted(after - before), "removed": sorted(before - after),
                        "retained": sorted(before & after)})
    summary = {"status": "complete", "experiment_sha256": experiment_hash,
               "unseen_claim_permitted": False, "uses_2026": False,
               "fold_count": len(folds), "failed_fold_count": 0,
               "cash_fold_count": sum(o["status"] == "no_candidates" for o in outcomes),
               "positive_fold_count": positive, "positive_fold_fraction": positive / len(folds),
               "all_costs_portfolio": combined,
               "accounting_disclosure": "quarterly liquidated sleeves; no optimized allocation; not continuous live deployment",
               "worst_fold_return": min(o["portfolio_metrics"]["total_return"] for o in outcomes),
               "selected_family_counts": dict(family_counts), "candidate_changes": changes,
               "folds": outcomes,
               "passed": bool(combined["total_return"] > 0 and combined["sharpe"] is not None
                              and combined["sharpe"] > config.min_all_costs_sharpe and positive > len(folds) / 2)}
    write_artifact(root / "summary.json", summary, immutable=True)
    (root / "status.txt").write_text("complete\n")
    return {"status": "complete", "artifact": str(root / "summary.json"), "passed": summary["passed"]}
