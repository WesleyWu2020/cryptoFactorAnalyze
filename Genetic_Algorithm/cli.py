"""Explicit, audit-first command line for the daily GP workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .artifacts import freeze_candidates, read_verified_manifest, write_artifact
from .config import STAGES, load_config
from .data import load_stage, run_training_audit
from .evolution import Candidate, SearchFormationError, search as evolution_search
from .evaluator import evaluate_tree
from .export import export_factor
from .expression import Node
from .features import RAW_FIELDS, expression_families
from .replay import ReplayEvaluationError, replay, test_manifest
from .search import run_search
from .selection import select_validation


def _runtime_hashes() -> dict[str, str]:
    from .search import _default_code_paths
    package = Path(__file__).resolve().parent
    names = ("config", "data", "evolution", "evaluator", "expression", "features", "operators", "selection", "replay", "export", "fitness", "cost_fitness", "incremental", "research")
    paths = set(_default_code_paths(package.parent)) | {f"Genetic_Algorithm/{name}.py" for name in names}
    return {path: hashlib.sha256((package.parent / path).read_bytes()).hexdigest() for path in sorted(paths)}


def _verify_training_runtime(provenance: dict[str, Any]) -> None:
    recorded = provenance.get("selected_code_content_hashes", {})
    if (provenance.get("backtest_profile", {}).get("group_tie_policy") != "symmetric_fractional"
            or any(recorded.get(path) != digest for path, digest in _runtime_hashes().items())):
        raise ValueError("training runtime/semantics mismatch: start a new run or use the original runtime")


def _tree(payload: dict[str, Any]) -> Node:
    return Node(payload["op"], tuple(_tree(child) for child in payload["children"]), payload["field"], payload["window"])


def _archive_candidates(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "training_candidates.json"
    if not path.is_file():
        raise FileNotFoundError(f"training candidate archive is missing: {path}")
    document = read_verified_manifest(path)
    entries = document.get("candidates")
    if not isinstance(entries, list):
        raise ValueError("training candidate archive is malformed")
    candidates = []
    for item in entries:
        direction = item.get("training_direction")
        if direction not in (-1, 1):
            raise ValueError(f"training candidate {item.get('expression_id')!r} lacks a valid training direction")
        candidates.append({"expression_id": item["expression_id"], "tree": _tree(item["ast"]), "direction": direction, "training_direction": direction, "complexity": 0,
                           "score": item.get("training_diagnostics", {}).get("score", ())})
    return candidates


def _current_candidates(run_dir: Path) -> list[dict[str, Any]]:
    """Return only candidates accepted by this run's deduplication step."""
    candidates = _archive_candidates(run_dir)
    if not candidates:
        return []
    deduplication_path = run_dir / "deduplication.json"
    if not deduplication_path.is_file():
        raise FileNotFoundError(f"training deduplication result is missing: {deduplication_path}")
    with deduplication_path.open(encoding="utf-8") as handle:
        deduplication = json.load(handle)
    if not isinstance(deduplication, dict):
        raise ValueError("training deduplication result is malformed")
    accepted = deduplication.get("accepted")
    if not isinstance(accepted, list) or not all(isinstance(item, str) for item in accepted):
        raise ValueError("training deduplication result is malformed")
    by_id = {candidate["expression_id"]: candidate for candidate in candidates}
    missing = [expression_id for expression_id in accepted if expression_id not in by_id]
    if missing:
        raise ValueError(f"training deduplication references missing candidates: {missing}")
    return [by_id[expression_id] for expression_id in accepted]


def _write_json(path: Path, payload: dict[str, Any], *, immutable: bool = False) -> Path:
    return write_artifact(path, payload, immutable=immutable)


def _verified(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    return read_verified_manifest(path)


def _load_run_config(path: Path) -> Any:
    document = _verified(path, "configuration")
    from .config import SearchConfig
    return SearchConfig(**{key: value for key, value in document.items() if key != "sha256"})


def _validation_evidence(candidate: dict[str, Any], stage_data: Any, config: Any) -> dict[str, Any]:
    """Compute gate evidence from the bounded validation panel, never defaults."""
    from factor_common.labels import make_labels
    from factor_common.metrics import _daily_ic

    values = evaluate_tree(candidate["tree"], stage_data.features, stage_data.eligible)
    values = values.loc[stage_data.opens.index]
    labels = make_labels(stage_data.opens, config.hold_days)
    quality = stage_data.quality_eligible.fillna(False).astype(bool)
    daily = _daily_ic(values.where(quality), labels.where(quality))
    daily = daily.loc[(daily["n_pairs"] >= config.min_pairs) & pd.to_numeric(daily["rank_ic"], errors="coerce").notna()].copy()
    direction = candidate["direction"]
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
        "quarter_valid_days": {f"Q{quarter}": int((quarters == quarter).sum()) for quarter in range(1, 5)},
        "mean_ic": float(daily["directed_ic"].mean()) if valid_days else None,
        "quarter_means": {f"Q{quarter}": (float(daily.loc[quarters == quarter, "directed_ic"].mean()) if bool((quarters == quarter).any()) else None) for quarter in range(1, 5)},
        "values_fingerprint": stage_data.fingerprint,
    }
    if config.signal_breadth_gate:
        from .cost_fitness import signal_breadth_evidence
        evidence["signal_breadth"] = signal_breadth_evidence(values.where(quality), config, direction)
    return evidence


def _all_costs_validation_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Map the certified full-ledger metric names into validation gates."""
    return {
        "all_costs_cumulative_return": metrics.get("total_return"),
        "net_sharpe": metrics.get("sharpe"),
        "turnover": metrics.get("turnover", 0.0),
    }


def _audit(args: argparse.Namespace) -> dict[str, Any]:
    if args.stage != "train":
        raise ValueError("audit supports only the frozen train stage")
    output = Path(args.output)
    run_training_audit(args.h5, output, stage=STAGES["train"], warmup_days=args.warmup_days, fields=sorted(RAW_FIELDS))
    return {"status": "complete", "artifact": str(output)}


def _search(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)  # validate before touching data or the run directory
    from .incremental import reference_library_snapshot
    library_snapshot = reference_library_snapshot(config)
    run_dir = Path(args.run_dir)
    raw_config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config_path = run_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != raw_config:
        raise ValueError("refusing to reuse run directory with a different config")
    fields = sorted(RAW_FIELDS)
    audit_path = run_dir / "audit_train.json"
    progress_path = getattr(args, "progress", None)
    search_kwargs = {}
    if config.quality_diversity_elites and args.archive:
        from .search import _load_archive
        entries, _ = _load_archive(args.archive)
        if any(item["operator_version"] != "daily-gp-search-v2" for item in entries):
            raise ValueError("elite library requires current GP signal semantics")
        search_kwargs["library_candidates"] = tuple(
            Candidate(_tree(item["ast"]), item["expression_id"],
                      tuple(item["training_diagnostics"]["score"]), direction=item["training_direction"])
            for item in entries
        )
    if progress_path:
        progress_target = Path(progress_path)
        def record_progress(entry):
            _write_json(progress_target, {
                "run_dir": str(run_dir), "generation": entry["generation"],
                "completed_generations": entry["generation"] + 1,
                "target_generations": config.generations,
                "attempted_trees": entry["attempted_trees"],
                "unique_evaluations": entry["unique_evaluations"],
                "eligible_population": entry["eligible_population"],
                "parameter_stability_candidates": entry.get(
                    "parameter_stability_candidates", 0
                ),
                "parameter_stability_backtests": entry.get(
                    "parameter_stability_backtests", 0
                ),
                **{name: entry[name] for name in (
                    "cumulative_evaluations", "cumulative_parameter_stability_candidates",
                    "cumulative_parameter_stability_backtests", "selected_eligible_population",
                    "elite_population", "exploration_population", "behavior_cells",
                    "mutation_statistics", "random_exploration_proposals",
                    "similarity_rejections", "pending_parameter_checks",
                    "best_checked_quality", "stagnant_generations", "early_stop", "variation_schedule",
                    "new_robust_elites", "robust_elite_yield",
                ) if name in entry},
            })
        search_kwargs["progress_callback"] = record_progress
    def search_stages(_audit):
        training = load_stage(
            args.h5, STAGES["train"], config.max_history, fields,
            include_accounting=config.fitness_mode == "all_costs_sharpe",
        )
        selection = (load_stage(args.h5, STAGES["validation"], config.max_history,
                                fields, include_accounting=True)
                     if config.cross_regime_elites else None)
        return evolution_search(training, config, selection_data=selection, **search_kwargs)

    result = run_search(
        args.h5, audit_path, stage=STAGES["train"], warmup_days=config.max_history,
        fields=fields,
        search_stage=search_stages,
        artifact_dir=run_dir, config=asdict(config), repository_root=Path.cwd(),
        selected_code_paths=(), seed=config.seed, experiment_id=run_dir.name,
        backtest_profile={"n_groups": config.n_groups, "rebalance_days": config.hold_days},
        archive_path=args.archive,
    )
    if library_snapshot is not None:
        if reference_library_snapshot(config) != library_snapshot:
            raise ValueError("GP_Factor library changed during search")
        _write_json(run_dir / "reference_library.json", library_snapshot, immutable=True)
    _write_json(config_path, raw_config, immutable=True)
    if config.fitness_mode == "all_costs_sharpe":
        _write_json(run_dir / "cost_fitness.json", {
            "config": asdict(config), "candidates": result.fitness_diagnostics,
        }, immutable=True)
    (run_dir / "generations.jsonl").write_text("".join(json.dumps(entry, sort_keys=True) + "\n" for entry in result.generation_log), encoding="utf-8")
    if getattr(result, "research_diagnostics", None):
        _write_json(run_dir / "search_research.json", result.research_diagnostics, immutable=True)
    return {"status": "complete" if result.candidates else "no_candidates", "run_dir": str(run_dir)}


def _validate(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    archive = _verified(run_dir / "training_candidates.json", "training candidate archive")
    provenance = _verified(run_dir / "provenance.json", "provenance")
    config_document = _verified(run_dir / "config.json", "configuration")
    _verify_training_runtime(provenance)
    config = _load_run_config(run_dir / "config.json")
    if config.reference_factor == "GP_Factor":
        from .incremental import reference_library_snapshot
        recorded_library = _verified(run_dir / "reference_library.json", "GP_Factor library")
        current_library = reference_library_snapshot(config)
        if (recorded_library.get("reference_factor") != current_library["reference_factor"]
                or recorded_library.get("factors") != current_library["factors"]):
            raise ValueError("GP_Factor library changed since search")
    candidates = _current_candidates(run_dir)
    if not candidates:
        # A zero-candidate validation still binds the terminal workflow to
        # point-in-time validation data.  This permits an auditable empty
        # freeze/test/export path without inventing a sentinel fingerprint.
        validation_data = load_stage(
            args.h5, STAGES["validation"], config.max_history, sorted(RAW_FIELDS)
        )
        _write_json(run_dir / "validation.json", {"status": "no_candidates", "accepted": [], "rejected": [], "results": {}, "training_archive_sha256": archive["sha256"], "provenance_sha256": provenance["sha256"], "config_sha256": config_document["sha256"], "validation_fingerprint": validation_data.fingerprint}, immutable=True)
        return {"status": "no_candidates", "artifact": str(run_dir / "validation.json")}
    trading_evidence = None
    trading_fingerprint = None
    if config.fitness_mode == "all_costs_sharpe":
        from .cost_fitness import evaluate_cost_window
        training = load_stage(args.h5, STAGES["train"], config.max_history, sorted(RAW_FIELDS), include_accounting=True)
        if training.fingerprint != provenance["stage_content_hashes"]["train"]:
            raise ValueError("training data changed before validation trading deduplication")
        cost_archive = _verified(run_dir / "cost_fitness.json", "training cost evidence")
        trading_fingerprint = training.audit["accounting_fingerprint"]
        trading_evidence = {}
        for candidate in candidates[:config.validation_limit]:
            original = cost_archive["candidates"].get(candidate["expression_id"], {})
            if original.get("accounting_fingerprint") != trading_fingerprint:
                raise ValueError("training accounting data changed before validation trading deduplication")
            values = evaluate_tree(candidate["tree"], training.features, training.eligible).loc[training.opens.index]
            comparison_start = ((STAGES["train"].start.to_period("Q") + 1).start_time
                                if config.quality_diversity_elites else STAGES["train"].start)
            _, returns, positions = evaluate_cost_window(
                values, training, config, candidate["direction"], comparison_start, STAGES["train"].end,
                include_positions=True,
            )
            trading_evidence[candidate["expression_id"]] = (returns, positions)
        del training
    stage_data = load_stage(args.h5, STAGES["validation"], config.max_history, sorted(RAW_FIELDS),
                            **({"include_accounting": True} if (config.cross_regime_elites or config.validation_stability or config.reference_factor or config.validation_parameter_stability or config.exposure_residual_mode != "off" or config.horizon_diagnostics) else {}))
    if config.cross_regime_elites:
        selection_audit = _verified(run_dir / "search_research.json", "2025 elite-selection audit")
        selected = selection_audit.get("cross_regime_selection", {})
        if (selected.get("selection_fingerprint") != stage_data.fingerprint or
                selected.get("selection_accounting_fingerprint") != stage_data.audit.get("accounting_fingerprint")):
            raise ValueError("2025 selection data changed since elite promotion")
    styles = None
    if config.exposure_residual_mode != "off":
        from barra.crypto_barra_exposure import BarraConfig, build_barra_exposures
        styles = build_barra_exposures(
            stage_data.opens, h5_path=args.h5,
            cfg=BarraConfig(min_count=max(2, config.min_pairs)),
            as_of=STAGES["validation"].end,
        )
    outcomes: dict[str, Any] = {}
    for candidate in candidates[:config.validation_limit]:
        result = replay(
            candidate,
            STAGES["validation"],
            args.h5,
            run_dir,
            direction=candidate["direction"],
            n_groups=config.n_groups,
            rebalance_days=config.hold_days,
            render_reports=config.render_reports,
        )
        metrics = result["metrics"]
        evidence = _validation_evidence(candidate, stage_data, config)
        if config.cross_regime_elites:
            from .cost_fitness import evaluate_dual_window, funding_adverse_evidence
            three_day_values = evaluate_tree(
                candidate["tree"], stage_data.features, stage_data.eligible
            ).loc[stage_data.opens.index]
            dual = evaluate_dual_window(
                three_day_values, stage_data, config, candidate["direction"],
                stage_data.stage.start, stage_data.stage.end)
            evidence["three_day_accounts"] = {
                "trading_net": dual["trading_net"]["metrics"],
                "all_costs": dual["all_costs"]["metrics"],
                "adverse_funding": funding_adverse_evidence(dual, config),
            }
        validation_values = None
        if config.validation_stability:
            from .cost_fitness import validation_cost_stability
            validation_values = evaluate_tree(
                candidate["tree"], stage_data.features, stage_data.eligible
            ).loc[stage_data.opens.index]
            evidence["cost_stability"] = validation_cost_stability(
                validation_values, stage_data, config, candidate["direction"]
            )
        if styles is not None:
            from .exposure import assess_exposure_residual
            if validation_values is None:
                validation_values = evaluate_tree(
                    candidate["tree"], stage_data.features, stage_data.eligible
                ).loc[stage_data.opens.index]
            evidence["exposure_residual"] = assess_exposure_residual(
                validation_values, stage_data, config, candidate["direction"], styles
            )
        if config.horizon_diagnostics:
            from .horizon import assess_horizon_execution
            if validation_values is None:
                validation_values = evaluate_tree(
                    candidate["tree"], stage_data.features, stage_data.eligible
                ).loc[stage_data.opens.index]
            evidence["horizon_execution"] = assess_horizon_execution(
                validation_values, stage_data, config, candidate["direction"]
            )
        if config.reference_factor or config.validation_parameter_stability:
            from .incremental import incremental_evidence, parameter_stability, similarity_evidence
            from .cost_fitness import evaluate_cost_window
            if config.reference_factor:
                values = validation_values if validation_values is not None else evaluate_tree(candidate["tree"], stage_data.features, stage_data.eligible).loc[stage_data.opens.index]
                _, returns, positions = evaluate_cost_window(
                    values, stage_data, config, candidate["direction"], stage_data.stage.start,
                    stage_data.stage.end, include_positions=True)
                best_quarter = (evidence.get("cost_stability") or {}).get("best_quarter")
                if config.training_reference_objective == "similarity_only":
                    evidence["reference_similarity"] = similarity_evidence(
                        returns, positions, stage_data, config,
                        start=stage_data.stage.start, end=stage_data.stage.end,
                    )
                else:
                    evidence["incremental"] = incremental_evidence(
                        returns, positions, stage_data, config,
                        start=stage_data.stage.start, end=stage_data.stage.end,
                        exclude_period=best_quarter,
                    )
            if config.validation_parameter_stability:
                evidence["parameter_stability"] = parameter_stability(
                    candidate["tree"], candidate["direction"], stage_data, config)
        outcomes[candidate["expression_id"]] = {
            **evidence,
            "feature_families": sorted(expression_families(candidate["tree"])),
            **_all_costs_validation_metrics(metrics),
            "replay": result["artifact_path"],
        }
    selected = select_validation(candidates, outcomes, config, trading_evidence=trading_evidence)
    _write_json(run_dir / "validation.json", {"status": "complete" if selected.accepted else "no_candidates", "accepted": [item["expression_id"] for item in selected.accepted], "rejected": [item["expression_id"] for item in selected.rejected], "rejection_reasons": selected.rejection_reasons, "results": outcomes, "training_archive_sha256": archive["sha256"], "provenance_sha256": provenance["sha256"], "config_sha256": config_document["sha256"], "validation_fingerprint": stage_data.fingerprint, "training_accounting_fingerprint": trading_fingerprint}, immutable=True)
    return {"status": "complete" if selected.accepted else "no_candidates", "artifact": str(run_dir / "validation.json")}


def _freeze(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    validation = _verified(run_dir / "validation.json", "validation result")
    archive = _verified(run_dir / "training_candidates.json", "training candidate archive")
    provenance = _verified(run_dir / "provenance.json", "provenance")
    config_document = _verified(run_dir / "config.json", "configuration")
    if (validation.get("training_archive_sha256"), validation.get("provenance_sha256"), validation.get("config_sha256")) != (archive["sha256"], provenance["sha256"], config_document["sha256"]):
        raise ValueError("validation result is not bound to the current verified training inputs")
    if not isinstance(validation.get("validation_fingerprint"), str) or not validation["validation_fingerprint"]:
        raise ValueError("validation result has no validation data fingerprint")
    _verify_training_runtime(provenance)
    accepted = set(validation.get("accepted", []))
    candidates = [candidate for candidate in _archive_candidates(run_dir) if candidate["expression_id"] in accepted]
    frozen = freeze_candidates(candidates, training_fingerprint=provenance["stage_content_hashes"]["train"], validation_fingerprint=validation["validation_fingerprint"], config={key: value for key, value in config_document.items() if key != "sha256"}, profile=provenance["backtest_profile"], runtime_source_hashes=_runtime_hashes(), selection_results={"accepted": list(accepted)}, path=run_dir / "frozen.json")
    return {"status": "complete" if candidates else "no_candidates", "artifact": str(frozen)}


def _test(args: argparse.Namespace) -> dict[str, Any]:
    manifest = Path(args.manifest)
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest is missing: {manifest}")
    frozen = read_verified_manifest(manifest)
    run_dir = manifest.parent
    config = _load_run_config(run_dir / "config.json")
    def evaluate(candidate: dict[str, Any], stage: Any, _data: Any, direction: int) -> dict[str, Any]:
        outcome = replay(
            {**candidate, "tree": _tree(candidate["ast"])},
            stage,
            args.h5,
            run_dir,
            direction=direction,
            n_groups=config.n_groups,
            rebalance_days=config.hold_days,
            render_reports=config.render_reports,
        )
        return {
            "identifier": outcome["identifier"],
            "expression_id": outcome["expression_id"],
            "direction": direction,
            "profile": asdict(outcome["profile"]),
            "all_costs_metrics": outcome["metrics"],
            "replay": outcome["artifact_path"],
            "report_path": outcome["report_path"],
        }

    receipt = test_manifest(manifest, test_stage=STAGES["test"], run_dir=run_dir, training_fingerprint=frozen["stage_fingerprints"]["training"], validation_fingerprint=frozen["stage_fingerprints"]["validation"], load_test_data=lambda stage: {"fingerprint": load_stage(args.h5, stage, config.max_history, sorted(RAW_FIELDS)).fingerprint, "history_start": stage.start - __import__("pandas").Timedelta(days=config.max_history), "end": stage.end}, evaluate=evaluate, runtime_source_hashes=_runtime_hashes, permitted_history_start=STAGES["test"].start - __import__("pandas").Timedelta(days=config.max_history))
    outcomes = json.loads(receipt.read_text(encoding="utf-8"))["outcomes"]
    complete = sum(item["status"] == "complete" for item in outcomes)
    return {"status": "complete" if complete == len(outcomes) else ("partial" if complete else "failed"), "receipt": str(receipt)}


def _export(args: argparse.Namespace) -> dict[str, Any]:
    frozen = read_verified_manifest(args.manifest)
    if frozen.get("runtime_source_hashes") != _runtime_hashes():
        raise ValueError("frozen runtime/semantics mismatch: start a new run or use the original runtime")
    exports = [export_factor({**candidate, "tree": _tree(candidate["ast"])}, args.output_dir, direction=candidate["direction"]) for candidate in frozen.get("candidates", [])]
    return {"status": "complete" if exports else "no_candidates", "exports": [str(item.path) for item in exports]}


def _walk_forward(args):
    from .walk_forward import run_walk_forward
    return run_walk_forward(args.h5, args.run_dir, load_config(args.config),
                            first_test_start=args.first_test_start, last_test_end=args.last_test_end,
                            allow_2026_test=args.allow_2026_test)


def _experiment_init(args):
    from .experiment import initialize_experiment
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    return initialize_experiment(
        args.config, args.h5, args.experiment_dir, seeds, archive_path=args.archive,
    )


def _experiment_merge(args):
    from .experiment import merge_seed_runs
    return merge_seed_runs(args.experiment_dir)


def _experiment_status(args):
    from .experiment import update_experiment_progress
    return update_experiment_progress(args.experiment_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    walk = commands.add_parser("walk-forward")
    walk.add_argument("--config", required=True)
    walk.add_argument("--h5", required=True)
    walk.add_argument("--run-dir", required=True)
    walk.add_argument("--first-test-start", default="2025-01-01")
    walk.add_argument("--last-test-end", default="2025-12-31")
    walk.add_argument("--allow-2026-test", action="store_true",
                      help="record one explicit 2026 walk-forward repeat evaluation")
    walk.set_defaults(handler=_walk_forward)
    audit = commands.add_parser("audit"); audit.add_argument("--stage", required=True, choices=sorted(STAGES)); audit.add_argument("--h5", required=True); audit.add_argument("--output", required=True); audit.add_argument("--warmup-days", type=int, default=180); audit.set_defaults(handler=_audit)
    search = commands.add_parser("search"); search.add_argument("--config", required=True); search.add_argument("--h5", required=True); search.add_argument("--run-dir", required=True); search.add_argument("--archive"); search.add_argument("--progress"); search.set_defaults(handler=_search)
    validate = commands.add_parser("validate"); validate.add_argument("--run-dir", required=True); validate.add_argument("--h5", required=True); validate.set_defaults(handler=_validate)
    freeze = commands.add_parser("freeze"); freeze.add_argument("--run-dir", required=True); freeze.set_defaults(handler=_freeze)
    test = commands.add_parser("test"); test.add_argument("--manifest", required=True); test.add_argument("--h5", required=True); test.set_defaults(handler=_test)
    export = commands.add_parser("export"); export.add_argument("--manifest", required=True); export.add_argument("--output-dir", required=True); export.set_defaults(handler=_export)
    experiment_init = commands.add_parser("experiment-init")
    experiment_init.add_argument("--config", required=True)
    experiment_init.add_argument("--h5", required=True)
    experiment_init.add_argument("--experiment-dir", required=True)
    experiment_init.add_argument("--seeds", required=True)
    experiment_init.add_argument("--archive")
    experiment_init.set_defaults(handler=_experiment_init)
    experiment_merge = commands.add_parser("experiment-merge")
    experiment_merge.add_argument("--experiment-dir", required=True)
    experiment_merge.set_defaults(handler=_experiment_merge)
    experiment_status = commands.add_parser("experiment-status")
    experiment_status.add_argument("--experiment-dir", required=True)
    experiment_status.set_defaults(handler=_experiment_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        outcome = args.handler(args)
        print(json.dumps(outcome, sort_keys=True))
        return 2 if args.command in {"test", "walk-forward"} and outcome.get("status") in {"partial", "failed"} else 0
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, ReplayEvaluationError, SearchFormationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
