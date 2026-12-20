"""Fixed-reference research on training/validation data, never test data."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import STAGES
from .daily_intraday.expression import Node, expression_hash, history_days, required_fields
from .daily_intraday.evaluator import evaluate_tree
from .daily_intraday.operators import MIN_OPERATOR_WINDOW
from .selection import trading_similarity
from factor_common.metrics import summarize_returns


def reference_tree():
    # Frozen 06418510; its original direction is -1, never recalibrated here.
    tree = Node("range_relative")
    for op, window in (("rolling_max", 40), ("rolling_std", 60),
                       ("rolling_mean", 10), ("rolling_mean", 10)):
        tree = Node(op, (tree,), window=window)
    return tree


def second_reference_tree():
    # Frozen a37c60cf; its original direction is -1, never recalibrated here.
    tree = Node("body_relative")
    for op, window in (("rolling_max", 10), ("rolling_min", 60),
                       ("rolling_max", 60), ("rolling_min", 40)):
        tree = Node(op, (tree,), window=window)
    return tree


def third_reference_tree():
    # Frozen 0006a47b; its original direction is -1, never recalibrated here.
    tree = Node("return_1d")
    for op, window in (("rolling_max", 5), ("rolling_min", 20),
                       ("rolling_max", 60), ("rolling_mean", 60)):
        tree = Node(op, (tree,), window=window)
    return tree


def _gp_factor_registry():
    """Load the declared admission registry for the released GP factor folder."""
    from .artifacts import read_verified_manifest

    path = Path(__file__).resolve().parent / "gp_factor_registry.json"
    if not path.is_file():
        # Fail closed: with no registry, a factor must prove formal ingestion.
        return {}
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or document.get("registry_version") != "gp-factor-registry-v1":
        raise ValueError("unsupported GP_Factor release registry")
    factors = document.get("factors")
    if not isinstance(factors, dict):
        raise ValueError("GP_Factor release registry is malformed")
    return factors


def _verify_formal_manifest(document, identifier, full_hash):
    """A formally ingested export must carry its verified ingestion chain."""
    ingestion = document.get("ingestion")
    provenance = document.get("search_provenance")
    if document.get("admission_status") != "formal":
        raise ValueError(f"GP_Factor is neither formally ingested nor declared legacy: {identifier}")
    if not isinstance(ingestion, dict) or not isinstance(provenance, dict):
        raise ValueError(f"GP_Factor formal manifest lacks ingestion evidence: {identifier}")
    if provenance.get("provenance_version") != "gp-search-provenance-v1":
        raise ValueError(f"GP_Factor has an unsupported search provenance: {identifier}")
    if not isinstance(ingestion.get("run_id"), str) or not ingestion.get("run_id"):
        raise ValueError(f"GP_Factor ingestion has no run id: {identifier}")
    if not isinstance(ingestion.get("search_provenance_sha256"), str):
        raise ValueError(f"GP_Factor ingestion has no provenance digest: {identifier}")
    if full_hash not in set(ingestion.get("frozen_candidates", ())):
        raise ValueError(f"GP_Factor is not bound to its frozen candidate batch: {identifier}")
    record = (provenance.get("candidates") or {}).get(full_hash)
    if not isinstance(record, dict) or record.get("expression_hash") != full_hash:
        raise ValueError(f"GP_Factor is absent from its search provenance: {identifier}")
    return "formal"


def _verify_legacy_entry(entry, identifier, full_hash, wrapper_hash, manifest_hash):
    if entry.get("status") != "legacy_unverified":
        raise ValueError(f"GP_Factor registry status is unsupported: {identifier}")
    for name, expected in (
        ("expression_hash", full_hash),
        ("wrapper_sha256", wrapper_hash),
        ("manifest_sha256", manifest_hash),
    ):
        if entry.get(name) != expected:
            raise ValueError(f"GP_Factor legacy registry {name} mismatch: {identifier}")
    if not isinstance(entry.get("missing_evidence"), list) or not entry["missing_evidence"]:
        raise ValueError(f"GP_Factor legacy entry must disclose missing evidence: {identifier}")
    return "legacy_unverified"


def _gp_factor_library():
    """Load every exported GP factor from verified manifests, without importing wrappers.

    Released factors are either formally ingested (the manifest carries the
    verified search-provenance chain) or explicitly declared
    ``legacy_unverified`` in the release registry with their exact bytes and
    disclosed missing evidence. A research-only temporary export has neither
    and is refused here, so it can never be mistaken for an accepted factor.
    """
    from .artifacts import read_verified_manifest
    from .export import (_existing_expression_hash, _existing_factor_direction,
                         _node_from_payload, verify_export_runtime)

    folder = Path(__file__).resolve().parent.parent / "factor_analyse/factor_mining/GP_Factor"
    modules = {path.stem: path for path in folder.glob("GP_*.py")}
    manifests = {path.name.removesuffix(".export_manifest.json"): path
                 for path in folder.glob("GP_*.export_manifest.json")}
    if not modules or modules.keys() != manifests.keys():
        raise ValueError("GP_Factor requires a matching export manifest for every factor module")
    registry = _gp_factor_registry()
    records = []
    for identifier in sorted(modules):
        document = read_verified_manifest(manifests[identifier])
        if document.get("identifier") != identifier:
            raise ValueError(f"GP_Factor manifest identity mismatch: {identifier}")
        verify_export_runtime(document.get("gp_semantics_version"),
                              document.get("runtime_module_hashes", {}))
        wrapper_hash = hashlib.sha256(modules[identifier].read_bytes()).hexdigest()
        if document.get("wrapper_sha256") != wrapper_hash:
            raise ValueError(f"GP_Factor wrapper hash mismatch: {identifier}")
        tree = _node_from_payload(document.get("ast"))
        full_hash = expression_hash(tree)
        direction = document.get("factor_direction")
        if (full_hash != document.get("expression_hash")
                or identifier != f"GP_{full_hash[:16]}"
                or type(direction) is not int or direction not in (-1, 1)
                or _existing_expression_hash(modules[identifier]) != full_hash
                or _existing_factor_direction(modules[identifier]) != direction
                or sorted(required_fields(tree)) != document.get("data_needed")
                or history_days(tree) != document.get("warmup_bars")
                or document.get("group_tie_policy") != "symmetric_fractional"
                or document.get("context_eligible") is not True):
            raise ValueError(f"GP_Factor manifest formula or settings mismatch: {identifier}")
        entry = registry.get(identifier)
        if entry is not None:
            admission = _verify_legacy_entry(
                entry, identifier, full_hash, wrapper_hash, document["sha256"])
        else:
            admission = _verify_formal_manifest(document, identifier, full_hash)
        records.append((identifier, tree, direction, {
            "identifier": identifier,
            "expression_hash": full_hash,
            "factor_direction": direction,
            "manifest_sha256": document["sha256"],
            "wrapper_sha256": wrapper_hash,
            "admission_status": admission,
        }))
    return records


def gp_factor_admission():
    """Report the disclosed admission status of every released GP factor."""
    return {
        identifier: record["admission_status"]
        for identifier, _, _, record in _gp_factor_library()
    }


def reference_library_snapshot(config):
    """Bind one GP_Factor run to the exact modules and manifests it searched against."""
    if config.reference_factor != "GP_Factor":
        return None
    records = _gp_factor_library()
    if any(history_days(tree) > config.max_history for _, tree, _, _ in records):
        raise ValueError("max_history cannot warm up every GP_Factor reference")
    return {"reference_factor": "GP_Factor", "factors": [record[3] for record in records]}


def reference_specs(config):
    if config.reference_factor == "GP_Factor":
        return [(identifier, tree, direction)
                for identifier, tree, direction, _ in _gp_factor_library()]
    specs = [("064185107a8f267e", reference_tree(), -1)]
    if config.reference_factor in {
        "064185107a8f267e+a37c60cf4492e9f1",
        "064185107a8f267e+a37c60cf4492e9f1+0006a47b612eaf9b",
    }:
        specs.append(("a37c60cf4492e9f1", second_reference_tree(), -1))
    if config.reference_factor == "064185107a8f267e+a37c60cf4492e9f1+0006a47b612eaf9b":
        specs.append(("0006a47b612eaf9b", third_reference_tree(), -1))
    elif config.reference_factor != "064185107a8f267e":
        if config.reference_factor != "064185107a8f267e+a37c60cf4492e9f1":
            raise ValueError("reference factor is not configured")
    return specs


def reference_evidence(data, config, *, start=None, end=None):
    from .cost_fitness import evaluate_cost_window
    from .search_budget import backtest_identity, record_cache_event
    rolling_reference = config.chronological_search and data.stage.name == "walk_forward_train"
    if config.chronological_search:
        from .config import require_research_training
        require_research_training(data.stage, config)
    elif data.stage not in (STAGES["train"], STAGES["validation"]):
        raise ValueError("reference research only permits fixed train/validation stages")
    start = pd.Timestamp(start) if start is not None else data.stage.start
    end = pd.Timestamp(end) if end is not None else data.stage.end
    if start < data.stage.start or end > data.stage.end or start > end:
        raise ValueError("reference evidence window exceeds bounded stage")
    reference_fingerprint = (data.audit.get("candidate_placebo", {}).get("base_fingerprint", data.fingerprint)
                             if getattr(data, "reference_features", None) is not None else data.fingerprint)
    key = (config.reference_factor, config.n_groups, data.stage, start, end,
           reference_fingerprint, data.audit.get("accounting_fingerprint"))
    if key not in data.reference_evidence:
        record_cache_event(data, kind='reference_evidence', status='miss', key=key)
        specs = reference_specs(config)
        if config.max_history < max(history_days(tree) for _, tree, _ in specs):
            raise ValueError("max_history cannot warm up reference factors")
        records = []
        for identifier, tree, direction in specs:
            source = getattr(data, "reference_features", None)
            values = evaluate_tree(tree, source if source is not None else data.features,
                                   data.eligible).loc[data.opens.index]
            with backtest_identity(reference_id=identifier):
                metrics, returns, positions = evaluate_cost_window(
                    values, data, config, direction, start, end,
                    include_positions=True)
            records.append({"reference_id": identifier, "metrics": metrics,
                            "returns": returns, "positions": positions})
        data.reference_evidence[key] = records
    else:
        record_cache_event(data, kind='reference_evidence', status='hit', key=key)
    return data.reference_evidence[key]


def net_summary(returns):
    values = np.asarray(returns, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("invalid net return series")
    summary = summarize_returns(pd.Series(values), periods_per_year=365)
    if summary["sharpe"] is None or summary["total_return"] is None:
        raise ValueError("undefined net Sharpe")
    return {k: summary[k] for k in ("total_return", "sharpe")}


def similarity_evidence(returns, positions, data, config, *, start=None, end=None):
    """Factor-library admission without making any portfolio allocation."""
    references = reference_evidence(data, config, start=start, end=end)
    comparisons = []
    for record in references:
        if not returns.index.equals(record["returns"].index):
            raise ValueError("reference/candidate accounting calendars differ")
        comparisons.append({"reference_id": record["reference_id"], **trading_similarity(
            returns, record["returns"], positions, record["positions"], config)})
    reasons = (["candidate too similar to fixed reference"]
               if any(item["too_similar"] for item in comparisons) else [])
    return {"reference_id": config.reference_factor, "comparisons": comparisons,
            "passed": not reasons, "reasons": reasons, "mode": "similarity_only"}


def incremental_evidence(
    returns, positions, data, config, *, start=None, end=None, exclude_period=None,
):
    references = (
        reference_evidence(data, config, start=start, end=end)
        if start is not None or end is not None
        else reference_evidence(data, config)
    )
    comparisons = []
    reference_returns = []
    for record in references:
        baseline = record["returns"]
        if not returns.index.equals(baseline.index):
            raise ValueError("reference/candidate accounting calendars differ")
        comparisons.append({"reference_id": record["reference_id"], **trading_similarity(
            returns, baseline, positions, record["positions"], config)})
        reference_returns.append(baseline.rename(record["reference_id"]))
    # All sleeves receive equal initial capital; no weight fitting or transfers.
    reference_wealth = (1 + pd.concat(reference_returns, axis=1)).cumprod().mean(axis=1)
    baseline = reference_wealth / reference_wealth.shift(1, fill_value=1.0) - 1
    all_returns = [*reference_returns, returns.rename("candidate")]
    wealth = (1 + pd.concat(all_returns, axis=1)).cumprod().mean(axis=1)
    combination = wealth / wealth.shift(1, fill_value=1.0) - 1
    base_metrics = net_summary(baseline)
    combined_metrics = net_summary(combination)
    delta = combined_metrics["sharpe"] - base_metrics["sharpe"]
    reasons = []
    if any(comparison["too_similar"] for comparison in comparisons):
        reasons.append("candidate too similar to fixed reference")
    if delta <= config.validation_min_incremental_sharpe or combined_metrics["total_return"] <= 0:
        reasons.append("fixed equal-weight net portfolio does not improve reference Sharpe")
    leave_out = None
    if exclude_period is not None:
        period = pd.Period(exclude_period, freq="Q")
        keep = returns.index.to_period("Q") != period
        if int(keep.sum()) < 2:
            raise ValueError("insufficient portfolio returns after removing best quarter")
        leave_base = net_summary(baseline.loc[keep])
        leave_combined = net_summary(combination.loc[keep])
        leave_out = {
            "excluded_period": str(period),
            "reference": leave_base,
            "combination": leave_combined,
            "sharpe_increment": leave_combined["sharpe"] - leave_base["sharpe"],
            "days": int(keep.sum()),
        }
    return {"comparisons": comparisons, "reference_id": config.reference_factor,
            "reference": base_metrics, "combination": combined_metrics,
            "combination_rule": "equal initial capital per independently funded sleeve; no transfers",
            "sharpe_increment": delta, "leave_best_quarter_out": leave_out,
            "passed": not reasons, "reasons": reasons}


def neighboring_trees(tree, fraction):
    """Change one window at a time, never choose a best-performing variant."""
    variants = {}
    def visit(node):
        if node.window is not None:
            for multiplier in (1 - fraction, 1 + fraction):
                minimum = MIN_OPERATOR_WINDOW.get(node.op, 1)
                window = max(minimum, int(math.floor(node.window * multiplier + .5)))
                if window != node.window:
                    yield replace(node, window=window)
        for i, child in enumerate(node.children):
            for changed in visit(child):
                children = list(node.children)
                children[i] = changed
                yield replace(node, children=tuple(children))
    for variant in visit(tree):
        variants[expression_hash(variant)] = variant
    return list(variants.values())


def parameter_stability(tree, direction, data, config):
    from .cost_fitness import evaluate_cost_window
    rolling_screen = config.chronological_search and data.stage.name in {"walk_forward_validation", "walk_forward_promotion"}
    if config.chronological_search:
        quarter = data.stage.start.to_period("Q")
        if (not rolling_screen or data.stage.start != quarter.start_time
                or data.stage.end != quarter.end_time.normalize()):
            raise ValueError("rolling parameter stability requires one bounded screening quarter")
    elif data.stage != STAGES["validation"]:
        raise ValueError("parameter stability only permits fixed 2025 validation")
    minimum_days = config.min_quarter_days if rolling_screen else config.min_overlap_days
    records = []
    for variant in neighboring_trees(tree, config.parameter_perturbation):
        record = {"expression_id": expression_hash(variant), "tree": asdict(variant), "passed": False}
        try:
            if history_days(variant) > config.max_history:
                raise ValueError("neighbor exceeds available warmup budget")
            values = evaluate_tree(variant, data.features, data.eligible).loc[data.opens.index]
            metrics, returns = evaluate_cost_window(values, data, config, direction,
                                                    data.stage.start, data.stage.end)
            if len(returns) < minimum_days:
                raise ValueError("insufficient neighbor accounting days")
            record.update(metrics=metrics, passed=bool(all(
                metrics.get(k) is not None and math.isfinite(metrics[k]) and metrics[k] > 0
                for k in ("total_return", "sharpe"))))
        except ValueError as exc:
            if rolling_screen and ("uncertified" in str(exc) or "retains positions" in str(exc)):
                raise
            record["error"] = str(exc)
        records.append(record)
    # Window-free trees have no tunable windows; this check is not applicable.
    fraction = sum(r["passed"] for r in records) / len(records) if records else None
    passed = fraction >= config.parameter_min_positive_fraction if records else None
    return {"status": ('passed' if passed else 'failed') if records else 'not_applicable',
            "passed": passed, "applicable": bool(records), "variants": records,
            "positive_fraction": fraction, "perturbation": config.parameter_perturbation,
            "required_fraction": config.parameter_min_positive_fraction,
            "reasons": [] if passed or not records else ["neighboring parameters lack positive net stability"]}
