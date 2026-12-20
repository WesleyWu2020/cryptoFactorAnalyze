"""Registered research queries; evaluation is delegated to FactorManager."""
import json
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from factor_common.manager import FactorManager
from factor_common.loader import load_factor
from factor_common.storage import _json_safe
from factor_common.value_engine import compute_factor
from .diagnostics import correlation_diagnostics
from .evidence import incremental_sequence, mechanism_sequence, paired_evidence, unavailable
from .ledger import BudgetExhausted, ResearchLedger
from .plan import ROOT, comparison_contract, file_hash, verify_plan
from .protocol import is_failures, oos_failures


def _metrics(performance, sample="full"):
    block = performance["samples"][sample]
    net = performance["scenarios"]["trading_net"][sample] or {}
    return {**{k: block["ic"].get(k) for k in ("rank_ic_mean", "rank_icir", "rank_t_stat")},
            **{k: net.get(k) for k in ("annual_return", "sharpe", "max_drawdown", "turnover")},
            "mean_joint_coverage": block["coverage"].get("mean_joint_coverage")}


def _write_table(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"query table already exists: {path}")
    frame.to_parquet(path)
    return {"path": str(path.resolve()), "sha256": file_hash(path), "hash_kind": "file_sha256"}


def _values(manager, path, start, end, *, audit=None):
    spec = load_factor(path)
    matrix, _ = compute_factor(spec, manager.dp, start=pd.Timestamp(start), end=pd.Timestamp(end))
    cutoff = manager._cutoff_check(spec, matrix, pd.Timestamp(start), pd.Timestamp(end))
    if audit is not None:
        audit.append({"path": str(path), "cutoff": cutoff})
    return matrix


def _append_semantic(path, record):
    # The SQLite ledger is authoritative. This compatibility export is recoverable
    # on result reuse and never rewrites historical records.
    import fcntl
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        for line in handle:
            if line.strip() and json.loads(line).get("research_query_id") == record["research_query_id"]:
                return
        handle.seek(0, 2)
        handle.write(json.dumps(_json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        __import__("os").fsync(handle.fileno())


def _reuse(ledger, research, query, semantic_log):
    old = ledger.lookup(research, query)
    if old is None:
        return None
    if old["state"] in ("RESERVED", "CRASH"):
        raise RuntimeError("query reserved or interrupted; inspect saved failure and register an explicit new attempt")
    path = old["payload"].get("artifact_path")
    if not path:
        raise RuntimeError("completed query has no recoverable artifact")
    result = read_verified_manifest(path)
    if result["sha256"] != old["payload"]["sha256"]:
        raise ValueError("committed result changed")
    if semantic_log:
        _append_semantic(semantic_log, _semantic(result))
    return result


def _semantic(result):
    metrics = result.get("metrics", {})
    conclusion = f'{result["decision_class"]}: {", ".join(result["failures"]) or "registered gates passed"}'
    if result["phase"] == "diagnostic":
        conclusion = f'{result["decision_class"]}: mechanism {result["evidence_results"]["mechanism"]["status"]}; investment gates not evaluated'
    return {
        "ts": result["created_at"], "research_query_id": result["query_id"],
        "factor_id": result["candidate_id"], "semantic_key": result["semantic_key"],
        "mechanism_id": result["mechanism_id"], "proxy_id": result["proxy_id"],
        "batch_id": result["batch_id"], "decision_class": result["decision_class"],
        "research_state": result.get("stage_status"),
        "assessment_basis": {"is": "formal_is", "oos": "oos_validation",
                             "diagnostic": "is_mechanism_diagnostic"}[result["phase"]],
        "label_contract": "next-open with explicit price maturity boundary",
        "formal_is_evaluations": result["query_counts"]["formal_is"],
        "label_looks": result["query_counts"]["label_looks"],
        "evidence_plan_ref": {"path": result["plan_path"], "artifact_hash": result["plan_sha256"]},
        "evidence_results": result["evidence_results"], "oos_exposure": result["oos_exposure"],
        "metrics": metrics, "evidence_refs": [result["artifact_path"]],
        "memory_use": result.get("memory_use", []),
        "research_diagnosis": result.get("research_diagnosis"),
        "conclusion": conclusion,
    }


def run_candidate(plan_path, candidate_id, *, output_dir=None, ledger_path=None,
                  semantic_log=None, phase="is", attempt=0, plot=True):
    if phase not in ("is", "oos") or type(attempt) is not int or attempt < 0:
        raise ValueError("invalid query phase/attempt")
    plan = verify_plan(plan_path)
    found = [c for c in plan["candidates"] if c["candidate_id"] == candidate_id]
    if len(found) != 1:
        raise ValueError("candidate not in frozen bank")
    candidate = found[0]
    output = Path(output_dir or ROOT / "outputs/factor_mine_research").resolve()
    ledger = ResearchLedger(ledger_path or ROOT / "outputs/factor_mine_research.sqlite")
    ledger.register(plan["research_id"], plan["batch_id"], plan["sha256"], plan["budgets"])
    query = f'{plan["sha256"]}:{candidate_id}:{phase}' + (f":attempt{attempt}" if attempt else "")
    reused = _reuse(ledger, plan["research_id"], query, semantic_log)
    if reused is not None:
        return reused
    if attempt:
        previous_attempts = [r for r in ledger.records(plan["research_id"])
                             if r["query"].startswith(f'{plan["sha256"]}:{candidate_id}:{phase}')
                             and r["phase"] == phase]
        if not previous_attempts or previous_attempts[-1]["state"] != "CRASH":
            raise ValueError("explicit retry requires a recorded crash, not a rejected market result")
    oracle = None
    if candidate.get("oracle_path"):
        from .semantics import evaluate_oracle
        oracle = evaluate_oracle(candidate["path"], candidate["oracle_path"])
    lineage = ledger.bind_lineage(plan["snapshot"]["formula_ids"][candidate["path"]], candidate["lineage_id"])
    window = dict(plan["boundary"])
    is_result = None
    if phase == "oos":
        prior = [r for r in ledger.records(plan["research_id"])
                 if r["query"].startswith(f'{plan["sha256"]}:{candidate_id}:is')
                 and r["phase"] == "is" and r["state"] == "IS_PASS"]
        if not prior:
            raise ValueError("OOS requires the unchanged candidate's committed passed IS query")
        previous = prior[-1]
        is_result = read_verified_manifest(previous["payload"]["artifact_path"])
        if is_result["sha256"] != previous["payload"]["sha256"]:
            raise ValueError("committed IS result changed")
        if not plan["budgets"]["oos"] or not plan.get("oos_end"):
            raise ValueError("OOS is disabled without a frozen end and query allowance")
        window.update(signal_end=str((pd.Timestamp(plan["oos_end"])
                          - pd.Timedelta(days=plan["horizon"] + 1)).date()),
                      as_of=plan["oos_end"], label_maturity_end=plan["oos_end"],
                      accounting_end=plan["oos_end"])
    query_id = ledger.reserve(plan["research_id"], plan["batch_id"], query, lineage, phase,
                              formal_is=int(phase == "is"), label_looks=int(phase == "is"),
                              oos=int(phase == "oos"))
    import hashlib
    ledger_namespace = hashlib.sha256(str(ledger.path.resolve()).encode()).hexdigest()[:16]
    query_output = output / ledger_namespace
    directory = query_output / str(query_id)
    begin, cpu = time.monotonic(), time.process_time()
    counts_before = ledger.counts(plan["research_id"])
    own_counts = {"formal_is": int(phase == "is"), "label_looks": int(phase == "is"),
                  "oos": int(phase == "oos")}
    evidence = {k: unavailable("not executed; see registered plan and gate result")
                for k in ("search", "incremental", "mechanism")}
    try:
        directory.mkdir(parents=True, exist_ok=False)
        manager = FactorManager(h5_path=plan["h5_path"], intraday_dir=plan.get("intraday_dir"),
            base_dir=directory / "factor_results", reports_dir=directory / "reports",
            persist_evaluations=True, as_of=window["as_of"])
        params = {**plan["profile"], "start": window["signal_start"], "end": window["signal_end"],
                  "rebalance_days": plan["horizon"]}
        if phase == "oos":
            params["split_date"] = "2026-01-01"
        result = manager.evaluate(candidate["path"], params=params, plot=plot)
        references = {}
        refs = []
        if phase == "is":
            correlation = {"status": "UNAVAILABLE", "max_abs_mean_rho": None, "comparisons": {},
                           "limitations": "reference computation skipped after a necessary statistical gate failed"}
            preliminary = is_failures(result["factor_performance"],
                                      load_factor(candidate["path"]).setting["factor_direction"], correlation)
            hard_reject = any(f != "correlation" for f in preliminary)
            if not (plan.get("skip_reference_on_statistical_reject", False) and hard_reject):
                references = {path: _values(manager, path, window["signal_start"], window["signal_end"])
                              for path in plan["references"]}
                eligible = manager.dp.get_universe(start=window["signal_start"], end=window["signal_end"])
                correlation = correlation_diagnostics(result["factor_value"], references, eligible,
                    start=window["signal_start"], end=window["signal_end"], **plan["correlation_support"])
            failures = is_failures(result["factor_performance"],
                                   load_factor(candidate["path"]).setting["factor_direction"], correlation)
            rho = correlation["max_abs_mean_rho"]
            if rho is not None and .6 <= rho < .85 and not candidate.get("correlation_rationale"):
                failures.append("correlation_rationale")
            funded = result["factor_performance"]["scenarios"]["all_costs"].get("full")
            if (not failures and funded is not None and funded.get("annual_return") is not None
                    and funded["annual_return"] <= 0 and not candidate.get("cost_sensitivity_rationale")):
                failures.append("cost_sensitivity_rationale")
            decision = ("DIAGNOSTIC_ONLY" if plan["diagnostic_only"] else
                        "REDUNDANCY_REJECT" if rho is not None and rho >= .85 else
                        "STATISTICAL_REJECT" if failures else "IS_PASS")
            metrics = _metrics(result["factor_performance"])
            if references:
                refs.append(_write_table(directory / "reference_values.parquet",
                                        pd.concat(references, names=["reference", "date"])))
            if not failures:
                evidence, extra_refs, extra_counts = _supplementary(
                    plan, candidate, manager, result, references, ledger, directory, query)
                refs.extend(extra_refs)
                own_counts["label_looks"] += extra_counts
            elif plan["evidence"]["mechanism"].get("run_on_reject", False):
                try:
                    identifier = ledger.reserve(plan["research_id"], plan["batch_id"],
                        query + ":mechanism", lineage, "mechanism", label_looks=1)
                except BudgetExhausted as exc:
                    evidence["mechanism"] = unavailable(f"diagnostic budget unavailable: {exc}")
                else:
                    own_counts["label_looks"] += 1
                    try:
                        evidence["mechanism"], extra_refs = _mechanism_diagnostic(
                            plan, manager, result["factor_value"], directory)
                        refs.extend(extra_refs)
                        ledger.finish(identifier, "COMPLETE", evidence["mechanism"])
                    except Exception as exc:
                        ledger.finish(identifier, "CRASH", {"error": str(exc)})
                        evidence["mechanism"] = unavailable(f"diagnostic failed: {type(exc).__name__}: {exc}")
        else:
            correlation = is_result["correlation"]
            perf = result["factor_performance"]
            failures = oos_failures(is_result["metrics"]["rank_ic_mean"],
                                    perf["samples"]["out_of_sample"]["ic"],
                                    perf["scenarios"]["trading_net"]["out_of_sample"])
            decision = "OOS_REJECT" if failures else "ACCEPTED"
            metrics = is_result["metrics"]
            evidence = is_result["evidence_results"]
        net = result["factor_result"]["scenarios"]["trading_net"]
        refs.append(_write_table(directory / "net_returns.parquet", net["ledger"][["return"]]))
        verify_plan(plan_path)
        from datetime import datetime, timezone
        historic = plan["history"]["prior_oos_queries"]
        counts = ledger.counts(plan["research_id"])
        artifact = directory / "result.json"
        record = {
            "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "query_id": query, "phase": phase, "research_id": plan["research_id"],
            "batch_id": plan["batch_id"], "plan_sha256": plan["sha256"],
            "plan_path": str(Path(plan_path).resolve()), "candidate_id": candidate_id,
            "lineage_id": lineage, "semantic_key": candidate["semantic_key"],
            "mechanism_id": candidate["mechanism_id"], "proxy_id": candidate["proxy_id"],
            "window": window, "profile": {**plan["profile"], "rebalance_days": plan["horizon"]},
            "stage_status": decision,
            "decision_class": "DIAGNOSTIC_ONLY" if decision == "IS_PASS" else decision,
            "failures": failures, "correlation": correlation,
            "metrics": metrics, "evidence_results": evidence, "evidence_refs": refs,
            "research_diagnosis": _diagnosis_result(plan, evidence["mechanism"]),
            "functional_semantics": oracle or unavailable("no synthetic semantic cases registered"),
            "evaluation_id": result["evaluation_id"], "run_id": result["run_id"],
            "paths": result["paths"], "artifact_path": str(artifact),
            "contract": comparison_contract(plan),
            "model_configuration": plan["provenance"].get("model"),
            "memory_use": candidate.get("memory_use", []),
            "query_counts": own_counts,
            "resources": {"wall_seconds": time.monotonic() - begin,
                          "cpu_seconds": time.process_time() - cpu, "tokens": 0, "api_calls": 0},
            "oos_exposure": {"new_queries": int(phase == "oos"),
                "managed_queries_total": ledger.total_oos(),
                "research_queries_total": historic + ledger.total_oos() if historic is not None else None,
                "history_complete": plan["history"]["complete"],
                "information_revealed": "full_metrics" if phase == "oos" else "none",
                "query_id": query if phase == "oos" else None,
                "batch_query_limit": plan["budgets"]["oos"]},
            "unseen_claim_permitted": False,
        }
        if phase == "oos":
            record["oos_metrics"] = _metrics(result["factor_performance"], "out_of_sample")
        write_artifact(artifact, _json_safe(record), immutable=True)
        saved = read_verified_manifest(artifact)
        ledger.finish(query_id, decision, {"artifact_path": str(artifact), "sha256": saved["sha256"]})
        if semantic_log:
            _append_semantic(semantic_log, _semantic(saved))
        return saved
    except Exception as exc:
        from datetime import datetime, timezone
        related = [r for r in ledger.records(plan["research_id"])
                   if r["query"] == query or r["query"].startswith(query + ":")]
        own_counts = {k: sum(r[k] for r in related) for k in own_counts}
        failure = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
                   "query_id": query, "phase": phase, "research_id": plan["research_id"],
                   "batch_id": plan["batch_id"], "plan_sha256": plan["sha256"],
                   "plan_path": str(Path(plan_path).resolve()), "candidate_id": candidate_id,
                   "lineage_id": lineage, "semantic_key": candidate["semantic_key"],
                   "mechanism_id": candidate["mechanism_id"], "proxy_id": candidate["proxy_id"],
                   "window": window, "profile": {**plan["profile"], "rebalance_days": plan["horizon"]},
                   "stage_status": "CRASH", "decision_class": "IMPLEMENTATION_INVALID",
                   "failures": [f"{type(exc).__name__}: {exc}"], "metrics": {},
                   "evidence_results": evidence, "evidence_refs": [],
                   "contract": comparison_contract(plan), "evaluation_id": None,
                   "model_configuration": plan["provenance"].get("model"),
                   "memory_use": candidate.get("memory_use", []),
                   "oos_exposure": {"new_queries": int(phase == "oos"),
                                    "research_queries_total": None,
                                    "managed_queries_total": ledger.total_oos(),
                                    "history_complete": False},
                   "error": f"{type(exc).__name__}: {exc}",
                   "counts_before": counts_before, "query_counts": own_counts,
                   "resources": {"wall_seconds": time.monotonic() - begin,
                                 "cpu_seconds": time.process_time() - cpu, "tokens": 0, "api_calls": 0}}
        failure_path = query_output / f"{query_id}-failure.json"
        failure["artifact_path"] = str(failure_path)
        write_artifact(failure_path, failure, immutable=True)
        # A post-commit compatibility-export error must not mutate the outcome.
        if ledger.lookup(plan["research_id"], query)["state"] == "RESERVED":
            ledger.finish(query_id, "CRASH", {"artifact_path": str(failure_path),
                                            "sha256": read_verified_manifest(failure_path)["sha256"]})
        if semantic_log:
            _append_semantic(semantic_log, _semantic(failure))
        raise


def _supplementary(plan, candidate, manager, result, baselines, ledger, directory, query):
    evidence = {k: unavailable("not executed") for k in ("search", "incremental", "mechanism")}
    evidence["search"] = unavailable("audit_only; frozen-bank analysis is a separate batch query")
    refs, count = [], 0
    settings = plan["evidence"]
    labels = None
    def charge(name):
        nonlocal count
        identifier = ledger.reserve(plan["research_id"], plan["batch_id"], f"{query}:{name}",
            candidate["lineage_id"], name, label_looks=1)
        count += 1
        return identifier
    def target():
        nonlocal labels
        if labels is None:
            from factor_common.labels import make_labels
            window = plan["boundary"]
            opens = manager.dp.get_single_data("open", start=window["signal_start"], end=window["as_of"])
            labels = make_labels(opens, plan["horizon"]).reindex_like(result["factor_value"])
            pool = manager.dp.get_universe(start=window["signal_start"], end=window["signal_end"])
            labels = labels.where(pool.reindex_like(labels).fillna(False))
        return labels
    inc = settings["incremental"]
    if inc["enabled"]:
        identifier = charge("incremental")
        try:
            sequence, folds = incremental_sequence(list(baselines.values()), result["factor_value"],
                target(), horizon=plan["horizon"], validation_start=inc["validation_start"],
                ridge=inc["ridge"], min_train_cells=inc["min_train_cells"])
            ref = _write_table(directory / "incremental_losses.parquet", sequence)
            refs.append(ref)
            evidence["incremental"] = paired_evidence(sequence.delta_loss, minimum=inc["minimum"],
                                                       **settings["inference"])
            evidence["incremental"].update(evidence_refs=[ref], folds=folds,
                                           baseline_paths=plan["references"], loss="date_mean_squared_error")
            ledger.finish(identifier, "COMPLETE", evidence["incremental"])
        except Exception as exc:
            ledger.finish(identifier, "CRASH", {"error": str(exc)})
            raise
    else:
        evidence["incremental"] = unavailable("disabled in frozen plan")
    mech = settings["mechanism"]
    if mech["enabled"]:
        identifier = charge("mechanism")
        try:
            evidence["mechanism"], extra_refs = _mechanism_diagnostic(
                plan, manager, result["factor_value"], directory)
            refs.extend(extra_refs)
            ledger.finish(identifier, "COMPLETE", evidence["mechanism"])
        except Exception as exc:
            ledger.finish(identifier, "CRASH", {"error": str(exc)})
            raise
    else:
        evidence["mechanism"] = unavailable(mech["reason"])
    return evidence, refs, count


def _diagnosis_result(plan, evidence):
    card = plan["evidence"]["mechanism"].get("diagnosis")
    if not card:
        return None
    return {**card, "status": evidence["status"],
            "next_action": card["next_actions"][evidence["status"]],
            "scope": "registered IS proxy contrast; not causal identification or investment admission"}


def _mechanism_diagnostic(plan, manager, candidate_values, directory):
    """One bounded comparison; caller reserves its label look before entering."""
    from factor_common.labels import make_labels
    window, mech = plan["boundary"], plan["evidence"]["mechanism"]
    audit, values = [], []
    for key in ("control_path", "state_path"):
        logging.getLogger(__name__).info("Diagnostic signal and cutoff: %s", mech[key])
        values.append(_values(manager, mech[key], window["signal_start"], window["signal_end"], audit=audit))
    control, state = values
    opens = manager.dp.get_single_data("open", start=window["signal_start"], end=window["as_of"])
    dates = pd.date_range(window["signal_start"], window["signal_end"])
    target = make_labels(opens, plan["horizon"]).reindex(index=dates, columns=candidate_values.columns)
    pool = manager.dp.get_universe(start=window["signal_start"], end=window["signal_end"])
    target = target.where(pool.reindex_like(target).fillna(False))
    min_assets = mech.get("min_assets", 5)
    sequence = mechanism_sequence(candidate_values, control, state, target,
                                  expected_sign=mech["expected_sign"], min_assets=min_assets)
    common = (np.isfinite(candidate_values.reindex_like(target))
              & np.isfinite(control.reindex_like(target)) & np.isfinite(state.reindex_like(target))
              & np.isfinite(target) & (state.reindex_like(target) > 0))
    table = sequence.rename("signed_contrast").to_frame()
    table["n_assets"] = common.sum(axis=1)
    ref = _write_table(Path(directory) / "mechanism_contrast.parquet", table)
    evidence = paired_evidence(sequence, minimum=mech.get("minimum", 0),
                               **plan["evidence"]["inference"])
    evidence.update(evidence_refs=[ref], contrast="positive_state_paired_rank_return_slopes",
                    signal_validation=audit,
                    support={"calendar_dates": len(dates),
                             "dates_with_min_assets": int(common.sum(axis=1).ge(min_assets).sum()),
                             "finite_contrast_dates": int(sequence.notna().sum()),
                             "min_assets": min_assets},
                    limitations="observational IS proxy contrast; approximate interval is not adaptive-search corrected")
    diagnosis = _diagnosis_result(plan, evidence)
    if diagnosis:
        evidence.update(registration=diagnosis["registration"], next_action=diagnosis["next_action"])
    return _json_safe(evidence), [ref]


def run_diagnostic(plan_path, candidate_id, *, output_dir=None, ledger_path=None,
                   semantic_log=None):
    """Standalone IS-only learning query; never evaluates or changes admission."""
    from datetime import datetime, timezone
    import hashlib
    plan = verify_plan(plan_path)
    mech = plan["evidence"]["mechanism"]
    if not plan["diagnostic_only"] or plan["budgets"]["oos"] or not mech["enabled"] or not mech.get("diagnosis"):
        raise ValueError("diagnose requires a diagnostic-only plan, no OOS and one registered mechanism diagnosis")
    subjects = [c for c in plan["candidates"] if c["candidate_id"] == candidate_id]
    if len(subjects) != 1:
        raise ValueError("candidate not in frozen bank")
    candidate = subjects[0]
    ledger = ResearchLedger(ledger_path or ROOT / "outputs/factor_mine_research.sqlite")
    source = mech["diagnosis"].get("source_result")
    if source:
        original = read_verified_manifest(source["path"])
        committed = ledger.lookup(plan["research_id"], original["query_id"])
        if (committed is None or committed["state"] in {"RESERVED", "CRASH"}
                or committed["payload"].get("sha256") != source["sha256"]):
            raise ValueError("diagnosis source result must be committed in the same research ledger")
    ledger.register(plan["research_id"], plan["batch_id"], plan["sha256"], plan["budgets"])
    query = f'{plan["sha256"]}:{candidate_id}:diagnostic'
    reused = _reuse(ledger, plan["research_id"], query, semantic_log)
    if reused is not None:
        return reused
    lineage = ledger.bind_lineage(plan["snapshot"]["formula_ids"][candidate["path"]], candidate["lineage_id"])
    identifier = ledger.reserve(plan["research_id"], plan["batch_id"], query, lineage,
                                "diagnostic", label_looks=1)
    namespace = hashlib.sha256(str(ledger.path.resolve()).encode()).hexdigest()[:16]
    directory = Path(output_dir or ROOT / "outputs/factor_mine_research").resolve() / namespace / str(identifier)
    begin, cpu = time.monotonic(), time.process_time()
    evidence = {k: unavailable("not executed by a standalone mechanism diagnostic")
                for k in ("search", "incremental", "mechanism")}
    record = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
              "query_id": query, "phase": "diagnostic", "research_id": plan["research_id"],
              "batch_id": plan["batch_id"], "plan_sha256": plan["sha256"],
              "plan_path": str(Path(plan_path).resolve()), "candidate_id": candidate_id,
              "lineage_id": lineage, "semantic_key": candidate["semantic_key"],
              "mechanism_id": candidate["mechanism_id"], "proxy_id": candidate["proxy_id"],
              "window": plan["boundary"], "profile": {**plan["profile"], "rebalance_days": plan["horizon"]},
              "stage_status": "DIAGNOSTIC_ONLY", "decision_class": "DIAGNOSTIC_ONLY",
              "metrics": {}, "failures": [], "evidence_results": evidence, "evidence_refs": [],
              "contract": comparison_contract(plan), "unseen_claim_permitted": False,
              "query_counts": {"formal_is": 0, "label_looks": 1, "oos": 0},
              "oos_exposure": {"new_queries": 0, "managed_queries_total": ledger.total_oos(),
                               "research_queries_total": None, "history_complete": plan["history"]["complete"]},
              "artifact_path": str(directory / "result.json")}
    try:
        directory.mkdir(parents=True, exist_ok=False)
        manager = FactorManager(h5_path=plan["h5_path"], intraday_dir=plan.get("intraday_dir"),
            base_dir=directory / "factor_results", as_of=plan["boundary"]["as_of"])
        w = plan["boundary"]
        record["signal_validation"] = []
        logging.getLogger(__name__).info("Diagnostic signal and cutoff: %s", candidate["path"])
        values = _values(manager, candidate["path"], w["signal_start"], w["signal_end"],
                         audit=record["signal_validation"])
        evidence["mechanism"], refs = _mechanism_diagnostic(plan, manager, values, directory)
        record.update(evidence_refs=refs, research_diagnosis=_diagnosis_result(plan, evidence["mechanism"]))
        verify_plan(plan_path)
    except Exception as exc:
        record.update(stage_status="CRASH", decision_class="IMPLEMENTATION_INVALID",
                      failures=[f"{type(exc).__name__}: {exc}"],
                      research_diagnosis=_diagnosis_result(plan, unavailable(str(exc))))
        record["evidence_results"]["mechanism"] = unavailable(str(exc))
        record["resources"] = {"wall_seconds": time.monotonic() - begin, "cpu_seconds": time.process_time() - cpu}
        write_artifact(record["artifact_path"], _json_safe(record), immutable=True)
        saved = read_verified_manifest(record["artifact_path"])
        ledger.finish(identifier, "CRASH", {"artifact_path": saved["artifact_path"], "sha256": saved["sha256"]})
        if semantic_log:
            _append_semantic(semantic_log, _semantic(saved))
        raise
    record["resources"] = {"wall_seconds": time.monotonic() - begin, "cpu_seconds": time.process_time() - cpu}
    write_artifact(record["artifact_path"], _json_safe(record), immutable=True)
    saved = read_verified_manifest(record["artifact_path"])
    ledger.finish(identifier, "DIAGNOSTIC_ONLY", {"artifact_path": saved["artifact_path"], "sha256": saved["sha256"]})
    if semantic_log:
        _append_semantic(semantic_log, _semantic(saved))
    return saved


def evaluate_search_bank(plan_path, *, ledger_path=None, output_path):
    """Correct only a fully registered fixed bank, never an unknown adaptive history."""
    plan = verify_plan(plan_path)
    if plan["evidence"]["search"]["method"] != "frozen_bank_max_t":
        raise ValueError("search history is audit_only; no corrected claim is available")
    ledger = ResearchLedger(ledger_path or ROOT / "outputs/factor_mine_research.sqlite")
    committed = {}
    for candidate in plan["candidates"]:
        record = ledger.lookup(plan["research_id"], f'{plan["sha256"]}:{candidate["candidate_id"]}:is')
        if not record or record["state"] in ("RESERVED", "CRASH"):
            raise ValueError("the complete frozen bank including failures is required")
        committed[candidate["candidate_id"]] = record
    query = f'{plan["sha256"]}:search_bank'
    previous = ledger.lookup(plan["research_id"], query)
    if previous:
        if previous["state"] != "COMPLETE":
            raise RuntimeError("search evidence query reserved or interrupted; inspect its record")
        saved = read_verified_manifest(previous["payload"]["path"])
        if saved["sha256"] != previous["payload"]["sha256"]:
            raise ValueError("search evidence artifact changed")
        return saved
    query_id = ledger.reserve(plan["research_id"], plan["batch_id"], query, "frozen_bank",
                              "search", label_looks=len(committed))
    try:
        accounts = {}
        for name, record in committed.items():
            result = read_verified_manifest(record["payload"]["artifact_path"])
            if result["sha256"] != record["payload"]["sha256"]:
                raise ValueError("candidate result hash changed")
            refs = [r for r in result["evidence_refs"] if Path(r["path"]).name == "net_returns.parquet"]
            if len(refs) != 1:
                raise ValueError("complete candidate account missing; correction unavailable")
            ref = refs[0]
            if file_hash(ref["path"]) != ref["sha256"]:
                raise ValueError("candidate account artifact changed")
            accounts[name] = pd.read_parquet(ref["path"])["return"]
        from Genetic_Algorithm.evidence import simultaneous_mean_gate
        settings = plan["evidence"]["inference"]
        result = simultaneous_mean_gate(accounts, repeats=settings["repeats"],
            block_days=settings["block_days"], lags=settings["block_days"],
            alpha=settings["alpha"], seed=settings["seed"], min_days=settings["min_dates"])
        result["multiple_comparisons_scope"] = "this precommitted candidate bank only; no omitted historical searches"
        for item in result["records"].values():
            item["status"] = "SUPPORTED" if item["passed"] else "INCONCLUSIVE"
        result.update(plan_sha256=plan["sha256"], query_id=query)
        write_artifact(output_path, _json_safe(result), immutable=True)
        saved = read_verified_manifest(output_path)
        ledger.finish(query_id, "COMPLETE", {"path": str(output_path), "sha256": saved["sha256"]})
        return saved
    except Exception as exc:
        ledger.finish(query_id, "CRASH", {"error": str(exc)})
        raise
