"""Label-free registration and immutable source/input commitments."""
import ast
import hashlib
import importlib.metadata
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from factor_common.data_provider import INTRADAY_DAILY_FIELDS
from factor_common.loader import load_factor
from factor_common.storage import snapshot_source_stats
from factor_common.validation import scan_future_leaks
from .protocol import PROFILE, research_window

ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def formula_identity(path):
    """Ignore META names/comments, retaining the actual imports, code and settings."""
    tree = ast.parse(Path(path).read_text())
    body = []
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign) else
                   [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id in {
                "META", "ITER_NOTE", "SEMANTIC_PLAN", "MECHANISM_CARD", "EVIDENCE_PLAN"} for t in targets):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        body.append(node)
    return hashlib.sha256(ast.dump(ast.Module(body=body, type_ignores=[])).encode()).hexdigest()


def draft_plan(candidate_paths, reference_paths, *, h5_path, research_id, batch_id, horizon=1, n_groups=5):
    return {
        "schema_version": 1, "research_id": research_id, "batch_id": batch_id,
        "window": {"start": "2024-01-01", "maturity_end": "2025-12-31"},
        "horizon": horizon, "profile": {**PROFILE, "n_groups": n_groups}, "diagnostic_only": False,
        "h5_path": str(Path(h5_path).resolve()), "intraday_dir": None,
        "candidates": [{"candidate_id": Path(p).stem, "path": str(Path(p).resolve()),
                        "semantic_key": "", "lineage_id": "", "mechanism_id": "",
                        "proxy_id": "", "iter_note": {}} for p in candidate_paths],
        "references": [str(Path(p).resolve()) for p in reference_paths],
        "reference_pool_complete": False,
        "budgets": {"formal_is": len(candidate_paths), "label_looks": 4 * len(candidate_paths), "oos": 0},
        "history": {"complete": False, "prior_oos_queries": None,
                    "reason": "historical shared-test exposure has not been reconstructed"},
        "evidence": {
            "search": {"method": "audit_only", "candidate_bank_fixed": False},
            "incremental": {"enabled": True, "validation_start": "2025-01-01",
                            "ridge": .01, "minimum": 0., "min_train_cells": 100},
            "mechanism": {"enabled": False, "reason": "candidate-specific contrast not registered"},
            "inference": {"repeats": 999, "block_days": 14, "alpha": .05,
                          "seed": 1049, "min_dates": 60},
        },
        "correlation_support": {"min_assets": 5, "min_dates": 60, "min_date_coverage": .6},
        "provenance": {"model": None, "model_knowledge_cutoff": None,
                       "sources": [], "registration": "exploratory_historical_IS"},
        "oos_end": None,
    }


def _validate(plan):
    if plan.get("schema_version") != 1:
        raise ValueError("unsupported research plan schema")
    profile = plan.get("profile", {})
    groups = profile.get("n_groups") if isinstance(profile, dict) else None
    if (type(groups) is not int or groups not in (5, 10)
            or profile != {**PROFILE, "n_groups": groups}):
        raise ValueError("research profile requires frozen five or ten groups and fixed costs")
    window = research_window(plan["horizon"], **plan["window"])
    if type(plan.get("diagnostic_only")) is not bool:
        raise ValueError("diagnostic_only must be explicit")
    if type(plan.get("skip_reference_on_statistical_reject", False)) is not bool:
        raise ValueError("skip_reference_on_statistical_reject must be boolean")
    if not plan["diagnostic_only"] and plan["window"] != {"start": "2024-01-01", "maturity_end": "2025-12-31"}:
        raise ValueError("formal IS requires the full fixed window; mark shortened runs diagnostic_only")
    if plan["diagnostic_only"] and plan["budgets"]["oos"]:
        raise ValueError("diagnostic plans cannot authorize OOS")
    for name in ("research_id", "batch_id"):
        if not isinstance(plan.get(name), str) or not plan[name].strip():
            raise ValueError(f"missing {name}")
    candidates = plan.get("candidates", [])
    if not candidates:
        raise ValueError("nonempty frozen candidate bank required")
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate identity")
    for item in candidates:
        if item["candidate_id"] != Path(item["path"]).stem:
            raise ValueError("candidate identity must match factor filename")
        for name in ("lineage_id", "semantic_key", "mechanism_id", "proxy_id"):
            if not isinstance(item.get(name), str) or not item[name].strip():
                raise ValueError(f"candidate lacks {name}")
        if len(item["semantic_key"].split("|")) != 5:
            raise ValueError("semantic_key must have five dimensions")
        for key in ("op_type", "hypothesis", "change", "expected"):
            if not isinstance(item.get("iter_note", {}).get(key), str) or not item["iter_note"][key].strip():
                raise ValueError(f"candidate lacks ITER_NOTE.{key}")
    limits = plan["budgets"]
    if (set(limits) != {"formal_is", "label_looks", "oos"}
            or any(type(v) is not int or v < 0 for v in limits.values())):
        raise ValueError("finite research budgets required")
    if limits["label_looks"] < 1 or (limits["formal_is"] < 1 and not plan["diagnostic_only"]):
        raise ValueError("IS query budgets must be positive")
    if not plan.get("references") or len(set(plan["references"])) != len(plan["references"]):
        raise ValueError("nonempty unique frozen reference pool required")
    if plan.get("reference_pool_complete") is not True:
        raise ValueError("declare and audit the complete reference pool before freezing")
    evidence = plan["evidence"]
    if set(evidence) != {"search", "incremental", "mechanism", "inference"}:
        raise ValueError("all three evidence dimensions and inference must be registered")
    if evidence["search"]["method"] not in ("audit_only", "frozen_bank_max_t"):
        raise ValueError("unsupported search correction method")
    if evidence["search"]["method"] == "frozen_bank_max_t" and (
            not plan["history"]["complete"] or not evidence["search"].get("candidate_bank_fixed")):
        raise ValueError("search correction requires complete registered fixed-bank history")
    inc = evidence["incremental"]
    if (inc["ridge"] <= 0 or inc["min_train_cells"] < 10
            or not pd_timestamp(window["signal_start"]) < pd_timestamp(inc["validation_start"]) <= pd_timestamp(window["signal_end"])):
        # Short implementation fixtures may not have an internal validation period;
        # disable the computation explicitly rather than silently moving it.
        if inc["enabled"]:
            raise ValueError("incremental validation requires a registered IS training prefix")
    inf = evidence["inference"]
    if (type(inf["repeats"]) is not int or inf["repeats"] < 99
            or type(inf["block_days"]) is not int or inf["block_days"] < 1
            or type(inf["min_dates"]) is not int or inf["min_dates"] < 2
            or not 0 < inf["alpha"] < 1 or 1 / (inf["repeats"] + 1) > inf["alpha"]):
        raise ValueError("invalid precommitted inference")
    history = plan["history"]
    if type(history.get("complete")) is not bool:
        raise ValueError("history completeness must be explicit")
    prior = history.get("prior_oos_queries")
    if prior is not None and (type(prior) is not int or prior < 0):
        raise ValueError("invalid historical OOS count")
    if history["complete"] and prior is None:
        raise ValueError("complete history requires an explicit historical OOS count")
    if not history["complete"] and not history.get("reason"):
        raise ValueError("unknown history requires a reason")
    if limits["oos"]:
        if not plan.get("oos_end") or pd_timestamp(plan["oos_end"]) < pd_timestamp("2026-01-03") + pd.Timedelta(days=plan["horizon"]):
            raise ValueError("OOS end and finite query allowance must be frozen together")
    mech = evidence["mechanism"]
    if type(mech.get("run_on_reject", False)) is not bool:
        raise ValueError("mechanism.run_on_reject must be boolean")
    if mech["enabled"]:
        if mech.get("expected_sign") not in (-1, 1) or not mech.get("control_path") or not mech.get("state_path"):
            raise ValueError("mechanism requires predeclared control/state/direction")
        if not mech.get("support_statement") or not mech.get("competing_explanation"):
            raise ValueError("mechanism requires support and competing explanation")
        if type(mech.get("min_assets", 5)) is not int or mech.get("min_assets", 5) < 5:
            raise ValueError("mechanism requires at least five paired assets per date")
    needs_diagnosis = mech.get("run_on_reject", False) or limits["formal_is"] == 0
    if needs_diagnosis and not mech["enabled"]:
        raise ValueError("failure diagnosis requires an enabled mechanism contrast")
    if needs_diagnosis or "diagnosis" in mech:
        _validate_diagnosis(plan, mech)
    if mech.get("run_on_reject") and limits["formal_is"] and limits["label_looks"] < 2:
        raise ValueError("failure diagnosis requires a reserved extra label look")
    return window


def _validate_diagnosis(plan, mechanism):
    card = mechanism.get("diagnosis", {})
    if not isinstance(card.get("question"), str) or not card["question"].strip():
        raise ValueError("diagnosis requires one primary question")
    if card.get("failure_stage") not in {"measurement", "timing", "prediction", "portfolio_cost"}:
        raise ValueError("invalid diagnosis failure_stage")
    actions = card.get("next_actions", {})
    if (set(actions) != {"SUPPORTED", "CONTRADICTED", "INCONCLUSIVE", "UNAVAILABLE"}
            or any(not isinstance(v, str) or not v.strip() for v in actions.values())):
        raise ValueError("diagnosis requires a next action for every evidence status")
    basis = card.get("registration")
    if basis not in {"before_candidate_labels", "post_result_exploratory"}:
        raise ValueError("diagnosis registration basis must be explicit")
    source = card.get("source_result")
    if basis == "post_result_exploratory" and not source:
        raise ValueError("post-result diagnosis requires an immutable source_result")
    if source:
        old = read_verified_manifest(source["path"])
        if old["sha256"] != source["sha256"] or old["phase"] != "is":
            raise ValueError("diagnosis source_result identity or IS scope differs")
        subjects = [c for c in plan["candidates"] if c["candidate_id"] == old["candidate_id"]]
        if (len(plan["candidates"]) != 1 or len(subjects) != 1
                or old["research_id"] != plan["research_id"]
                or old["lineage_id"] != subjects[0]["lineage_id"]
                or old["proxy_id"] != subjects[0]["proxy_id"]
                or old["profile"]["rebalance_days"] != plan["horizon"]):
            raise ValueError("diagnosis must retain source study, subject, proxy, lineage and horizon")
        if basis != "post_result_exploratory":
            raise ValueError("diagnosis with a prior result is post_result_exploratory")


def pd_timestamp(value):
    return pd.Timestamp(value)


def comparison_contract(plan):
    import json
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    data = digest(plan["snapshot"]["data_hashes"])
    engine_roots = tuple(str(ROOT / name) + "/" for name in
                         ("factor_common", "Genetic_Algorithm", "data/crypto_quant"))
    engine = {p: h for p, h in plan["snapshot"]["code_hashes"].items() if p.startswith(engine_roots)}
    # Shared intraday kernels live beside generated factors. Their implementation
    # must match across arms even though the generated candidate bank may differ.
    helpers = {p: h for p, h in plan["snapshot"]["code_hashes"].items()
               if Path(p).parent == ROOT / "factor_analyse/factor_mining"
               and (Path(p).name.startswith("_") or Path(p).name == "util_factor.py")}
    references = {p: {"formula": plan["snapshot"]["formula_ids"][p],
                       "source": plan["snapshot"]["code_hashes"][p]}
                  for p in plan["references"]}
    return {"input_hash": digest({"data": data, "window": plan["boundary"]}), "data_snapshot": data,
            "code_hash": digest({"engine": engine, "helpers": helpers, "runtime": plan["snapshot"]["runtime"]}),
            "baseline_pool_hash": digest({"references": references, "helpers": helpers}),
            "label_contract": "next_open_to_next_open_matured_v1", "horizon": plan["horizon"],
            "universe": "historical_top50", "profile": dict(plan.get("profile", PROFILE))}


def _inventory(plan):
    window = _validate(plan)
    paths = {Path(c["path"]).resolve() for c in plan["candidates"]}
    paths.update(Path(p).resolve() for p in plan["references"])
    mech = plan["evidence"]["mechanism"]
    if mech["enabled"]:
        paths.update(Path(mech[k]).resolve() for k in ("control_path", "state_path"))
    specs = {str(p): load_factor(p) for p in sorted(paths)}
    if mech.get("diagnosis") and specs[str(Path(mech["state_path"]).resolve())].setting["preprocessing"] != "none":
        raise ValueError("diagnosis positive state requires native preprocessing=none")
    sources = set(paths)
    for folder in ("factor_common", "data/crypto_quant", "Genetic_Algorithm"):
        sources.update((ROOT / folder).rglob("*.py"))
    sources.update((ROOT / "factor_analyse/factor_mining").glob("*.py"))
    findings = scan_future_leaks(sorted(paths))
    if findings:
        raise ValueError(f"future-leak source pattern: {findings}")
    code_hashes = {str(p): file_hash(p) for p in sorted(sources)}
    for candidate in plan["candidates"]:
        if candidate.get("oracle_path"):
            oracle = Path(candidate["oracle_path"]).resolve()
            code_hashes[str(oracle)] = file_hash(oracle)
    data_paths = {Path(plan["h5_path"]).resolve()}
    data_root = Path(plan["h5_path"]).resolve().parent
    minute_root = Path(plan.get("intraday_dir") or data_root / "crypto_quant_5m")
    for spec in specs.values():
        if "market_cap_usd" in spec.setting["data_needed"]:
            caps = [data_root / f"market_cap_usd_daily.{suffix}" for suffix in ("parquet", "csv")]
            found = [p for p in caps if p.is_file()]
            if len(found) != 1:
                raise ValueError("exactly one market-cap source required")
            data_paths.add(found[0].resolve())
        if spec.setting.get("data_frequency") == "5m" or set(spec.setting["data_needed"]) & set(INTRADAY_DAILY_FIELDS):
            start = pd_timestamp(window["signal_start"]) - pd.Timedelta(days=spec.setting["warmup_bars"])
            first, last = str(start.to_period("M")), str(pd_timestamp(plan.get("oos_end") or window["as_of"]).to_period("M"))
            data_paths.update(p.resolve() for p in (minute_root / "klines").glob("*/*.parquet")
                              if first <= p.stem <= last)
            data_paths.update((minute_root / name).resolve() for name in
                              ("manifest.json", "validation.json", "quality_exclusions.json")
                              if (minute_root / name).is_file())
    # Snapshot partition inventory as well as stats; later added minute files change it.
    before = snapshot_source_stats(sorted(data_paths))
    hashes = {str(p): file_hash(p) for p in sorted(data_paths)}
    source_result = mech.get("diagnosis", {}).get("source_result")
    if source_result:
        original = read_verified_manifest(source_result["path"])
        original_plan = read_verified_manifest(original["plan_path"])
        if original_plan["sha256"] != original["plan_sha256"]:
            raise ValueError("diagnosis source plan changed")
        subject = plan["candidates"][0]["path"]
        if (code_hashes[subject] != original_plan["snapshot"]["code_hashes"].get(subject)
                or hashes != original_plan["snapshot"]["data_hashes"]
                or window != original["window"]):
            raise ValueError("diagnosis source signal, data or label boundary changed")
    if before != snapshot_source_stats(sorted(data_paths)):
        raise ValueError("source data changed while fingerprinting")
    runtime = {"python": sys.version, **{name: importlib.metadata.version(name)
               for name in ("numpy", "pandas", "scipy", "pyarrow", "tables")}}
    return {"code_hashes": code_hashes, "data_stats": before, "data_hashes": hashes,
            "runtime": runtime, "formula_ids": {str(p): formula_identity(p) for p in paths}}


def freeze_plan(draft, destination):
    _validate(draft)
    if "sha256" in draft or "snapshot" in draft:
        raise ValueError("freeze a draft, not a modified frozen plan")
    snapshot = _inventory(draft)
    archive = Path(destination).parent / "source_snapshots"
    archive.mkdir(parents=True, exist_ok=True)
    for source, digest in snapshot["code_hashes"].items():
        path = archive / f"{digest}.py"
        if path.exists():
            if file_hash(path) != digest:
                raise ValueError("source snapshot changed")
        else:
            payload = Path(source).read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError("source changed while freezing")
            with path.open("xb") as handle:
                handle.write(payload)
    document = {**draft, "snapshot": snapshot,
                "frozen_at": datetime.now(timezone.utc).isoformat(),
                "boundary": research_window(draft["horizon"], **draft["window"]),
                "unseen_claim_permitted": False}
    _verify_memory(document)
    write_artifact(destination, document, immutable=True)
    return read_verified_manifest(destination)


def verify_plan(path):
    plan = read_verified_manifest(path)
    if _inventory(plan) != plan["snapshot"]:
        raise ValueError("frozen source/runtime/data inventory changed; create a new registered plan")
    _verify_memory(plan)
    return plan


def _verify_memory(plan):
    from .memory import applicable_memory, _verified_ref
    contract = comparison_contract(plan)
    for candidate in plan["candidates"]:
        refs = candidate.get("memory_use", [])
        if not isinstance(refs, list):
            raise ValueError("memory_use must reference immutable scoped judgments")
        context = {k: contract[k] for k in ("label_contract", "horizon", "data_snapshot",
                                           "universe", "baseline_pool_hash")}
        context.update(proxy_id=candidate["proxy_id"],
                       formula_version=plan["snapshot"]["formula_ids"][candidate["path"]])
        for ref in refs:
            item = _verified_ref(ref)
            selected = applicable_memory([ref["path"]], context, include_heuristics=True)
            if item["context"] != context or not any(selected.values()):
                raise ValueError("memory scope differs from current research context")
