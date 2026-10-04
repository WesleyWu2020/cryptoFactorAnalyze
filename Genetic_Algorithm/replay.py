"""Replay exported GP candidates over bounded stages via FactorManager.

A replay exports the candidate's wrapper under the run directory, then runs
the standard ``FactorManager`` evaluation with the manager knowledge cutoff
pinned at ``stage.end`` and the signal window ending
``1 + rebalance_days`` before the stage end. This leaves the full execution
tail inside the bounded stage. The replay profile is the resolved ``perp_1d``
profile with the requested ``rebalance_days``, configured ``n_groups``, the
fixed training direction, fees 0.0005, slippage 0.001, strict funding, and
unit gross exposure; the framework's 50/50 long-short weights and accounting
are used unchanged.

Stage-wide ``all_costs`` metrics are extracted from the full certified ledger
via the framework's existing summary helpers. The framework's automatic
in-sample/out-of-sample split is disclosed in the replay artifact but never
used as the GP stage selector. A non-complete ``all_costs`` accounting is a
failed evaluation (``ReplayEvaluationError``), never a zero return.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

import pandas as pd

from factor_common.manager import FactorManager
from factor_common.profiles import resolve_profile

from .artifacts import read_verified_manifest, write_artifact
from .config import Stage
from .export import export_factor


class ReplayEvaluationError(RuntimeError):
    """A stage replay failed to produce a certified complete evaluation."""


_REPLAY_OVERRIDES = {
    "group_tie_policy": "symmetric_fractional",
    "rebalance_days": 1,
    "fee_rate": 0.0005,
    "slippage": 0.001,
    "include_funding": True,
}

_SPLIT_DISCLOSURE = (
    "the framework report's in_sample/out_of_sample blocks come from its "
    "automatic internal split (split_date / out_of_sample_days); they are "
    "disclosed for completeness and are not the train/validation/test "
    "research split — the GP stage metrics use the full stage-wide "
    "all_costs ledger only"
)


def _iso(day: Any) -> str:
    return pd.Timestamp(day).date().isoformat()


def replay(
    candidate: Any,
    stage: Stage,
    h5_path: str | Path,
    run_dir: str | Path,
    *,
    direction: int,
    n_groups: int = 10,
    rebalance_days: int = 1,
    render_reports: bool = True,
    reports_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Replay one candidate on one stage and return the replay outcome.

    ``direction`` is the fixed training direction (1 or -1), applied to both
    the exported module and the resolved profile without re-derivation.
    """
    if not isinstance(stage, Stage):
        raise TypeError("stage must be a Genetic_Algorithm.config.Stage")
    run_dir = Path(run_dir)
    exported = export_factor(
        candidate, run_dir / "exported_factors", direction=direction
    )
    if type(n_groups) is not int or n_groups < 2:
        raise ValueError("n_groups must be an integer of at least 2")
    if type(render_reports) is not bool:
        raise TypeError("render_reports must be a boolean")
    overrides = {
        **_REPLAY_OVERRIDES,
        "factor_direction": direction,
        "n_groups": n_groups,
        "rebalance_days": rebalance_days,
    }
    profile = resolve_profile("perp_1d", overrides)
    if profile.gross_exposure != 1.0 or profile.funding_price_mode != "strict":
        raise ValueError(
            "replay requires strict funding and unit gross exposure from the "
            "resolved profile"
        )

    manager = FactorManager(
        h5_path=h5_path,
        base_dir=run_dir / "factor_results",
        reports_dir=Path(reports_dir) if reports_dir is not None else run_dir / "reports",
        persist_evaluations=True,
        as_of=stage.end,
    )
    _, available_end = manager.dp.get_time_range()
    if available_end is None or available_end < stage.end:
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay requires market data through {_iso(stage.end)}; "
            f"available end is {available_end}"
        )
    result = manager.evaluate(
        str(exported.path),
        params={
            "start": stage.start,
            "end": stage.end - pd.Timedelta(days=1 + rebalance_days),
            **overrides,
        },
        plot=False,
    )

    all_costs = result["factor_result"]["scenarios"]["all_costs"]
    diagnostics = all_costs["diagnostics"]
    if all_costs["status"] != "complete":
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay of {exported.identifier} is not "
            f"certified: all_costs status={all_costs['status']!r} "
            f"halt_reason={diagnostics.get('halt_reason')!r}"
        )
    ledger = all_costs["ledger"]
    if ledger.empty:
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay of {exported.identifier} produced "
            "no usable signals; an empty ledger is a failed evaluation, not "
            "a zero return"
        )
    liquidation = pd.Timestamp(diagnostics["liquidation_date"])
    if not diagnostics["liquidation_reached"] or liquidation > stage.end:
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay liquidation "
            f"{diagnostics['liquidation_date']} exceeds the stage end "
            f"{_iso(stage.end)}"
        )
    if diagnostics["final_quantities"]:
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay retains unliquidated positions: "
            f"{sorted(diagnostics['final_quantities'])}"
        )
    positions = all_costs["positions"]
    if not positions.empty and bool((positions.iloc[-1] != 0.0).any()):
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay final positions are not zero"
        )

    # Stage-wide metrics: the framework's "full" sample summarizes the whole
    # certified ledger; its internal IS/OOS split is never consulted here.
    metrics = result["factor_performance"]["scenarios"]["all_costs"]["full"]
    if metrics is None:
        raise ReplayEvaluationError(
            f"stage {stage.name!r} replay of {exported.identifier} has no "
            "stage-wide all_costs metrics"
        )

    report_path = None
    if render_reports:
        report_name = f"{exported.identifier}_{stage.name}_{result['run_id']}.html"
        report_path = manager.plot_result(
            result, output_path=manager.reports_dir / report_name
        )["output_path"]

    artifact_path = write_artifact(
        run_dir / f"replay_{stage.name}_{exported.identifier}.json",
        {
            "replay_version": 1,
            "stage": {
                "name": stage.name,
                "start": _iso(stage.start),
                "end": _iso(stage.end),
                "signal_end": _iso(stage.end - pd.Timedelta(days=1 + rebalance_days)),
            },
            "identifier": exported.identifier,
            "expression_hash": exported.expression_hash,
            "factor_direction": direction,
            "profile": asdict(profile),
            "run_id": result["run_id"],
            "evaluation_id": result["evaluation_id"],
            "h5_path": str(h5_path),
            "exported_factor_path": str(exported.path),
            "export_manifest_path": str(exported.manifest_path),
            "report_path": report_path,
            "factor_path": result["paths"]["factor_path"],
            "metadata_path": result["paths"]["metadata_path"],
            "evaluation_dir": result["paths"]["evaluation_dir"],
            "all_costs_metrics": metrics,
            "framework_split": result["factor_performance"]["split"],
            "framework_split_disclosure": _SPLIT_DISCLOSURE,
            "liquidation_date": diagnostics["liquidation_date"],
            "manager_metadata": result["metadata"],
        },
    )
    return {
        "stage": stage,
        "identifier": exported.identifier,
        "expression_id": exported.expression_hash,
        "direction": direction,
        "profile": profile,
        "metrics": metrics,
        "result": result,
        "export": exported,
        "run_id": result["run_id"],
        "evaluation_id": result["evaluation_id"],
        "report_path": report_path,
        "artifact_path": str(artifact_path),
    }


def test_manifest(
    frozen_manifest: str | Path,
    *,
    test_stage: Stage,
    run_dir: str | Path,
    training_fingerprint: str,
    validation_fingerprint: str,
    load_test_data: Callable[[Stage], Mapping[str, Any]],
    evaluate: Callable[[Mapping[str, Any], Stage, Mapping[str, Any], int], Mapping[str, Any]],
    runtime_source_hashes: Callable[[], Mapping[str, str]],
    permitted_history_start: str | pd.Timestamp,
) -> Path:
    """Evaluate every frozen candidate once test access is explicitly recorded.

    The injected loader is deliberately stage-bounded; production callers may
    wrap :func:`replay`, while unit tests avoid market reads entirely.
    """
    manifest_path = Path(frozen_manifest)
    manifest = read_verified_manifest(manifest_path)
    if not isinstance(test_stage, Stage):
        raise TypeError("test_stage must be a Genetic_Algorithm.config.Stage")
    fingerprints = manifest.get("stage_fingerprints", {})
    if fingerprints.get("training") != str(training_fingerprint):
        raise ValueError("frozen training fingerprint does not match historical training data")
    if fingerprints.get("validation") != str(validation_fingerprint):
        raise ValueError("frozen validation fingerprint does not match historical validation data")
    # The manifest owns the holdout ledger; a caller cannot redirect it to an
    # empty run directory and thereby claim the holdout is unseen.
    run_dir = manifest_path.parent
    actual_hashes = dict(runtime_source_hashes())
    if manifest.get("runtime_source_hashes") != actual_hashes:
        raise ValueError("frozen runtime source hashes do not match actual runtime sources")
    access_log = run_dir / "test_access_log.json"
    prior = _access_entries(access_log)
    repeated = _immutable_access_record(manifest_path, manifest["sha256"]) is not None
    commitment = run_dir / f"test_access_commitment_{uuid4().hex}.json"
    write_artifact(commitment, {
        "commitment_version": 1,
        "manifest_sha256": manifest["sha256"],
        "repeat": repeated,
        "test_stage": {"name": test_stage.name, "start": _iso(test_stage.start), "end": _iso(test_stage.end)},
    }, immutable=True)
    data = load_test_data(test_stage)
    fingerprint = data.get("fingerprint")
    if not fingerprint:
        raise ValueError("bounded test data must provide a fingerprint")
    history_start = data.get("history_start")
    data_end = data.get("end")
    if history_start is None or data_end is None:
        raise ValueError("bounded test data must declare history_start and end")
    if pd.Timestamp(history_start) < pd.Timestamp(permitted_history_start) or pd.Timestamp(data_end) > test_stage.end:
        raise ValueError("bounded test data exceeds the permitted history or test stage")
    outcomes = []
    for candidate in manifest.get("candidates", []):
        try:
            outcome = evaluate(candidate, test_stage, data, candidate["direction"])
            outcomes.append({"expression_id": candidate["expression_id"], "status": "complete", "outcome": outcome})
        except Exception as exc:  # preserve individual evaluation failures
            outcomes.append({"expression_id": candidate["expression_id"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    # Receipts live in their own append-only namespace.  This keeps the run
    # root legible while preserving a distinct immutable record for every
    # holdout access (including deliberate repeats).
    receipts_dir = run_dir / "test_receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    receipt = receipts_dir / f"{uuid4().hex}.json"
    write_artifact(receipt, {
        "receipt_version": 1,
        "manifest_sha256": manifest["sha256"],
        "access_commitment_sha256": read_verified_manifest(commitment)["sha256"],
        "repeat": repeated,
        "test_stage": {"name": test_stage.name, "start": _iso(test_stage.start), "end": _iso(test_stage.end)},
        "test_data_fingerprint": str(fingerprint),
        "outcomes": outcomes,
    }, immutable=True)
    prior.append({"manifest_sha256": manifest["sha256"], "receipt": str(receipt), "test_data_fingerprint": str(fingerprint)})
    write_artifact(access_log, {"accesses": prior}, immutable=False)
    require_test_access(run_dir, manifest_path)
    return receipt


def _access_entries(access_log: Path) -> list[dict[str, Any]]:
    if not access_log.exists():
        return []
    payload = json.loads(access_log.read_text(encoding="utf-8"))
    entries = payload.get("accesses", [])
    if not isinstance(entries, list):
        raise ValueError("test access log is malformed")
    return entries


def require_test_access(run_dir: str | Path, frozen_manifest: str | Path) -> Path:
    """Return immutable, manifest-bound proof of holdout access.

    ``run_dir`` is retained for API compatibility but is deliberately not an
    authority: records beside the frozen manifest are the sole ledger.
    """
    del run_dir
    manifest_path = Path(frozen_manifest)
    manifest = read_verified_manifest(manifest_path)
    record = _immutable_access_record(manifest_path, manifest["sha256"])
    if record is not None:
        return record
    raise ValueError("no recorded holdout access for frozen manifest")


def _immutable_access_record(manifest_path: Path, manifest_sha256: str) -> Path | None:
    """Find verified immutable evidence, preferring completed receipts."""
    root = manifest_path.parent
    # Completed Task 10 receipts live under a dedicated namespace; retain
    # legacy root receipts while continuing to discover root commitments made
    # before a loader can fail.
    receipt_records = (*sorted((root / "test_receipts").glob("*.json")), *sorted(root.glob("test_receipt_*.json")))
    for record in receipt_records:
        try:
            document = read_verified_manifest(record)
        except (OSError, ValueError):
            continue
        commitment_hash = document.get("access_commitment_sha256")
        commitments = sorted(root.glob("test_access_commitment_*.json"))
        linked = False
        if isinstance(commitment_hash, str):
            for commitment in commitments:
                try:
                    commitment_document = read_verified_manifest(commitment)
                except (OSError, ValueError):
                    continue
                if commitment_document.get("sha256") == commitment_hash and commitment_document.get("manifest_sha256") == manifest_sha256:
                    linked = True
                    break
        if document.get("manifest_sha256") == manifest_sha256 and linked:
            return record
    for record in sorted(root.glob("test_access_commitment_*.json")):
        try:
            document = read_verified_manifest(record)
        except (OSError, ValueError):
            continue
        if document.get("manifest_sha256") == manifest_sha256:
            return record
    return None


def guard_unseen_holdout_claim(run_dir: str | Path, frozen_manifest: str | Path) -> None:
    """Reject an experiment that claims a holdout is unseen after recorded access."""
    try:
        receipt = require_test_access(run_dir, frozen_manifest)
    except ValueError as exc:
        if "no recorded holdout access" in str(exc):
            return
        raise
    raise ValueError(f"cannot claim unseen holdout after recorded test receipt: {receipt}")


# This is a workflow API, not a pytest test despite its deliberately explicit name.
test_manifest.__test__ = False


__all__ = ["ReplayEvaluationError", "guard_unseen_holdout_claim", "replay", "require_test_access", "test_manifest"]
