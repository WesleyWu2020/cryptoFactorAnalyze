"""Search provenance that a formal GP ingestion must be able to answer.

A formally ingested factor must be traceable to the run that produced it:

* which run directory produced the candidate,
* which code and configuration were active,
* which seed / search strategy proposed it,
* which expression and direction were frozen,
* which dates were actually used for search and promotion,
* when the freeze happened and which candidate batch it covered,
* and a hash chain binding the candidate identity to the real freeze manifest
  and the real training artifacts.

The chain is:

``provenance.json``  (seed, code hashes, stage hash, backtest profile)
    -> ``search_provenance.json``  (lineage, dates, archive hash, ledger hash)
    -> ``frozen.json``             (``ingestion`` block binds the candidate set)
    -> export manifest             (embeds the verified ingestion evidence)

Research-only exports (the temporary module written during validation replay)
carry no ``ingestion`` block and can never be mistaken for a formally accepted
factor by the downstream factor-library reader.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

PROVENANCE_VERSION = "gp-search-provenance-v1"
INGESTION_VERSION = 1

#: Fields every formally ingested candidate must be able to answer.
REQUIRED_ANSWERS = (
    "run_id",
    "config_sha256",
    "seed",
    "search_strategy",
    "expression_hash",
    "factor_direction",
    "search_signal_start",
    "search_label_exit",
    "frozen_at",
    "frozen_candidates",
)


class IngestionEvidenceError(ValueError):
    """A formal ingestion cannot be certified from the available evidence."""


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unsigned_digest(document: Mapping[str, Any]) -> str:
    unsigned = {key: value for key, value in document.items() if key != "sha256"}
    return hashlib.sha256(_canonical(unsigned)).hexdigest()


def build_search_provenance(
    *,
    run_id: str,
    config_sha256: str,
    provenance_sha256: str,
    training_archive_sha256: str,
    generation_log_sha256: str,
    selection_ledger_sha256: str | None,
    seed: int,
    search_strategy: str,
    operator_version: str,
    search_data: Mapping[str, Any],
    selection_intervals: Iterable[Mapping[str, Any]],
    lineage: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the immutable search-provenance document for one run."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("search provenance requires a run id")
    if type(seed) is not int or seed < 0:
        raise ValueError("search provenance requires a non-negative integer seed")
    candidates = {}
    for identifier, record in sorted(lineage.items()):
        expression = str(record.get("expression_hash", identifier))
        if expression != identifier:
            raise ValueError(
                f"lineage candidate {identifier!r} does not match its expression hash"
            )
        generation = record.get("generation")
        parents = [str(parent) for parent in record.get("parents", ())]
        origin = str(record.get("origin", "unknown"))
        if generation is not None and type(generation) is not int:
            raise ValueError(f"lineage generation for {identifier} must be an integer or null")
        # A random initial individual legitimately has no parents; a mutated
        # or crossed child must retain the true parent identities.
        if origin in {"mutation", "crossover"} and not parents:
            raise ValueError(f"{origin} candidate {identifier} has no recorded parents")
        candidates[identifier] = {
            "expression_hash": expression,
            "generation": generation,
            "parents": parents,
            "origin": origin,
        }
    return {
        "provenance_version": PROVENANCE_VERSION,
        "run_id": run_id,
        "config_sha256": config_sha256,
        "provenance_sha256": provenance_sha256,
        "training_archive_sha256": training_archive_sha256,
        "generation_log_sha256": generation_log_sha256,
        "selection_ledger_sha256": selection_ledger_sha256,
        "seed": seed,
        "search_strategy": search_strategy,
        "operator_version": operator_version,
        "search_data": dict(search_data),
        "selection_intervals": [dict(item) for item in selection_intervals],
        "candidates": candidates,
    }


def ingestion_block(
    provenance_document: Mapping[str, Any],
    *,
    frozen_candidates: Iterable[str],
    frozen_at: str | None = None,
    evidence_role: str = "independent_validation",
) -> dict[str, Any]:
    """Return the freeze-time block that binds the candidate batch to the run."""
    document = dict(provenance_document)
    if document.get("provenance_version") != PROVENANCE_VERSION:
        raise IngestionEvidenceError("unsupported search provenance document")
    run_id = document.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise IngestionEvidenceError("search provenance has no run id")
    candidates = {str(item) for item in frozen_candidates}
    if not candidates:
        raise IngestionEvidenceError("formal ingestion requires at least one frozen candidate")
    known = set(document.get("candidates", {}))
    unknown = candidates - known
    if unknown:
        raise IngestionEvidenceError(
            "frozen candidates are not in the search provenance: " + ", ".join(sorted(unknown))
        )
    search_data = document.get("search_data")
    if not isinstance(search_data, Mapping) or not search_data.get("signal_end") or not search_data.get("label_exit"):
        raise IngestionEvidenceError("search provenance has no bounded search data interval")
    timestamp = frozen_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "ingestion_version": INGESTION_VERSION,
        "run_id": run_id,
        "search_provenance_sha256": _unsigned_digest(document),
        "config_sha256": document.get("config_sha256"),
        "training_archive_sha256": document.get("training_archive_sha256"),
        "seed": document.get("seed"),
        "search_strategy": document.get("search_strategy"),
        "operator_version": document.get("operator_version"),
        "search_data": dict(search_data),
        "selection_ledger_sha256": document.get("selection_ledger_sha256"),
        "frozen_at": timestamp,
        "frozen_candidates": sorted(candidates),
        "evidence_role": evidence_role,
    }


def answer(
    provenance_document: Mapping[str, Any],
    *,
    expression_hash: str,
    ingestion: Mapping[str, Any],
    factor_direction: int | None = None,
) -> dict[str, Any]:
    """Return the provenance answers for one ingested candidate.

    A missing answer is reported as ``None`` rather than filled with a default,
    so a legacy or partial record is visibly incomplete. The direction is taken
    from the frozen manifest when the provenance itself did not record it.
    """
    record = (provenance_document.get("candidates") or {}).get(expression_hash) or {}
    search_data = provenance_document.get("search_data") or {}
    return {
        "run_id": provenance_document.get("run_id"),
        "config_sha256": provenance_document.get("config_sha256"),
        "seed": provenance_document.get("seed"),
        "search_strategy": provenance_document.get("search_strategy"),
        "expression_hash": record.get("expression_hash"),
        "factor_direction": record.get("factor_direction", factor_direction),
        "search_signal_start": search_data.get("signal_start"),
        "search_label_exit": search_data.get("label_exit"),
        "frozen_at": ingestion.get("frozen_at"),
        "frozen_candidates": list(ingestion.get("frozen_candidates", ())),
        "generation": record.get("generation"),
        "parents": list(record.get("parents", ())),
        "origin": record.get("origin"),
    }


def verify_formal_ingestion(frozen_document: Mapping[str, Any], run_dir: str | Path) -> dict[str, Any]:
    """Verify a frozen manifest against the real run artifacts before export.

    Rejects a freeze whose ingestion block is missing, whose hashes point at a
    different run/config/archive, or whose candidate set is not the frozen set.
    """
    root = Path(run_dir)
    ingestion = frozen_document.get("ingestion")
    if not isinstance(ingestion, Mapping):
        raise IngestionEvidenceError(
            "frozen manifest has no search-provenance ingestion block; "
            "legacy frozen runs cannot be formally ingested"
        )
    if ingestion.get("ingestion_version") != INGESTION_VERSION:
        raise IngestionEvidenceError("unsupported ingestion block version")

    provenance_path = root / "search_provenance.json"
    if not provenance_path.is_file():
        raise IngestionEvidenceError(f"search provenance artifact is missing: {provenance_path}")
    with provenance_path.open(encoding="utf-8") as handle:
        provenance_document = json.load(handle)
    if provenance_document.get("provenance_version") != PROVENANCE_VERSION:
        raise IngestionEvidenceError("unsupported search provenance artifact")
    actual_provenance_sha = _unsigned_digest(provenance_document)
    if ingestion.get("search_provenance_sha256") != actual_provenance_sha:
        raise IngestionEvidenceError("search provenance artifact does not match the frozen ingestion block")

    archive_path = root / "training_candidates.json"
    if not archive_path.is_file():
        raise IngestionEvidenceError(f"training candidate archive is missing: {archive_path}")
    actual_archive_sha = _manifest_sha(archive_path)
    if ingestion.get("training_archive_sha256") != actual_archive_sha:
        raise IngestionEvidenceError("training candidate archive does not match the frozen ingestion block")

    config_path = root / "config.json"
    if not config_path.is_file():
        raise IngestionEvidenceError(f"configuration is missing: {config_path}")
    actual_config_sha = _manifest_sha(config_path)
    if ingestion.get("config_sha256") != actual_config_sha or provenance_document.get("config_sha256") != actual_config_sha:
        raise IngestionEvidenceError("configuration does not match the frozen ingestion block")

    run_provenance_path = root / "provenance.json"
    if not run_provenance_path.is_file():
        raise IngestionEvidenceError(f"run provenance is missing: {run_provenance_path}")
    if provenance_document.get("provenance_sha256") != _manifest_sha(run_provenance_path):
        raise IngestionEvidenceError("run provenance does not match the search provenance")
    if provenance_document.get("training_archive_sha256") != actual_archive_sha:
        raise IngestionEvidenceError("search provenance does not bind the training archive")

    if provenance_document.get("run_id") != ingestion.get("run_id"):
        raise IngestionEvidenceError("search provenance run id disagrees with the ingestion block")

    archive_ids = set(_archive_identifiers(archive_path))
    frozen_ids = {
        str(candidate.get("expression_id"))
        for candidate in frozen_document.get("candidates", ())
        if isinstance(candidate, Mapping)
    }
    if not frozen_ids:
        raise IngestionEvidenceError("frozen manifest has no candidates to ingest")
    if set(ingestion.get("frozen_candidates", ())) != frozen_ids:
        raise IngestionEvidenceError("ingestion block frozen candidates disagree with the frozen manifest")
    unknown = frozen_ids - set(provenance_document.get("candidates", {}))
    if unknown:
        raise IngestionEvidenceError(
            "frozen candidates are absent from the search provenance: " + ", ".join(sorted(unknown))
        )
    missing_archive = frozen_ids - archive_ids
    if missing_archive:
        raise IngestionEvidenceError(
            "frozen candidates are absent from the training archive: " + ", ".join(sorted(missing_archive))
        )

    direction_by_id = {
        str(candidate.get("expression_id")): candidate.get("direction")
        for candidate in frozen_document.get("candidates", ())
        if isinstance(candidate, Mapping)
    }
    for identifier, direction in direction_by_id.items():
        record = provenance_document["candidates"][identifier]
        recorded = record.get("factor_direction")
        if recorded is not None and recorded != direction:
            raise IngestionEvidenceError(
                f"candidate {identifier} direction disagrees with the search provenance"
            )
    return {
        "status": "verified",
        "ingestion": dict(ingestion),
        "search_provenance": provenance_document,
        "answers": {
            identifier: answer(
                provenance_document, expression_hash=identifier, ingestion=ingestion,
                factor_direction=direction_by_id.get(identifier),
            )
            for identifier in sorted(frozen_ids)
        },
    }


def _manifest_sha(path: Path) -> str:
    """Return the recorded payload digest of an immutable manifest file."""
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    digest = document.get("sha256")
    if not isinstance(digest, str):
        raise IngestionEvidenceError(f"artifact has no recorded digest: {path}")
    return digest


def _archive_identifiers(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    entries = document.get("candidates")
    if not isinstance(entries, list):
        raise IngestionEvidenceError("training candidate archive is malformed")
    return [str(entry.get("expression_id")) for entry in entries if isinstance(entry, Mapping)]


__all__ = [
    "INGESTION_VERSION",
    "IngestionEvidenceError",
    "PROVENANCE_VERSION",
    "REQUIRED_ANSWERS",
    "answer",
    "build_search_provenance",
    "file_sha256",
    "ingestion_block",
    "verify_formal_ingestion",
]
