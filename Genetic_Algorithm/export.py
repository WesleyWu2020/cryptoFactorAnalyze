"""Export GP candidate expressions as standalone regular factor modules.

An export renders the candidate's canonical AST as a literal dictionary into
a ``factor_common`` regular factor module whose ``calc_factor`` reconstructs
and revalidates the tree, then delegates to
``Genetic_Algorithm.evaluator.evaluate_tree`` with the point-in-time
eligibility matrix injected by the loader contract (``context_eligible``).
The module carries no runs-directory dependency and no training labels.

Exports are immutable: an existing file is never overwritten. A name reuse is
accepted only when the embedded full expression hash and the baked-in
direction both match exactly, so prefix collisions between different
expressions are detected against the full hashes and a flipped training
direction can never silently reuse a module. Alongside the module a manifest
records the wrapper hash and the
content hashes of every transitive runtime module (``expression``,
``evaluator``, ``operators``, ``features``), because the wrapper source alone
is not a complete fingerprint of the formula implementation.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .artifacts import read_verified_manifest, write_artifact
from .daily_intraday.expression import (
    Node,
    canonical_tree,
    expression_hash,
    history_days,
    required_fields,
    validate_node_attributes,
)

_IDENTIFIER_PREFIX_CHARS = 16
_HASH_MARKER_RE = re.compile(r'^_EXPRESSION_HASH = "([0-9a-f]{64})"$', re.MULTILINE)
_DIRECTION_MARKER_RE = re.compile(r'"factor_direction": (-?1)\b')
_AST_KEYS = {"op", "field", "window", "children"}
# Transitive runtime closure of the exported calc_factor: evaluator imports
# expression, operators, and features; features imports operators.
_RUNTIME_MODULES = ("expression", "evaluator", "operators", "features")


@dataclass(frozen=True)
class ExportResult:
    """Identity and provenance of one exported factor module."""

    identifier: str
    path: Path
    manifest_path: Path
    expression_hash: str
    runtime_hashes: dict[str, str]


def _identifier(full_hash: str) -> str:
    return f"GP_{full_hash[:_IDENTIFIER_PREFIX_CHARS]}"


def _validate_direction(direction: Any) -> int:
    if isinstance(direction, bool) or not isinstance(direction, int):
        raise TypeError("direction must be an integer in {-1, 1}")
    if direction not in (-1, 1):
        raise ValueError("direction must be an integer in {-1, 1}")
    return direction


def _node_from_payload(payload: Mapping[str, Any]) -> Node:
    if not isinstance(payload, Mapping) or set(payload) != _AST_KEYS:
        raise ValueError("candidate AST payload is malformed")
    op, field, window, children = (
        payload["op"], payload["field"], payload["window"], payload["children"]
    )
    if not isinstance(op, str) or (field is not None and not isinstance(field, str)):
        raise ValueError("candidate AST payload is malformed")
    if window is not None and type(window) is not int:
        raise ValueError("candidate AST payload is malformed")
    if not isinstance(children, (list, tuple)):
        raise ValueError("candidate AST payload is malformed")
    return Node(
        op,
        tuple(_node_from_payload(child) for child in children),
        field,
        window,
    )


def _candidate_tree(candidate: Any) -> Node:
    if isinstance(candidate, Mapping):
        payload = candidate.get("ast")
        if payload is None:
            payload = candidate.get("tree")
        if isinstance(payload, Node):
            return payload
        if payload is not None:
            return _node_from_payload(payload)
        raise TypeError("candidate mapping requires an 'ast' payload")
    tree = getattr(candidate, "tree", None)
    if not isinstance(tree, Node):
        raise TypeError("candidate must provide a Node tree")
    return tree


def _candidate_expression_id(candidate: Any) -> str | None:
    if isinstance(candidate, Mapping):
        value = candidate.get("expression_id")
    else:
        value = getattr(candidate, "expression_id", None)
    return None if value is None else str(value)


def _ast_payload(node: Node) -> dict[str, Any]:
    return {
        "op": node.op,
        "field": node.field,
        "window": node.window,
        "children": [_ast_payload(child) for child in node.children],
    }


def _runtime_module_hashes() -> dict[str, str]:
    """Keep the historical zero-argument v2 fingerprint interface."""
    return _runtime_hashes_for_semantics(2)


def _runtime_hashes_for_semantics(semantics_version: int) -> dict[str, str]:
    package_dir = Path(__file__).resolve().parent
    extra = (() if semantics_version == 2 else (
        "Genetic_Algorithm/daily_intraday/__init__.py",
        "Genetic_Algorithm/daily_intraday/features.py",
        "Genetic_Algorithm/daily_intraday/expression.py",
        "Genetic_Algorithm/daily_intraday/evaluator.py",
        "factor_common/data_provider.py", "factor_common/storage.py",
        "data/crypto_quant/schemas.py",
    ))
    if semantics_version in (3, 4, 5, 6, 7):
        extra += ("Genetic_Algorithm/daily_intraday/operators.py",)
    return {
        relative: hashlib.sha256(
            (package_dir.parent / relative).read_bytes()
        ).hexdigest()
        for relative in (*[f"Genetic_Algorithm/{name}.py" for name in _RUNTIME_MODULES],
                         "factor_common/grouping.py", "factor_common/profiles.py", *extra)
    }


def _has_available_operator(ast_payload):
    from .daily_intraday.operators import AVAILABLE_OPERATORS
    return bool(ast_payload and (ast_payload["op"] in AVAILABLE_OPERATORS
                or any(_has_available_operator(c) for c in ast_payload["children"])))


def _has_extended_operator(ast_payload):
    from .daily_intraday.operators import EXTENDED_OPERATORS
    return bool(ast_payload and (ast_payload["op"] in EXTENDED_OPERATORS
                or any(_has_extended_operator(c) for c in ast_payload["children"])))


def _export_semantics(data_needed, ast_payload=None) -> int:
    from .daily_intraday.features import ALL_PATH_FIELDS as PATH_FIELDS
    from factor_common.data_provider import (INTRADAY_PATH_FIELDS_V3, INTRADAY_EVENT_FIELDS,
                                           INTRADAY_MOMENT_FIELDS, EXTERNAL_DAILY_FIELDS)
    if set(data_needed) & set(EXTERNAL_DAILY_FIELDS):
        return 7
    if set(data_needed) & set(INTRADAY_MOMENT_FIELDS):
        return 6
    if set(data_needed) & set(INTRADAY_EVENT_FIELDS):
        return 5
    if set(data_needed) & set(INTRADAY_PATH_FIELDS_V3) or _has_extended_operator(ast_payload):
        return 4
    return 3 if set(data_needed) & PATH_FIELDS else 2


def _existing_expression_hash(target: Path) -> str | None:
    source = target.read_text(encoding="utf-8")
    match = _HASH_MARKER_RE.search(source)
    return match.group(1) if match else None


def _existing_factor_direction(target: Path) -> int | None:
    source = target.read_text(encoding="utf-8")
    match = _DIRECTION_MARKER_RE.search(source)
    return int(match.group(1)) if match else None


def _render_module(
    identifier: str,
    full_hash: str,
    ast_payload: dict[str, Any],
    data_needed: list[str],
    warmup: int,
    direction: int,
) -> str:
    GP_SEMANTICS_VERSION = _export_semantics(data_needed, ast_payload)
    runtime_hashes = _runtime_hashes_for_semantics(GP_SEMANTICS_VERSION)
    runtime_package = "Genetic_Algorithm.daily_intraday" if GP_SEMANTICS_VERSION >= 3 else "Genetic_Algorithm"
    description = f"GP export {identifier} (expression {full_hash})"
    return f'''"""Exported GP factor {identifier}.

Generated by Genetic_Algorithm.export.export_factor. The literal ``_AST``
dictionary below is the complete formula; evaluation is delegated to
``Genetic_Algorithm.evaluator.evaluate_tree`` with the point-in-time
eligibility context injected by factor_common (``context_eligible``).
"""

from {runtime_package}.evaluator import evaluate_tree
from Genetic_Algorithm.export import verify_export_runtime
from {runtime_package}.expression import (
    Node,
    expression_hash,
    validate_node_attributes,
)

TYPE = "regular"

META = {{"factor_name": "{identifier}", "author": "genetic_algorithm",
        "level": "daily", "category": "gp",
        "description": {description!r}}}

_EXPRESSION_HASH = "{full_hash}"
_GP_SEMANTICS_VERSION = {GP_SEMANTICS_VERSION}
_RUNTIME_HASHES = {runtime_hashes!r}
verify_export_runtime(_GP_SEMANTICS_VERSION, _RUNTIME_HASHES)

_AST = {ast_payload!r}

SETTING = {{"data_needed": {data_needed!r}, "universe": "historical_top50",
           "warmup_bars": {warmup}, "preprocessing": "none",
           "params": {{}}, "factor_direction": {direction},
           "context_eligible": True, "group_tie_policy": "symmetric_fractional"}}


def _build_node(payload):
    node = Node(
        payload["op"],
        tuple(_build_node(child) for child in payload["children"]),
        field=payload["field"],
        window=payload["window"],
    )
    validate_node_attributes(node)
    return node


def calc_factor(data_ctx):
    verify_export_runtime(_GP_SEMANTICS_VERSION, _RUNTIME_HASHES)
    tree = _build_node(_AST)
    if expression_hash(tree) != _EXPRESSION_HASH:
        raise ValueError(
            "exported AST does not match the recorded expression hash"
        )
    return evaluate_tree(tree, data_ctx, data_ctx["__eligible__"])
'''


def _write_manifest(
    manifest_path: Path,
    *,
    identifier: str,
    full_hash: str,
    ast_payload: dict[str, Any],
    direction: int,
    data_needed: list[str],
    warmup: int,
    wrapper_sha256: str,
    runtime_hashes: dict[str, str],
    ingestion: Mapping[str, Any] | None = None,
    search_provenance: Mapping[str, Any] | None = None,
) -> None:
    GP_SEMANTICS_VERSION = _export_semantics(data_needed, ast_payload)
    from .daily_intraday.features import INTRADAY_PATH_VERSION, INTRADAY_PATH_VERSION_V3
    from factor_common.data_provider import (INTRADAY_PATH_FIELDS, INTRADAY_PATH_FIELDS_V3,
                                           INTRADAY_EVENT_FIELDS, INTRADAY_EVENT_VERSION,
                                           INTRADAY_MOMENT_FIELDS, INTRADAY_MOMENT_VERSION,
                                           EXTERNAL_DAILY_FIELDS, EXTERNAL_DAILY_VERSION)
    versions = ([INTRADAY_PATH_VERSION] if set(data_needed) & set(INTRADAY_PATH_FIELDS) else [])
    if set(data_needed) & set(INTRADAY_PATH_FIELDS_V3):
        versions.append(INTRADAY_PATH_VERSION_V3)
    if set(data_needed) & set(INTRADAY_EVENT_FIELDS):
        versions.append(INTRADAY_EVENT_VERSION)
    if set(data_needed) & set(INTRADAY_MOMENT_FIELDS):
        versions.append(INTRADAY_MOMENT_VERSION)
    intraday_meta = {}
    if GP_SEMANTICS_VERSION >= 3:
        intraday_meta["intraday_aggregation_version"] = versions[0] if len(versions) == 1 else versions
        if set(data_needed) & set(EXTERNAL_DAILY_FIELDS):
            intraday_meta["external_daily_version"] = EXTERNAL_DAILY_VERSION
        intraday_meta.update({
            "signal_frequency": "daily",
            "input_frequency": "5m" if versions else "daily",
            "signal_available": "UTC day close; execute next-day open",
        })
    document = {
        "export_version": 3 if ingestion is not None else 2,
        "gp_semantics_version": GP_SEMANTICS_VERSION,
        "group_tie_policy": "symmetric_fractional",
        "identifier": identifier,
        "expression_hash": full_hash,
        "ast": ast_payload,
        "factor_direction": direction,
        "data_needed": data_needed,
        "warmup_bars": warmup,
        "preprocessing": "none",
        "universe": "historical_top50",
        "context_eligible": True,
        "wrapper_sha256": wrapper_sha256,
        "runtime_module_hashes": runtime_hashes,
        **intraday_meta,
        **({"available_window_policy": {"minimum_fraction": .9, "max_consecutive_missing": 1,
                                         "current_observation_required": True, "calendar_window": True}}
           if _has_available_operator(ast_payload) else {}),
    }
    if ingestion is not None:
        document["admission_status"] = "formal"
        document["ingestion"] = dict(ingestion)
        document["search_provenance"] = dict(search_provenance or {})
    write_artifact(manifest_path, document, immutable=True)


def verify_export_runtime(semantics_version: int, runtime_hashes: Mapping[str, str]) -> None:
    if semantics_version not in (2, 3, 4, 5, 6, 7):
        raise ValueError("GP runtime/semantics mismatch: re-export or use the original runtime")
    expected = _runtime_module_hashes() if semantics_version == 2 else _runtime_hashes_for_semantics(semantics_version)
    if dict(runtime_hashes) != expected:
        raise ValueError("GP runtime/semantics mismatch: re-export or use the original runtime")


def _provenance_payload(provenance: Mapping[str, Any]) -> dict[str, Any]:
    ingestion = provenance.get("ingestion")
    search_provenance = provenance.get("search_provenance")
    if not isinstance(ingestion, Mapping) or not isinstance(search_provenance, Mapping):
        raise ValueError(
            "formal export requires verified ingestion and search-provenance evidence"
        )
    return {"ingestion": ingestion, "search_provenance": search_provenance}


def _certify_existing_ingestion(
    manifest: Mapping[str, Any],
    provenance: Mapping[str, Any],
    full_hash: str,
    manifest_path: Path,
) -> None:
    """Reuse a formal export only when it comes from the same verified run."""
    if manifest.get("admission_status") != "formal" or not isinstance(manifest.get("ingestion"), Mapping):
        raise ValueError(
            f"existing export {manifest_path} is research-only and cannot be "
            "re-certified as a formally ingested factor"
        )
    existing = manifest["ingestion"]
    requested = provenance["ingestion"]
    for field in ("run_id", "search_provenance_sha256", "config_sha256", "training_archive_sha256"):
        if existing.get(field) != requested.get(field):
            raise ValueError(
                f"existing export {manifest_path} belongs to a different run "
                f"({field} mismatch)"
            )
    if full_hash not in set(existing.get("frozen_candidates", ())):
        raise ValueError(
            f"existing export {manifest_path} does not bind this expression to "
            "its frozen candidate batch"
        )
    recorded = manifest.get("search_provenance") or {}
    if recorded.get("provenance_version") != provenance["search_provenance"].get("provenance_version"):
        raise ValueError(f"existing export {manifest_path} has a different provenance schema")


def export_factor(
    candidate: Any,
    destination: str | Path,
    *,
    direction: int,
    provenance: Mapping[str, Any] | None = None,
) -> ExportResult:
    """Export one candidate as a regular factor module under ``destination``.

    ``direction`` is the fixed training direction (1 or -1); it is baked into
    the module unchanged and never re-derived here. Existing exports are
    reused only when the embedded full expression hash and the baked-in
    direction both match; a different expression at the same path raises
    ``FileExistsError`` and a direction mismatch raises ``ValueError``.

    ``provenance`` is the verified formal-ingestion evidence
    (``{"ingestion": ..., "search_provenance": ...}``). Without it the export
    is a research-only temporary module and its manifest carries no admission
    status. With it, the manifest records ``admission_status="formal"`` and the
    hash chain back to the real freeze. A research export can never be
    upgraded into a formal one in place, and a formally exported expression
    cannot be re-attributed to a different run.
    """
    direction = _validate_direction(direction)
    tree = canonical_tree(_candidate_tree(candidate))
    validate_node_attributes(tree)
    from .daily_intraday.expression import expression_value_domain
    expression_value_domain(tree)
    full_hash = expression_hash(tree)
    declared = _candidate_expression_id(candidate)
    if declared is not None and declared != full_hash:
        raise ValueError(
            f"candidate expression_id {declared!r} does not match the "
            f"canonical expression hash {full_hash}"
        )
    identifier = _identifier(full_hash)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{identifier}.py"
    manifest_path = destination / f"{identifier}.export_manifest.json"
    ast_payload = _ast_payload(tree)
    data_needed = sorted(required_fields(tree))
    runtime_hashes = _runtime_hashes_for_semantics(_export_semantics(data_needed, ast_payload))
    warmup = history_days(tree)

    if os.path.lexists(target):
        existing = _existing_expression_hash(target)
        if existing is None:
            raise FileExistsError(
                f"refusing to overwrite a foreign file: {target}"
            )
        if existing != full_hash:
            raise FileExistsError(
                f"export identifier collision at {target}: {identifier} is "
                f"shared with a different expression {existing}"
            )
        # The expression hash covers only the tree; direction is part of the
        # reuse key, or a caller with the opposite direction would silently
        # reuse a module with the wrong baked-in factor_direction.
        existing_direction = _existing_factor_direction(target)
        if existing_direction is None:
            raise FileExistsError(
                f"refusing to reuse an export without a direction marker: {target}"
            )
        if existing_direction != direction:
            raise ValueError(
                f"export direction mismatch at {target}: existing export "
                f"fixes factor_direction={existing_direction}, requested "
                f"{direction}"
            )
        if manifest_path.exists():
            manifest = read_verified_manifest(manifest_path)
            verify_export_runtime(manifest.get("gp_semantics_version"), manifest.get("runtime_module_hashes", {}))
            if manifest.get("wrapper_sha256") != hashlib.sha256(target.read_bytes()).hexdigest():
                raise ValueError("export wrapper hash mismatch")
            if manifest.get("expression_hash") != full_hash:
                raise FileExistsError(
                    f"export manifest collision at {manifest_path}: recorded "
                    f"expression {manifest.get('expression_hash')} differs "
                    f"from {full_hash}"
                )
            if manifest.get("factor_direction") != direction:
                raise ValueError(
                    f"export manifest direction mismatch at {manifest_path}: "
                    f"recorded factor_direction="
                    f"{manifest.get('factor_direction')}, requested {direction}"
                )
            if provenance is not None:
                _certify_existing_ingestion(manifest, provenance, full_hash, manifest_path)
        else:
            expected_source = _render_module(identifier, full_hash, ast_payload, data_needed, warmup, direction)
            if target.read_text(encoding="utf-8") != expected_source:
                raise ValueError("cannot certify existing export with unknown runtime semantics")
            _write_manifest(
                manifest_path,
                identifier=identifier,
                full_hash=full_hash,
                ast_payload=ast_payload,
                direction=direction,
                data_needed=data_needed,
                warmup=warmup,
                wrapper_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                runtime_hashes=runtime_hashes,
                **(_provenance_payload(provenance) if provenance is not None else {}),
            )
        return ExportResult(identifier, target, manifest_path, full_hash, runtime_hashes)

    source = _render_module(
        identifier, full_hash, ast_payload, data_needed, warmup, direction
    )
    try:
        with target.open("x", encoding="utf-8") as handle:
            handle.write(source)
    except FileExistsError:
        # Lost a creation race: re-enter the collision/idempotency path.
        return export_factor(candidate, destination, direction=direction, provenance=provenance)
    _write_manifest(
        manifest_path,
        identifier=identifier,
        full_hash=full_hash,
        ast_payload=ast_payload,
        direction=direction,
        data_needed=data_needed,
        warmup=warmup,
        wrapper_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        runtime_hashes=runtime_hashes,
        **(_provenance_payload(provenance) if provenance is not None else {}),
    )
    return ExportResult(identifier, target, manifest_path, full_hash, runtime_hashes)


__all__ = ["ExportResult", "export_factor"]
