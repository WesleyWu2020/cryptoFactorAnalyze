"""Separate search *attempts* from physical backtest consumption.

``search_budget.BacktestBudget`` counts real ``run_backtest`` invocations: one
charge per physical call, all scenarios sharing that call. It deliberately does
not count proposals that never reached a backtest, expressions re-evaluated in
a later generation, cache hits, or failed evaluations. Those are *search
attempts*, and they are what a statistical trial count would need.

This module records attempt events where they actually happen and produces a
summary that keeps the two ledgers apart. It never converts a deduplicated
expression count into an "independent trial" count: repeated evaluations of
nearby expressions on the same data are dependent, and only the caller's
predeclared design can decide what constitutes an independent trial.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

ATTEMPT_VERSION = "gp-attempt-ledger-v1"

#: Every attempt event this ledger understands. Unknown kinds are rejected so a
#: typo cannot silently produce a zero.
EVENT_KINDS = frozenset({
    "evaluated",
    "cache_hit",
    "duplicate_expression",
    "formation_rejected",
    "rank_alias_rejected",
    "failed",
    "retried",
    "screened",
    "frozen",
    "exported",
})

#: Confirmed fields that identify a run without embedding market data.
RUN_IDENTITY_KEYS = (
    "run_id",
    "config_sha256",
    "training_fingerprint",
    "seed",
    "search_strategy",
    "operator_version",
)


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def make_event(kind: str, *, candidate_id: str | None = None, **fields: Any) -> dict[str, Any]:
    """Return one immutable-by-convention attempt record.

    ``candidate_id`` is the canonical expression hash when the candidate formed
    a validated tree. A proposal that failed structural formation has no
    expression hash; it is still an attempt and is recorded without one.
    """
    if kind not in EVENT_KINDS:
        raise ValueError(f"unknown attempt event kind: {kind}")
    if candidate_id is not None and not isinstance(candidate_id, str):
        raise TypeError("attempt candidate_id must be a string or None")
    return {"version": ATTEMPT_VERSION, "kind": kind, "candidate_id": candidate_id, **_json_safe(fields)}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


@dataclass
class AttemptLedger:
    """Bounded in-memory attempt recorder wired into one search."""

    run_id: str
    seed: int
    search_strategy: str
    config_sha256: str | None = None
    training_fingerprint: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, kind: str, *, candidate_id: str | None = None, **fields: Any) -> None:
        self.events.append(make_event(kind, candidate_id=candidate_id, **fields))

    def __len__(self) -> int:
        return len(self.events)

    def identity(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "search_strategy": self.search_strategy,
            "config_sha256": self.config_sha256,
            "training_fingerprint": self.training_fingerprint,
        }

    def summary(self, *, physical_calls: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return summarize(self.events, identity=self.identity(), physical_calls=physical_calls)


def _unique_ids(events: Iterable[Mapping[str, Any]], kinds: set[str]) -> set[str]:
    return {
        str(event["candidate_id"])
        for event in events
        if event.get("kind") in kinds and event.get("candidate_id")
    }


def summarize(
    events: Iterable[Mapping[str, Any]],
    *,
    identity: Mapping[str, Any],
    physical_calls: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the two ledgers side by side, plus the data needed to audit them.

    ``physical_calls`` is the existing ``BacktestBudget.report()`` document
    (or a subset). It is copied, never recomputed from attempt events.
    """
    rows = list(events)
    counts = Counter(str(row.get("kind")) for row in rows)
    evaluated = _unique_ids(rows, {"evaluated"})
    failed = _unique_ids(rows, {"failed"})
    screened = _unique_ids(rows, {"screened"})
    frozen = _unique_ids(rows, {"frozen"})
    exported = _unique_ids(rows, {"exported"})
    evaluated_events = [
        row for row in rows
        if row.get("kind") == "evaluated" and row.get("status") == "complete"
    ]
    return {
        "attempt_version": ATTEMPT_VERSION,
        "identity": dict(identity),
        "ledger_roles": {
            "physical_backtest_calls": "one charge per run_backtest invocation; all scenarios share it",
            "attempt_events": "proposal/evaluation/selection events; not statistically independent",
        },
        "physical_backtest_calls": dict(physical_calls or {}),
        "attempt_counts": {
            "evaluated_events": len(evaluated_events),
            "cache_hit_events": counts.get("cache_hit", 0),
            "duplicate_expression_events": counts.get("duplicate_expression", 0),
            "formation_rejections": counts.get("formation_rejected", 0),
            "rank_alias_rejections": counts.get("rank_alias_rejected", 0),
            "failed_events": counts.get("failed", 0),
            "retry_events": counts.get("retried", 0),
        },
        "candidate_counts": {
            "unique_expressions_evaluated": len(evaluated),
            "unique_expressions_failed": len(failed),
            "screen_entrants": len(screened),
            "frozen": len(frozen),
            "formally_accepted": len(exported),
        },
        "cross_generation_reuse": _reuse_count(rows),
        "by_generation": _by_generation(evaluated_events),
        "independent_trials": {
            "value": None,
            "reason": (
                "dependent attempts: repeated/nearby expressions, shared data and "
                "cross-generation reuse cannot be counted as independent trials "
                "without a predeclared design"
            ),
        },
        "gaps": _gaps(rows),
    }


def _reuse_count(rows: list[Mapping[str, Any]]) -> int:
    seen: dict[str, int] = {}
    reuse = 0
    for row in rows:
        if row.get("kind") == "cache_hit" and row.get("candidate_id"):
            identifier = str(row["candidate_id"])
            seen[identifier] = seen.get(identifier, 0) + 1
            reuse += 1
    return reuse


def _by_generation(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[int] = Counter()
    for row in rows:
        generation = row.get("generation")
        if type(generation) is int:
            counts[generation] += 1
    return {str(key): counts[key] for key in sorted(counts)}


def _gaps(rows: list[Mapping[str, Any]]) -> list[str]:
    gaps = []
    if any(row.get("kind") == "formation_rejected" and not row.get("reason") for row in rows):
        gaps.append("formation rejection without a recorded reason")
    if not any(row.get("kind") == "screened" for row in rows):
        gaps.append("no screening events recorded for this run")
    return gaps


def events_digest(events: Iterable[Mapping[str, Any]]) -> str:
    return hashlib.sha256(_canonical({"events": list(events)})).hexdigest()


def write_attempt_artifacts(
    run_dir: str | Path,
    events: Iterable[Mapping[str, Any]],
    *,
    identity: Mapping[str, Any],
    physical_calls: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the JSONL event log and the reconciled summary beside a run.

    These are replaceable diagnostics, not immutable manifests: the attempt log
    of a live search grows and is allowed to be rewritten on replay. The
    immutable identity of the run remains ``provenance.json``.
    """
    from .artifacts import write_artifact

    rows = list(events)
    root = Path(run_dir)
    log_path = root / "attempts.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = log_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_safe(row), sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
    temporary.replace(log_path)
    summary = summarize(rows, identity=identity, physical_calls=physical_calls)
    summary["attempt_log_sha256"] = events_digest(rows)
    write_artifact(root / "attempt_summary.json", summary)
    return summary


__all__ = [
    "ATTEMPT_VERSION",
    "EVENT_KINDS",
    "AttemptLedger",
    "events_digest",
    "make_event",
    "summarize",
    "write_attempt_artifacts",
]
