"""The hard gate the v6 ledger was missing.

The v5/v6 entry point called ``flow.stage(with_labels=True)`` and only then
looked at the label-free artefacts, if at all. That is backwards: a run whose
design, data scope or look-ahead check failed should never have read a return.
This module is the single verification path used by ``experiment.run`` -- and
therefore by the CLI's ``ledger`` command, which calls the same function.

Order of what is checked, and why each one is a refusal rather than a warning:

``design``       a frozen design must exist and must agree, field by field, with
                 the parameters the run is about to use: candidate, controls,
                 window, cost, holding period, statistics;
``fingerprint``  the design and every check artefact must be sealed with the code
                 digest of the modules the ledger executes (feature calculator,
                 account builder, inference -- not only ``dfq_v6/``) and with the
                 current data fingerprints; otherwise the checks certify a run
                 that no longer exists;
``audit``        the data audit must declare the *actual* usable range the ledger
                 will consume, and every unresolved manifest item must be recorded
                 with whether it is inside that input;
``label_free``   coverage, cross-section, duplicate and corpus gates must pass;
``lookahead``    the static scan must be clean and the dynamic cutoff rebuild must
                 agree on raw candidate, raw placebo, the 20-day body, the missing
                 and common-support masks and the target holdings -- on a cutoff in
                 the middle of a month, not just at a month boundary.

Nothing in this module opens a label. ``labels_read`` is always 0 in what it
returns, and a failed check explains itself instead of raising an opaque KeyError.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import common, flow

ARTIFACT_NAMES = ("audit", "label_free", "lookahead")

#: Required cutoffs for the dynamic look-ahead check. 2024-06-15 is the one that
#: exposes a month-file broadcast: a month-boundary cutoff truncates the file at
#: the same day it already ended on and cannot see it.
REQUIRED_CUTOFFS = ("2024-06-15",)

class GateFailure(RuntimeError):
    """Raised when the run may not read a return."""

    def __init__(self, reasons: list[str], payload: dict):
        super().__init__("ledger gate failed: " + "; ".join(reasons))
        self.reasons = list(reasons)
        self.payload = payload


def _load(path: Path) -> dict | None:
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        return body if isinstance(body, dict) else None
    except (OSError, ValueError):
        return None


def verify(design_path: Path, artifacts: dict[str, Path], *,
           expected: dict | None = None,
           required_cutoffs: tuple[str, ...] = REQUIRED_CUTOFFS) -> dict:
    """Check everything that can be checked without a return."""
    expected = expected if expected is not None else flow.registered_design()
    design_path = Path(design_path)
    current_code = common.code_digest()
    current_data = common.data_fingerprint()
    current_five = common.five_min_fingerprint()
    checks: dict[str, dict] = {}
    reasons: list[str] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            reasons.append(f"{name}: {detail}")

    # 1. the frozen design
    design_payload = _load(design_path)
    if design_payload is None or not isinstance(design_payload.get("design"), dict):
        record("design_file", False, f"{design_path} is missing or not a frozen design")
        design = None
    else:
        record("design_file", True, str(design_path))
        design = design_payload["design"]

    if design is None:
        record("design_parameters", False, "no design to compare")
        record("design_fingerprint", False, "no design to compare")
    else:
        drift = sorted(key for key in expected.keys() | design.keys()
                       if expected.get(key) != design.get(key))
        record("design_parameters", not drift,
               "matches the run parameters" if not drift
               else f"design differs from the run on: {', '.join(drift)}")
        same_code = (design_payload.get("fingerprint_schema") == common.FINGERPRINT_SCHEMA
                     and design_payload.get("code") == current_code)
        same_data = design_payload.get("data") == current_data
        same_five = design_payload.get("five_min") == current_five
        record("design_fingerprint", same_code and same_data and same_five,
               "code, daily data and 5-minute manifest all current"
               if same_code and same_data and same_five else
               "stale seal: code={0} data={1} five_min={2}".format(
                   same_code, same_data, same_five))

    # 2. every artefact exists and was sealed by this same code and data
    payloads = {}
    for name in ARTIFACT_NAMES:
        path = artifacts.get(name)
        body = _load(path) if path is not None else None
        payloads[name] = body
    missing = [name for name in ARTIFACT_NAMES if payloads[name] is None]
    record("artifacts_present", not missing,
           "audit, label_free and lookahead present" if not missing
           else f"missing or unreadable: {', '.join(missing)}")

    stale = []
    for name in ARTIFACT_NAMES:
        body = payloads[name]
        if body is None:
            continue
        if (body.get("fingerprint_schema") != common.FINGERPRINT_SCHEMA
                or body.get("code") != current_code or body.get("data") != current_data
                or body.get("five_min") != current_five):
            stale.append(name)
    record("artifact_fingerprints", not stale,
           "all artefacts sealed with the current code and data" if not stale
           else f"sealed against different code/data: {', '.join(stale)}")

    # 3. the data audit must describe the range this run will consume
    audit = payloads["audit"] or {}
    scope = audit.get("scope") or {}
    months = scope.get("months") or {}
    covered = bool(scope.get("window_covered"))
    recorded_manifest = bool((scope.get("manifest") or {}).get("unresolved_recorded"))
    has_coverage = bool(months) and (scope.get("coin_days_finite") or 0) > 0
    record("audit_scope", covered and recorded_manifest and has_coverage,
           f"first_finite={scope.get('first_finite')} last_finite={scope.get('last_finite')} "
           f"coin_days={scope.get('coin_days_finite')} months={len(months)} "
           f"window_covered={covered} manifest_recorded={recorded_manifest}"
           if not (covered and recorded_manifest and has_coverage) else
           f"{scope.get('first_finite')}..{scope.get('last_finite')}, "
           f"{scope.get('coins')} coins, {scope.get('days_with_any')} days with a value")

    # 4. label-free gates
    label_free = payloads["label_free"] or {}
    record("label_free", label_free.get("passed") is True,
           "every label-free gate passed" if label_free.get("passed") is True
           else f"passed={label_free.get('passed')} gates="
                f"{sorted(k for k, v in (label_free.get('gates') or {}).items() if not v.get('pass'))}")

    # 5. look-ahead: static and dynamic
    look = payloads["lookahead"] or {}
    static = (look.get("static") or {})
    record("lookahead_static", static.get("clean") is True,
           "no forbidden pattern" if static.get("clean") is True
           else f"hits: {static.get('hits')}")

    dynamic = look.get("cutoff") or {}
    rows = dynamic.get("cutoffs") or {}
    absent = [day for day in required_cutoffs if day not in rows]
    failed = [day for day, row in rows.items() if not row.get("clean")]
    empty = [day for day, row in rows.items() if row.get("empty_intersection")]
    weak = [day for day, row in rows.items()
            if not (row.get("shared_keys") or 0) > 0
            or "components" not in row or "holdings" not in row]
    ok_dynamic = (dynamic.get("clean") is True and not absent and not failed
                  and not empty and not weak)
    if ok_dynamic:
        detail = (f"{len(rows)} cutoffs clean, shared keys "
                  f"{min((row.get('shared_keys') or 0) for row in rows.values())}.."
                  f"{max((row.get('shared_keys') or 0) for row in rows.values())}")
    else:
        detail = (f"missing cutoffs={absent} failing={failed} empty={empty} "
                  f"incomplete={weak} clean_flag={dynamic.get('clean')}")
    record("lookahead_dynamic", ok_dynamic, detail)

    passed = all(check["ok"] for check in checks.values())
    return {
        "kind": "ledger_gate",
        "design": str(design_path),
        "artifacts": {name: (str(path) if path is not None else None)
                      for name, path in artifacts.items()},
        "required_cutoffs": list(required_cutoffs),
        "registration": expected if passed else None,
        "checks": checks,
        "passed": bool(passed),
        "reasons": reasons,
        "labels_read": 0,
        "fingerprint_schema": common.FINGERPRINT_SCHEMA,
        "code_files": sorted(current_code),
        "data": current_data,
        "five_min": current_five,
        "note": ("no label is opened by this check; a run that fails here must not "
                 "reach a return, and a repaired run writes its own directory"),
    }


def enforce(design_path: Path, artifacts: dict[str, Path], *,
            expected: dict | None = None, out: Path | None = None) -> dict:
    """``verify`` plus a refusal: raise before anything reads a label."""
    payload = verify(design_path, artifacts, expected=expected)
    if out is not None:
        common.dump(Path(out) / "gate.json", payload)
    if not payload["passed"]:
        raise GateFailure(payload["reasons"], payload)
    return payload
