"""``python -m Reinforcement_Learning.dfq_h5_preflight_2026_12_12 --out <new dir>``.

The registration is written and hashed before the first panel is built, and the
digest is re-checked at the end. A run that had to change its own freeze would be
a different run and is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from . import common, preflight

CHECKS = (
    ("C0_base", preflight.base_integrity, "base_integrity.json"),
    ("C1_grid", preflight.grid, "grid_h3_vs_h5.json"),
    ("C2_coverage", preflight.coverage, "coverage.json"),
    ("C3_support", preflight.support, "support.json"),
    ("C4_identity", preflight.identity, "zero_identity.json"),
    ("C5_risk", preflight.risk, "risk.json"),
    ("C6_cutoffs", preflight.cutoffs, "cutoffs.json"),
    ("C7_static", preflight.static, "static.json"),
)

#: Where the amended verdict lives inside a check payload. Anything absent falls
#: back to the registered boolean, so an amendment can only re-scope a check it
#: names explicitly.
AMENDED = {
    "C2_coverage": ("gating", "amended_passed"),
    "C5_risk": ("machinery", "amended_passed"),
}


def inventory(directory: Path) -> dict:
    return {path.relative_to(directory).as_posix(): common.sha256_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="New, empty output directory outside the frozen inputs")
    parser.add_argument("--amendment", choices=sorted(common.AMENDMENTS), default=None,
                        help="Also write the amendment document and the amended verdict")
    parser.add_argument("--supersedes", default=None,
                        help="Registration digest of the run this amendment follows")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"output directory already exists: {out}")
    out.mkdir(parents=True)

    started = time.perf_counter()
    digest = common.registration_digest()
    common.dump(out / "prereg.json", common.REGISTRATION)
    (out / "prereg.sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"registered {digest}", flush=True)

    if args.amendment:
        amendment = {**common.AMENDMENTS[args.amendment], "supersedes_digest": args.supersedes}
        common.dump(out / "amendment.json", amendment)
        print(f"amendment {amendment['version']} supersedes {args.supersedes}", flush=True)

    results, status, amended = {}, {}, {}
    for name, function, filename in CHECKS:
        begin = time.perf_counter()
        try:
            payload = function()
        except Exception as error:                      # noqa: BLE001 - reported, not hidden
            payload = {"error": f"{type(error).__name__}: {error}", "passed": False}
        results[name] = payload
        status[name] = bool(payload.get("passed") or payload.get("clean"))
        amended[name] = status[name]
        if args.amendment and name in AMENDED:
            outer, inner = AMENDED[name]
            amended[name] = bool(payload.get(outer, {}).get(inner, status[name]))
        common.dump(out / filename, payload)
        flag = "PASS" if status[name] else "FAIL"
        note = "" if amended[name] == status[name] else f" [amended: {'PASS' if amended[name] else 'FAIL'}]"
        print(f"{name}: {flag}{note} ({time.perf_counter() - begin:.1f}s)", flush=True)

    # A check that could not run is a failure, never an "unknown".
    passed = all(status.values())
    amended_passed = all(amended.values())
    decision = {
        "decision": "PREFLIGHT_PASS" if passed else "PREFLIGHT_FAIL",
        "decision_amended": ("PREFLIGHT_PASS_AMENDED" if amended_passed
                             else "PREFLIGHT_FAIL_AMENDED") if args.amendment else None,
        "checks": status,
        "checks_amended": amended if args.amendment else None,
        "failed": [name for name, ok in status.items() if not ok],
        "failed_amended": [name for name, ok in amended.items() if not ok] if args.amendment else None,
        "registration_digest": digest,
        "registration_digest_after": common.registration_digest(),
        "registration_unchanged": common.registration_digest() == digest,
        "amendment_version": common.AMENDMENTS[args.amendment]["version"] if args.amendment else None,
        "authorized_next": (
            "request explicit authorization for the single h=5 development label batch"
            if amended_passed and args.amendment else
            "request explicit authorization for the single h=5 development label batch"
            if passed else "stop; do not spend a label until the failing check is resolved"),
        "budget_used": common.REGISTRATION["budget"],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    common.dump(out / "decision.json", decision)
    if decision["registration_unchanged"] is not True:
        raise SystemExit("registration changed during the run")

    command = ".".join(["python", "-m", "Reinforcement_Learning.dfq_h5_preflight_2026_12_12"])
    flag = " --amendment" + (f" --supersedes {args.supersedes}" if args.supersedes else "")
    (out / "commands.txt").write_text(
        f"[exit {0 if passed else 1}] ./.venv/bin/python {command} --out {out}{flag}\n",
        encoding="utf-8")
    files = inventory(out)
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha}  {name}\n" for name, sha in files.items()), encoding="utf-8")

    print(json.dumps({"decision": decision["decision"],
                      "decision_amended": decision["decision_amended"],
                      "failed": decision["failed"],
                      "failed_amended": decision["failed_amended"],
                      "elapsed_seconds": decision["elapsed_seconds"]}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
