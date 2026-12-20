"""CLI for the event-level funding round.

    ./.venv/bin/python -m Reinforcement_Learning.funding_event_2026-12-10 audit
    ./.venv/bin/python -m Reinforcement_Learning.funding_event_2026-12-10 ledger
    ./.venv/bin/python -m Reinforcement_Learning.funding_event_2026-12-10 verify

``audit`` writes the unlabeled audit and the registration fingerprint. It is the
only step that may run before the candidate is frozen, and it reads no return.
"""
from __future__ import annotations

import argparse
import json

from . import audit, common, ledger, verify


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="funding_event_2026-12-10")
    parser.add_argument("command", choices=("audit", "ledger", "verify", "all"))
    args = parser.parse_args(argv)

    if args.command in ("audit", "all"):
        common.dump(common.RUNS / "preregistration.json", {
            "registration": common.REGISTRATION,
            "digest": common.registration_digest(),
            "data": common.data_fingerprint(),
        })
        summary = audit.execute()
        print(json.dumps({"coverage": summary["coverage_2024"],
                          "cadence": summary["cadence"],
                          "daily_reconciliation": summary["daily_reconciliation"]},
                         indent=2, default=str))
    if args.command in ("ledger", "all"):
        summary = ledger.execute()
        print(json.dumps({key: {"mean_bp": value["mean_bp"],
                                "interval": [value["block_low_bp"], value["block_high_bp"]],
                                "se_bp": value["se_bp"]}
                          for key, value in summary["scenarios"]["all_costs"]["paired"].items()},
                         indent=2))
    if args.command in ("verify", "all"):
        report = verify.execute()
        print(json.dumps({"clean": report["clean"],
                          "static_hits": report["static"]["hits"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
