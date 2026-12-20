"""CLI: audit | freeze | ledger | analyse | verify | all."""
from __future__ import annotations

import argparse

from . import analyse, audit, ledger, scorers, verify


def main() -> None:
    parser = argparse.ArgumentParser(prog="candspace_2026_12_10")
    parser.add_argument("command", choices=("audit", "freeze", "ledger", "analyse", "verify", "all"))
    parser.add_argument("--folds", default="0,1,2,3")
    args = parser.parse_args()

    if args.command in ("audit", "all"):
        report = audit.execute()
        print(f"audit: {len(report['candidates'])} candidates, "
              f"{len(report['dedup']['dropped'])} duplicates dropped", flush=True)
    if args.command in ("freeze", "all"):
        payload = scorers.freeze()
        print(f"freeze: {len(payload['folds'])} folds ranked", flush=True)
    if args.command in ("ledger", "all"):
        folds = tuple(int(x) for x in args.folds.split(","))
        ledger.execute(folds=folds)
    if args.command in ("analyse", "all"):
        report = analyse.execute()
        qualified = report["acceptance"]["qualified"]
        print(f"analyse: qualified={qualified}", flush=True)
    if args.command in ("verify", "all"):
        report = verify.execute()
        print(f"verify: clean={report['clean']}", flush=True)


if __name__ == "__main__":
    main()
