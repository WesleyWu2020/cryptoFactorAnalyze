"""CLI for the v4 round.

    python -m Reinforcement_Learning.dfq_v4 prereg
    python -m Reinforcement_Learning.dfq_v4 folds
    python -m Reinforcement_Learning.dfq_v4 ftm
    python -m Reinforcement_Learning.dfq_v4 reward
    python -m Reinforcement_Learning.dfq_v4 negcontrol
    python -m Reinforcement_Learning.dfq_v4 data5m
    python -m Reinforcement_Learning.dfq_v4 verify
"""
from __future__ import annotations

import argparse
import json
import sys

from . import common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dfq_v4")
    parser.add_argument("command", choices=("prereg", "folds", "ftm", "reward", "negcontrol",
                                            "data5m", "verify", "all"))
    parser.add_argument("--force", action="store_true", help="rebuild prereg (draft only)")
    parser.add_argument("--label-in-mask", action="store_true",
                        help="reward sensitivity: label also inside the regression mask")
    parser.add_argument("--folds", default="0,1,2,3", help="comma-separated fold indexes")
    args = parser.parse_args(argv)

    if args.command in ("prereg", "all"):
        from . import prereg
        print(json.dumps(prereg.write(force=args.force), indent=2))
        if args.command == "prereg":
            return 0
    if args.command in ("folds", "all"):
        from . import folds
        print(json.dumps(folds.execute()["folds"], indent=2))
        if args.command == "folds":
            return 0
    if args.command in ("ftm", "all"):
        from . import ftm
        print(json.dumps(ftm.execute()["paired"], indent=2))
        if args.command == "ftm":
            return 0
    if args.command in ("reward", "all"):
        from . import ablate
        summary = ablate.execute(label_in_mask=args.label_in_mask)
        print(json.dumps([{"fold": f["fold"], "agreement": f["agreement"],
                           "reorder": f["reorder"]} for f in summary["per_fold"]], indent=2))
        if args.command == "reward":
            return 0
    if args.command in ("negcontrol", "all"):
        from . import negcontrol
        folds = tuple(int(x) for x in args.folds.split(",") if x != "")
        print(json.dumps(negcontrol.execute(folds=folds)["pooled"], indent=2))
        if args.command == "negcontrol":
            return 0
    if args.command in ("data5m", "all"):
        from . import data5m
        print(json.dumps(data5m.execute()["gate_results"], indent=2))
        if args.command == "data5m":
            return 0
    if args.command == "verify":
        from . import verify
        print(json.dumps(verify.execute(), indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
