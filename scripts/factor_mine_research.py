"""CLI for frozen factor-mine plans, queries and supplementary evidence."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="write a label-free draft for review")
    prepare.add_argument("candidates", nargs="+")
    prepare.add_argument("--reference", nargs="+", required=True)
    prepare.add_argument("--h5", default=str(ROOT / "data/crypto_quant.h5"))
    prepare.add_argument("--research-id", default="crypto_daily_shared_2026")
    prepare.add_argument("--batch-id", required=True)
    prepare.add_argument("--horizon", type=int, choices=(1, 3, 5), default=1)
    prepare.add_argument("--groups", type=int, choices=(5, 10), default=5,
                         help="freeze group count; default five, explicit ten supported")
    prepare.add_argument("--output", required=True)
    freeze = sub.add_parser("freeze", help="validate registration and freeze code/input identity")
    freeze.add_argument("draft")
    freeze.add_argument("--output", required=True)
    check = sub.add_parser("check", help="verify immutable plan and current source/input identity")
    check.add_argument("plan")
    run = sub.add_parser("run", help="run only a registered candidate; IS by default")
    run.add_argument("plan")
    run.add_argument("--candidate", required=True)
    run.add_argument("--phase", choices=("is", "oos"), default="is")
    run.add_argument("--attempt", type=int, default=0)
    run.add_argument("--output-dir")
    run.add_argument("--ledger")
    run.add_argument("--semantic-log", default=str(ROOT / "outputs/factor_mine_semantic_log.jsonl"))
    run.add_argument("--no-plot", action="store_true")
    diagnose = sub.add_parser("diagnose", help="one frozen IS mechanism diagnostic; no admission or OOS")
    diagnose.add_argument("plan")
    diagnose.add_argument("--candidate", required=True)
    diagnose.add_argument("--output-dir")
    diagnose.add_argument("--ledger")
    diagnose.add_argument("--semantic-log", default=str(ROOT / "outputs/factor_mine_semantic_log.jsonl"))
    search = sub.add_parser("search-evidence", help="registered fixed-bank correction only")
    search.add_argument("plan")
    search.add_argument("--ledger")
    search.add_argument("--output", required=True)
    ledger_parser = sub.add_parser("ledger", help="inspect managed query records and counts")
    ledger_parser.add_argument("--ledger", default=str(ROOT / "outputs/factor_mine_research.sqlite"))
    ledger_parser.add_argument("--research-id", required=True)
    oracle = sub.add_parser("oracle", help="verify hand-computable raw-formula cases without labels")
    oracle.add_argument("factor")
    oracle.add_argument("cases")
    args = parser.parse_args(argv)
    try:
        from factor_common.research.plan import draft_plan, freeze_plan, verify_plan
        if args.command == "prepare":
            draft = draft_plan(args.candidates, args.reference, h5_path=args.h5,
                               research_id=args.research_id, batch_id=args.batch_id,
                               horizon=args.horizon, n_groups=args.groups)
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x") as handle:
                json.dump(draft, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            result = {"draft": str(target), "status": "requires_registration",
                      "next": "fill identities, ITER_NOTE, complete pool declaration and evidence plan; then freeze"}
        elif args.command == "freeze":
            result = freeze_plan(json.loads(Path(args.draft).read_text()), args.output)
        elif args.command == "check":
            plan = verify_plan(args.plan)
            result = {"plan_sha256": plan["sha256"], "status": "verified", "boundary": plan["boundary"]}
        elif args.command == "run":
            from factor_common.research.runner import run_candidate
            result = run_candidate(args.plan, args.candidate, output_dir=args.output_dir,
                ledger_path=args.ledger, semantic_log=args.semantic_log, phase=args.phase,
                attempt=args.attempt, plot=not args.no_plot)
        elif args.command == "diagnose":
            import logging
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
            from factor_common.research.runner import run_diagnostic
            result = run_diagnostic(args.plan, args.candidate, output_dir=args.output_dir,
                ledger_path=args.ledger, semantic_log=args.semantic_log)
        elif args.command == "search-evidence":
            from factor_common.research.runner import evaluate_search_bank
            result = evaluate_search_bank(args.plan, ledger_path=args.ledger, output_path=args.output)
        elif args.command == "oracle":
            from factor_common.research.semantics import evaluate_oracle
            result = evaluate_oracle(args.factor, args.cases)
        else:
            from factor_common.research.ledger import ResearchLedger
            ledger = ResearchLedger(args.ledger)
            result = {"counts": ledger.counts(args.research_id), "records": ledger.records(args.research_id),
                      "global_oos_limit": ledger.global_oos_limit(), "managed_oos_total": ledger.total_oos()}
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, AssertionError) as exc:
        print(f"Research query stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
