"""Run the opt-in generalization-first DFQ experiments."""
import argparse
from pathlib import Path

from Reinforcement_Learning import runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fixed", "negative", "search", "report", "expanded"))
    parser.add_argument("--out", type=Path,
                        default=Path("Reinforcement_Learning/runs/dfq_generalization_2026_12_13"))
    parser.add_argument("--latest-only", action="store_true",
                        help="Run only the registered 2025Q3 fixed-candidate fold")
    parser.add_argument("--skip-accounts", action="store_true")
    parser.add_argument("--skip-negative", action="store_true")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--mechanism-steps", type=int, default=None)
    parser.add_argument("--search-out", type=Path,
                        default=Path("Reinforcement_Learning/runs/dfq_generalization_search_final_2026_12_13"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fixed":
        from .audit import run_fixed
        folds = (("2025-06-30", "2025-07-01", "2025-09-30"),) if args.latest_only else None
        result = run_fixed(args.out, folds=folds, latest_accounts=not args.skip_accounts,
                           negative_control=not args.skip_negative)
        print(result, flush=True)
    elif args.stage == "negative":
        from .audit import run_negative
        print(run_negative(args.out), flush=True)
    elif args.stage == "search":
        from .search_smoke import run
        print(run(args.out, steps=args.steps, mechanism_steps=args.mechanism_steps), flush=True)
    elif args.stage == "expanded":
        from .expanded import run
        print(run(args.out), flush=True)
    else:
        from .audit import finalize
        finalize(args.out, args.search_out)
    fingerprints = {str(path.relative_to(args.out)): runner.digest(path)
                    for path in sorted(args.out.rglob("*")) if path.is_file()
                    and path.name not in ("source_fingerprints.json",)}
    runner.dump(args.out / "source_fingerprints.json", fingerprints)


if __name__ == "__main__":
    main()
