import argparse
from pathlib import Path

from . import protocol as p


def main():
    parser = argparse.ArgumentParser(description="DFQ development-only pilot")
    parser.add_argument("stage", choices=("audit", "syntax", "panels", "mechanism", "ranking"))
    parser.add_argument("--out", type=Path, default=p.OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    p.freeze(args.out)
    ext = args.out / "ext_train_development.h5"
    if args.stage == "audit":
        from . import baseline
        p.dump(args.out / "baseline_archive.json", baseline.archived())
    elif args.stage == "syntax":
        from . import syntax
        print(syntax.run(args.out), flush=True)
    elif args.stage == "panels":
        from . import panels
        print(panels.build(args.out, workers=args.workers), flush=True)
    else:
        import json
        coverage = json.loads((args.out / "coverage_cutoff.json").read_text())
        if coverage["snapshot_sha256"] != p.sha256_file(ext) or any(
                row["mask_mismatch"] or row["max_abs_diff"] > p.TOLERANCE
                for rows in coverage["cutoffs"].values() for row in rows.values()):
            raise RuntimeError("a passing matching feature cutoff report is required")
        if args.stage == "mechanism":
            from . import mechanism
            print(mechanism.run(args.out, ext), flush=True)
        else:
            from . import ranking
            print(ranking.run(args.out, ext), flush=True)


if __name__ == "__main__":
    main()
