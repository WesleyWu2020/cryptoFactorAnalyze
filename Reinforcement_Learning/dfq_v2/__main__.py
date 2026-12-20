"""Command line entry point for the DFQ v2 ablations.

Everything is written under an explicit ``--run`` directory. Nothing is shared
with, or written into, the archived v1 runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .. import runner as v1runner
from . import variants, windows

DEFAULT_DATA = v1runner.DEFAULT_DATA
CONFIGS = Path(__file__).resolve().parent / "configs"


def _variant(name: str) -> dict:
    path = Path(name) if str(name).endswith(".json") else CONFIGS / f"{name}.json"
    variant = variants.load(path)
    variants.verify(variant)
    variant["_source"] = str(path)
    return variant


def _fold_target(run: Path, variant: dict, index: int) -> Path:
    return run / "folds" / f"fold{index}" / "search"


def cmd_cv(args) -> None:
    from .run import run_window

    variant = _variant(args.variant)
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    v1runner.dump(run / "variant.json", variant)
    v1runner.dump(run / "windows.json", windows.describe(variant))
    indexes = [int(x) for x in args.folds.split(",")] if args.folds else range(len(variant["folds"]))
    for index in indexes:
        fold = variant["folds"][index]
        out = _fold_target(run, variant, index)
        if (out / "window_result.json").exists():
            print(f"fold{index} already complete, skipping", flush=True)
            continue
        print(f"== fold{index} fit={fold['fit']} score={fold['score']}", flush=True)
        run_window(variant, Path(args.data).resolve(), tuple(fold["fit"]), tuple(fold["score"]),
                   out, workers=args.workers)
    summary_folds(run)


def summary_folds(run: Path) -> None:
    from .selection import fold_table

    rows = []
    for index in range(8):
        path = run / "folds" / f"fold{index}" / "search" / "window_result.json"
        if not path.exists():
            continue
        rows.extend(fold_table(json.loads(path.read_text()), index))
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(run / "folds" / "fold_scores.csv", index=False)


def cmd_fit(args) -> None:
    from .run import run_window

    variant = _variant(args.variant)
    run = Path(args.run).resolve()
    out = run / "fit"
    if (out / "window_result.json").exists():
        raise SystemExit("fit window already complete")
    run.mkdir(parents=True, exist_ok=True)
    v1runner.dump(run / "variant.json", variant)
    v1runner.dump(run / "windows.json", windows.describe(variant))
    train = tuple(variant["stages"]["train"])
    run_window(variant, Path(args.data).resolve(), train, None, out, workers=args.workers)


def cmd_select(args) -> None:
    from .selection import freeze_selection

    run = Path(args.run).resolve()
    payload = freeze_selection(run)
    print(json.dumps(payload["decision"], ensure_ascii=False, indent=2))


def cmd_evaluate(args) -> None:
    from .acceptance import evaluate

    run = Path(args.run).resolve()
    data = Path(args.data).resolve()
    payload = evaluate(run, data, args.stage, Path(args.out).resolve(),
                       sealed=not args.no_seal)
    print(json.dumps(payload["headline"], ensure_ascii=False, indent=2))


def cmd_replay(args) -> None:
    from .replay_run import archive_replay, control_paired_delta

    source = Path(args.source).resolve()
    out = Path(args.out).resolve()
    if (source / "market_snapshot.h5").exists():
        payload = archive_replay(source, out)
        print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    else:
        rows = []
        for fold in [int(x) for x in (args.folds or "1,2").split(",")]:
            rows.extend(control_paired_delta(source, out, fold)["rows"])
        print(json.dumps(rows, ensure_ascii=False, indent=2))


def cmd_report(args) -> None:
    from .report import write

    print(write(Path(args.run).resolve()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cv = sub.add_parser("cv", help="run the sequential 2024 folds for one variant")
    cv.add_argument("--variant", required=True)
    cv.add_argument("--run", required=True)
    cv.add_argument("--data", default=str(DEFAULT_DATA))
    cv.add_argument("--folds", default=None, help="comma separated fold indexes to run")
    cv.add_argument("--workers", type=int, default=2)

    fit = sub.add_parser("fit", help="fit one variant on the full 2024 window")
    fit.add_argument("--variant", required=True)
    fit.add_argument("--run", required=True)
    fit.add_argument("--data", default=str(DEFAULT_DATA))
    fit.add_argument("--workers", type=int, default=2)

    select = sub.add_parser("select", help="freeze the selection rule from the 2024 folds")
    select.add_argument("--run", required=True)

    evaluate = sub.add_parser("evaluate", help="score the frozen ensembles on one sealed stage")
    evaluate.add_argument("--run", required=True)
    evaluate.add_argument("--stage", required=True, choices=("validation", "test"))
    evaluate.add_argument("--data", default=str(DEFAULT_DATA))
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--no-seal", action="store_true")

    replay = sub.add_parser("weight-replay", help="replay archived candidates under several weight schemes")
    replay.add_argument("--source", required=True)
    replay.add_argument("--out", required=True)
    replay.add_argument("--data", default=str(DEFAULT_DATA))
    replay.add_argument("--folds", default=None)

    report = sub.add_parser("report")
    report.add_argument("--run", required=True)

    args = parser.parse_args()
    {"cv": cmd_cv, "fit": cmd_fit, "select": cmd_select, "evaluate": cmd_evaluate,
     "weight-replay": cmd_replay, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
