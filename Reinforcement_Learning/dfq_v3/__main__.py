"""Command line entry point for DFQ v3.

Nothing is written outside the explicit ``--run`` / ``--out`` path, and the only
stage this CLI can score is the registered confirmation window (``validation``).
The test window (2026) has no subcommand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .. import runner as v1runner
from ..dfq_v2 import selection as v2selection
from ..dfq_v2 import variants
from . import acceptance, anchor_replay, prereg, schema

DEFAULT_DATA = v1runner.DEFAULT_DATA
CONFIGS = Path(__file__).resolve().parent / "configs"
REGISTERED_KEYS = ("weight_mode", "anchor_scale", "reward_mode", "window_copies", "completion_mask")


def load_variant(name: str) -> dict:
    path = Path(name) if str(name).endswith(".json") else CONFIGS / f"{name}.json"
    variant = variants.load(path)
    schema.verify(variant)
    if variant["reward_mode"] == "residual":
        if not variant.get("residual"):
            raise ValueError("a residual variant must register its residual block")
        if variant.get("residual_penalty") is None:
            raise ValueError("a residual variant must register residual_penalty")
    variant["_source"] = str(path)
    return variant


def cmd_cv(args) -> None:
    from .run3 import run_window

    variant = load_variant(args.variant)
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    v1runner.dump(run / "variant.json", variant)
    indexes = [int(x) for x in args.folds.split(",")] if args.folds else range(len(variant["folds"]))
    for index in indexes:
        fold = variant["folds"][index]
        out = run / "folds" / f"fold{index}" / "search"
        if (out / "window_result.json").exists():
            print(f"fold{index} already complete, skipping", flush=True)
            continue
        print(f"== fold{index} fit={fold['fit']} score={fold['score']}", flush=True)
        run_window(variant, Path(args.data).resolve(), tuple(fold["fit"]), tuple(fold["score"]),
                   out, workers=args.workers)
    summary_folds(run)


def summary_folds(run: Path) -> None:
    rows = []
    for index in range(8):
        path = run / "folds" / f"fold{index}" / "search" / "window_result.json"
        if not path.exists():
            continue
        rows.extend(v2selection.fold_table(json.loads(path.read_text()), index))
    if rows:
        pd.DataFrame(rows).to_csv(run / "folds" / "fold_scores.csv", index=False)


def cmd_fit(args) -> None:
    from .run3 import run_window

    variant = load_variant(args.variant)
    run = Path(args.run).resolve()
    out = run / "fit"
    if (out / "window_result.json").exists():
        raise SystemExit("fit window already complete")
    run.mkdir(parents=True, exist_ok=True)
    v1runner.dump(run / "variant.json", variant)
    run_window(variant, Path(args.data).resolve(), tuple(variant["stages"]["train"]), None,
               out, workers=args.workers)


def cmd_prereg(args) -> None:
    payload = prereg.write(Path(args.run).resolve() / "prereg.json")
    print(json.dumps(payload, indent=2))


def cmd_select(args) -> None:
    """Freeze the shared checkpoint from the 2024 folds, with the v3 gate attached."""
    run = Path(args.run).resolve()
    frame, windows = v2selection.load_folds(run)
    oof = v2selection.oof_matrix(frame)
    primary = v2selection.choose(oof, "dfq")
    step = int(primary["primary_step"])
    curve = primary["primary_curve"]
    random_curve = oof.loc["random"].mean(axis=0)
    gaps = {str(int(step_)): float(curve[str(int(step_))] - random_curve.loc[step_])
            for step_ in random_curve.index}
    gate = {**prereg.PREREG, "registered_utc": pd.Timestamp.utcnow().isoformat(),
            "frozen_variant": json.loads((run / "variant.json").read_text())["name"],
            "step": step, "oof_curve": curve}
    decision = {
        "rule": prereg.PREREG["selection_rule"], "step": step,
        "dfq_curve": curve, "random_curve": {str(int(s_)): float(v) for s_, v in random_curve.items()},
        "dfq_minus_random": gaps,
        "per_seed_step": primary["per_seed"], "seed_spread": primary["seed_spread"],
        "fold_windows": windows,
        "V1_observed": float(curve.get("4096", float("nan")) - curve.get("1024", float("nan"))),
        "frozen_utc": pd.Timestamp.utcnow().isoformat(),
        "validation_read_before_this_file": False,
    }
    v1runner.dump(run / "gate.json", gate)
    v1runner.dump(run / "selection.json", {"gate": gate, "decision": decision})
    print(json.dumps(decision, indent=2, ensure_ascii=False))


def cmd_evaluate(args) -> None:
    payload = acceptance.evaluate(Path(args.run).resolve(), Path(args.data).resolve(),
                                  args.stage, Path(args.out).resolve(),
                                  sealed=not args.no_seal)
    print(json.dumps(payload["headline"], indent=2, ensure_ascii=False))


def cmd_checkpoints(args) -> None:
    payload = anchor_replay.replay_archive(
        Path(args.source).resolve(), Path(args.out).resolve(),
        data=Path(args.data).resolve(),
        fit_window=tuple(args.fit_window.split(",")),
        score_window=tuple(args.score_window.split(",")),
        schemes=tuple(args.schemes.split(",")))
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))


def cmd_decide(args) -> None:
    run = Path(args.run).resolve()
    metrics = json.loads((run / "evaluation_2025" / "metrics.json").read_text())
    selection = json.loads((run / "selection.json").read_text())["decision"]
    oof = selection["dfq_curve"]
    verdict = prereg.decide(metrics["paired"], oof)
    v1runner.dump(run / "decision.json", verdict)
    print(json.dumps(verdict, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cv = sub.add_parser("cv", help="sequential 2024 folds for one variant")
    cv.add_argument("--variant", required=True)
    cv.add_argument("--run", required=True)
    cv.add_argument("--data", default=str(DEFAULT_DATA))
    cv.add_argument("--folds", default=None)
    cv.add_argument("--workers", type=int, default=2)

    fit = sub.add_parser("fit", help="full 2024 fit, never builds a scoring panel")
    fit.add_argument("--variant", required=True)
    fit.add_argument("--run", required=True)
    fit.add_argument("--data", default=str(DEFAULT_DATA))
    fit.add_argument("--workers", type=int, default=2)

    pre = sub.add_parser("prereg", help="write the pre-registration and its digest")
    pre.add_argument("--run", required=True)

    sel = sub.add_parser("select", help="freeze the shared checkpoint from the 2024 folds")
    sel.add_argument("--run", required=True)

    ev = sub.add_parser("evaluate", help="score the frozen ensembles on the confirmation window")
    ev.add_argument("--run", required=True)
    ev.add_argument("--stage", default="validation", choices=("validation",))
    ev.add_argument("--data", default=str(DEFAULT_DATA))
    ev.add_argument("--out", required=True)
    ev.add_argument("--no-seal", action="store_true")

    ck = sub.add_parser("checkpoints", help="40-checkpoint 2024-only anchored replay")
    ck.add_argument("--source", required=True)
    ck.add_argument("--out", required=True)
    ck.add_argument("--data", required=True)
    ck.add_argument("--fit-window", required=True, help="start,end")
    ck.add_argument("--score-window", required=True, help="start,end")
    ck.add_argument("--schemes", default="C,As,anchor_fit")

    dec = sub.add_parser("decide", help="apply the four registered checks")
    dec.add_argument("--run", required=True)

    args = parser.parse_args()
    {"cv": cmd_cv, "fit": cmd_fit, "prereg": cmd_prereg, "select": cmd_select,
     "evaluate": cmd_evaluate, "checkpoints": cmd_checkpoints, "decide": cmd_decide}[args.command](args)


if __name__ == "__main__":
    main()
