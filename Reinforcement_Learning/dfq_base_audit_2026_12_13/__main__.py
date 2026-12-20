"""Stage-free entry point: ``freeze`` -> ``build`` -> ``stats``.

Each stage writes one artifact and re-seals the run directory. ``freeze`` refuses to
run twice, and every later stage refuses to run if the registration digest moved.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import anatomy, build, common, ic, stats


def _seal(out: Path) -> None:
    files = {path.relative_to(out).as_posix(): common.sha256_file(path)
             for path in sorted(out.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"}
    (out / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in files.items()),
                                    encoding="utf-8")


def _require(out: Path, name: str) -> dict:
    path = out / name
    if not path.is_file():
        raise SystemExit(f"missing {name}; run the earlier stage first")
    return common.pre.load(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "ic", "stats"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nulls", type=int, default=len(common.NULL_SEEDS),
                        help="Number of matched-donor nulls. Declared as 2 in the freeze; "
                             "any other value is written to an amendment first.")
    parser.add_argument("--amendment", choices=("a1",), default=None)
    args = parser.parse_args(argv)
    out = args.out.resolve()

    if args.stage == "freeze":
        if out.exists():
            raise SystemExit(f"{out} exists; the design is frozen once")
        out.mkdir(parents=True)
        digest = common.registration_digest()
        common.dump(out / "prereg.json", common.REGISTRATION)
        (out / "prereg.sha256").write_text(digest + "\n", encoding="utf-8")
        common.dump(out / "inputs.json", common.data_fingerprint())
        members = common.base_members()
        common.dump(out / "members.json", {
            "members": members,
            "effective_weights": common.effective_weights(members),
            "digest": common.pre.base_digest(members),
        })
        print(f"frozen {digest}")
        _seal(out)
        return 0

    if not (out / "prereg.sha256").is_file():
        raise SystemExit("run freeze first")
    frozen = (out / "prereg.sha256").read_text(encoding="utf-8").strip()
    if common.registration_digest() != frozen:
        raise SystemExit("freeze digest mismatch: the design moved after freezing")

    members = common.base_members()

    if args.stage == "build":
        if args.amendment == "a1":
            amendment = {**common.AMENDMENT_A1, "supersedes_digest": frozen,
                         "written_before": "any label read for this stage"}
            common.dump(out / "amendment_a1.json", amendment)
            print(f"amendment a1: {amendment['change']}")
        seeds = tuple(range(1, args.nulls + 1))
        stage = common.stage(with_labels=False)
        score_map = build.scores(stage, members, seeds)
        report = build.execute(stage, score_map,
                               [f"null_{seed}" for seed in seeds])
        report["nulls_registered"] = len(common.NULL_SEEDS)
        report["nulls_run"] = args.nulls
        report["amended"] = args.amendment
        name = "build.json" if args.nulls == len(common.NULL_SEEDS) else "build_extended.json"
        report["inputs"] = common.data_fingerprint()
        frame = report.pop("_frame")
        frame.index.name = "date"
        frame.to_parquet(out / ("ledger_returns.parquet" if name == "build.json"
                                else "ledger_returns_extended.parquet"))

        single = {member_name: score_map[f"member_{member_name}"]
                  for member_name in common.MEMBERS}
        panel = anatomy.report(stage, members, single, score_map["base"])
        common.dump(out / "anatomy.json", panel)

        report["anatomy_anchor"] = panel["dominant_member"]
        common.dump(out / name, report)
        print(f"accounts={len(report['accounts'])} days={report['common_days']} "
              f"clean={report['reconcile_clean']} null={report['null_mean_bp_per_day']:+.2f}")
        for name, row in report["accounts"].items():
            print(f"  {name:22s} {row['mean_bp_per_day']:+7.2f} se={row['block_se_bp_per_day']:5.2f} "
                  f"turn={row['turnover_per_day']:.3f} "
                  f"2024={row['by_half']['2024']['mean_bp_per_day']:+7.2f} "
                  f"2025={row['by_half']['2025']['mean_bp_per_day']:+7.2f}")
        _seal(out)
        return 0

    if args.stage == "ic":
        stage = common.stage(with_labels=True)
        score_map = build.scores(stage, members)
        report = ic.execute(stage, score_map)
        common.dump(out / "ic.json", report)
        for name, row in report["arms"].items():
            print(f"  {name:22s} RankIC={row['mean_rank_ic']:+.4f} se={row['se']:.4f} "
                  f"t={row['t']:+.2f} stable={row['sign_stable']}")
        _seal(out)
        return 0

    report = _require(out, "build_extended.json" if (out / "build_extended.json").is_file()
                      else "build.json")
    anatomy_panel = _require(out, "anatomy.json")
    ic_panel = _require(out, "ic.json")
    decision = stats.decide(report, ic_panel, anatomy_panel)
    decision["registration_digest"] = frozen
    decision["budget"] = common.REGISTRATION["budget"]
    common.dump(out / "decision.json", decision)
    print(f"verdict={decision['verdict']}")
    print(f"  {decision['reason']}")
    _seal(out)
    return 0 if decision["verdict"] != "PRECISION_INSUFFICIENT" else 1


if __name__ == "__main__":
    sys.exit(main())
