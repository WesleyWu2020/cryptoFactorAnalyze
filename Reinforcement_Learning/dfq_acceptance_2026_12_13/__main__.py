"""``freeze`` -> ``exposure`` -> ``preflight`` -> ``rewrite``, then (later) ``band``.

The first four stages are label-free and leave 2026 untouched. ``band`` is the only
stage that consumes the confirmation window, and it must be pointed at an explicit
arm list; nothing is evaluated by default.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_base_audit_2026_12_13 import build as base_build

from . import band, common, exposure, preflight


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


def _vol20d(stage) -> pd.DataFrame:
    """The single control the new rule is demonstrated on: the cheapest volatility sort."""
    formula = "Neg(CsZ(Rank(TsStd(ret1, 20))))"
    return stage.evaluator(common.grammar().parse_formula(formula)).where(stage.eligible)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "exposure", "preflight", "rewrite",
                                          "persistence", "validate"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out.resolve()

    if args.stage == "freeze":
        if out.exists():
            raise SystemExit(f"{out} exists; the design is frozen once")
        out.mkdir(parents=True)
        digest = common.registration_digest()
        common.dump(out / "prereg.json", common.REGISTRATION)
        (out / "prereg.sha256").write_text(digest + "\n", encoding="utf-8")
        end = common.data_end()
        common.dump(out / "window.json", {
            "start": common.OOS[0], "end": end.date().isoformat(),
            "rule": "pinned at freeze; later stages must not re-read the live snapshot",
            "snapshot_bytes": int(common.pre.DATA.stat().st_size),
            "snapshot_sha256": common.sha256_file(common.pre.DATA),
        })
        print(f"frozen {digest} | window {common.OOS[0]}..{end.date()}")
        _seal(out)
        return 0

    if not (out / "prereg.sha256").is_file():
        raise SystemExit("run freeze first")
    frozen = (out / "prereg.sha256").read_text(encoding="utf-8").strip()
    if common.registration_digest() != frozen:
        raise SystemExit("freeze digest mismatch: the design moved after freezing")

    if args.stage == "exposure":
        report = exposure.build()
        common.dump(out / "exposure.json", report)
        print("as of", report["as_of_kline"], "| window", report["confirmation_window"])
        for name, row in report["months"].items():
            print(f"  {name}: panel reads={row['reads_panel_data']} "
                  f"reported numbers={row['has_a_reported_number']}")
        print("clean for arms:", report["conclusion"]["clean_for_arms"],
              "| clean for base:", report["conclusion"]["clean_for_base"])
        _seal(out)
        return 0

    if args.stage == "preflight":
        report = preflight.execute(common.resolved_window(out))
        common.dump(out / "preflight.json", report)
        grid = report["grid"]
        print(f"window {report['window']} | rebalances {grid['rebalances']} "
              f"({grid['first']}..{grid['last']}) | last mature {grid['last_mature_signal']}")
        print(f"projected band sd {report['power']['band_sd_projected_here']:.2f} bp/day "
              f"-> implied 95th percentile {report['power']['implied_95th_percentile_bp_per_day']:.2f}")
        _seal(out)
        return 0

    if args.stage == "persistence":
        from . import persistence
        report = persistence.build()
        common.dump(out / "band_persistence.json", report)
        print(f"verdict {report['verdict']} | year corr "
              f"{report['year_correlation_of_null_means']:+.2f} | noise share "
              f"{report['noise_share_estimate']}")
        print(f"  projected 2026 band sd {report['projection']['projected_band_sd_for_2026']:.2f} "
              f"-> bar {report['projection']['implied_bar_bp_per_day']:.2f} bp/day")
        _seal(out)
        return 0

    if args.stage == "rewrite":
        report = {"labels_read": 0, "entries": common.REWRITES,
                  "rule": common.RULE, "economic_anchor": common.ECONOMIC_ANCHOR,
                  "open": [row["id"] for row in common.REWRITES if row["status"] == "open"],
                  "closed": [row["id"] for row in common.REWRITES if row["status"] == "closed"]}
        common.dump(out / "rewrite.json", report)
        for row in common.REWRITES:
            print(f"  {row['id']} [{row['status']:6s}] {row['where']}")
        _seal(out)
        return 0

    # ``validate`` re-measures on the development window, where every number is already
    # spent, purely to show the estimator produces the same answer as its unit tests.
    panels = {"vol20d": None}
    dev = ("2024-02-01", "2025-12-31")
    stage = common.stage_of(dev, with_labels=False)
    panels["vol20d"] = _vol20d(stage)
    report = band.evaluate(stage, panels, dev)
    report["role"] = ("estimator validation on an already-spent window; this is not a "
                      "confirmation and not a new candidate")
    report["development_window"] = list(dev)
    common.dump(out / "validate_development.json", report)
    row = report["arms"]["vol20d"]
    print(f"vol20d on {dev}: net {row['net_bp_per_day']:+.2f} bp/day, "
          f"band {row['band']['mean_bp_per_day']:+.2f} +- {row['band']['sd_bp_per_day']:.2f} "
          f"(range {row['band']['min_bp_per_day']:+.2f}..{row['band']['max_bp_per_day']:+.2f})")
    print(f"  z {row['z']:+.2f} | beats {row['beats_of_k'][0]}/{row['beats_of_k'][1]} | "
          f"halves {[v['arm_above_band_median'] for v in row['by_half'].values()]} | "
          f"accepted {row['accepted']}")
    _seal(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
