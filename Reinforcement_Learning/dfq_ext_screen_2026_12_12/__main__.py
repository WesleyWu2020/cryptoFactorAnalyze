"""``python -m Reinforcement_Learning.dfq_ext_screen_2026_12_12 <freeze|build|gates|screen>``.

The four subcommands are ordered on purpose and each refuses to run out of order:

``freeze``  writes the design and its digest before anything is read.
``build``   materialises the nine panels from 5m partitions; no label exists.
``gates``   coverage, grid, base integrity, static scan, cutoff comparison.
``screen``  the single label look; requires a passing ``gates.json`` and an
            unchanged freeze digest.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import common, gates, panels5m, screen

PANELS = "ext_features.h5"


def _inventory(directory: Path) -> dict:
    return {path.relative_to(directory).as_posix(): common.sha256_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"}


def _seal(directory: Path) -> None:
    (directory / "SHA256SUMS").write_text(
        "".join(f"{sha}  {name}\n" for name, sha in _inventory(directory).items()), encoding="utf-8")


def _require(directory: Path, name: str) -> dict:
    path = directory / name
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the earlier stage first")
    return common.load(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "gates", "screen", "stability"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=common.REGISTRATION["budget"]["workers"])
    args = parser.parse_args(argv)
    out = args.out.resolve()

    if args.stage == "freeze":
        if out.exists():
            raise SystemExit(f"{out} exists; the design is frozen once")
        out.mkdir(parents=True)
        digest = common.registration_digest()
        common.dump(out / "prereg.json", common.REGISTRATION)
        (out / "prereg.sha256").write_text(digest + "\n", encoding="utf-8")
        print(f"frozen {digest}")
        _seal(out)
        return 0

    if not (out / "prereg.sha256").is_file():
        raise SystemExit(f"missing {out/'prereg.sha256'}; run freeze first")

    if args.stage == "build":
        started = time.perf_counter()
        payload = panels5m.build(workers=args.workers)
        info = panels5m.save(payload, out / PANELS)
        report = {"panels": info, "cutoffs": panels5m.cutoff_report(payload["panels"], payload["truncated"]),
                  "elapsed_seconds": round(time.perf_counter() - started, 2),
                  "labels_read": 0}
        common.dump(out / "build.json", report)
        print(f"panels built {info['sha256'][:12]} in {report['elapsed_seconds']}s, "
              f"cutoffs clean={report['cutoffs']['clean']}")
        _seal(out)
        return 0 if report["cutoffs"]["clean"] else 1

    if args.stage == "gates":
        build = _require(out, "build.json")
        panels = panels5m.load(out / PANELS)
        report = {"base_integrity": gates.base_integrity(), "grid": gates.grid(),
                  "coverage": gates.coverage(panels), "static": gates.static(),
                  "cutoffs": build["cutoffs"]}
        report["passed"] = bool(report["base_integrity"]["passed"] and report["grid"]["passed"]
                                and report["coverage"]["passed"] and report["static"]["clean"]
                                and report["cutoffs"]["clean"])
        common.dump(out / "gates.json", report)
        print(f"gates passed={report['passed']} rebalances={report['grid']['rebalances']} "
              f"risk_scored={report['grid']['risk_scored_dates']}")
        _seal(out)
        return 0 if report["passed"] else 1

    gate = _require(out, "gates.json")
    if not gate.get("passed"):
        raise SystemExit("gates did not pass; the label is not spent")

    if args.stage == "stability":
        if not (out / "screen.json").is_file():
            raise SystemExit("run screen first; stability only explains an existing verdict")
        report = screen.stability(out, out / PANELS)
        common.dump(out / "stability.json", report)
        tail = report["tail_dependence"]
        print(f"worst={tail['worst_feature']} mean={tail['mean']:+.4f} "
              f"neg_days={tail['share_of_negative_days']:.1%}")
        for name, entry in report["segments"].items():
            cells = " ".join(f"{label}={entry[label]['mean']:+.3f}" for label, _, _ in screen.SEGMENTS)
            print(f"  {name:28s} {cells}")
        _seal(out)
        return 0

    result = screen.execute(out, out / PANELS)
    common.dump(out / "screen.json", result)
    print(f"round={result['decision']['round']} promoted={result['decision']['promoted']}")
    for name, row in result["decision"]["verdicts"].items():
        print(f"  {name:28s} {row['verdict']:14s} point={row['point']:+.4f} "
              f"simLB={row['simultaneous_lower_90']:+.4f} adjp={row['adjusted_p_one_sided']:.3f}")
    _seal(out)
    return 0 if result["decision"]["round"] == "PROMOTE" else 1


if __name__ == "__main__":
    sys.exit(main())
