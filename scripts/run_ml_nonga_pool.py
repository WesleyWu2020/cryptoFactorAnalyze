"""Run the non-GA increment pool test on the isolated frozen runtime.

``PLAN.md`` must exist in the output directory first: the selection rule is
pre-registered, not discovered.  The live checkout's ``factor_common`` no longer
reproduces the frozen panel's value-pipeline fingerprint, so the hash-matched
historical stack is restored into ``<output>/runtime``; the checkout itself is
never modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / "PLAN.md").is_file():
        raise ValueError("write PLAN.md before running the experiment")
    sys.path.insert(0, str(ROOT))
    from run_ml_breadth50 import assert_active_runtime, prepare_runtime
    runtime = prepare_runtime(out)
    sys.path.insert(0, str(runtime))
    assert_active_runtime(runtime)
    from ML_factor_mining.nonga_pool_run import run
    run(out, force=args.force)


if __name__ == "__main__":
    main()
