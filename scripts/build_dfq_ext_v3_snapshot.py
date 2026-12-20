"""Build the sealed ext_v3 DFQ snapshot (existing ext panels + external daily fields).

Usage:
    ./.venv/bin/python scripts/build_dfq_ext_v3_snapshot.py \
        --out outputs/dfq_ext_v3_2026_12_20/market_snapshot_ext_v3.h5

The snapshot copies the base tables filtered to ``<= 2025-12-31`` and stores
every panel under ``/ext_features/<name>``. All source data are local; no
network access is performed and no 2026 row enters the file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.mining import external_panels as ep  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "outputs/dfq_ext_v3_2026_12_20/market_snapshot_ext_v3.h5")
    parser.add_argument("--base", type=Path, default=ep.DATA)
    parser.add_argument("--source", type=Path, default=ep.EXTERNAL_SOURCE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sealed-end", default=str(ep.SEALED_END.date()),
                        help="last calendar day allowed into the sealed snapshot")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    manifest = ep.build_snapshot(args.out, base=args.base, source=args.source,
                                 sealed_end=args.sealed_end, workers=args.workers,
                                 overwrite=args.overwrite)
    print(json.dumps({"path": manifest["path"], "features": len(manifest["features"]),
                      "rows": manifest["rows"], "sha256": manifest["sha256"],
                      "seconds": round(time.perf_counter() - started, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
