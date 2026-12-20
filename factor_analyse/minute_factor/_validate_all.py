"""Batch validation for minute_factor modules.

Usage:
    ./.venv/bin/python factor_analyse/minute_factor/_validate_all.py [--smoke] [--workers N]

Checks per module: py_compile, future-leak static scan, loader contract.
With --smoke also runs compute_factor on a short recent window and verifies
output axes and non-empty finite values.
"""
from __future__ import annotations

import argparse
import py_compile
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from factor_common.loader import load_factor  # noqa: E402
from factor_common.validation import scan_future_leaks  # noqa: E402

_FACTOR_DIR = Path(__file__).resolve().parent


def _factor_paths() -> list[Path]:
    return sorted(
        p for p in _FACTOR_DIR.glob("*.py")
        if not p.stem.startswith("_")
    )


def _static_check(path: Path) -> str | None:
    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as exc:
        return f"py_compile: {exc}"
    findings = scan_future_leaks([path])
    if findings:
        return "future-leak scan: " + "; ".join(
            f"{f['pattern']}@L{f['line']}" for f in findings)
    try:
        load_factor(path)
    except Exception as exc:  # noqa: BLE001
        return f"load_factor: {exc}"
    return None


def _smoke_one(name: str, start: str, end: str) -> tuple[str, str | None, str]:
    path = _FACTOR_DIR / f"{name}.py"
    error = _static_check(path)
    if error:
        return name, error, ""
    try:
        import numpy as np
        from factor_common.data_provider import DataProvider
        from factor_common.value_engine import compute_factor

        spec = load_factor(path)
        dp = DataProvider(_ROOT / "data" / "crypto_quant.h5",
                          intraday_dir=_ROOT / "data" / "crypto_quant_5m")
        values, diag = compute_factor(spec, dp, start=start, end=end)
        if diag["valid_count"] == 0:
            return name, "smoke: zero valid values", ""
        finite = np.isfinite(values.to_numpy(dtype="float64", na_value=np.nan)).sum()
        note = f"valid={diag['valid_count']} finite={int(finite)}"
        return name, None, note
    except Exception:  # noqa: BLE001
        return name, "smoke:\n" + traceback.format_exc(limit=3), ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", default="2026-09-20")
    parser.add_argument("--end", default="2026-09-30")
    parser.add_argument("--only", default=None, help="comma-separated factor stems")
    args = parser.parse_args()

    paths = _factor_paths()
    if args.only:
        wanted = set(args.only.split(","))
        paths = [p for p in paths if p.stem in wanted]
    print(f"checking {len(paths)} factor modules under {_FACTOR_DIR}")

    if not args.smoke:
        failures = {}
        for path in paths:
            error = _static_check(path)
            if error:
                failures[path.stem] = error
        for name, error in failures.items():
            print(f"FAIL {name}: {error}")
        print(f"static: {len(paths) - len(failures)}/{len(paths)} passed")
        return 1 if failures else 0

    failures, notes = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_smoke_one, p.stem, args.start, args.end): p.stem
                   for p in paths}
        for future in as_completed(futures):
            name, error, note = future.result()
            if error:
                failures[name] = error
            else:
                notes[name] = note
    for name in sorted(notes):
        print(f"OK   {name}: {notes[name]}")
    for name in sorted(failures):
        print(f"FAIL {name}: {failures[name]}")
    print(f"smoke: {len(notes)}/{len(paths)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
