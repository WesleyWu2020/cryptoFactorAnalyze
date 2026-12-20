"""Run the 50-factor breadth experiment on the frozen 2024-2026 panel.

The live checkout's ``factor_common`` no longer reproduces the frozen panel's
value-pipeline fingerprint, so the hash-matched historical stack is restored
into an isolated runtime inside the experiment directory.  The checkout itself
is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/portfolio/quarterly_sharpe_oos_20260701_20261002"


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_runtime(out: Path) -> Path:
    """Restore the historical ``factor_common`` and ``Genetic_Algorithm`` stack.

    The GP pool members import ``Genetic_Algorithm`` from the live checkout,
    whose ``export`` module now depends on the newer intraday layer.  Restoring
    both packages to their frozen hashes keeps factor semantics consistent with
    the panel that produced the baseline seven.  Run artefacts under
    ``Genetic_Algorithm/runs`` are never needed and are skipped.
    """
    experiment = json.loads((SOURCE / "experiment.json").read_text())
    runtime = out / "runtime"
    receipt = out / "runtime.json"
    if receipt.exists():
        recorded = json.loads(receipt.read_text())
        for path, expected in recorded["files"].items():
            if digest(path) != expected:
                raise ValueError(f"isolated runtime changed: {path}")
        return runtime
    if runtime.exists():
        raise ValueError("unregistered runtime directory already exists")
    packages = ("factor_common", "Genetic_Algorithm")
    for package in packages:
        shutil.copytree(ROOT / package, runtime / package,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs"))
    restored = []
    for name, expected in experiment["code_hashes"].items():
        live = Path(name)
        if not live.is_relative_to(ROOT):
            continue
        relative = live.relative_to(ROOT)
        if relative.parts[0] not in packages or "runs" in relative.parts:
            continue
        dest = runtime / relative
        if dest.is_file() and digest(dest) == expected:
            continue
        commits = subprocess.check_output(
            ["git", "log", "-300", "--format=%H", "--", str(relative)], cwd=ROOT, text=True).splitlines()
        for commit in commits:
            result = subprocess.run(["git", "show", f"{commit}:{relative}"],
                                    cwd=ROOT, capture_output=True)
            if result.returncode == 0 and hashlib.sha256(result.stdout).hexdigest() == expected:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(result.stdout)
                restored.append({"live_path": str(live), "runtime_path": str(dest),
                                 "commit": commit, "sha256": expected,
                                 "live_sha256": digest(live) if live.is_file() else None})
                break
        else:
            raise ValueError(f"cannot recover frozen source: {relative}")
    files = {str(path): digest(path) for path in sorted(runtime.rglob("*.py"))}
    receipt.write_text(json.dumps({"restored": restored, "files": files}, indent=2) + "\n")
    return runtime


def assert_active_runtime(runtime: Path) -> None:
    import factor_common.value_engine as engine
    if not Path(engine.__file__).resolve().is_relative_to(Path(runtime).resolve()):
        raise SystemExit(f"isolated runtime is not active: {engine.__file__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end", default="2026-10-02")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / "PLAN.md").is_file():
        raise ValueError("write PLAN.md before preparing the experiment")
    sys.path.insert(0, str(ROOT))
    runtime = prepare_runtime(out)
    sys.path.insert(0, str(runtime))
    assert_active_runtime(runtime)
    if args.inputs_only:
        from ML_factor_mining.breadth50_inputs import compute_pool
        compute_pool(out / "inputs", end=__import__("pandas").Timestamp(args.end))
        return
    from ML_factor_mining.breadth50_run import run
    run(out, end=args.end, limit=args.limit, smoke=args.smoke, force=args.force)


if __name__ == "__main__":
    main()
