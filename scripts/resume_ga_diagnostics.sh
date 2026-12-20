#!/usr/bin/env bash
set -euo pipefail
[[ "$#" -ge 1 ]] || { printf 'Usage: bash scripts/resume_ga_diagnostics.sh RUN_DIR [--verify-only | --recovery-dir PATH]\n' >&2; exit 2; }
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ga_run=$("$ga_repo/.venv/bin/python" -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1")
shift
cd "$ga_run.runtime"
export PYTHONPATH="$ga_run.runtime" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$ga_repo/.venv/bin/python" -u -B "$ga_repo/scripts/resume_ga_diagnostics.py" --run-dir "$ga_run" "$@"
