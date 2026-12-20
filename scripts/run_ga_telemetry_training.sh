#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_telemetry_training.sh'
  echo 'Frozen seed 42001: fixed preparation, random and GA; telemetry enabled; stop after training.'
  echo '128 search calls, 512 total calls per task including preparation; no Q3/Q4 validation.'
  echo 'Environment: GA_REPO, GA_H5, GA_RUN_DIR, GA_TELEMETRY_DESIGN, GA_TRAINING_MODULE.'
  exit 0
fi
[[ "$#" -eq 0 ]] || { echo 'Unknown argument; use --help.' >&2; exit 2; }
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ga_repo"
ga_python="$ga_repo/.venv/bin/python"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
ga_design="${GA_TELEMETRY_DESIGN:-$ga_repo/Genetic_Algorithm/configs/telemetry_training_pilot_20261031.json}"
ga_module="${GA_TRAINING_MODULE:-Genetic_Algorithm.telemetry_training_experiment}"
case "$ga_module" in
  Genetic_Algorithm.telemetry_training_experiment|Genetic_Algorithm.raw_account_training_experiment|Genetic_Algorithm.pressure_response_experiment) ;;
  *) echo 'Unsupported training module.' >&2; exit 2 ;;
esac
ga_run="${GA_RUN_DIR:-$ga_repo/Genetic_Algorithm/runs/gp_telemetry_training_$(date -u +%Y%m%dT%H%M%SZ)}"
ga_run=$("$ga_python" -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$ga_run")
[[ ! -e "$ga_run" && ! -e "$ga_run.runtime" && ! -e "$ga_run.inputs" ]] || {
  echo 'Run or snapshot already exists.' >&2; exit 2;
}
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" --destination "$ga_run.runtime" --config "$ga_design"
cd "$ga_run.runtime"
export PYTHONPATH="$ga_run.runtime" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ga_base=$("$ga_python" -B -c 'import importlib,sys; d,_,_=importlib.import_module(sys.argv[1]).load_design("launch_config.json"); print(d["base_config"])' "$ga_module")
"$ga_python" -B -m Genetic_Algorithm.source_snapshot --h5 "$ga_h5" --destination "$ga_run.inputs" \
  --config "$ga_run.runtime/Genetic_Algorithm/configs/$ga_base" --first-outer 2025-10-01 --last-outer 2025-12-31 --training-only
"$ga_python" -u -B -m "$ga_module" --h5 "$ga_run.inputs/crypto_quant.h5" \
  --design "$ga_run.runtime/launch_config.json" --run-dir "$ga_run" 2>&1 | tee "$ga_run.console.log"
