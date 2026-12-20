#!/usr/bin/env bash
set -euo pipefail
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ga_python="$ga_repo/.venv/bin/python"
ga_run="${GA_RUN_DIR:?Set GA_RUN_DIR to a new absolute run directory}"
ga_config="$ga_repo/Genetic_Algorithm/configs/realized_moments_training_36x8.json"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
[[ ! -e "$ga_run" && ! -e "$ga_run.runtime" && ! -e "$ga_run.inputs" ]] || { echo 'Run or snapshot exists' >&2; exit 2; }
cd "$ga_repo"
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" --destination "$ga_run.runtime" --config "$ga_config"
cd "$ga_run.runtime"
export PYTHONPATH="$ga_run.runtime" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$ga_python" -B -m Genetic_Algorithm.source_snapshot --h5 "$ga_h5" --destination "$ga_run.inputs" \
  --config "$ga_run.runtime/launch_config.json" --first-outer 2025-10-01 --last-outer 2025-12-31 --training-only
"$ga_python" -u -B -m Genetic_Algorithm.moments_training --h5 "$ga_run.inputs/crypto_quant.h5" --run-dir "$ga_run"
