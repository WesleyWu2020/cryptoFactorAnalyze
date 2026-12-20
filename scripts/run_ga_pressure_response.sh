#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_pressure_response.sh'
  echo 'Frozen five-member pressure/response bank; seed 42001; no GA breeding.'
  echo '64 search calls / 256 including preparation; stop after training, no Q3/Q4/2026.'
  echo 'Creates independent read-only runtime/input snapshots. Environment: GA_RUN_DIR, GA_H5, GA_REPO.'
  exit 0
fi
ga_study_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_TRAINING_MODULE=Genetic_Algorithm.pressure_response_experiment
export GA_TELEMETRY_DESIGN="$ga_study_repo/Genetic_Algorithm/configs/pressure_response_study_20261101.json"
export GA_RUN_DIR="${GA_RUN_DIR:-$ga_study_repo/Genetic_Algorithm/runs/gp_pressure_response_$(date -u +%Y%m%dT%H%M%SZ)}"
exec bash "$ga_study_repo/scripts/run_ga_telemetry_training.sh" "$@"
