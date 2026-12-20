#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_raw_account_training.sh'
  echo 'Fresh off/on processes; fixed baselines, random and GA seed 42001 in each mode.'
  echo 'Training only, search cap 128 and total cap 512 per task; no Q3/Q4 or 2026 evaluation.'
  echo 'Environment: GA_REPO, GA_H5, GA_RUN_DIR, GA_TELEMETRY_DESIGN.'
  exit 0
fi
ga_entry_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_entry_repo"
export GA_TELEMETRY_DESIGN="${GA_TELEMETRY_DESIGN:-$ga_entry_repo/Genetic_Algorithm/configs/raw_account_training_20261101.json}"
export GA_TRAINING_MODULE=Genetic_Algorithm.raw_account_training_experiment
exec bash "$ga_entry_repo/scripts/run_ga_telemetry_training.sh" "$@"
