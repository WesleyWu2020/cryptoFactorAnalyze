#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_cold_start_discovery.sh'
  echo '48 synthetic tasks: simple/pure interaction x null/strong x 3 new seeds x 4 arms.'
  echo 'Random, previous GA, scheduled continuation, continuation plus bounded pair discovery.'
  echo '512 new-search calls per arm; same grammar, cadence, costs and Q3/Q4 gates; no 2026 or market launch.'
  exit 0
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_repo"
export GA_DIAGNOSTIC_DESIGN="$ga_repo/Genetic_Algorithm/configs/cold_start_discovery_experiment.json"
exec bash "$ga_repo/scripts/run_ga_diagnostics.sh" "$@"
