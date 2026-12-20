#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_state_calibration_expanded.sh'
  echo 'Frozen paired calibration: 60 null seeds + 10 medium seeds, each pending off/on (140 searches).'
  echo '512 new-search calls per task; identical Q3/Q4 gates; synthetic-only; no automatic market enablement.'
  exit 0
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_repo"
export GA_DIAGNOSTIC_DESIGN="$ga_repo/Genetic_Algorithm/configs/pending_state_expanded_experiment.json"
exec bash "$ga_repo/scripts/run_ga_diagnostics.sh" "$@"
