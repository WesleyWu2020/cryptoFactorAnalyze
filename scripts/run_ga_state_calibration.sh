#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_state_calibration.sh'
  echo 'Synthetic-only state-profit calibration; 12 frozen controls, pending capacity 3.'
  echo 'No market search, no 2026, no automatic enablement. Uses independent runtime/input snapshots.'
  echo 'Environment: GA_REPO, GA_H5, GA_RUN_DIR.'
  exit 0
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_repo"
export GA_DIAGNOSTIC_DESIGN="$ga_repo/Genetic_Algorithm/configs/pending_state_calibration_experiment.json"
exec bash "$ga_repo/scripts/run_ga_diagnostics.sh" "$@"
