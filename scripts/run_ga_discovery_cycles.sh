#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_discovery_cycles.sh'
  echo '108 synthetic tasks: additive, simple path and pure interaction; null/medium/strong; 3 seeds.'
  echo 'Fixed, random, GA legacy and GA reserved cycles; same grammar, costs, single-candidate feedback cadence and Q3/Q4 gates.'
  echo 'No automatic market launch; runtime/input snapshots; 2026 excluded.'
  exit 0
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_repo"
export GA_DIAGNOSTIC_DESIGN="$ga_repo/Genetic_Algorithm/configs/discovery_cycles_experiment.json"
exec bash "$ga_repo/scripts/run_ga_diagnostics.sh" "$@"
