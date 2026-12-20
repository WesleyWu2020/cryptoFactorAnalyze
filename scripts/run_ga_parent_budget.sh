#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_parent_budget.sh'
  echo '10 frozen market tasks: fixed bank plus random / legacy-parent GA / route-aware-parent GA x 3 fresh seeds.'
  echo 'The two GA arms differ only in main-parent budget eligibility; same features, pair budget, costs, calendar and final gates.'
  echo '512 new-search calls each, preparation separate; 2026 excluded; no automatic export/admission.'
  exit 0
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_repo"
export GA_MARKET_DESIGN="$ga_repo/Genetic_Algorithm/configs/parent_budget_market_pilot_experiment.json"
exec bash "$ga_repo/scripts/run_ga_market_discovery_pilot.sh" "$@"
