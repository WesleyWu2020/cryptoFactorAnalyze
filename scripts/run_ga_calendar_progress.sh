#!/usr/bin/env bash
# Five-quarter training, Q3 screening, one Q4 pooled test; paired feedback ablation.
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  cat <<'HELP'
Usage: bash scripts/run_ga_calendar_progress.sh
Frozen plan: 2024Q2 calibration; 2024Q3–2025Q2 scoring;
2025Q3 pass/reject screening; one pooled 2025Q4 independent test.
Market: fixed baselines, random, GA, and GA with legacy progress credit;
seeds 49/73/101; 512 new-search backtests per task, capped preparation separate.
All 10 searches freeze before later prices; no 2026 data or outer reuse of Q4.
Uses the existing runtime/input snapshot launcher. No launch occurs with --help.
Environment: GA_REPO, GA_H5, GA_RUN_DIR, GA_DIAGNOSTIC_DESIGN.
HELP
  exit 0
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_repo"
export GA_DIAGNOSTIC_DESIGN="${GA_DIAGNOSTIC_DESIGN:-$ga_repo/Genetic_Algorithm/configs/explicit_calendar_progress_experiment.json}"
exec bash "$ga_repo/scripts/run_ga_diagnostics.sh" "$@"
