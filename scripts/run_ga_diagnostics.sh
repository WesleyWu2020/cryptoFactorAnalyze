#!/usr/bin/env bash
# Freeze one shared runtime/input snapshot for the complete predeclared suite.
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  cat <<'HELP'
Usage: bash scripts/run_ga_diagnostics.sh
Runs the predeclared synthetic controls and historical search tasks.
Market: mixed daily/5m-aggregated grammar; fixed baselines plus random/genetic;
seeds 49/73/101; actual training backtest caps 512/1024; 2025 Q3/Q4 folds.
Synthetic: daily-feature boundary, built-in daily reference, 4 fixed strengths.
One pooled real promotion bank per fold across all methods/seeds/budgets.
Frozen costs, 3-day execution and GP_Factor novelty .6.
GA_DIAGNOSTIC_DESIGN can select the paired parameter-evidence qualification ablation.
route_account_ablation.json compares existing rules, route-aware feedback, then
complete baselines/shared preparation accounts with separate exploration budgets.
2026 is excluded. Generation ceiling 128; base safety cap 4096.
Environment: GA_REPO, GA_H5, GA_RUN_DIR, GA_DIAGNOSTIC_DESIGN.
HELP
  exit 0
fi
[[ "$#" -eq 0 ]] || { printf 'Unknown argument; use --help.\n' >&2; exit 2; }
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ga_repo"
ga_python="$ga_repo/.venv/bin/python"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
ga_design="${GA_DIAGNOSTIC_DESIGN:-$ga_repo/Genetic_Algorithm/configs/search_diagnostic_experiment.json}"
ga_run="${GA_RUN_DIR:-$ga_repo/Genetic_Algorithm/runs/gp_diagnostics_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
ga_run=$("$ga_python" -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$ga_run")
[[ ! -e "$ga_run" && ! -e "$ga_run.runtime" && ! -e "$ga_run.inputs" ]] || {
  printf 'Diagnostic run or snapshot already exists: %s\n' "$ga_run" >&2; exit 2;
}
ga_runtime="$ga_run.runtime"
ga_inputs="$ga_run.inputs"
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" \
  --destination "$ga_runtime" --config "$ga_design"
cd "$ga_runtime"
export PYTHONPATH="$ga_runtime"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ga_plan=$("$ga_python" -B - "$ga_runtime/launch_config.json" <<'PY'
import sys
from Genetic_Algorithm.diagnostic_experiment import load_design, comparison_configs
from Genetic_Algorithm.walk_forward import configured_research_folds
design, base = load_design(sys.argv[1])
configs = comparison_configs(base, design)
folds = configured_research_folds(base, design['first_outer'], design['last_outer'])
print(design['base_config'])
print(design['first_outer'])
print(design['last_outer'])
print(f"Frozen diagnostic suite: {0 if design.get('synthetic_only') else len(configs)*len(folds)} market searches; "
      f"seeds={design['seeds']}, backtest budgets={design['backtest_budgets']}", file=sys.stderr, flush=True)
PY
)
ga_base=$(printf '%s\n' "$ga_plan" | sed -n '1p')
ga_first=$(printf '%s\n' "$ga_plan" | sed -n '2p')
ga_last=$(printf '%s\n' "$ga_plan" | sed -n '3p')
"$ga_python" -B -m Genetic_Algorithm.source_snapshot --h5 "$ga_h5" \
  --destination "$ga_inputs" --config "$ga_runtime/Genetic_Algorithm/configs/$ga_base" \
  --first-outer "$ga_first" --last-outer "$ga_last"
"$ga_python" -u -B -m Genetic_Algorithm.diagnostic_experiment \
  --h5 "$ga_inputs/crypto_quant.h5" --design "$ga_runtime/launch_config.json" \
  --run-dir "$ga_run" 2>&1 | tee "$ga_run.console.log"
