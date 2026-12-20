#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Usage: bash scripts/run_ga_factor_library.sh [--smoke]
Runs search -> validate -> freeze. Does not access the 2026 test stage.
Default: population 200, generations 20; --smoke: population 8, generations 2.
Overrides: GA_REPO, GA_H5, GA_RUN_DIR, GA_ARCHIVE, GA_SEED, GA_CONFIG,
           GA_POPULATION, GA_GENERATIONS, GA_STABILITY_TOP_K.
GA_ARCHIVE optionally points to a verified training_candidates.json library.
HELP
  exit 0
fi
ga_smoke=0
if [[ "${1:-}" == "--smoke" && "$#" -eq 1 ]]; then
  ga_smoke=1
elif [[ "$#" -ne 0 ]]; then
  printf 'Unknown arguments; use --help.\n' >&2
  exit 2
fi

ga_repo="${GA_REPO:-/Users/dmiwu/work/PythonProject/cryptoFactorAnalyze}"
cd "$ga_repo"
ga_python="$ga_repo/.venv/bin/python"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
ga_run="${GA_RUN_DIR:-$ga_repo/Genetic_Algorithm/runs/factor_library_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
ga_artifacts="$ga_run/artifacts"
[[ -x "$ga_python" && -f "$ga_h5" ]] || { printf 'Missing Python runtime or H5 data.\n' >&2; exit 2; }
if [[ -e "$ga_run" ]]; then
  printf 'Run directory already exists: %s\n' "$ga_run" >&2
  exit 2
fi
mkdir -p "$(dirname "$ga_run")"
mkdir "$ga_run"
: > "$ga_run/run.log"
ga_run_stage() {
  "$@" 2>&1 | tee -a "$ga_run/run.log"
}
trap 'ga_exit=$?; if [[ "$ga_exit" -ne 0 ]]; then printf "failed (exit %s)\n" "$ga_exit" > "$ga_run/status.txt"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'running\n' > "$ga_run/status.txt"

ga_run_stage "$ga_python" -B - "$ga_smoke" "$ga_run/input_config.json" <<'PY'
import json, os, sys
from pathlib import Path
from Genetic_Algorithm.config import SearchConfig
config = json.loads(Path(os.environ.get('GA_CONFIG', 'Genetic_Algorithm/configs/daily_5groups_robust_library.json')).read_text())
if sys.argv[1] == '1':
    config.update(population=8, generations=2, training_parameter_stability_top_k=2)
for env, field in [('GA_SEED', 'seed'), ('GA_POPULATION', 'population'),
                   ('GA_GENERATIONS', 'generations'), ('GA_STABILITY_TOP_K', 'training_parameter_stability_top_k')]:
    if env in os.environ:
        config[field] = int(os.environ[env])
SearchConfig(**config)
Path(sys.argv[2]).write_text(json.dumps(config, indent=2) + '\n')
print(f"population={config['population']}, generations={config['generations']}, seed={config['seed']}")
print(f"robust_net_objective={config.get('robust_net_objective', False)}, parameter_plateau_fitness={config.get('parameter_plateau_fitness', False)}, adaptive_variation={config.get('adaptive_variation', False)}")
PY

ga_search_args=(--config "$ga_run/input_config.json" --h5 "$ga_h5" --run-dir "$ga_artifacts"
                --progress "$ga_run/progress.json")
if [[ -n "${GA_ARCHIVE:-}" ]]; then
  ga_search_args+=(--archive "$GA_ARCHIVE")
fi
printf 'Run directory: %s\n' "$ga_run"
ga_run_stage "$ga_python" -u -B -m Genetic_Algorithm search "${ga_search_args[@]}"
ga_run_stage "$ga_python" -u -B -m Genetic_Algorithm validate --run-dir "$ga_artifacts" --h5 "$ga_h5"
ga_run_stage "$ga_python" -u -B -m Genetic_Algorithm freeze --run-dir "$ga_artifacts"
printf 'complete\n' > "$ga_run/status.txt"
printf 'Completed. Validation: %s/validation.json\n' "$ga_artifacts"
