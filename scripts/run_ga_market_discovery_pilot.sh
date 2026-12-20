#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: bash scripts/run_ga_market_discovery_pilot.sh'
  echo 'Frozen market pilot: one fixed bank plus random / continuation GA / pair-discovery GA x seeds 31001/31002/31003.'
  echo '512 new-search calls per search; preparation capped separately; all 10 tasks freeze before pooled Q3/Q4 gates.'
  echo '5-minute features aggregated daily; 3-day execution; GP_Factor return correlation .6; 2026 excluded.'
  echo 'Environment: GA_REPO, GA_H5, GA_RUN_DIR. No automatic factor export or library admission.'
  exit 0
fi
[[ "$#" -eq 0 ]] || { printf 'Unknown argument; use --help.\n' >&2; exit 2; }
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ga_repo"
ga_python="$ga_repo/.venv/bin/python"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
ga_design="${GA_MARKET_DESIGN:-$ga_repo/Genetic_Algorithm/configs/cold_start_market_pilot_experiment.json}"
ga_run="${GA_RUN_DIR:-$ga_repo/Genetic_Algorithm/runs/gp_market_discovery_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
ga_run=$("$ga_python" -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$ga_run")
[[ ! -e "$ga_run" && ! -e "$ga_run.runtime" && ! -e "$ga_run.inputs" ]] || {
  printf 'Market run or snapshot already exists: %s\n' "$ga_run" >&2; exit 2;
}
ga_runtime="$ga_run.runtime"
ga_inputs="$ga_run.inputs"
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" \
  --destination "$ga_runtime" --config "$ga_design"
cd "$ga_runtime"
export PYTHONPATH="$ga_runtime"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ga_base=$("$ga_python" -B - "$ga_runtime/launch_config.json" <<'PY'
import sys
from Genetic_Algorithm.market_discovery_experiment import load_design
design, base, configs, audit = load_design(sys.argv[1])
print(design['base_config'])
print(f"Frozen market pilot: {len(configs)} tasks; seeds={design['seeds']}; 512 new-search calls; prior audit={audit['sha256']}", file=sys.stderr, flush=True)
PY
)
"$ga_python" -B -m Genetic_Algorithm.source_snapshot --h5 "$ga_h5" \
  --destination "$ga_inputs" --config "$ga_runtime/Genetic_Algorithm/configs/$ga_base" \
  --first-outer 2025-10-01 --last-outer 2025-12-31
"$ga_python" -u -B -m Genetic_Algorithm.market_discovery_experiment \
  --h5 "$ga_inputs/crypto_quant.h5" --design "$ga_runtime/launch_config.json" \
  --run-dir "$ga_run" 2>&1 | tee "$ga_run.console.log"
