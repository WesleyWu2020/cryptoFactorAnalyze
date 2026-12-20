#!/usr/bin/env bash
# Historical search-procedure audit. Never loads the 2026 test stage.
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Usage: bash scripts/run_ga_chronological.sh [--smoke]
Default: two outer quarters (2025 Q3-Q4), population 200, generations 20.
Current config: four search quarters -> untouched promotion quarter -> screen -> outer.
Minute features use versioned activity semantics and available-observation operators.
--smoke: one outer quarter (2025 Q3), population 8, generations 2.
Overrides: GA_REPO, GA_CONFIG, GA_H5, GA_RUN_DIR, GA_SEED,
           GA_POPULATION, GA_GENERATIONS, GA_STABILITY_TOP_K,
           GA_FIRST_OUTER_START, GA_LAST_OUTER_END.
Results are historical diagnostics, not an unseen holdout or factor admission.
Before training: create verified read-only code/config/library copies in
<run-dir>.runtime and input copies in <run-dir>.inputs. Run from the frozen code.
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
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ga_repo"
ga_python="$ga_repo/.venv/bin/python"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
ga_run="${GA_RUN_DIR:-$ga_repo/Genetic_Algorithm/runs/chronological_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
ga_base="${GA_CONFIG:-$ga_repo/Genetic_Algorithm/configs/daily_5m_chronological_3d_library.json}"
ga_first="${GA_FIRST_OUTER_START:-2025-07-01}"
ga_last="${GA_LAST_OUTER_END:-2025-12-31}"
if [[ "$ga_smoke" -eq 1 ]]; then
  ga_last="${GA_LAST_OUTER_END:-2025-09-30}"
fi
[[ -x "$ga_python" && -f "$ga_h5" ]] || { printf 'Missing Python runtime or H5 data.\n' >&2; exit 2; }
[[ ! -e "$ga_run" ]] || { printf 'Run directory already exists: %s\n' "$ga_run" >&2; exit 2; }
mkdir -p "$(dirname "$ga_run")"
# Resolve caller paths before changing cwd to the frozen runtime. No shared
# repository paths may be used for imports by the new Python processes.
ga_paths=$("$ga_python" -B - "$ga_run" "$ga_h5" "$ga_base" <<'PY'
import sys
from pathlib import Path
for value in sys.argv[1:]:
    print(Path(value).resolve())
PY
)
ga_run=$(printf '%s\n' "$ga_paths" | sed -n '1p')
ga_h5=$(printf '%s\n' "$ga_paths" | sed -n '2p')
ga_base=$(printf '%s\n' "$ga_paths" | sed -n '3p')
ga_runtime="$ga_run.runtime"
printf 'Creating private runtime snapshot: %s\n' "$ga_runtime"
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" \
  --destination "$ga_runtime" --config "$ga_base"
cd "$ga_runtime"
export PYTHONPATH="$ga_runtime"
export PYTHONDONTWRITEBYTECODE=1
ga_base="$ga_runtime/launch_config.json"
ga_config="$ga_runtime/resolved_config.json"
"$ga_python" -B - "$ga_base" "$ga_config" "$ga_smoke" <<'PY'
import json, os, sys
from pathlib import Path
from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm import walk_forward
from Genetic_Algorithm.incremental import reference_library_snapshot
assert Path(walk_forward.__file__).resolve().is_relative_to(Path.cwd())
cfg = json.loads(Path(sys.argv[1]).read_text())
if sys.argv[3] == '1':
    cfg.update(population=8, generations=2, training_parameter_stability_top_k=2)
for env, key in [('GA_SEED', 'seed'), ('GA_POPULATION', 'population'),
                 ('GA_GENERATIONS', 'generations'), ('GA_STABILITY_TOP_K', 'training_parameter_stability_top_k')]:
    if env in os.environ:
        cfg[key] = int(os.environ[env])
resolved = SearchConfig(**cfg)
if not resolved.chronological_search:
    raise ValueError('launcher requires chronological_search=true')
reference_library_snapshot(resolved)
Path(sys.argv[2]).write_text(json.dumps(cfg, indent=2) + '\n')
Path(sys.argv[2]).chmod(0o444)
print(f"Runtime root: {Path.cwd()}")
print(f"population={resolved.population}, generations={resolved.generations}, seed={resolved.seed}, "
      f"promotion={resolved.chronological_promotion}, intraday_version={resolved.intraday_aggregation_version}")
PY
ga_snapshot="$ga_run.inputs"
printf 'Creating private input snapshot: %s\n' "$ga_snapshot"
"$ga_python" -B -m Genetic_Algorithm.source_snapshot --h5 "$ga_h5" \
  --destination "$ga_snapshot" --config "$ga_config" \
  --first-outer "$ga_first" --last-outer "$ga_last"
# macOS /tmp is an alias of /private/tmp. Use the same canonical root as the
# verified snapshot inventory, without relaxing any source-integrity guard.
ga_h5=$("$ga_python" -B - "$ga_snapshot/crypto_quant.h5" <<'PY'
import sys
from pathlib import Path
print(Path(sys.argv[1]).resolve())
PY
)
printf 'Run: %s\nOuter dates: %s through %s\n' "$ga_run" "$ga_first" "$ga_last"
"$ga_python" -u -m Genetic_Algorithm walk-forward --config "$ga_config" \
  --h5 "$ga_h5" --run-dir "$ga_run" \
  --first-test-start "$ga_first" --last-test-end "$ga_last" 2>&1 | tee "$ga_run.console.log"
