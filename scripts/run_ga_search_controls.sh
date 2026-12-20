#!/usr/bin/env bash
# Mechanism templates, valid-account comparisons and time/state selection, no 2026.
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Usage: bash scripts/run_ga_search_controls.sh [--smoke]
Formal defaults: daily/intraday/mixed, population 24, generation ceiling 16, seed 49;
Valid comparison accounts, two bounded context mechanisms and time/state selection.
Legal-edit mutation, predeclared temporal interactions and bounded exploration niches.
Dual-ledger incremental Pareto selection and bounded effective-offspring protection.
Parameter-platform parent selection; opportunity priority stays within a Pareto front.
Failure-directed legal edits, fresh-formula filtering and measured training feedback.
Real training backtest cap 512/search; base-fitness safety cap 512/search.
Feedback batches of 8 within each generation, with 24 calls reserved for completion.
Role-preserving local edits; mechanism-changing edits use a bounded discovery quota.
Fresh-edit parent selection; failed proposals leave short batches without random refill.
Admission checks precede bounded incremental learning and niche probes.
Exploration parameter target 96/search; completion can borrow up to 25% of the real budget.
Fixed simple structures receive complete training checks before evolution.
Frozen candidates face joint promotion-account evidence (999 block bootstraps).
Past-only feature placebos are optional diagnostics (default 0), not admission gates.
Outer quarters: 2025 Q3-Q4. 3-day net ledger; GP_Factor correlation limit 0.6.
--smoke: population 2, one generation, Q3 only; no admissions.
Overrides: GA_REPO, GA_CONFIG, GA_H5, GA_RUN_DIR, GA_SEED, GA_POPULATION,
GA_GENERATIONS, GA_STABILITY_TOP_K, GA_NULL_REPEATS, GA_NULL_SEED,
GA_FIRST_OUTER_START, GA_LAST_OUTER_END, GA_EVALUATION_BUDGET (base-fitness safety cap),
GA_BACKTEST_BUDGET, GA_FEEDBACK_BATCH_SIZE, GA_FEEDBACK_RESERVE.
Legacy control config still requires >=19.
All arms/placebos have the same configured budget; actual evaluations are recorded.
Private code/library/config and input snapshots are created before evaluation.
HELP
  exit 0
fi
ga_smoke=0
if [[ "${1:-}" == "--smoke" && "$#" -eq 1 ]]; then
  ga_smoke=1
elif [[ "$#" -ne 0 ]]; then
  printf 'Unknown argument; use --help.\n' >&2; exit 2
fi
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ga_repo"
ga_python="$ga_repo/.venv/bin/python"
ga_config="${GA_CONFIG:-$ga_repo/Genetic_Algorithm/configs/mechanism_temporal_3d_library.json}"
ga_h5="${GA_H5:-$ga_repo/data/crypto_quant.h5}"
ga_run="${GA_RUN_DIR:-$ga_repo/Genetic_Algorithm/runs/search_controls_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
ga_first="${GA_FIRST_OUTER_START:-2025-07-01}"
ga_last="${GA_LAST_OUTER_END:-2025-12-31}"
ga_repeats="${GA_NULL_REPEATS:-}"
ga_null_seed="${GA_NULL_SEED:-1049}"
if [[ "$ga_smoke" -eq 1 ]]; then
  ga_last="${GA_LAST_OUTER_END:-2025-09-30}"
fi
ga_paths=$("$ga_python" -B - "$ga_run" "$ga_h5" "$ga_config" <<'PY'
from pathlib import Path
import sys
for p in sys.argv[1:]: print(Path(p).resolve())
PY
)
ga_run=$(printf '%s\n' "$ga_paths" | sed -n '1p')
ga_h5=$(printf '%s\n' "$ga_paths" | sed -n '2p')
ga_config=$(printf '%s\n' "$ga_paths" | sed -n '3p')
[[ ! -e "$ga_run" ]] || { printf 'Run already exists: %s\n' "$ga_run" >&2; exit 2; }
ga_runtime="$ga_run.runtime"
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" \
  --destination "$ga_runtime" --config "$ga_config"
cd "$ga_runtime"
export PYTHONPATH="$ga_runtime"
export PYTHONDONTWRITEBYTECODE=1
ga_config="$ga_runtime/resolved_config.json"
"$ga_python" -B - "$ga_config" "$ga_smoke" <<'PY'
import json, os, sys
from pathlib import Path
from Genetic_Algorithm.config import SearchConfig
from Genetic_Algorithm.research_protocol import arm_configs
from Genetic_Algorithm.incremental import reference_library_snapshot
cfg=json.loads(Path('launch_config.json').read_text())
if sys.argv[2]=='1': cfg.update(population=2,generations=1,training_parameter_stability_top_k=1)
for env,key in [('GA_SEED','seed'),('GA_POPULATION','population'),('GA_GENERATIONS','generations'),
                ('GA_STABILITY_TOP_K','training_parameter_stability_top_k'),
                ('GA_EVALUATION_BUDGET','search_evaluation_budget'),
                ('GA_BACKTEST_BUDGET','search_backtest_budget'),
                ('GA_FEEDBACK_BATCH_SIZE','feedback_batch_size'),
                ('GA_FEEDBACK_RESERVE','feedback_completion_reserve')]:
    if env in os.environ: cfg[key]=int(os.environ[env])
c=SearchConfig(**cfg)
arm_configs(c)
reference_library_snapshot(c)
if c.hold_days!=3 or c.reference_factor!='GP_Factor' or c.return_correlation_limit!=.6:
    raise ValueError('Expected 3-day GP_Factor novelty control at 0.6')
Path(sys.argv[1]).write_text(json.dumps(cfg,indent=2)+'\n')
Path(sys.argv[1]).chmod(0o444)
print(f'controls population={c.population}, generations={c.generations}, seed={c.seed}',flush=True)
print(f'robust exploration={c.exploration_robust_selection}, diagnostic variation={c.diagnostic_variation}, '
      f'base budget={c.search_evaluation_budget}, extra parameter budget={c.exploration_parameter_backtest_budget}',flush=True)
print(f'incremental feedback={c.incremental_variation_feedback}, local edits={c.mechanism_local_variation}, '
      f'total training backtest budget={c.search_backtest_budget}',flush=True)
print(f'feedback batch={c.feedback_batch_size}, completion reserve={c.feedback_completion_reserve}, '
      f'semantic local edits={c.semantic_local_variation}, discovery fraction={c.mechanism_discovery_fraction}',flush=True)
print(f'fresh edit parent selection={c.fresh_edit_parent_selection}, '
      f'decision value parameter checks={c.decision_value_parameter_checks}, '
      f'learning hard budget fraction={c.parameter_learning_fraction}',flush=True)
PY
if [[ -z "$ga_repeats" ]]; then
  ga_repeats=$("$ga_python" -B - "$ga_config" "$ga_smoke" <<'PY'
import json,sys
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text())
print(0 if cfg.get('baseline_guided_search') else (1 if sys.argv[2]=='1' else 19))
PY
)
fi
ga_snapshot="$ga_run.inputs"
"$ga_python" -B -m Genetic_Algorithm.source_snapshot --h5 "$ga_h5" \
  --destination "$ga_snapshot" --config "$ga_config" \
  --first-outer "$ga_first" --last-outer "$ga_last"
set -- --h5 "$ga_snapshot/crypto_quant.h5" --config "$ga_config" --run-dir "$ga_run" \
  --first-outer "$ga_first" --last-outer "$ga_last" --repeats "$ga_repeats" --null-seed "$ga_null_seed" \
  --ablations "$ga_runtime/Genetic_Algorithm/configs/feature_search_ablations.json"
# Bash 3.2 treats an empty array as unset under nounset. Positional arguments
# always contain the required options, including in formal mode.
if [[ "$ga_smoke" -eq 1 ]]; then set -- "$@" --smoke; fi
"$ga_python" -u -m Genetic_Algorithm.research_protocol "$@" 2>&1 | tee "$ga_run.console.log"
