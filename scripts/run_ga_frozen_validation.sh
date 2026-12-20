#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" && "$#" -eq 1 ]]; then
  echo 'Usage: GA_SOURCE_RUN=... GA_VALIDATION_RUN=... GA_EVIDENCE_HOLDOUTS=... bash scripts/run_ga_frozen_validation.sh'
  echo 'Preserves all searches, candidates and original artifacts. Runs revised calibration, then the frozen final test once.'
  exit 0
fi
[[ "$#" -eq 0 ]] || { echo 'Unknown argument; use --help.' >&2; exit 2; }
ga_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ga_python="$ga_repo/.venv/bin/python"
ga_source="${GA_SOURCE_RUN:?Set GA_SOURCE_RUN to the interrupted frozen market run}"
ga_output="${GA_VALIDATION_RUN:?Set GA_VALIDATION_RUN to a new sibling run}"
ga_holdouts="${GA_EVIDENCE_HOLDOUTS:?Set GA_EVIDENCE_HOLDOUTS to the passed synthetic holdout manifest}"
ga_session="${GA_VALIDATION_SESSION:-}"
cd "$ga_repo"
"$ga_python" -B - "$ga_repo" "$ga_source" "$ga_output" "$ga_holdouts" "$ga_session" <<'PY'
import hashlib, json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from Genetic_Algorithm.artifacts import write_artifact
repo, source, output, holdouts = [Path(v).resolve() for v in sys.argv[1:5]]
if output.exists():
    raise FileExistsError(output)
for original, suffix in [(repo/'Genetic_Algorithm/frozen_validation.py', '.driver.py'),
                         (repo/'Genetic_Algorithm/evidence.py', '.checker.py')]:
    target = Path(str(output)+suffix)
    before = original.read_bytes()
    with target.open('xb') as stream:
        stream.write(before)
    target.chmod(0o444)
    if hashlib.sha256(original.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
        raise ValueError('validation source changed while freezing')
metadata = dict(session=sys.argv[5], run_dir=str(output), source_run=str(source),
    status='running', started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
    kind='frozen_bank_validation', new_search_calls=0, uses_2026=False,
    holdouts=str(holdouts), driver=str(output)+'.driver.py', checker=str(output)+'.checker.py')
Path(str(output)+'.launch.json').write_text(json.dumps(metadata, indent=2)+'\n')
for pointer in ['/tmp/ga_frozen_validation_latest.json', '/tmp/ga_current_training_latest.json']:
    Path(pointer).write_text(json.dumps(metadata, indent=2)+'\n')
PY
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH
set +e
"$ga_python" -u -B "$ga_output.driver.py" --source-run "$ga_source" --output "$ga_output" \
  --checker "$ga_output.checker.py" --holdouts "$ga_holdouts" 2>&1 | tee "$ga_output.console.log"
ga_exit=$?
set -e
"$ga_python" -B - "$ga_output" "$ga_exit" <<'PY'
import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
output, code = Path(sys.argv[1]), int(sys.argv[2])
path=Path(str(output)+'.launch.json')
metadata=json.loads(path.read_text())
metadata.update(status='complete' if code==0 else 'failed', exit_code=code,
                finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
path.write_text(json.dumps(metadata,indent=2)+'\n')
Path(str(output)+'.exit_code').write_text(str(code)+'\n')
for name in ['/tmp/ga_frozen_validation_latest.json','/tmp/ga_current_training_latest.json']:
    pointer=Path(name)
    if pointer.exists() and json.loads(pointer.read_text()).get('run_dir')==str(output):
        pointer.write_text(json.dumps(metadata,indent=2)+'\n')
PY
exit "$ga_exit"
