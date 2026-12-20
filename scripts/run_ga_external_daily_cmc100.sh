#!/usr/bin/env bash
# Formal annual GA run on the CMC100 research H5 and external daily fields.
# Pipeline: search (2024 train) -> validate (2025) -> freeze -> test (2026).
set -euo pipefail

ga_repo="${GA_REPO:-/Users/dmiwu/work/PythonProject/cryptoFactorAnalyze}"
ga_python="${GA_PYTHON:-$ga_repo/.venv/bin/python}"
ga_config="${GA_CONFIG:-$ga_repo/Genetic_Algorithm/configs/external_daily_cmc100_repaired_deep_library.json}"
ga_h5_src="${GA_H5:-$ga_repo/data/crypto_quant_cmc100_research.h5}"
ga_ext_src="${GA_EXT_DIR:-$ga_repo/data/external_daily_cmc100_repaired}"
ga_run="${GA_RUN_DIR:?Set GA_RUN_DIR to a new absolute run directory}"
ga_session="${GA_SESSION:-ga_external_daily}"

[[ -x "$ga_python" && -f "$ga_h5_src" && -d "$ga_ext_src" ]] || {
  echo "Missing python, h5 source or external daily directory" >&2; exit 2;
}
[[ ! -e "$ga_run" && ! -e "$ga_run.runtime" && ! -e "$ga_run.inputs" ]] || {
  echo "Run, runtime or input snapshot already exists: $ga_run" >&2; exit 2;
}
mkdir -p "$(dirname "$ga_run")"
ga_runtime="$ga_run.runtime"
ga_inputs="$ga_run.inputs"
ga_artifacts="$ga_run/artifacts"
ga_log="$ga_run/console.log"

cd "$ga_repo"
"$ga_python" -B -m Genetic_Algorithm.runtime_snapshot --source-root "$ga_repo" \
  --destination "$ga_runtime" --config "$ga_config"

mkdir "$ga_inputs"
cp "$ga_h5_src" "$ga_inputs/crypto_quant.h5"
mkdir "$ga_inputs/external_daily_cmc100"
cp "$ga_ext_src"/*.parquet "$ga_inputs/external_daily_cmc100/"
cp "$ga_ext_src"/_manifest.json "$ga_inputs/external_daily_cmc100/" 2>/dev/null || true
chmod 444 "$ga_inputs/crypto_quant.h5" "$ga_inputs/external_daily_cmc100/"*
"$ga_python" -B - "$ga_repo" "$ga_h5_src" "$ga_ext_src" "$ga_inputs" <<'PY'
import hashlib, json, sys
from pathlib import Path
repo, h5_src, ext_src, inputs = (Path(value).resolve() for value in sys.argv[1:5])
files = []
for target in sorted([inputs / "crypto_quant.h5", *sorted((inputs / "external_daily_cmc100").glob("*"))]):
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if target.name == "crypto_quant.h5":
        source = h5_src
        relative = "crypto_quant.h5"
    else:
        source = ext_src / target.name
        relative = f"external_daily_cmc100/{target.name}"
    files.append({"source": str(source), "path": relative,
                  "size": target.stat().st_size, "sha256": digest})
document = {
    "kind": "annual_private_input_snapshot",
    "source_h5": str(h5_src), "source_external_daily": str(ext_src),
    "h5": "crypto_quant.h5", "external_daily_dir": "external_daily_cmc100",
    "files": files,
    "policy": "independent read-only copies; no hard links; sha256 verified",
}
manifest = inputs / "snapshot.json"
manifest.write_text(json.dumps(document, indent=2) + "\n")
manifest.chmod(0o444)
print(f"Input snapshot ready: {inputs} ({len(files)} files)", flush=True)
PY

mkdir -p "$ga_run"
: > "$ga_log"
printf 'running\n' > "$ga_run/status.txt"

record_pointer() {
  "$ga_python" -B - "$ga_repo" "$ga_run" "$ga_runtime" "$ga_inputs" "$ga_config" "$ga_session" "$ga_log" "$1" <<'PY'
import datetime, json, sys
from pathlib import Path
repo, run, runtime, inputs, config, session, log, status = sys.argv[1:9]
Path("/tmp/ga_current_training_latest.json").write_text(json.dumps({
    "session": session, "run_dir": run, "runtime": runtime, "inputs": inputs,
    "config": config, "log": log, "status": status,
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
}
record_pointer "running"

ga_stage() {
  local name="$1"; shift
  echo "=== stage $name started $(date -u +%FT%TZ) ===" | tee -a "$ga_log"
  set +e
  "$ga_python" -u -B -m Genetic_Algorithm "$@" 2>&1 | tee -a "$ga_log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "=== stage $name exit $rc $(date -u +%FT%TZ) ===" | tee -a "$ga_log"
  if [[ $rc -ne 0 ]]; then
    printf 'failed:%s:%s\n' "$name" "$rc" > "$ga_run/status.txt"
    echo "$rc" > "$ga_run/exit_code"
    record_pointer "failed:$name"
    exit "$rc"
  fi
  return 0
}

cd "$ga_runtime"
export PYTHONPATH="$ga_runtime" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

ga_stage search search --config "$ga_runtime/launch_config.json" --h5 "$ga_inputs/crypto_quant.h5" \
  --run-dir "$ga_artifacts" --progress "$ga_run/progress.json"
ga_stage validate validate --run-dir "$ga_artifacts" --h5 "$ga_inputs/crypto_quant.h5"
ga_stage freeze freeze --run-dir "$ga_artifacts"
if [[ -f "$ga_artifacts/frozen.json" ]]; then
  ga_stage test test --manifest "$ga_artifacts/frozen.json" --h5 "$ga_inputs/crypto_quant.h5"
fi

printf 'complete\n' > "$ga_run/status.txt"
echo "0" > "$ga_run/exit_code"
record_pointer "complete"
echo "Completed. Artifacts: $ga_artifacts" | tee -a "$ga_log"
