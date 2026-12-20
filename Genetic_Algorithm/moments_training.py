"""Training-only, frozen v5 moments search; no screening or final test."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json

import numpy as np

from factor_common.data_provider import DataProvider, INTRADAY_MOMENT_FIELDS
from .artifacts import read_verified_manifest, write_artifact
from .baseline_protocol import run_baseline_protocol
from .config import SearchConfig
from .evolution import search_terminals
from .runtime_snapshot import verify_runtime_snapshot
from .temporal import calibrate_state_risk


def run(h5, output):
    runtime_root = Path(__file__).resolve().parents[1]
    runtime = verify_runtime_snapshot(runtime_root)
    if runtime is None:
        raise ValueError("private runtime snapshot required")
    config = SearchConfig(**json.loads((runtime_root / "launch_config.json").read_text()))
    if (config.population != 36 or config.generations != 8 or config.seed != 49
            or config.search_strategy != "genetic" or config.search_backtest_budget != 512
            or config.search_evaluation_budget != 512
            or search_terminals(config) != set(INTRADAY_MOMENT_FIELDS)
            or config.research_stage_plan.scoring_end != "2025-06-30"):
        raise ValueError("training configuration differs from frozen scope")
    inputs = read_verified_manifest(Path(h5).resolve().parent / "snapshot.json")
    if inputs.get("training_only") is not True or inputs["last_loaded_stage_end"][:10] != "2025-06-30":
        raise ValueError("training-bounded inputs required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_artifact(output / "registration.json", {
        "purpose": "Explore three realized-moment measures and local daily operators as a hypothesis about volatility and discontinuous price variation; no claimed direction or validated alpha.",
        "baseline": "fixed single-terminal and rolling baselines within the same three features; GP_Factor reference library",
        "config": asdict(config), "runtime_sha256": runtime["sha256"], "inputs_sha256": inputs["sha256"],
        "search_backtest_limit": 512, "total_backtest_limit_including_preparation": 1024,
        "stop_after_training": True, "validation_outcomes_loaded": False, "uses_2026": False,
        "limitations": "one seed, no random search control, historically exposed training dates",
    }, immutable=True)
    (output / "status.txt").write_text("running\n")
    try:
        write_artifact(output / "progress.json", {"phase": "zero_label_cutoff_preflight"})
        full = DataProvider(h5, as_of="2024-08-02")
        cut = DataProvider(h5, as_of="2024-07-31")
        checks = {}
        for name in sorted(INTRADAY_MOMENT_FIELDS):
            a = full.get_single_data(name, start="2024-07-30", end="2024-08-02").loc[:"2024-07-31"]
            b = cut.get_single_data(name, start="2024-07-30", end="2024-08-02").reindex(index=a.index, columns=a.columns)
            if not a.isna().equals(b.isna()):
                raise ValueError(f"cutoff missing-mask mismatch: {name}")
            diff = (a - b).abs().to_numpy()
            finite = np.isfinite(diff)
            if not finite.any() or float(diff[finite].max()) > 1e-12:
                raise ValueError(f"cutoff mismatch or no finite values: {name}")
            checks[name] = {"finite_pairs": int(finite.sum()), "max_abs_diff": float(diff[finite].max()), "nan_masks_equal": True}
        write_artifact(output / "cutoff_preflight.json", {"checks": checks, "cutoff": "2024-07-31",
            "scope": "two prefix days, all available instruments; not PIT coverage or a return test"}, immutable=True)
        write_artifact(output / "progress.json", {"phase": "state_risk_calibration"})
        calibration = calibrate_state_risk(config)
        write_artifact(output / "state_risk_calibration.json", calibration, immutable=True)
        if calibration["status"] != "passed":
            raise ValueError("state risk calibration failed; search not started")
        summary_path = run_baseline_protocol(h5, output / "training", config,
            first_outer=config.research_stage_plan.independent_start,
            last_outer=config.research_stage_plan.independent_end,
            diagnostic_repeats=0, search_configs={"genetic_s49": config},
            record_training_telemetry=True, stop_after_training=True, total_backtest_limit=1024)
        summary = read_verified_manifest(summary_path)
        if summary["status"] != "training_complete" or summary["validation_outcomes_loaded"] is not False:
            raise ValueError("training-only boundary did not complete")
        write_artifact(output / "summary.json", {"status": "training_complete", "training_summary": str(summary_path),
            "training_summary_sha256": summary["sha256"], "validation_outcomes_loaded": False,
            "uses_2026": False, "automatic_export_or_admission": False}, immutable=True)
        (output / "status.txt").write_text("training_complete\n")
        write_artifact(output / "progress.json", {"phase": "training_complete"})
    except Exception as exc:
        write_artifact(output / "failure.json", {"type": type(exc).__name__, "error": str(exc)}, immutable=True)
        (output / "status.txt").write_text("failed\n")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run(args.h5, args.run_dir)
