#!/usr/bin/env python
"""Merge placebo worlds run in parallel into one S3.4 null-calibration bank.

``placebo_gate_bank.py`` runs worlds sequentially inside a single output
directory. To shorten wall-clock time the 19 worlds can be split across
``--seed-base`` slices (separate part directories); this script renumbers the
world files, copies the budget-matched real record and recomputes the same
summary/``empirical_gate`` entries as the original script.

Usage:
    ./.venv/bin/python scripts/merge_placebo_bank.py \
        --real-dir outputs/placebo_bank_p4_pilot/partReal \
        --output-dir outputs/placebo_bank_p4_pilot \
        outputs/placebo_bank_p4_pilot/partA outputs/placebo_bank_p4_pilot/partB
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from Genetic_Algorithm.research_protocol import empirical_gate


def _world_files(directory: Path) -> list[Path]:
    worlds = directory / "worlds"
    if not worlds.is_dir():
        raise ValueError(f"missing worlds directory: {worlds}")
    return sorted(worlds.glob("null_*.json"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+")
    parser.add_argument("--real-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    worlds_dir = output / "worlds"
    if worlds_dir.exists():
        shutil.rmtree(worlds_dir)
    worlds_dir.mkdir(parents=True)

    records = []
    for part in args.parts:
        files = _world_files(Path(part))
        if not files:
            raise ValueError(f"no world files in {part}")
        for path in files:
            records.append(json.loads(path.read_text()))
    if not records:
        raise ValueError("no placebo worlds found")

    maxima = []
    for index, record in enumerate(records, start=1):
        record = {**record, "replicate": index}
        target = worlds_dir / f"null_{index:02d}.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        value = record.get("best_score")
        maxima.append(float(value) if value is not None and float(value) > 0 else None)

    real_path = Path(args.real_dir) / "real.json"
    summary = {
        "mode": "placebo",
        "repeats": len(maxima),
        "maxima": maxima,
        "positive_maxima": [value for value in maxima if value is not None],
        "lag_seeds": [record.get("lag_seed") for record in records],
    }
    if real_path.is_file():
        real = json.loads(real_path.read_text())
        shutil.copyfile(real_path, output / "real.json")
        summary["real"] = real
        observed = real.get("best_score")
        if observed is not None and observed > 0 and maxima:
            summary["real_best_score"] = float(observed)
            summary["empirical_gate_alpha_0.05"] = empirical_gate(
                float(observed), maxima, alpha=0.05, expected_repeats=len(maxima))
            summary["empirical_gate_alpha_0.10"] = empirical_gate(
                float(observed), maxima, alpha=0.10, expected_repeats=len(maxima))
    if len(maxima) != 19:
        summary["note"] = (
            f"{len(maxima)} placebo worlds; empirical_gate uses len(maxima) as "
            "expected_repeats, so alpha=0.05 is only reachable with 0 exceedances "
            "when at least 19 worlds are present"
        )
    (output / "bank.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
