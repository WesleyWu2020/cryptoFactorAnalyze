"""Run from the repository root using ./.venv/bin/python -B."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if Path.cwd() != ROOT:
    raise SystemExit("Run from the repository root")
sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.dfq_v6_diagnose import run
from report import render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Render from the four completed JSON exhibits")
    if not parser.parse_args().report_only:
        run()
    render()
