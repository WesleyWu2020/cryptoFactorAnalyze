"""Run from the repository root; the sealed panel is reused on every later invocation."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if ROOT != Path.cwd():
    raise SystemExit("Run from the repository root")
sys.path.insert(0, str(ROOT))

from Reinforcement_Learning.eval_audit import run


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture-only", action="store_true")
    options = cli.parse_args()
    run(capture_only=options.capture_only)
