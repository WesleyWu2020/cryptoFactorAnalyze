#!/usr/bin/env python3
"""Reproduce the inference diagnosis on sealed synthetic-account inputs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from Reinforcement_Learning import threshold_fix as fix


if __name__ == "__main__":
    panel = fix.load_sealed_panel()
    registered = fix.registration()
    fix.write("registration.json", registered)
    paths, summaries = fix.replay_all(panel)
    from Reinforcement_Learning.threshold_fix_report import finish

    finish(paths, summaries)
