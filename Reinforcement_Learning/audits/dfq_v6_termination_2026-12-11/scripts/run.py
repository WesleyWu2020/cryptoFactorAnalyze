from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from Reinforcement_Learning.advance_v2b_report import run  # noqa: E402

if __name__ == "__main__":
    run()
