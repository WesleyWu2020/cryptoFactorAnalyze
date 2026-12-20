"""Run the preregistered matched-budget search comparison."""
import argparse
from pathlib import Path

from .compare import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("Reinforcement_Learning/runs/dfq_search_compare_2026_12_15"))
    args = parser.parse_args()
    print(run(args.out), flush=True)


if __name__ == "__main__":
    main()
