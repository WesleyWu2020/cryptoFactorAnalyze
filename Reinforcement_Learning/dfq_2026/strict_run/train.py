"""Run registered training without a pre-freeze 2026 coverage query."""
import argparse
from pathlib import Path

from .. import protocol
from .training import train

DEFAULT_DATA = protocol.ROOT / "data" / "crypto_quant.h5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    receipt = protocol.load(args.run / "receipts" / "plan_freeze.json")
    if protocol.digest(args.config) != receipt["config_sha256"]:
        raise ValueError("training configuration does not match the registration receipt")
    train(protocol.load_config(args.config), args.data.resolve(), args.run.resolve())


if __name__ == "__main__":
    main()
