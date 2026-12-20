"""CLI: ``python -m Reinforcement_Learning.recheck5m {all,evaluate,audit,verify}``."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import audit, common, data5m, evaluate, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recheck5m")
    parser.add_argument("command", choices=("all", "evaluate", "audit", "verify", "panel"))
    parser.add_argument("--panel", type=Path, default=None,
                        help="use an existing panel parquet instead of rebuilding")
    args = parser.parse_args(argv)

    panel_path = args.panel
    if panel_path is None and args.command != "panel":
        panel_path = common.RICH_PANEL
        if not panel_path.is_file():
            panel = data5m.build_panel()
            panel_path.parent.mkdir(parents=True, exist_ok=True)
            panel.to_parquet(panel_path)
            print(f"panel -> {panel_path} ({len(panel)} rows)")

    if args.command == "panel":
        panel = data5m.build_panel()
        target = common.RICH_PANEL
        target.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(target)
        print(f"panel -> {target} ({len(panel)} rows)")
        return 0
    if args.command in ("evaluate", "all"):
        evaluate.execute(panel_path=panel_path)
        print("evaluate done")
    if args.command in ("audit", "all"):
        audit.execute(panel_path=panel_path)
        print("audit done")
    if args.command in ("verify", "all"):
        verify.execute(panel_path=panel_path)
        print("verify done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
