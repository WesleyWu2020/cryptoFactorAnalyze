"""Entry point. Every command reads archived ledgers only; none opens a market label.

    ./.venv/bin/python -m Reinforcement_Learning.candspace_fix_2026_12_10 reproduce
    ./.venv/bin/python -m Reinforcement_Learning.candspace_fix_2026_12_10 correct
    ./.venv/bin/python -m Reinforcement_Learning.candspace_fix_2026_12_10 mechanism
    ./.venv/bin/python -m Reinforcement_Learning.candspace_fix_2026_12_10 scorer
    ./.venv/bin/python -m Reinforcement_Learning.candspace_fix_2026_12_10 power
    ./.venv/bin/python -m Reinforcement_Learning.candspace_fix_2026_12_10 all
"""
from __future__ import annotations

import sys

from . import archives, correction, mechanism, power_budget, scorer_check


def _reproduce() -> dict:
    report = correction.reproduce_old()
    archives.dump(archives.RUNS / "reproduce_old.json", report)
    old = report["old_account_returns"]
    print(f"old reality check: p={old['p_value']:.4f} statistic={old['statistic']:.6f} "
          f"null_mean={old['null_mean']:.6f}", flush=True)
    return report


def _correct() -> dict:
    report = correction.corrected()
    archives.dump(archives.RUNS / "search_correction.json", report)
    stats = report["statistics"]
    print(f"corrected max_t p={stats['max_t']['p_value']:.4f} "
          f"max_stat p={stats['max_stat']['p_value']:.4f} "
          f"family_reject={report['family_rejects_at_5pct']} "
          f"survivors={report['candidates_surviving_adjusted_and_bar']}", flush=True)
    return report


def _mechanism() -> dict:
    report = mechanism.execute()
    archives.dump(archives.RUNS / "mechanism_contrast.json", report)
    print(f"flips passing the simultaneous band: {report['passing_selection_adjusted']} "
          f"(exact-zero days: {report['total_exact_zero_days']})", flush=True)
    return report


def _scorer() -> dict:
    report = {"audit": scorer_check.audit(),
              "level_shift": scorer_check.level_shift_decomposition()}
    archives.dump(archives.RUNS / "scorer_audit.json", report)
    for scorer, row in report["audit"]["per_scorer"].items():
        print(f"{scorer:14s} spearman={row['mean_spearman']:+.3f} "
              f"topK-random={row['mean_top_minus_random_bp']:+.3f} "
              f"percentile={row['mean_percentile']:.3f}", flush=True)
    print("fold level share of variance:", report["level_shift"]["share_of_variance_from_fold_level"])
    return report


def _power() -> dict:
    report = power_budget.execute()
    archives.dump(archives.RUNS / "power_budget.json", report)
    for block, row in report["per_block"].items():
        low = row["representatives"]["low_volatility"]
        print(f"block={block:>2s} days={row['days']} blocks={row['blocks']} "
              f"MDE={low['mde_bp']:.2f} detect={low['detect_vs_zero_at_bar']:.2f} "
              f"joint={low['joint_threshold_at_bar']:.2f} "
              f"need_days~{low['required_days']:.0f}", flush=True)
    print(report["verdict"], flush=True)
    return report


COMMANDS = {"reproduce": _reproduce, "correct": _correct, "mechanism": _mechanism,
            "scorer": _scorer, "power": _power}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else "all"
    if command == "all":
        for name in ("reproduce", "correct", "mechanism", "scorer", "power"):
            COMMANDS[name]()
        return 0
    if command not in COMMANDS:
        print(f"unknown command {command!r}; choose from {sorted(COMMANDS)} or 'all'")
        return 2
    COMMANDS[command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
