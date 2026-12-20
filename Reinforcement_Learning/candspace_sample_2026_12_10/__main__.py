"""Entry point.

Order is enforced by the code, not by convention:

    freeze     writes prereg.json and its digest; refuses to overwrite
    gates      label-free coverage, PIT, static and multi-cutoff checks
    ledger     the single return read; refuses unless prereg matches and gates passed
    infer      paired inference on the ledger

    ./.venv/bin/python -m Reinforcement_Learning.candspace_sample_2026_12_10 freeze
"""
from __future__ import annotations

import sys

import numpy as np

from . import common


def _freeze() -> dict:
    path = common.RUNS / "prereg.json"
    if path.exists():
        raise SystemExit(f"prereg already exists at {path}; refusing to overwrite a frozen design")
    payload = {"registration": common.REGISTRATION, "digest": common.registration_digest(),
               "data_fingerprint": common.data_fingerprint(),
               "base_instability": common.base_instability()}
    common.dump(path, payload)
    print(f"frozen digest {payload['digest'][:16]}…  window {common.WINDOW}  "
          f"candidates {len(common.CANDIDATE_NAMES)}", flush=True)
    return payload


def _gates() -> dict:
    from . import gates
    report = gates.execute()
    cov = report["coverage"]
    print(f"gates passed={report['passed']} scorable={cov['scorable_dates']} "
          f"{cov['first_scorable']}..{cov['last_scorable']} "
          f"coverage={min(r['raw_coverage'] for r in cov['candidates'].values()):.3f}"
          f"..{max(r['raw_coverage'] for r in cov['candidates'].values()):.3f} "
          f"cutoffs_clean={report['cutoffs']['clean']} static_clean={report['static']['clean']}",
          flush=True)
    return report


def _ledger() -> dict:
    from . import run
    record = run.execute()
    print(f"ledger: {record['score_dates']} signal dates, base mean "
          f"{record['base_mean_bp']:+.3f} bp/day", flush=True)
    return record


def _infer() -> dict:
    from . import infer
    report = infer.execute()
    common.dump(common.RUNS / "inference.json", report)
    fam = report["family"]
    print(f"family max_t p={fam['max_t_p_value']:.4f} max_stat p={fam['max_stat_p_value']:.4f} "
          f"null_mean={fam['max_stat_null_mean_bp']:+.3f} bp", flush=True)
    for name, row in sorted(report["candidates"].items(),
                            key=lambda kv: np.inf if kv[1]["mean_bp"] is None else -kv[1]["mean_bp"])[:5]:
        print(f"  {name:20s} mean={row['mean_bp']:+.2f} low={row['low_bp']:+.2f} "
              f"se={row['se_bp']:.2f} mde={row['mde_bp']:.2f} "
              f"pos_q={row['positive_quarters']} adj_p={row['p_adjusted_max_t']:.3f}",
              flush=True)
    print("passing all:", report["candidates_passing_all"], flush=True)
    return report


def _contrast() -> dict:
    from . import contrast
    report = contrast.execute()
    common.dump(common.RUNS / "mechanism_pooled.json", report)
    for flip, row in report["flips"].items():
        control = row["selected_control"]
        band = row["by_control"][control]
        print(f"  {flip:20s} vs {control:12s} contrast={band['mean_bp']:+6.2f} "
              f"sim_low={band['simultaneous_low_bp']:+6.2f} passes={row['passes']}", flush=True)
    print("passing:", report["passing"], flush=True)
    return report


COMMANDS = {"freeze": _freeze, "gates": _gates, "ledger": _ledger,
            "infer": _infer, "contrast": _contrast}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[0] if argv else "all"
    if command == "all":
        for name in ("freeze", "gates", "ledger", "infer", "contrast"):
            COMMANDS[name]()
        return 0
    if command not in COMMANDS:
        print(f"unknown command {command!r}; choose from {sorted(COMMANDS)} or 'all'")
        return 2
    COMMANDS[command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
