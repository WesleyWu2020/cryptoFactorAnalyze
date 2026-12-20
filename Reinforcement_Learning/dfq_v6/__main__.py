"""CLI: ``python -m Reinforcement_Learning.dfq_v6 <command>``.

Commands
--------
``audit``       audit the sampled 5-minute slice (no label)
``design``      freeze the improve-2 design (refuses to overwrite)
``label-free``  coverage, correlation and de-duplication gates (no label)
``ledger``      the full-cost development ledger on the pooled window
``lookahead``   static scan and cutoff rebuilds
``replay``      the improve-3 archive replay (no new return)
"""
from __future__ import annotations

import argparse

from . import arms, audit5m, common, experiment, flow, gate, lookahead


def cmd_audit(_args) -> dict:
    payload = audit5m.execute()
    print(f"audited {payload['sample']['coin_days_checked']} coin-days, "
          f"{payload['sample']['failures']} failures")
    return payload


def cmd_design(_args) -> dict:
    payload = flow.freeze_design()
    print("design frozen")
    return payload


def cmd_label_free(_args) -> dict:
    payload = flow.label_free()
    print(f"label-free passed={payload['passed']}")
    return payload


def cmd_ledger(args) -> dict:
    """The one ledger-producing entry point: the CLI and a program call share
    ``experiment.run`` and therefore share its gate."""
    try:
        payload = experiment.run(getattr(args, "out", None),
                                 design_path=getattr(args, "design", None))
    except (gate.GateFailure, FileExistsError) as exc:
        print(f"blocked: {exc}")
        return {"blocked": True, "reason": str(exc),
                "reasons": getattr(exc, "reasons", None), "labels_read": 0}
    primary = payload["primary"]
    if primary.get("low_bp") is not None:
        print(f"primary mean {primary['point_bp']:+.4f} bp/day "
              f"[{primary['low_bp']:+.4f}, {primary['high_bp']:+.4f}]")
    print(f"inference status={payload['inference']['status']}")
    print(f"advanced={payload['advanced']} verdict={payload['verdict_kind']}")
    return payload


def cmd_lookahead(args) -> dict:
    payload = lookahead.execute(cutoffs=args.cutoffs)
    print(f"static clean={payload['static']['clean']} cutoff clean={payload['cutoff']['clean']}")
    return payload


def cmd_replay(_args) -> dict:
    payload = arms.replay()
    common.dump(common.GATE_RUNS / "improve3" / "replay.json", payload)
    print(f"same-token seeds={payload['same_token']['seeds']} "
          f"matched N={payload['matched_train'].get('common_candidate')}")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="Reinforcement_Learning.dfq_v6")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("audit", cmd_audit), ("design", cmd_design),
                       ("label-free", cmd_label_free), ("ledger", cmd_ledger),
                       ("lookahead", cmd_lookahead), ("replay", cmd_replay)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if name == "lookahead":
            p.add_argument("--cutoffs", nargs="+", default=None)
        if name == "ledger":
            p.add_argument("--out", default=None)
            p.add_argument("--design", default=None)
    args = parser.parse_args(argv)
    result = args.func(args)
    return 2 if isinstance(result, dict) and result.get("blocked") else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
