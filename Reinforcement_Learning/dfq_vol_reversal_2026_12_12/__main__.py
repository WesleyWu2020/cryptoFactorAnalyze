"""``python -m Reinforcement_Learning.dfq_vol_reversal_2026_12_12 <freeze|build|stats|rankic>``.

``freeze``  writes the design and its digest before anything is read.
``build``   five oriented scores, five all-cost accounts, reconciles the cash
            identity, and reports beta plus the leg-volatility spread. No label.
``stats``   paired block bootstrap, MDE and the registered verdict. No label.
``rankic``  the single label look, purely descriptive: the verdict above does not
            depend on it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, measure, stats


def _inventory(directory: Path) -> dict:
    return {path.relative_to(directory).as_posix(): common.sha256_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"}


def _seal(directory: Path) -> None:
    (directory / "SHA256SUMS").write_text(
        "".join(f"{sha}  {name}\n" for name, sha in _inventory(directory).items()), encoding="utf-8")


def _require(directory: Path, name: str) -> dict:
    path = directory / name
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the earlier stage first")
    return common.load(path)


def _rank_ic(stage, score_map: dict) -> dict:
    from Reinforcement_Learning.dfq_ext_screen_2026_12_12.screen import SEGMENTS
    from Reinforcement_Learning.pool import daily_ic

    labels = stage.labels.to_numpy(dtype=float)
    sample = np.asarray(stage.sample)
    dates = stage.labels.index[sample]
    rows = {}
    for name, values in score_map.items():
        score = values.reindex(index=stage.eligible.index,
                               columns=stage.eligible.columns).to_numpy(dtype=float)[sample]
        corr, _ = daily_ic(score, labels[sample], rank=True)
        series = pd.Series(corr, index=dates)
        rows[name] = {
            "mean_rank_ic": float(series.mean()) if series.notna().any() else None,
            "valid_days": int(series.notna().sum()),
            "by_fold": {label: (float(series.loc[pd.Timestamp(start):pd.Timestamp(end)].mean())
                                if series.loc[pd.Timestamp(start):pd.Timestamp(end)].notna().any()
                                else None)
                        for label, start, end in SEGMENTS},
        }
    return {"label_looks": 1, "sample_days": int(len(sample)), "arms": rows,
            "note": "descriptive only; the portfolio verdict in stats.json does not use labels"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "stats", "rankic", "scaling"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--amendment", choices=["a1"], default=None,
                        help="Record a post-freeze correction before running the stage")
    args = parser.parse_args(argv)
    out = args.out.resolve()

    if args.stage == "freeze":
        if out.exists():
            raise SystemExit(f"{out} exists; the design is frozen once")
        out.mkdir(parents=True)
        digest = common.registration_digest()
        common.dump(out / "prereg.json", common.REGISTRATION)
        (out / "prereg.sha256").write_text(digest + "\n", encoding="utf-8")
        print(f"frozen {digest}")
        _seal(out)
        return 0

    if not (out / "prereg.sha256").is_file():
        raise SystemExit("run freeze first")
    frozen = (out / "prereg.sha256").read_text(encoding="utf-8").strip()
    if common.registration_digest() != frozen:
        raise SystemExit("freeze digest mismatch")

    if args.amendment == "a1":
        amendment = {**common.AMENDMENT_A1, "supersedes_digest": frozen}
        common.dump(out / "amendment_a1.json", amendment)
        print(f"amendment a1 recorded: {amendment['change']}")

    if args.stage == "build":
        stage = common.stage()
        score_map = measure.scores(stage)
        results = measure.accounts(stage, score_map)
        report = {
            "scores": {name: {"finite_coin_days": int(np.isfinite(values.to_numpy(dtype=float)).sum()),
                              "median_cross_section": float(np.median(
                                  np.isfinite(values.to_numpy(dtype=float)).sum(axis=1)))}
                       for name, values in score_map.items()},
            "reconcile": measure.reconcile(results),
            "beta": measure.beta_report(stage, results),
            "leg_volatility": measure.leg_volatility(stage, score_map),
        }
        returns = {name: {scenario: payload["return"] for scenario, payload in arm["scenarios"].items()}
                   for name, arm in results.items()}
        frame = pd.DataFrame({f"{name}_{scenario}": series
                              for name, per in returns.items() for scenario, series in per.items()})
        frame.index.name = "date"
        frame.to_parquet(out / "ledger_returns.parquet")
        report["ledger_returns"] = list(frame.columns)
        common.dump(out / "build.json", report)
        print(f"accounts clean={report['reconcile']['clean']}")
        for name, row in report["reconcile"]["arms"].items():
            print(f"  {name:20s} net={row['mean_return_bp']:+8.2f} bp/d "
                  f"fee={row['fee_bp_per_day']:.2f} slip={row['slippage_bp_per_day']:.2f} "
                  f"fund={row['funding_bp_per_day']:+.2f}")
        _seal(out)
        return 0 if report["reconcile"]["clean"] else 1

    if args.stage == "stats":
        _require(out, "build.json")
        frame = pd.read_parquet(out / "ledger_returns.parquet")
        results = {}
        for name in common.ARMS:
            results[name] = {"scenarios": {
                scenario: {"return": frame[f"{name}_{scenario}"]}
                for scenario in ("gross", "trading_net", "all_costs")}}
        report = stats.analyse(results)
        report["decision"] = stats.decide(report)
        report["power_budget"] = common.POWER_BUDGET
        common.dump(out / "stats.json", report)
        decision = report["decision"]
        print(f"verdict={decision['verdict']}  ({decision['reason']})")
        for label, row in report["comparisons"].items():
            print(f"  {label:32s} {row['mean_bp_per_day']:+8.2f} bp/d "
                  f"simLB={row['simultaneous_lower_90']:+8.2f} MDE={row['mde_bp_per_day']:7.2f}")
        _seal(out)
        return 0 if decision["verdict"] == "CANDIDATE_HOLDS" else 1

    _require(out, "build.json")

    if args.stage == "scaling":
        from . import scaling
        report = scaling.build()
        common.dump(out / "scaling.json", report)
        for label, block in report["by_pair"].items():
            print(f"{label}: t by weight {[round(v['t'], 2) for v in block.values()]}")
            for weight, row in block.items():
                print(f"   w={weight} mean={row['mean_bp_per_day']:+7.2f} "
                      f"se={row['block_se_bp_per_day']:5.2f} t={row['t']:+5.2f} "
                      f"mean/w={row['mean_per_unit_tilt']:+7.2f} se/w={row['se_per_unit_tilt']:5.2f}")
        for label, law in report["scale_law"].items():
            print(f"{label}: t spread {law['t_spread']:.3f} "
                  f"monotone={law['t_monotone_in_weight']} "
                  f"invariant={law['t_invariant_in_weight']}")
        _seal(out)
        return 0

    stage = common.stage_for_labels()
    score_map = measure.scores(stage)
    report = _rank_ic(stage, score_map)
    common.dump(out / "rankic.json", report)
    for name, row in report["arms"].items():
        print(f"  {name:20s} RankIC={row['mean_rank_ic']:+.4f} days={row['valid_days']}")
    _seal(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
