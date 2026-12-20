"""Priority-1 diagnostics for the DFQ v3 run.

* ``standalone_2024_summary.json``: gate distribution on the 37 frozen v2
  shortlist candidates;
* ``delta_ic_2025.csv`` / ``delta_ic_2026.csv``: full-pool monthly delta-IC for
  all 291 candidates (2025 from the v1 rolling scores, 2026 recomputed here);
* ``permutation_2025_ic.json`` / ``permutation_2026_ic.json``: PPO shortlist
  vs size-matched random draws from the pool, PPO vs random arm, and random
  arm vs pool draws;
* ``paired_arm_daily.json``: v2 shortlist PPO-minus-random paired daily net
  series (2025/2026);
* ``ic_passer_decomposition_2026.csv``: standalone and old/new A2 full-cost
  decomposition for the three 2026 IC-gate passers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import head_v3, joint_head, net_eval
from Reinforcement_Learning.dfq_robustness import common, evaluate, selection
from Reinforcement_Learning.pool import normalize

DRAWS = 10000
V1 = common.ROOT / "Reinforcement_Learning/runs/dfq_joint_2024_2025_2026_12_15"


def _score_key(arm, formula):
    return f"{arm}||{formula}"


def _standalone_summary(folder):
    path = folder / "standalone_2024.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    values = frame["standalone_net_bp"].dropna()
    summary = {
        "evaluated": int(len(frame)), "finite": int(len(values)),
        "positive": int((values > 0).sum()),
        "positive_share": float((values > 0).mean()) if len(values) else None,
        "mean_bp": float(values.mean()) if len(values) else None,
        "median_bp": float(values.median()) if len(values) else None,
        "q10_bp": float(values.quantile(0.10)) if len(values) else None,
        "q90_bp": float(values.quantile(0.90)) if len(values) else None,
        "min_bp": float(values.min()) if len(values) else None,
        "max_bp": float(values.max()) if len(values) else None,
    }
    runner.dump(folder / "standalone_2024_summary.json", summary)
    return summary


def _subset_test(values, keys, size, draws, seed):
    keys = [key for key in keys if key in values.index]
    if not keys:
        return {"observed_mean": None, "p_value": None, "n": 0}
    observed = float(values.reindex(keys).mean())
    pool = values.to_numpy()
    rng = np.random.default_rng(seed)
    scores = rng.random((draws, len(pool)))
    picks = np.argpartition(scores, min(size, len(pool)) - 1, axis=1)[:, :min(size, len(pool))]
    null = pool[picks].mean(axis=1)
    return {"observed_mean": observed, "p_value": (1 + int((null >= observed).sum())) / (draws + 1),
            "n": len(keys), "null_mean": float(null.mean()),
            "null_q95": float(np.quantile(null, 0.95)), "draws": draws}


def _difference_test(values, left_keys, right_keys, draws, seed):
    left = [key for key in left_keys if key in values.index]
    right = [key for key in right_keys if key in values.index]
    if not left or not right:
        return None
    observed = float(values.reindex(left).mean() - values.reindex(right).mean())
    pool = values.to_numpy()
    rng = np.random.default_rng(seed)
    null = np.empty(draws)
    for start in range(0, draws, 1000):
        count = min(1000, draws - start)
        left_scores = rng.random((count, len(pool)))
        right_scores = rng.random((count, len(pool)))
        left_pick = np.argpartition(left_scores, len(left) - 1, axis=1)[:, :len(left)]
        right_pick = np.argpartition(right_scores, len(right) - 1, axis=1)[:, :len(right)]
        null[start:start + count] = (pool[left_pick].mean(axis=1)
                                     - pool[right_pick].mean(axis=1))
    p_pos = (1 + int((null >= observed).sum())) / (draws + 1)
    p_neg = (1 + int((null <= observed).sum())) / (draws + 1)
    return {"observed_diff": observed, "p_one_sided": p_pos,
            "p_two_sided": min(1.0, 2 * min(p_pos, p_neg)),
            "null_mean": float(null.mean()), "draws": draws}


def _permutation_ic(folder, year, values, shortlist):
    ppo = [_score_key(row["arm"], row["formula"]) for row in shortlist["accepted"]
           if row["arm"] == "joint_ppo"]
    rnd = [_score_key(row["arm"], row["formula"]) for row in shortlist["accepted"]
           if row["arm"] == "joint_random"]
    out = {"year": year, "pool_evaluated": int(len(values)),
           "pool_mean_ic": float(values.mean()), "pool_median_ic": float(values.median()),
           "pool_positive_share": float((values > 0).mean()),
           "ppo_arm": _subset_test(values, ppo, len(ppo), DRAWS, 20261215),
           "random_arm": _subset_test(values, rnd, len(rnd), DRAWS, 20261216),
           "ppo_vs_random_arm": _difference_test(values, ppo, rnd, DRAWS, 20261217),
           "random_arm_vs_pool": _subset_test(values, rnd, len(rnd), DRAWS, 20261218)}
    if ppo:
        observed = float(values.reindex([key for key in ppo if key in values.index]).mean())
        pool = values.to_numpy()
        rng = np.random.default_rng(20261219)
        scores = rng.random((DRAWS, len(pool)))
        picks = np.argpartition(scores, len(ppo) - 1, axis=1)[:, :len(ppo)]
        null = pool[picks].mean(axis=1)
        out["ppo_vs_pool_draw"] = {
            "observed_mean": observed,
            "p_value": (1 + int((null >= observed).sum())) / (DRAWS + 1),
            "null_mean": float(null.mean()), "null_q95": float(np.quantile(null, 0.95)),
            "draws": DRAWS}
    runner.dump(folder / f"permutation_{year}_ic.json", out)
    return out


def delta_ic_2025(folder):
    path = V1 / "validation/rolling_scores.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    rows = []
    for row in frame.itertuples():
        series = row.series
        finite = [float(value) for value in series if value is not None and np.isfinite(value)]
        if len(finite) < 4:
            continue
        rows.append({"arm": row.arm, "formula": row.formula,
                     "score_key": _score_key(row.arm, row.formula),
                     "mean_ic": float(np.mean(finite)), "valid": bool(row.valid),
                     "t": getattr(row, "t", None), "max_t_pass": getattr(row, "max_t_pass", None)})
    out = pd.DataFrame(rows)
    out.to_csv(folder / "delta_ic_2025.csv", index=False)
    return out


def delta_ic_2026(folder):
    path = folder / "delta_ic_2026.csv"
    if path.exists():
        return pd.read_csv(path)
    market = joint_head.data_market("test")
    shortlist = head_v3._source_shortlist()
    mags = net_eval.magnitude_stats(head_v3._public_base(shortlist["base"]))
    generated = {"cutoff": str(head_v3.TRAIN_END.date()), "base": shortlist["base"], "banks": []}
    _, base_scores = evaluate.basis(market, generated)
    inner = selection.Inner(market, head_v3.TEST_START, pd.Timestamp("2026-12-01"), base_scores)
    eligible = inner.eligible
    base_values = base_scores.loc[inner.mature].to_numpy()
    frozen = runner.load(head_v3.SOURCE / "frozen_candidates.json")
    rows = []
    for index, item in enumerate(frozen["candidates"]):
        member = {"name": f"{item['arm']}_{item['key'][:8]}", "formula": item["formula"],
                  "ast": item["ast"], "rpn": item["rpn"],
                  "weight": float(np.sign(item["direction"]) * 0.1)}
        try:
            raw = common.values(market, member).loc[inner.mature].to_numpy()
            z = normalize(raw, eligible, fill=True)
            joined = base_values + mags["old"] * item["direction"] * z
            ic, levels, coverage = inner.ic(raw, base_values, joined)
            finite = ic[np.isfinite(ic)]
            rows.append({"arm": item["arm"], "formula": item["formula"],
                         "score_key": _score_key(item["arm"], item["formula"]),
                         "mean_ic": float(np.mean(finite)) if len(finite) else None,
                         "valid": all(level is not None for level in levels),
                         "months": len(levels)})
        except Exception as error:  # noqa: BLE001
            rows.append({"arm": item["arm"], "formula": item["formula"],
                         "score_key": _score_key(item["arm"], item["formula"]),
                         "mean_ic": None, "valid": False, "months": 0,
                         "error": f"{type(error).__name__}:{error}"})
        if (index + 1) % 50 == 0:
            print(f"delta_ic_2026 {index + 1}/{len(frozen['candidates'])}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    del market
    return frame


def _paired_arm_daily(folder):
    out = {}
    for profile, path in (("2025", head_v3.SOURCE / "validation/daily_diffs_2025.parquet"),
                          ("2026", head_v3.SOURCE / "test/daily_diffs_2026.parquet")):
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        ppo = [column for column in frame.columns if column.startswith("cand:joint_ppo:")]
        rnd = [column for column in frame.columns if column.startswith("cand:joint_random:")]
        if not ppo or not rnd:
            continue
        diff = frame[ppo].mean(axis=1) - frame[rnd].mean(axis=1)
        stats = joint_head.block_stats(diff, block=10, draws=4000)
        out[profile] = {"mean_diff_bp": stats["mean"], "low90": stats["low90"],
                        "high90": stats["high90"], "t": stats["t"], "days": stats["days"],
                        "ppo_members": len(ppo), "random_members": len(rnd)}
    runner.dump(folder / "paired_arm_daily.json", out)
    return out


def _decompose_passers(out, workers=2):
    folder = Path(out) / "diagnostics"
    summary_path = head_v3.SOURCE / "test/rolling_summary.csv"
    if not summary_path.exists():
        return None
    summary = pd.read_csv(summary_path)
    passers = summary[summary["max_t_pass"].fillna(False).astype(bool)].copy()
    if not len(passers):
        return None
    shortlist = head_v3._source_shortlist()
    lookup = {(row["arm"], row["formula"]): row for row in shortlist["accepted"]}
    rows = [head_v3._minimal_row(lookup[(row.arm, row.formula)])
            for row in passers.itertuples() if (row.arm, row.formula) in lookup]
    base = head_v3._public_base(head_v3._base_members())
    mags = net_eval.magnitude_stats(base)
    records, _, _ = net_eval.run_candidates(
        "test", base, head_v3.TEST_START, head_v3.TEST_END, rows,
        modes=("standalone", "overlay_old", "overlay_new"), magnitudes=mags,
        workers=workers, need_base=True, chunk=1, save_daily=False, label="ic-passers-2026")
    frame = net_eval.records_frame(records)
    merge_cols = ["arm", "formula"] + [c for c in ("t", "monthly_delta_ic") if c in passers.columns]
    frame = frame.merge(passers[merge_cols], on=["arm", "formula"], how="left", suffixes=("", "_ic"))
    frame.to_csv(folder / "ic_passer_decomposition_2026.csv", index=False)
    runner.dump(folder / "ic_passer_decomposition_2026.json", {
        "rows": frame.to_dict("records"), "magnitude": mags,
        "source": str(summary_path.relative_to(common.ROOT))})
    return frame


def run(out=head_v3.RUN, workers=2):
    out = Path(out)
    folder = out / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    shortlist = head_v3._source_shortlist()
    summary = {"standalone": _standalone_summary(folder)}
    ic2025 = delta_ic_2025(folder)
    if ic2025 is not None:
        values = ic2025.set_index("score_key")["mean_ic"].dropna()
        summary["permutation_2025"] = _permutation_ic(folder, "2025", values, shortlist)
    ic2026 = delta_ic_2026(folder)
    if ic2026 is not None:
        values = ic2026.set_index("score_key")["mean_ic"].dropna()
        summary["permutation_2026"] = _permutation_ic(folder, "2026", values, shortlist)
    summary["paired_arm_daily"] = _paired_arm_daily(folder)
    decompose = _decompose_passers(out, workers=workers)
    summary["ic_passer_decomposition"] = None if decompose is None else decompose.to_dict("records")
    runner.dump(folder / "diagnostics_summary.json", summary)
    import json
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "ic"), nargs="?", default="run")
    parser.add_argument("--out", type=Path, default=head_v3.RUN)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.out, workers=args.workers)


if __name__ == "__main__":
    main()
