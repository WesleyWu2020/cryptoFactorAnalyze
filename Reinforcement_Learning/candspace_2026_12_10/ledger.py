"""Four-fold full-cost ledger for every registered candidate, one shared base.

Each fold loads its own frozen five-formula base, overlays every candidate at the
fixed 10% weight, and settles real funding through ``factor_common`` on the same
PIT pool, execution grid and quality mask. A zero-weight overlay is run through
the same account and required to reproduce the base ledger day by day, which is
the identity the whole design rests on.

Every candidate is ledgered, including the ones all three scorers rank last: only
then can "the library has no increment" be told apart from "the scorers missed
the winner".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v2 import grammar2, windows
from Reinforcement_Learning.dfq_v2.acceptance import _accounts
from Reinforcement_Learning.pool import daily_ic, normalize

from . import common, panels, scorers

ARMS = ("base",) + common.CANDIDATE_NAMES
SCENARIOS = ("gross", "trading_net", "all_costs")
DECOMPOSITION = ("price_pnl", "funding_cashflow", "fee", "slippage")


def overlay(base: pd.DataFrame, candidate: pd.DataFrame, eligible: pd.DataFrame,
            *, weight: float = common.WEIGHT) -> pd.DataFrame:
    """``(1-w) * base + w * z(candidate)``, renormalised, NaN candidate = zero."""
    if weight == 0.0:
        return base.copy()
    eligible_arr = eligible.to_numpy(dtype=bool)
    raw = candidate.reindex(index=base.index, columns=base.columns).to_numpy(dtype=float)
    z = normalize(raw, eligible_arr, fill=False)
    contribution = np.where(np.isfinite(z), z, 0.0)
    mixed = (1.0 - weight) * base.to_numpy(dtype=float) + weight * contribution
    return pd.DataFrame(normalize(mixed, eligible_arr, fill=True),
                        index=base.index, columns=base.columns)


def _read(ledger_dir: Path, name: str, scenario: str = "all_costs",
          book: str = "long_short") -> pd.Series:
    frame = pd.read_csv(Path(ledger_dir) / f"score_{name}_{book}_{scenario}.csv",
                        parse_dates=["date"])
    return frame.set_index("date")["return"].astype(float)


def _read_frame(ledger_dir: Path, name: str, scenario: str = "all_costs",
                book: str = "long_short") -> pd.DataFrame:
    frame = pd.read_csv(Path(ledger_dir) / f"score_{name}_{book}_{scenario}.csv",
                        parse_dates=["date"])
    return frame.set_index("date")


def _rank_ic(panel: pd.DataFrame, labels: pd.DataFrame, eligible: pd.DataFrame,
             sample: np.ndarray) -> dict:
    z = normalize(panel.to_numpy(dtype=float)[sample], eligible.to_numpy(dtype=bool)[sample],
                  fill=False)
    corr, _ = daily_ic(z, labels.to_numpy(dtype=float)[sample], rank=True)
    finite = corr[np.isfinite(corr)]
    return {"days": int(finite.sum()),
            "mean": float(finite.mean()) if len(finite) else None,
            "positive_share": float((finite > 0).mean()) if len(finite) else None}


def _marginal_ic(panel: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
                 eligible: pd.DataFrame, sample: np.ndarray) -> dict:
    z_candidate = normalize(panel.to_numpy(dtype=float), eligible.to_numpy(dtype=bool), fill=False)
    z_base = normalize(base.to_numpy(dtype=float), eligible.to_numpy(dtype=bool), fill=False)
    residual = np.full_like(z_candidate, np.nan)
    for day in sample:
        pair = np.isfinite(z_candidate[day]) & np.isfinite(z_base[day])
        if pair.sum() < 5:
            continue
        design = np.column_stack([np.ones(int(pair.sum())), z_base[day][pair]])
        beta, *_ = np.linalg.lstsq(design, z_candidate[day][pair], rcond=None)
        residual[day, pair] = z_candidate[day][pair] - design @ beta
    corr, _ = daily_ic(residual[sample], labels.to_numpy(dtype=float)[sample], rank=True)
    finite = corr[np.isfinite(corr)]
    return {"mean": float(finite.mean()) if len(finite) else None,
            "positive_share": float((finite > 0).mean()) if len(finite) else None}


def _coverage(panel: pd.DataFrame, eligible: pd.DataFrame, sample: np.ndarray) -> dict:
    values = panel.to_numpy(dtype=float)[sample]
    mask = eligible.to_numpy(dtype=bool)[sample]
    finite = np.isfinite(values) & mask
    return {"raw_coverage": float(finite.sum() / max(mask.sum(), 1)),
            "finite_coin_days": int(finite.sum()), "eligible_coin_days": int(mask.sum())}


def run_fold(variant: dict, fold: int, out: Path) -> dict:
    _, score = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, common.DATA, "score", score, cache=32)
    grammar = grammar2.make_grammar(variant)
    eligible = stage.eligible
    ledger_dir = out / "ledgers" / f"fold{fold}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    members = common.load(common.V3 / "residual_anchor" / "folds" / f"fold{fold}" /
                          "search" / "initial_pool.json")["members"]
    base = stage.values([members], grammar)
    candidate_panels = panels.build(stage)
    sample = stage.sample

    arms = {"base": base}
    for name in common.CANDIDATE_NAMES:
        arms[name] = overlay(base, candidate_panels[name], eligible)

    series, reports = {}, {}
    for name in ARMS:
        reports[name] = _accounts(arms[name], stage, ledger_dir, name)
        series[name] = {scenario: _read(ledger_dir, name, scenario) for scenario in SCENARIOS}

    # Zero-weight identity: the same candidate at weight 0 must reproduce the base.
    zero = overlay(base, candidate_panels[common.CANDIDATE_NAMES[0]], eligible, weight=0.0)
    zero_reports = _accounts(zero, stage, ledger_dir, "zeroweight")
    identity = {}
    for book in ("long_short", "long_only"):
        for scenario in SCENARIOS:
            left = _read(ledger_dir, "zeroweight", scenario, book)
            right = _read(ledger_dir, "base", scenario, book)
            both = left.notna() & right.notna()
            identity[f"{book}:{scenario}"] = {
                "days": int(both.sum()),
                "max_abs_diff": float(np.max(np.abs(left[both] - right[both]))) if both.any() else 0.0,
                "dates_equal": bool(left.index.equals(right.index))}

    baseline = series["base"]["all_costs"]
    record = {
        "fold": fold,
        "score": list(score),
        "score_dates": int(len(sample)),
        "columns": int(stage.open.shape[1]),
        "eligible_coin_days": int(eligible.to_numpy()[sample].sum()),
        "first_signal": stage.open.index[sample][0].date().isoformat(),
        "last_signal": stage.open.index[sample][-1].date().isoformat(),
        "zero_weight_identity": identity,
        "account_status": {name: reports[name]["long_short"]["all_costs"]["status"] for name in ARMS},
        "candidates": {},
    }
    for name in common.CANDIDATE_NAMES:
        diff = (series[name]["all_costs"] - baseline).dropna()
        diff.rename("diff").to_frame().assign(date=diff.index).to_csv(
            ledger_dir / f"paired_{name}-base_all_costs.csv", index=False)
        frame = _read_frame(ledger_dir, name)
        decomposition = {}
        base_frame = _read_frame(ledger_dir, "base")
        for column in DECOMPOSITION:
            delta = (frame[column] - base_frame[column]).dropna()
            decomposition[column] = {"mean_bp": float(delta.mean()) * 1e4 if len(delta) else None}
        record["candidates"][name] = {
            "days": int(len(diff)),
            "mean_bp": float(diff.mean()) * 1e4 if len(diff) else None,
            "coverage": _coverage(candidate_panels[name], eligible, sample),
            "rank_ic": _rank_ic(candidate_panels[name], stage.labels, eligible, sample),
            "marginal_ic": _marginal_ic(candidate_panels[name], base, stage.labels, eligible, sample),
            "turnover": float(frame["trade_notional"].mean()) if "trade_notional" in frame else None,
            "decomposition": decomposition,
            "account_status": reports[name]["long_short"]["all_costs"]["status"],
        }
    return record


def execute(out: Path | None = None, folds: tuple[int, ...] = (0, 1, 2, 3)) -> dict:
    out = Path(out) if out is not None else common.RUNS / "fold_ledgers"
    out.mkdir(parents=True, exist_ok=True)
    frozen = scorers.load_frozen()
    prereg = common.load(common.RUNS / "scoring" / "prereg.json")
    if prereg["digest"] != common.registration_digest():
        raise RuntimeError("prereg digest does not match the registered design")

    variant = common.load(common.V3 / "residual_anchor" / "variant.json")
    common.dump(out / "variant.json", variant)
    common.dump(out / "registration.json", {"registration": common.REGISTRATION,
                                            "digest": common.registration_digest()})
    records = []
    for fold in folds:
        record = run_fold(variant, fold, out)
        common.dump(out / f"fold{fold}.json", record)
        records.append(record)
        best = max(record["candidates"].items(), key=lambda kv: kv[1]["mean_bp"] or -1e9)
        print(f"fold{fold}: best {best[0]} {best[1]['mean_bp']:+.4f} bp/day | "
              f"days {best[1]['days']}", flush=True)
    common.dump(out / "folds.json", {"folds": [record["fold"] for record in records],
                                     "candidates": list(common.CANDIDATE_NAMES)})
    return {"folds": records}
