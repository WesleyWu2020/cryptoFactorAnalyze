"""Four frozen 2024 folds, four arms, one benchmark, unchanged execution.

Arms
----
``base``         the fold's own frozen five formula ensemble (members, direction
                 and weight read from ``initial_pool.json``)
``daily``        ``base`` overlaid at weight 0.10 with the cutoff-aligned daily
                 funding mean, direction -1
``event``        ``base`` overlaid at weight 0.10 with the registered event score
``daily_event``  ``daily`` overlaid at weight 0.10 with the registered event score

``daily_event`` is the incremental test that matters: the daily funding arm keeps
its own internal weights fixed, so the second overlay asks how much event
*ordering* adds at a given level of daily funding exposure.

Nothing here re-searches, refits or re-selects. Each fold scores its own window,
clears its own account, and a label whose exit leaves the window is dropped by
the stage itself. The signal half of this round reads the raw settlement store;
the ledger half settles real cash flows through ``factor_common`` on actually
held quantities. The two paths never share a number.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_v2 import grammar2, windows
from Reinforcement_Learning.dfq_v2.acceptance import _accounts
from Reinforcement_Learning.dfq_v4 import power
from Reinforcement_Learning.pool import daily_ic, normalize

from . import common, signal

ARMS = ("base", "daily", "event", "daily_event")
COMPARISONS = {
    "event-base": ("event", "base"),
    "daily-base": ("daily", "base"),
    "daily_event-base": ("daily_event", "base"),
    "event-daily": ("event", "daily"),
}
SCENARIOS = ("gross", "trading_net", "all_costs")
DECOMPOSITION = ("price_pnl", "funding_cashflow", "fee", "slippage")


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


def _zscore(panel: pd.DataFrame, eligible: pd.DataFrame) -> np.ndarray:
    return normalize(panel.to_numpy(dtype=float), eligible.to_numpy(dtype=bool), fill=False)


def _rank_ic(values: pd.DataFrame, labels: pd.DataFrame, sample: np.ndarray) -> dict:
    corr, count = daily_ic(values.iloc[sample].to_numpy(dtype=float),
                           labels.iloc[sample].to_numpy(dtype=float), rank=True)
    finite = np.isfinite(corr)
    return {"days": int(finite.sum()),
            "mean": float(np.nanmean(corr)) if finite.any() else None,
            "positive_share": float((corr[finite] > 0).mean()) if finite.any() else None}


def _marginal(values: pd.DataFrame, base: pd.DataFrame, labels: pd.DataFrame,
              eligible: pd.DataFrame, sample: np.ndarray) -> dict:
    """RankIC of the part of the candidate that the base cannot explain.

    Each day: regress the candidate z on the base z across the eligible coins,
    keep the residual, then rank it against the same day's label. A candidate
    that only re-states the base has a residual of zero and no marginal IC.
    """
    candidate = _zscore(values, eligible)
    reference = _zscore(base, eligible)
    residual = np.full_like(candidate, np.nan)
    correlations = []
    for day in sample:
        x = reference[day]
        y = candidate[day]
        pair = np.isfinite(x) & np.isfinite(y)
        if pair.sum() < 5:
            continue
        design = np.column_stack([np.ones(pair.sum()), x[pair]])
        beta, *_ = np.linalg.lstsq(design, y[pair], rcond=None)
        residual[day, pair] = y[pair] - design @ beta
        correlations.append(float(np.corrcoef(x[pair], y[pair])[0, 1]))
    frame = pd.DataFrame(residual, index=values.index, columns=values.columns)
    ic = _rank_ic(frame, labels, sample)
    return {"marginal_ic": ic["mean"], "marginal_ic_days": ic["days"],
            "cross_sectional_correlation_with_base": float(np.mean(correlations)) if correlations else None}


def _overlay_diagnostics(values: pd.DataFrame, base: pd.DataFrame, eligible: pd.DataFrame,
                         sample: np.ndarray) -> dict:
    candidate = _zscore(values, eligible)
    reference = _zscore(base, eligible)
    per_day = []
    for day in sample:
        pair = np.isfinite(candidate[day]) & np.isfinite(reference[day])
        if pair.sum() >= 5:
            per_day.append(float(np.corrcoef(candidate[day][pair], reference[day][pair])[0, 1]))
    finite = np.isfinite(candidate[sample]).sum()
    eligible_days = eligible.to_numpy(dtype=bool)[sample].sum()
    return {"cross_sectional_correlation_with_base": float(np.mean(per_day)) if per_day else None,
            "finite_coin_days": int(finite), "eligible_coin_days": int(eligible_days),
            "raw_coverage": float(finite / max(eligible_days, 1))}


def factors(index: pd.DatetimeIndex, symbols, prepared: pd.DataFrame) -> dict:
    """Both candidate panels on one date grid, computed once and reused."""
    matrices = signal.window_matrices(prepared, index, symbols)
    return {
        "event": matrices["score"],
        "daily": -matrices["daily_mean"],
        "gate": matrices["gate"],
        "matrices": matrices,
    }


def run_fold(variant: dict, fold: int, out: Path, panels: dict) -> dict:
    fit, score = windows.fold_windows(variant)[fold]
    stage = windows.stage_for(variant, common.DATA, "score", score, cache=32)
    grammar = grammar2.make_grammar(variant)
    eligible = stage.eligible
    ledger_dir = out / "ledgers" / f"fold{fold}"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    members = json.loads((common.V3 / "residual_anchor" / "folds" / f"fold{fold}" /
                          "search" / "initial_pool.json").read_text())["members"]
    base = stage.values([members], grammar)

    event = panels["event"].reindex(index=base.index, columns=base.columns)
    daily = panels["daily"].reindex(index=base.index, columns=base.columns)

    arms = {
        "base": base,
        "daily": signal.overlay(base, daily, eligible),
        "event": signal.overlay(base, event, eligible),
    }
    arms["daily_event"] = signal.overlay(arms["daily"], event, eligible)

    series, reports = {}, {}
    for name in ARMS:
        reports[name] = _accounts(arms[name], stage, ledger_dir, name)
        series[name] = {scenario: _read(ledger_dir, name, scenario) for scenario in SCENARIOS}

    baseline = series["base"]["all_costs"]
    paired = {}
    for key, (left, right) in COMPARISONS.items():
        diff = (series[left]["all_costs"] - series[right]["all_costs"]).dropna()
        paired[key] = diff
        diff.rename("diff").to_frame().assign(date=diff.index).to_csv(
            ledger_dir / f"paired_{key}_all_costs.csv", index=False)

    decomposition = {}
    for key, (left, right) in COMPARISONS.items():
        left_frame = _read_frame(ledger_dir, left)
        right_frame = _read_frame(ledger_dir, right)
        decomposition[key] = {}
        for column in DECOMPOSITION:
            delta = (left_frame[column] - right_frame[column]).dropna()
            decomposition[key][column] = {
                "days": int(len(delta)),
                "mean_bp": float(delta.mean()) * power.BP if len(delta) else None,
            }

    record = {
        "fold": fold,
        "fit": list(fit),
        "score": list(score),
        "score_dates": int(len(stage.sample)),
        "columns": int(stage.open.shape[1]),
        "eligible_coin_days": int(eligible.to_numpy().sum()),
        "first_signal": stage.open.index[stage.sample][0].date().isoformat(),
        "last_signal": stage.open.index[stage.sample][-1].date().isoformat(),
        "raw_coverage": {name: _overlay_diagnostics(arms[name], base, eligible, stage.sample)
                         for name in ("event", "daily", "daily_event")},
        "rank_ic": {name: _rank_ic(arms[name], stage.labels, stage.sample) for name in ARMS},
        "marginal": {
            "event_vs_base": _marginal(event, base, stage.labels, eligible, stage.sample),
            "event_vs_daily": _marginal(event, arms["daily"], stage.labels, eligible, stage.sample),
        },
        "turnover": {
            name: {"mean_trade_notional": float(_read_frame(ledger_dir, name)["trade_notional"].mean())}
            for name in ARMS
        },
        "account_status": {name: reports[name]["long_short"]["all_costs"]["status"] for name in ARMS},
        "paired": {key: {"days": int(len(diff)),
                         "mean_bp": float(diff.mean()) * power.BP,
                         "se_bp": power.block_se([diff], [tuple(score)], block=common.BLOCK)["se_bp"]}
                   for key, diff in paired.items()},
        "decomposition": decomposition,
    }
    record["baseline_days"] = int(len(baseline))
    return record


def _pooled(records: list[dict], ledger_root: Path, scenario: str = "all_costs") -> dict:
    segments = [tuple(record["score"]) for record in records]
    frames = {name: pd.concat([_read(ledger_root / f"fold{record['fold']}", name,
                                     scenario=scenario) for record in records]).sort_index()
              for name in ARMS}
    out = {"scenario": scenario, "segments": [list(segment) for segment in segments],
           "folds": len(records), "paired": {}, "per_fold": {}, "decomposition": {}}
    daily = {}
    for key, (left, right) in COMPARISONS.items():
        both = frames[left].notna() & frames[right].notna()
        diff = (frames[left][both] - frames[right][both]).sort_index()
        daily[key] = diff
        primary = power.paired(frames[left], frames[right], segments, block=common.BLOCK,
                               seed=common.SEED)
        entry = {"days": int(len(diff)),
                 "mean_bp": primary["mean_bp"],
                 "block_low_bp": primary["block_low_bp"],
                 "block_high_bp": primary["block_high_bp"],
                 "se_bp": primary["se_bp"],
                 "blocks": primary["blocks"],
                 "block_sd_bp": primary.get("block_sd_bp"),
                 "mde": primary["mde"],
                 "sensitivity": power.sensitivity(frames[left], frames[right], segments,
                                                  blocks=common.BLOCKS),
                 "power": {
                     "detect_2bp_vs_zero": power.power_for(2.0, primary["se_bp"])["detect_vs_zero"],
                     "prove_at_least_2bp_true_2bp": power.power_for(2.0, primary["se_bp"],
                                                                   floor_bp=2.0)["prove_at_least"],
                     "prove_at_least_2bp_true_5bp": power.power_for(5.0, primary["se_bp"],
                                                                   floor_bp=2.0)["prove_at_least"],
                 }}
        out["paired"][key] = entry
        rows = {}
        for index, (start, end) in enumerate(segments):
            mask = (diff.index >= pd.Timestamp(start)) & (diff.index <= pd.Timestamp(end))
            window = diff.loc[mask]
            rows[f"fold{index}"] = {
                "days": int(len(window)),
                "mean_bp": float(window.mean()) * power.BP if len(window) else None,
                "sign": int(np.sign(window.mean())) if len(window) else 0,
            }
        out["per_fold"][key] = rows
        decomposition = {}
        for column in DECOMPOSITION:
            parts = []
            for record in records:
                fold_dir = ledger_root / f"fold{record['fold']}"
                delta = (_read_frame(fold_dir, left)[column] - _read_frame(fold_dir, right)[column]).dropna()
                parts.append(delta)
            joined = pd.concat(parts).sort_index()
            decomposition[column] = {"days": int(len(joined)),
                                     "mean_bp": float(joined.mean()) * power.BP if len(joined) else None}
        out["decomposition"][key] = decomposition

    frame = pd.DataFrame(daily)
    frame.index.name = "date"
    frame.to_csv(ledger_root / f"oof_paired_{scenario}.csv")
    out["positive_folds"] = {key: int(sum(1 for row in rows.values()
                                          if row["mean_bp"] is not None and row["mean_bp"] > 0))
                             for key, rows in out["per_fold"].items()}
    return out


def execute(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.RUNS / "fold_ledgers"
    out.mkdir(parents=True, exist_ok=True)
    variant = json.loads((common.V3 / "residual_anchor" / "variant.json").read_text())
    common.dump(out / "variant.json", variant)
    common.dump(out / "registration.json", {
        "registration": common.REGISTRATION,
        "digest": common.registration_digest(),
    })

    events = signal.load_events()
    prepared = signal.prepare(events)
    index = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    symbols = sorted(events["instrument"].unique())
    panels = factors(index, symbols, prepared)
    panels["event"].to_csv(out / "factor_event.csv")
    panels["daily"].to_csv(out / "factor_daily.csv")

    records = []
    for fold in range(4):
        record = run_fold(variant, fold, out, panels)
        common.dump(out / f"fold{fold}.json", record)
        records.append(record)
        print(f"fold{fold}: event-base {record['paired']['event-base']['mean_bp']:+.4f} bp/day "
              f"| daily_event-base {record['paired']['daily_event-base']['mean_bp']:+.4f} "
              f"| days {record['paired']['event-base']['days']}", flush=True)

    summary = {"folds": records, "scenarios": {}}
    for scenario in SCENARIOS:
        summary["scenarios"][scenario] = _pooled(records, out / "ledgers", scenario)
    summary["registered"] = {
        "weight": common.WEIGHT, "bar_bp_per_day": common.BAR_BP_PER_DAY,
        "block": common.BLOCK, "blocks": list(common.BLOCKS),
        "registration_digest": common.registration_digest(),
    }
    summary["fingerprints"] = {
        "code": common.digests(), "data": common.data_fingerprint(),
    }
    common.dump(out / "summary.json", summary)
    return summary
