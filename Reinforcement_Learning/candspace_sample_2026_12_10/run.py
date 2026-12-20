"""One full-cost ledger pass over the pooled window, for the base and every candidate.

This is the only place in the round that reads a return. It runs once, after the
registration is frozen and the label-free gates have passed, and it computes
every arm — including the candidates that would rank last — so the comparison
stays exhaustive.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning.candspace_2026_12_10 import ledger as prior_ledger
from Reinforcement_Learning.dfq_v2 import grammar2
from Reinforcement_Learning.dfq_v2.acceptance import _accounts

from . import common

ARMS = ("base",) + common.CANDIDATE_NAMES
SCENARIOS = ("gross", "trading_net", "all_costs")
DECOMPOSITION = ("price_pnl", "funding_cashflow", "fee", "slippage")


def _path(ledger_dir: Path, name: str, scenario: str = "all_costs",
          book: str = "long_short") -> Path:
    """``dfq_v2.acceptance._accounts`` prefixes its files with ``stage.name``.

    The archived round's stage happened to be called ``score``, which is why that
    round's reader hardcodes ``score_``. This round's stage is ``pooled_is``, so
    the prefix has to come from the stage name rather than a constant — the stage
    name is part of the frozen registration and may not be renamed to fit a
    hardcoded path.
    """
    return Path(ledger_dir) / f"{common.STAGE}_{name}_{book}_{scenario}.csv"


def _read(ledger_dir: Path, name: str, scenario: str = "all_costs",
          book: str = "long_short") -> pd.Series:
    frame = pd.read_csv(_path(ledger_dir, name, scenario, book), parse_dates=["date"])
    return frame.set_index("date")["return"].astype(float)


def _read_frame(ledger_dir: Path, name: str, scenario: str = "all_costs",
                book: str = "long_short") -> pd.DataFrame:
    frame = pd.read_csv(_path(ledger_dir, name, scenario, book), parse_dates=["date"])
    return frame.set_index("date")


def execute(out: Path | None = None) -> dict:
    out = Path(out) if out is not None else common.RUNS / "ledger"
    prereg_path = common.RUNS / "prereg.json"
    if not prereg_path.exists():
        raise RuntimeError("freeze the registration before running the ledger")
    prereg = common.load(prereg_path)
    if prereg["digest"] != common.registration_digest():
        raise RuntimeError("prereg digest does not match the registered design")
    gate_path = common.AUDITS / "gates.json"
    if not gate_path.exists() or not common.load(gate_path)["passed"]:
        raise RuntimeError("label-free gates have not passed; refusing to read returns")

    out.mkdir(parents=True, exist_ok=True)
    from . import gates
    stage = gates.stage_for(with_labels=True, cache=32)
    grammar = grammar2.make_grammar(common.load(common.V3 / "residual_anchor" / "variant.json"))
    eligible = stage.eligible

    base = stage.values([common.base_members()], grammar)
    built = {}
    from Reinforcement_Learning.candspace_2026_12_10 import panels as prior_panels
    built = prior_panels.build(stage)

    arms = {"base": base}
    for name in common.CANDIDATE_NAMES:
        arms[name] = prior_ledger.overlay(base, built[name], eligible)

    series, reports = {}, {}
    for name in ARMS:
        reports[name] = _accounts(arms[name], stage, out, name)
        series[name] = {scenario: _read(out, name, scenario) for scenario in SCENARIOS}

    zero = prior_ledger.overlay(base, built[common.CANDIDATE_NAMES[0]], eligible, weight=0.0)
    _accounts(zero, stage, out, "zeroweight")
    identity = {}
    for book in ("long_short", "long_only"):
        for scenario in SCENARIOS:
            left = _read(out, "zeroweight", scenario, book)
            right = _read(out, "base", scenario, book)
            both = left.notna() & right.notna()
            identity[f"{book}:{scenario}"] = {
                "days": int(both.sum()),
                "max_abs_diff": float(np.max(np.abs(left[both] - right[both]))) if both.any() else 0.0,
                "dates_equal": bool(left.index.equals(right.index))}

    baseline = series["base"]["all_costs"]
    record = {
        "window": list(common.WINDOW),
        "score_dates": int(len(stage.sample)),
        "first_signal": stage.open.index[stage.sample][0].date().isoformat(),
        "last_signal": stage.open.index[stage.sample][-1].date().isoformat(),
        "columns": int(stage.open.shape[1]),
        "eligible_coin_days": int(eligible.to_numpy()[stage.sample].sum()),
        "base_members": [member["name"] for member in common.base_members()],
        "base_mean_bp": float(baseline.mean()) * 1e4,
        "zero_weight_identity": identity,
        "account_status": {name: reports[name]["long_short"]["all_costs"]["status"] for name in ARMS},
        "candidates": {},
    }
    for name in common.CANDIDATE_NAMES:
        diff = (series[name]["all_costs"] - baseline).dropna()
        diff.rename("diff").to_frame().assign(date=diff.index).to_csv(
            out / f"paired_{name}-base_all_costs.csv", index=False)
        frame = _read_frame(out, name)
        base_frame = _read_frame(out, "base")
        decomposition = {column: {"mean_bp": float((frame[column] - base_frame[column]).dropna().mean()) * 1e4}
                         for column in DECOMPOSITION}
        record["candidates"][name] = {
            "days": int(len(diff)),
            "mean_bp": float(diff.mean()) * 1e4 if len(diff) else None,
            "decomposition": decomposition,
            "turnover": float(frame["trade_notional"].mean()) if "trade_notional" in frame else None,
            "account_status": reports[name]["long_short"]["all_costs"]["status"],
        }
    common.dump(out / "window.json", record)
    common.dump(common.RUNS / "registration_used.json",
                {"digest": common.registration_digest(), "data": common.data_fingerprint(),
                 "note": "written by the ledger, i.e. the fingerprint actually used for the read"})
    return record
