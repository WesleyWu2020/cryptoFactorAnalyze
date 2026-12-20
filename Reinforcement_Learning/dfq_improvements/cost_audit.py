"""Absolute cost-level audit for the base account and the top-5 basket.

The paired candidate differences live in the validation/test artifacts; this
module records the *absolute* ledger levels (turnover, fee, slippage, funding,
net bp) of the base A2 account and the equal-weight top-5 basket under each
target-cost variant, so the cost saving from longer holding or a no-trade band
can be read directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from Reinforcement_Learning import runner
from Reinforcement_Learning.dfq_improvements import cost_eval, source_panels
from Reinforcement_Learning.dfq_robustness import common, selection
from Reinforcement_Learning.pool import normalize


def _stats(book):
    monthly = book.net_bp.groupby(book.net_bp.index.to_period("M")).mean()
    return {"net_bp": float(book.net_bp.mean()),
            "price_pnl_bp": float(book.price_pnl_bp.mean()),
            "funding_bp": float(book.funding_bp.mean()),
            "fee_bp": float(book.fee_bp.mean()),
            "slip_bp": float(book.slip_bp.mean()),
            "turnover": float(book.turnover.mean()),
            "positive_months": int((monthly > 0).sum()), "months": int(len(monthly)),
            "net_std": float(book.net_bp.std(ddof=1))}


def audit(out, workers=None):
    out = Path(out)
    shortlist = runner.load(out / "shortlist.json")
    base = shortlist["base"]
    magnitude = float(shortlist["magnitude"]["new"])
    rows = []
    for profile, role, start, end in (
            ("2025", "validation", "2025-01-01", "2025-12-31"),
            ("2026", "test", "2026-01-01", "2026-12-06")):
        market = source_panels.data_market(role)
        eligible = market.eligible
        eligible_np = eligible.to_numpy()
        scores = None
        for member in base:
            z = normalize(source_panels.values(market, member).to_numpy(), eligible_np, fill=True)
            scores = member["weight"] * z if scores is None else scores + member["weight"] * z
        scores = pd.DataFrame(scores, index=eligible.index, columns=eligible.columns)
        account = common.Account(market, pd.Timestamp(start), pd.Timestamp(end))
        tradable = market.eligible.reindex(account.days)
        base_targets = account.targets(scores)
        for variant in cost_eval.VARIANTS:
            book = account.run(cost_eval.apply_variant(base_targets, variant, tradable))
            rows.append({"profile": profile, "subject": "base", "variant": variant, **_stats(book)})
        accepted = shortlist["accepted"]
        for arm in ("joint_ppo", "joint_random"):
            ordered = sorted([row for row in accepted if row["arm"] == arm],
                             key=lambda row: row["rank_in_arm"])[:5]
            if not ordered:
                continue
            signed, zdfs = [], {}
            for row in ordered:
                member = {"name": f"{row['arm']}_{row['key'][:8]}", "formula": row["formula"],
                          "ast": row["ast"], "rpn": row["rpn"],
                          "weight": float(np.sign(row["direction"]) * 0.1)}
                raw = source_panels.values(market, member)
                zdfs[row["key"]] = pd.DataFrame(normalize(raw.to_numpy(), eligible_np, fill=True),
                                                index=eligible.index, columns=eligible.columns)
                signed.append(selection.Candidate(member, row["key"], row["arm"], 0))
            combined = selection.combine(scores, signed, zdfs, eligible, magnitude)
            targets = account.targets(combined)
            for variant in cost_eval.VARIANTS:
                book = account.run(cost_eval.apply_variant(targets, variant, tradable))
                rows.append({"profile": profile, "subject": f"{arm}_top5", "variant": variant,
                             **_stats(book)})
        del market
    frame = pd.DataFrame(rows)
    folder = out / "diagnostics"
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder / "cost_layer_absolute.csv", index=False)
    runner.dump(folder / "cost_layer_absolute.json", {"rows": rows})
    print(frame.round(3).to_string(), flush=True)
    return frame
