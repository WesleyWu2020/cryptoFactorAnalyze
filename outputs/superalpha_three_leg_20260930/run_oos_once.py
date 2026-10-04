"""One frozen 2026 holdout validation of the fixed SuperAlpha formula."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from factor_common import FactorManager

OUT = Path(__file__).resolve().parent
RESULT = OUT / "oos_validation.json"
FACTOR = OUT / "SuperAlpha_GP_ThreeLeg_Factor.py"
H5 = ROOT / "outputs" / "gp_factor_audit_20260930" / "crypto_quant_snapshot.h5"
REPORTS = ROOT / "reports" / "superalpha_three_leg_20260930"


def compact_ic(block):
    return {key: value for key, value in block.items() if key != "daily"}


def main():
    if RESULT.exists():
        raise SystemExit(f"holdout already evaluated: {RESULT}")
    factor_hash = hashlib.sha256(FACTOR.read_bytes()).hexdigest()
    h5_hash = hashlib.sha256(H5.read_bytes()).hexdigest()
    manager = FactorManager(h5_path=H5, base_dir=REPORTS / "factor_results", reports_dir=REPORTS)
    result = manager.evaluate(
        FACTOR,
        params={
            "start": "2024-01-01", "end": "2026-09-27", "split_date": "2026-01-01",
            "rebalance_days": 1, "n_groups": 5, "funding_price_mode": "strict",
        },
        plot=True,
    )
    perf = result["factor_performance"]
    train = compact_ic(perf["samples"]["in_sample"]["ic"])
    holdout = compact_ic(perf["samples"]["out_of_sample"]["ic"])
    train_rank = train["rank_ic_mean"]
    holdout_rank = holdout["rank_ic_mean"]
    net = perf["scenarios"]["trading_net"]["out_of_sample"]
    gates = {
        "rankic_same_sign": train_rank is not None and holdout_rank is not None and train_rank * holdout_rank > 0,
        "rankic_retention_at_least_half": train_rank is not None and holdout_rank is not None and abs(holdout_rank) >= .5 * abs(train_rank),
        "trading_net_annual_positive": net["annual_return"] is not None and net["annual_return"] > 0,
    }
    summary = {
        "status": result["status"],
        "factor_source_sha256": factor_hash,
        "h5_sha256": h5_hash,
        "signal_window": ["2024-01-01", "2026-09-27"],
        "execution_tail_end": "2026-09-29",
        "split_date": "2026-01-01",
        "in_sample_ic": train,
        "out_of_sample_ic": holdout,
        "in_sample_trading_net": perf["scenarios"]["trading_net"]["in_sample"],
        "out_of_sample_trading_net": net,
        "out_of_sample_all_costs": perf["scenarios"]["all_costs"]["out_of_sample"],
        "gates": gates,
        "oos_verified": result["status"] == "complete" and all(gates.values()),
        "report_path": str(result["paths"]["report_path"]),
    }
    RESULT.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "in_sample_ic", "out_of_sample_ic", "out_of_sample_trading_net", "gates", "oos_verified", "report_path")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
