"""Research boundaries and the unchanged factor-mine investment gates."""
import math

import pandas as pd

IS_START = "2024-01-01"
IS_END = "2025-12-31"
PROFILE = {"n_groups": 5, "fee_rate": .0005, "slippage": .001,
           "include_funding": True, "funding_price_mode": "strict"}


def research_window(horizon, *, start=IS_START, maturity_end=IS_END):
    if type(horizon) is not int or horizon not in (1, 3, 5):
        raise ValueError("registered horizon must be one of 1, 3, 5")
    lo, hi = pd.Timestamp(start), pd.Timestamp(maturity_end)
    if (lo != lo.normalize() or hi != hi.normalize() or lo.tzinfo or hi.tzinfo
            or lo < pd.Timestamp(IS_START) or hi > pd.Timestamp(IS_END)
            or lo > hi - pd.Timedelta(days=horizon + 1)):
        raise ValueError("IS readable prices must remain inside 2024..2025")
    return {"signal_start": str(lo.date()),
            "signal_end": str((hi - pd.Timedelta(days=horizon + 1)).date()),
            "label_maturity_end": str(hi.date()), "accounting_end": str(hi.date()),
            "as_of": str(hi.date()), "rebalance_days": horizon,
            "boundary_version": "matured_next_open_v1"}


def _good(value, predicate):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and predicate(value))


def is_failures(performance, direction, correlation):
    sample = performance.get("samples", {}).get("full", {})
    ic = sample.get("ic", {})
    net = performance.get("scenarios", {}).get("trading_net", {}).get("full") or {}
    tests = {
        "metrics_schema": performance.get("metrics_schema_version") == "2",
        "rank_ic_direction": direction in (-1, 1) and _good(
            ic.get("rank_ic_mean"), lambda v: v * direction >= .02),
        "rank_icir": _good(ic.get("rank_icir"), lambda v: abs(v) >= .10),
        "rank_t_stat": _good(ic.get("rank_t_stat"), lambda v: abs(v) >= 2),
        "annual_return": _good(net.get("annual_return"), lambda v: v > 0),
        "sharpe": _good(net.get("sharpe"), lambda v: v >= 1),
        "max_drawdown": _good(net.get("max_drawdown"), lambda v: 0 <= v <= .25),
        "turnover": _good(net.get("turnover"), lambda v: 0 <= v <= 1),
        "pit_coverage": _good(sample.get("coverage", {}).get("mean_joint_coverage"),
                              lambda v: v >= .6),
        "correlation": correlation.get("status") == "complete" and _good(
            correlation.get("max_abs_mean_rho"), lambda v: 0 <= v < .85),
    }
    return [key for key, passed in tests.items() if not passed]


def oos_failures(is_rank_ic, oos_ic, oos_net):
    value = oos_ic.get("rank_ic_mean")
    tests = {
        "direction": _good(value, lambda v: v * is_rank_ic > 0),
        "decay": _good(value, lambda v: abs(v) >= .5 * abs(is_rank_ic)),
        "annual_return": _good((oos_net or {}).get("annual_return"), lambda v: v > 0),
    }
    return [key for key, passed in tests.items() if not passed]
