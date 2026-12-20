"""Is 2026 even a usable confirmation window? Answer before spending it.

Nothing here reads a return. The questions are structural: how many rebalance events
the window contains, how many complete blocks, whether the PIT pool and the five
members are covered, and what resolution the band rule would have at that length.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from factor_common.grouping import target_weights

from . import common


def _grid(stage, panel: pd.DataFrame, window) -> dict:
    prof = common.profile()
    targets = target_weights(panel, prof)["long_short"]
    maturity = pd.Timestamp(window[1])
    end = maturity - pd.Timedelta(days=1 + prof.rebalance_days)
    delay = pd.Timedelta(days=int(prof.signal_delay_days))
    grid = ((targets.index + delay - pd.Timestamp(prof.anchor_date)).days
            % prof.rebalance_days) == 0
    active = grid & (targets.index >= pd.Timestamp(window[0])) & (targets.index <= end) \
        & targets.notna().any(axis=1)
    dates = targets.index[np.asarray(active)]
    return {"rebalances": int(len(dates)),
            "first": dates[0].date().isoformat() if len(dates) else None,
            "last": dates[-1].date().isoformat() if len(dates) else None,
            "last_mature_signal": (maturity - pd.Timedelta(days=1 + prof.rebalance_days)).date().isoformat(),
            "maturity": maturity.date().isoformat(),
            "phase_offsets": sorted({int(((date + pd.Timedelta(days=1)
                                          - pd.Timestamp(prof.anchor_date)).days)
                                     % prof.rebalance_days) for date in dates})}


def execute(window=None) -> dict:
    started = time.perf_counter()
    end = common.data_end()
    window = window or [common.OOS[0], end.date().isoformat()]
    stage = common.stage(with_labels=False, out=common.OUT)
    members = common.base_members()
    grammar = common.grammar()
    panels = {"base": stage.values([members], grammar)}
    for member in members:
        panels[f"member_{member['name']}"] = stage.values([[member]], grammar)

    grid = _grid(stage, panels["base"], window)
    index = stage.open.index

    coverage = {}
    for name, values in panels.items():
        finite = np.isfinite(values.to_numpy(dtype=float))
        eligible = stage.eligible.to_numpy(dtype=bool)
        window_rows = (index >= pd.Timestamp(window[0])) & (index <= pd.Timestamp(window[1]))
        coverage[name] = {
            "raw_coverage": float((finite[window_rows] & eligible[window_rows]).sum()
                                  / max(eligible[window_rows].sum(), 1)),
            "months_available": int(pd.Series(index[window_rows]).dt.to_period("M").nunique()),
        }

    # Resolution: scale the band sd measured on 2024-2025 by the square root of the day ratio.
    measured_sd = 3.42
    measured_days = 696
    ratio = np.sqrt(measured_days / max(grid["rebalances"] * 5, 1))
    projected_sd = measured_sd * ratio
    power = {
        "band_sd_measured_2024_2025": measured_sd,
        "band_sd_projected_here": float(projected_sd),
        "derivation": ("sd scales as 1/sqrt(blocks); 2024-2025 had 139 blocks of 5 days, this "
                       "window has its own count, so the projected band width is mechanical"),
        "plus_2_in_projected_sd": float(2.0 / projected_sd),
        "implied_95th_percentile_bp_per_day": float(projected_sd * 1.6448536269514722),
        "reading": ("a level claim worth +2 bp/day sits at "
                    f"{2.0 / projected_sd:.2f} projected sd, so a +2 bp/day arm cannot clear the "
                    "rule on this window alone; only a larger effect can"),
    }

    return {
        "labels_read": 0,
        "window": window,
        "as_of_kline": end.date().isoformat(),
        "data_end_source": "last date in data/crypto_quant.h5",
        "grid": grid,
        "blocks_of_5": int(grid["rebalances"]),
        "signal_days_in_window": int(((index >= pd.Timestamp(window[0]))
                                      & (index <= pd.Timestamp(grid["last_mature_signal"]))).sum()),
        "coverage": coverage,
        "power": power,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
