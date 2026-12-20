"""Frozen 2026 acceptance settings backed by the stable matched-null estimator.

The implementation lives in ``Reinforcement_Learning.mining.acceptance``. This
module only supplies the historical K=8 rule, h=5 grid and execution settings so
old callers and archived development replays keep their original contract.
"""
from __future__ import annotations

import pandas as pd

from Reinforcement_Learning.mining import acceptance as stable

from . import common


def null_panel(panel: pd.DataFrame, eligible: pd.DataFrame, shift: int) -> pd.DataFrame:
    return stable.null_panel(panel, eligible, shift)


def account(stage, panel: pd.DataFrame, window) -> pd.Series:
    return stable.account(stage, panel, window, profile=common.profile(),
                          strict_execution_prices=common.STRICT_EXECUTION_PRICES)


def decide(z: float | None, beats: int, halves_above: bool, *, k: int = common.K_NULLS) -> dict:
    return stable.decide(z, beats, halves_above, k=k, rule=common.RULE)


def _block_se(series: pd.Series) -> float:
    """Historical private helper retained for callers from the frozen package."""
    return stable.block_se(series, block=common.BLOCK, draws=common.BOOTSTRAP, seed=common.SEED)


def halves(series: pd.Series, window) -> dict:
    return stable.halves(series, window)


def evaluate(stage, panels: dict, window, *, k: int = common.K_NULLS,
             nulls: dict | None = None) -> dict:
    return stable.evaluate(
        stage,
        panels,
        window,
        profile=common.profile(),
        horizon_days=common.HORIZON,
        k=k,
        nulls=nulls,
        rule=common.RULE,
        block_days=common.BLOCK,
        bootstrap=common.BOOTSTRAP,
        seed=common.SEED,
        strict_execution_prices=common.STRICT_EXECUTION_PRICES,
    )
