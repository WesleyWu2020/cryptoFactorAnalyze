"""Three fixed, direction-aligned GP ranks combined into one daily score.

Research candidate only. The component set and equal weights were frozen in
``outputs/superalpha_three_leg_20260930/experiment.md`` before this evaluation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from factor_analyse.factor_mining.GP_Factor import (
    GP_0006a47b612eaf9b,
    GP_a37c60cf4492e9f1,
    GP_d3bb94b552df08af,
)


SEMANTIC_PLAN: dict = {
    "event": {"id": "large_move+overnight_intraday_split+range_level+taker_imbalance",
              "statement": "收益路径、K 线实体路径、主动成交与振幅关系的固定三源组合"},
    "context": {"id": "-", "statement": "无条件市场状态"},
    "qualities": [],
    "direction": {"id": "relative_value", "statement": "交易方向统一后做多高综合排名、做空低综合排名"},
    "output": {"id": "rank", "statement": "三腿逐日截面百分位排名等权平均"},
    "mechanism": "三个经验信号的测量噪声若不完全重叠，等权排序可提高稳健性；GP 公式本身不构成因果解释。",
    "fields": ["close", "high", "low", "open", "taker_buy_base_volume", "volume"],
    "expected_horizon": "1d",
    "invalidation": "IS 任一硬门槛未通过，或与库内因子平均日截面 |rho| >= 0.85；增量另与固定两腿对照比较。",
    "search_mode": "exploit",
    "semantic_key": "large_move+overnight_intraday_split+range_level+taker_imbalance|-|-|relative_value|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "gp_signal_diversification",
    "proxy_id": "three_direction_aligned_gp_daily_percentile_ranks",
    "actors_and_constraint": "不直接识别交易主体；假设不同的价格与主动成交代理含有不完全重叠的可交易信息。",
    "payoff_channel": "若三种估计误差的共变较低，等权平均可降低单腿排序噪声；收益通道仍需实证验证。",
    "state_and_timing": "每日收盘后用当日及历史面板排序，次日开盘建仓并持有一天。",
    "observable_mapping": "close/open/high/low 为价格路径直接观测；taker_buy_base_volume/volume 为主动成交占比代理，不能识别知情交易。",
    "competing_explanation": "历史 GP 搜索幸存者在同一训练期的共同过拟合，可导致样本内组合改善但独立样本失效。",
    "novel_prediction": "固定三腿应优于两个现行价格腿的等权对照，并在现行 7 因子基线上提供净收益增量。",
    "minimal_test": "batch=superalpha_three_leg_20260930；一个三腿主候选、一个两腿对照；历史 Top50、每日、5组、固定成本；IS 收益信号截至 2025-12-29；全库相关性与未来函数双门禁；IS 全过才做一次 OOS。",
    "source_and_transfer": "成分选取受此前 2024–2025 IS 审计启发；没有独立外部机制证据，不将 IS 增益当作样本外发现。",
}

ITER_NOTE: dict = {
    "op_type": "compose_factor",
    "hypothesis": "GP_0006 的收益路径、GP_a37 的实体路径、GP_d3 的主动成交/振幅关系在旧 IS 的方向统一截面相关仅 0.15～0.40，等权排名可能降低单腿噪声。",
    "change": "三个冻结 GP 输出按原交易方向翻转，逐日截面百分位排名后等权平均；三腿全有效才输出。",
    "expected": "相对两条现行价格腿的固定等权对照，三腿综合的 IS 扣费 Sharpe 或 ICIR 至少一项改善；可能增加换手和缺失。",
    "parent_iter": "outputs/gp_factor_audit_20260930/report.md",
    "factor_family": "composite",
    "corr_note": "同一冻结 H5 快照重算当前 67 个库内因子，最大 |逐日截面 Spearman 均值|=0.749，命中组成腿 GP_0006；与另两腿分别为 0.718、0.625，属预期组合相关警戒区。",
    "is_result": "2024-01-01～2025-12-29 信号、5组、rb=1：RankIC +0.0632、ICIR +0.1924、t +5.19、trading_net 年化 +58.51%、Sharpe 2.05、最大回撤 12.60%、换手 18.39%、all_costs 年化 +57.99%；固定两腿对照 Sharpe 2.22，故单独交易表现未改善。加入现行7因子等权组合后 IS 净年化 30.7%→36.0%。",
}

TYPE = "regular"
META = {
    "factor_name": "SuperAlpha_GP_ThreeLeg_Factor",
    "author": "local_research",
    "level": "daily",
    "category": "composite",
    "description": "Fixed equal-weight rank ensemble of two live GP legs and one taker/range GP leg",
}
SETTING = {
    "data_needed": ["close", "high", "low", "open", "taker_buy_base_volume", "volume"],
    "universe": "historical_top50",
    "warmup_bars": 166,
    "preprocessing": "none",
    "params": {},
    "factor_direction": 1,
    "context_eligible": True,
    "group_tie_policy": "symmetric_fractional",
}

_COMPONENTS = (
    (GP_0006a47b612eaf9b, "6a2689fe4aa4e6beef1de1272687991190fbdd174bbb88a5134ada06a1dd2984"),
    (GP_a37c60cf4492e9f1, "d6df4a40b28b2e6cb1f21bed8554c649ad5f79ae61e2acb407f6a4473b32a733"),
    (GP_d3bb94b552df08af, "add46c44ad949aa56e15ac98df99820ab4ed28bef7bf35d9753069791bda1fd4"),
)


def _verify_components() -> None:
    for component, expected in _COMPONENTS:
        actual = hashlib.sha256(Path(component.__file__).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"component source changed: {component.META['factor_name']}")


_verify_components()


def combine_rank_legs(legs: tuple[pd.DataFrame, ...], directions: tuple[int, ...]) -> pd.DataFrame:
    """Return the strict-intersection mean of each day's oriented ranks."""
    if len(legs) != 3 or len(directions) != 3 or any(d not in (-1, 1) for d in directions):
        raise ValueError("exactly three legs and three +/-1 directions are required")
    ranks = [
        (leg * direction).replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True, method="average")
        for leg, direction in zip(legs, directions)
    ]
    return (ranks[0] + ranks[1] + ranks[2]) / 3.0


def calc_factor(data_ctx):
    _verify_components()
    legs = tuple(component.calc_factor(data_ctx) for component, _ in _COMPONENTS)
    directions = tuple(component.SETTING["factor_direction"] for component, _ in _COMPONENTS)
    return combine_rank_legs(legs, directions)
