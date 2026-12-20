"""Historical coefficient of variation of Binance base-asset trading volume.

The signal is available after the UTC daily candle closes. A smaller raw
coefficient is preferred; ``factor_direction=-1`` implements long stable
volume and short bursty volume without changing the supplied formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "volume",
    "hypothesis": "日成交数量稳定可能反映持续参与，阵发成交量可能反映事件驱动的短期关注；低变异系数相对高变异系数应有更高的后续收益。",
    "change": "按用户公式计算币数量 volume 的20日样本标准差/20日均值；窗口20日是未获附录窗口清单前固定的复现版本。",
    "expected": "低CV做多、高CV做空；需与成交量水平和成交笔数阵发性区分。",
    "reproduction_scope": "用户给出的公式与方向；原附录8个窗口及最终选入版本未披露，不能声称完全复现原文组合。",
    "evidence_plan_ref": "outputs/volume_coeff_var_replication_20261008/evidence_plan.json#volume_coeff_var_20d_3d10g_20261008_v1",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "volume_instability", "statement": "币数量 volume 的尾随日度变异系数"},
    "context": None,
    "qualities": [],
    "direction": {"id": "premium", "statement": "稳定成交量多、阵发成交量空"},
    "output": {"id": "rank", "statement": "每日每币一个CV分数"},
    "semantic_key": "volume_instability|-|-|premium|rank",
    "mechanism": "持续交易参与可能降低流动性供给的不确定性；阵发性成交可能对应事件驱动或投机关注。该统计量不能单独识别交易者动机。",
    "fields": ["volume"],
    "expected_horizon": "3d",
    "search_mode": "replication",
    "invalidation": "固定20日代理在预定3日持有期失败，只否定该版本，不否定其余未披露窗口。",
    "MECHANISM_CARD": {
        "mechanism_id": "trading_participation_stability",
        "proxy_id": "base_volume_cv_20d",
        "actors_and_constraint": "不同币的买卖双方与流动性提供者面对持续或阵发性的成交需求。",
        "payoff_channel": "稳定参与可能降低执行不确定性；阵发交易可能伴随临时注意力溢价。",
        "state_and_timing": "使用信号日及此前19个完整UTC日的币数量；信号日结束后可得，次日开盘执行。",
        "observable_mapping": "Binance永续K线 volume 是币数量；rolling std/mean 衡量相对波动，不是成交量水平。",
        "competing_explanation": "高CV可能是新上市或基本面信息到达，后续收益方向可能相反。",
        "novel_prediction": "原始CV与3日后续相对收益负相关。",
        "minimal_test": "固定20日、3天调仓、10组、历史top50；IS 2024-2025，随后按用户要求归档全段报告。",
        "source_and_transfer": "公式与方向由用户提供；未取得附录8个具体窗口及原始入选名单。",
    },
}

TYPE = "regular"
META = {
    "factor_name": "VolumeCoeffVar",
    "author": "local",
    "level": "daily",
    "category": "volume",
    "description": "20-day CV of Binance base-asset volume; prefer lower CV",
}
SETTING = {
    "data_needed": ["volume"],
    "universe": "historical_top50",
    "warmup_bars": 20,
    "preprocessing": "none",
    "params": {"window": 20, "std_ddof": 1},
    "factor_direction": -1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return std_w(volume) / mean_w(volume), using only days through t."""

    window = SETTING["params"]["window"]
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer >= 2")
    volume = data_ctx["volume"].astype("float64")
    # An absent or placeholder candle is not evidence of stable trading.
    volume = volume.where(np.isfinite(volume) & (volume > 0))
    trailing = volume.rolling(window=window, min_periods=window)
    mean = trailing.mean()
    std = trailing.std(ddof=SETTING["params"]["std_ddof"])
    return (std / mean.where(mean > 0)).replace([np.inf, -np.inf], np.nan)
