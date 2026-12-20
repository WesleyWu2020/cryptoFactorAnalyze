"""Reproduce original weighted 1/5/20-day turnover convergence and lag.

turnover is USDT amount (Binance quote_volume), not turnover ratio. Daily sums
come from observed five-minute bars. Keep exp(-0.3*i) weights, all-window
validity, shift(1), sign and float32 rounding from the supplied source.
"""
import numpy as np
import pandas as pd

ITER_NOTE = {
    "op_type": "add_factor", "hypothesis": "不同窗口成交金额均线接近可能表示参与度趋稳；规模效应是竞争解释。",
    "change": "复现1/5/20日均线指数加权标准差的负log1p，保留shift(1)，turnover映射quote_volume。",
    "expected": "相同5m输入下日频结果应与原始函数一致；权重及方向固定，无调参。",
    "purpose": "fixed-definition retrospective reproduction requested by user",
}
SEMANTIC_PLAN = {
    "event": {"id": "volume_instability", "statement": "成交金额多窗口均线的加权离散度"},
    "context": None, "qualities": [],
    "direction": {"id": "premium", "statement": "成交金额均线收敛高值优先"},
    "output": {"id": "rank", "statement": "每币每日原始分数供截面排序"},
    "semantic_key": "volume_instability|-|-|premium|rank",
    "fields": ["turnover_5m_daily"], "expected_horizon": "1d", "search_mode": "explore",
    "mechanism": "多窗口参与度接近的价格代理；原式非相对离散度，可能主要反映成交规模。",
    "invalidation": "固定定义复现，不由单段表现外推完整机制。",
}
MECHANISM_CARD = {
    "participants_and_constraint": "交易资金参与变化可导致成交金额均线发散；无法由成交金额识别具体身份。",
    "timing": "D日分数只用D-1及以前数据；框架D+1开盘成交。",
    "competing_explanation": "低绝对成交金额天然导致标准差低，不等同资金结构改善。",
    "minimal_test": "用户原式windows=(1,5,20), decay=.3, positive direction, 1d; 全区间固定复现，无搜索。",
}

TYPE = "regular"
META = {"factor_name": "crypto_alpha_dollar_volume_convergence_factor", "author": "wesleywu",
        "level": "daily", "category": "liquidity",
        "description": "Weighted turnover MA convergence (1/5/20d, exp decay=.3), original lag=1"}
SETTING = {"data_needed": ["turnover_5m_daily"], "universe": "historical_top50",
           "warmup_bars": 21, "preprocessing": "none",
           "params": {"windows": (1, 5, 20), "weight_decay": .3}, "factor_direction": 1}


def calc_factor(data_ctx):
    daily = data_ctx["turnover_5m_daily"].clip(lower=0)
    windows = SETTING["params"]["windows"]
    weights = np.exp(-SETTING["params"]["weight_decay"] * np.arange(len(windows), dtype=np.float64))
    weights /= weights.sum()
    values = np.stack([daily.rolling(w, min_periods=w).mean().to_numpy(dtype=np.float64) for w in windows])
    valid = np.isfinite(values)
    w = weights[:, None, None]
    valid_w_sum = np.where(valid, w, 0.).sum(axis=0)
    weighted_sum = np.where(valid, values*w, 0.).sum(axis=0)
    mean = np.divide(weighted_sum, valid_w_sum, out=np.full(daily.shape, np.nan), where=valid_w_sum>0)
    sq_diff = np.where(valid, (values-mean)**2, 0.)
    variance = np.divide((sq_diff*w).sum(axis=0), valid_w_sum,
                         out=np.full(daily.shape, np.nan), where=valid_w_sum>0)
    raw = np.where(valid.all(axis=0), -np.log1p(np.sqrt(variance)), np.nan)
    factor = pd.DataFrame(raw, index=daily.index, columns=daily.columns).shift(1)
    return factor.replace([np.inf, -np.inf], np.nan).astype(np.float32)
