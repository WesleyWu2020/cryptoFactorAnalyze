"""Reproduce the supplied 20-day negative dollar-volume population variance.

Use UTC daily sums of five-minute close*volume, approximating the original
Bybit one-minute dollar_volume. Preserve the original shift(1) and float32
rounding. Signal D uses observations through D-1; execution remains D+1 open.
"""
import numpy as np

ITER_NOTE = {
    "op_type": "add_factor", "hypothesis": "低成交金额方差对应较稳定资金参与；绝对规模也可能主导排序。",
    "change": "按用户给定原式复现20日总体方差负值，保留shift(1)；逐根5m close*volume汇总。",
    "expected": "相同5m输入应与原始代码每日值一致；不调参，不作新alpha接受判断。",
    "purpose": "fixed-definition retrospective reproduction requested by user",
}
SEMANTIC_PLAN = {
    "event": {"id": "volume_instability", "statement": "日成交金额20日总体方差"},
    "context": None, "qualities": [],
    "direction": {"id": "premium", "statement": "负方差高值优先"},
    "output": {"id": "rank", "statement": "每日每币原始分数供截面分组"},
    "semantic_key": "volume_instability|-|-|premium|rank",
    "fields": ["dollar_volume_5m_daily"], "expected_horizon": "1d", "search_mode": "explore",
    "mechanism": "成交金额稳定性的价格代理，绝对量纲使其同时暴露于流动性规模。",
    "invalidation": "本次仅复现固定定义；未检验的机制不作否决。",
}
MECHANISM_CARD = {
    "participants_and_constraint": "交易资金可能阵发进入；成交金额不能识别参与者身份。",
    "timing": "D-1及之前20日统计，在D标记，现有框架D+1开盘执行。",
    "competing_explanation": "低方差可能只是绝对成交金额低，而非稳定性溢价。",
    "minimal_test": "仅用户给定20日/ddof0/正方向定义，2024-01-01..2026-10-03回溯；不搜索参数。",
}

TYPE = "regular"
META = {"factor_name": "crypto_alpha_dollar_volume_var", "author": "wesleywu",
        "level": "daily", "category": "liquidity",
        "description": "Negative 20d variance of UTC sum(close_5m*volume_5m), original lag=1"}
SETTING = {"data_needed": ["dollar_volume_5m_daily"], "universe": "historical_top50",
           "warmup_bars": 21, "preprocessing": "none", "params": {"window_days": 20}, "factor_direction": 1}


def calc_factor(data_ctx):
    daily = data_ctx["dollar_volume_5m_daily"].clip(lower=0)
    window = SETTING["params"]["window_days"]
    variance = daily.rolling(window, min_periods=window).var(ddof=0).shift(1)
    return -variance.replace([np.inf, -np.inf], np.nan).astype(np.float32)
