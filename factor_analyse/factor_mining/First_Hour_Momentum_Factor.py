"""Daily first-hour UTC momentum from twelve observed five-minute bars.

Available at D 01:00 UTC; the daily framework executes at D+1 00:00 UTC.
Missing observations stay NaN. Do not shift signal dates to execution dates.
"""
import pandas as pd

ITER_NOTE = {
    "op_type": "add_factor",
    "hypothesis": "UTC首小时收益的截面方向可能延续，但23小时执行延迟可能削弱关系。",
    "change": "从5分钟模板创建每日首小时简单收益，固定正方向，无平滑或调参。",
    "expected": "框架应保留D日标签并在D+1开盘执行；首小时不完整则NaN。收益是否延续待研究。",
    "purpose": "DIAGNOSTIC_ONLY: framework compatibility; not alpha acceptance",
}

SEMANTIC_PLAN = {
    "event": {"id": "large_move", "statement": "UTC日首小时价格收益"},
    "context": None, "qualities": [],
    "direction": {"id": "continuation", "statement": "固定正方向，用于兼容性测试"},
    "output": {"id": "rank", "statement": "每天每币一个收益分数供截面排序"},
    "semantic_key": "large_move|-|-|continuation|rank",
    "fields": ["open", "close"], "expected_horizon": "1d",
    "search_mode": "explore",
    "mechanism": "首小时买卖压力可能存在延续；价格收益无法识别交易者身份或信息质量。",
    "invalidation": "本次只检验实现与日期契约，不进行投资接受判定。",
}

MECHANISM_CARD = {
    "participants_and_constraint": "持续执行订单的交易者可能分批成交；此身份不能由OHLC直接验证。",
    "return_source": "价格方向可能延续，竞争解释是短期压力随后反转或迅速衰减。",
    "timing": "D日UTC 00:00至01:00观测；框架D+1 00:00执行，存在23小时延迟。",
    "proxy_limit": "仅首小时价格变化，不含订单流、持仓或盘口信息。",
    "minimal_test": {
        "batch_id": "first_hour_framework_20261004", "candidates": ["First_Hour_Momentum_Factor"],
        "direction": 1, "rebalance_days": 1, "n_groups": 5,
        "is_start": "2024-01-02", "is_end": "2024-03-31", "formal_evaluations": 1,
        "support": "完整12根首小时K线且D日历史成分有效；不使用2026 OOS。",
        "decision": "验证契约和日期，不选择最优参数、不宣称有效alpha。",
    },
}

TYPE = "regular"

META = {"factor_name": "First_Hour_Momentum_Factor", "author": "local",
        "level": "daily", "category": "momentum",
        "description": "UTC first-hour momentum from 5m bars (daily next-open execution)"}

SETTING = {"data_needed": ["open", "close"], "data_frequency": "5m",
           "intraday_window_minutes": 60, "universe": "historical_top50",
           "warmup_bars": 0, "preprocessing": "none", "params": {}, "factor_direction": 1}


def calc_factor(data_ctx):
    opens, closes = data_ctx["open"], data_ctx["close"]
    days = pd.DatetimeIndex(opens.index.normalize().unique(), name="date")
    minutes = opens.index.hour * 60 + opens.index.minute
    first_hour = minutes < 60
    hour_opens, hour_closes = opens.loc[first_hour], closes.loc[first_hour]
    day_open = hour_opens.loc[hour_opens.index.minute == 0].copy()
    day_close = hour_closes.loc[hour_closes.index.minute == 55].copy()
    day_open.index = day_open.index.normalize()
    day_close.index = day_close.index.normalize()
    complete = (hour_opens.notna() & hour_closes.notna()).groupby(hour_opens.index.normalize()).sum().eq(12)
    factor = (day_close.reindex(days) / day_open.reindex(days) - 1).where(complete.reindex(days))
    factor.index.name, factor.columns.name = "date", None
    return factor
