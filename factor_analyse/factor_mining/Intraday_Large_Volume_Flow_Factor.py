"""Activity-conditioned taker flow from complete UTC 5-minute days.

The factor is a 20-calendar-day mean of the daily difference between signed
taker flow in the top-quartile quote-volume bars and the remaining bars. The
daily feature is only available after the final 5-minute bar closes; the
framework executes the signal at the next UTC daily open.
"""

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "parent_factor_id": "crypto_alpha_taker_flow_leads_price",
    "batch_id": "intraday_large_volume_flow_20261004",
    "hypothesis": (
        "在高成交额5分钟bar中出现、且连续多日强于其余bar的主动买卖失衡，"
        "比全日净主动流更可能包含持续的信息性需求；若主要是暂时流动性需求，"
        "该排序在D+1开盘后应衰减或反转。预设方向为高值正向。"
    ),
    "change": (
        "用large_volume_flow_5m_daily（当日quote_volume最高25% bar的加权净主动流，"
        "减其余bar的加权净主动流）做20日完整窗口均值；方向+1，不扫阈值或窗口。"
    ),
    "expected": (
        "主候选在3日持有、10组下应正向预测；需区别于Net_Order_Flow_Factor的"
        "20日全日净主动流。该预测跨越近24小时执行延迟，先验不保证成立。"
    ),
    "prior_evidence": (
        "outputs/factor_mine_semantic_log.jsonl中的crypto_alpha_taker_flow_leads_price"
        "及rb3版本在日频代理下未过IS；本轮只检验活动条件化的5m bar代理，不沿用其失败作全称否决。"
    ),
    "formal_is_evaluations": 4,
    "label_looks": 5,
    "boundary_audit": (
        "初次IS与基线命令误把信号日期跑到2025-12-31；rb=3标签对2025-12-28..31"
        "使用了2026-01-01..04开盘价。两次输出仅留审计、不用于最终IS门槛；"
        "已按exit<=2025-12-31将IS信号截止修正为2025-12-27后各重跑一次。"
    ),
    "oos_result": {
        "evaluation_count": 1,
        "report_path": "reports/Intraday_Large_Volume_Flow_Factor_3d_57972efaf10e238e.html",
        "split_date": "2026-01-01",
        "oos_signal_dates": 272,
        "last_signal_date": "2026-09-29",
        "requested_market_data_end": "2026-10-03",
        "rank_ic_mean": 0.0285,
        "rank_icir": 0.1635,
        "t_stat": 1.3538,
        "trading_net_annual_return": -0.1434,
        "trading_net_sharpe": -0.2781,
        "trading_net_max_drawdown": 0.2433,
        "trading_net_turnover": 0.2068,
        "rankic_half_is_threshold": 0.036298575,
        "rankic_half_is_gate_pass": False,
        "trading_net_return_gate_pass": False,
        "boundary_exposure": "初次IS错误使用2025-12-28..31信号，其标签读取2026-01-01..04开盘价；报告已排除正式IS门槛，但这些价格与OOS起点重叠。",
        "decision_class": "FAIL_OOS_BOUNDARY_EXPOSED",
    },
}

SEMANTIC_PLAN: dict = {
    "event": {
        "id": "conditional_minutes",
        "statement": "每日最高quote_volume四分位bar相对其余bar的净主动流差",
    },
    "context": None,
    "qualities": [{"id": "persistence", "statement": "完整20日均值，要求20个有效币日"}],
    "direction": {"id": "continuation", "statement": "高活动bar的净主动买流相对更强时预测后续跑赢"},
    "output": {"id": "rank", "statement": "截面排序，每币每日一个分数"},
    "semantic_key": "conditional_minutes|-|persistence|continuation|rank",
    "mechanism": "高活动时段的主动流可能更具信息性并反映持续需求；也可能是随后被库存管理反向交易的暂时压力。",
    "fields": ["large_volume_flow_5m_daily"],
    "expected_horizon": "3 calendar days",
    "search_mode": "explore",
    "invalidation": "在有效样本和覆盖充足时，若预设正向IC/收益不成立，则只否定该5m条件流代理在指定IS与成本口径下的预测，不否定所有主动流关系。",
    "MECHANISM_CARD": {
        "mechanism_id": "taker_flow_leads_price",
        "proxy_id": "top_quartile_activity_bar_flow_minus_rest_20d",
        "actors_and_constraint": (
            "急迫或信息型交易可能集中在高活动bar；5m成交额仅是活动强度代理，"
            "不识别账户身份、机构、大单或知情交易。"
        ),
        "payoff_channel": (
            "若高活动bar净买流对应尚未完成的信息定价，价格可能在D+1开盘后的"
            "3日持有窗口继续调整；若只是短暂需求冲击，做市库存回补会带来反转。"
        ),
        "state_and_timing": (
            "高成交额bar相对同日其余bar的流量差连续20个有效日偏正时预测跑赢；"
            "信号需等D全日bar收完后可用，D+1开盘入场，持有3天。"
        ),
        "observable_mapping": (
            "quote_volume top-quartile筛选→高活动5m bar（代理）；"
            "taker_buy_quote_volume→主动买额（直接字段）；"
            "2*buy/quote_volume-1→有符号主动流（推导代理）。"
            "不可观测订单簿、账户身份与真实信息优势。"
        ),
        "competing_explanation": (
            "高活动主动流是短暂流动性需求，随后库存回补使其反转；"
            "已有日频flow-leads-price的rb3版本在IS为负，故本次正向预测风险明确。"
        ),
        "novel_prediction": (
            "相较已测试的全日主动流领先代理，最高成交额四分位bar相对其余bar的"
            "净主动流差应改变截面排序，并在IS中表现为正向3日净收益。"
        ),
        "minimal_test": {
            "batch_id": "intraday_large_volume_flow_20261004",
            "candidates": ["Intraday_Large_Volume_Flow_Factor"],
            "contrast": ["Net_Order_Flow_Factor（现有20日全日净主动流，DIAGNOSTIC_ONLY）"],
            "direction": 1,
            "rebalance_days": 3,
            "n_groups": 10,
            "is_start": "2024-01-01",
            "is_end": "2025-12-27 signal; execution/label prices through 2025-12-31",
            "support": "每个日内终端严格要求UTC完整288根bar；20日均值需20个有效日；原始top50 point-in-time宇宙；主候选IS coverage至少0.6。",
            "budget": "四次IS标签查看（主候选初次/边界修正各一次、预登记基线初次/边界修正各一次），以及一次预登记OOS；两次初始IS结果含边界OOS价格，仅留审计。有效IS判定用修正后两次；不扫方向/窗口/阈值/horizon。",
            "stop_rule": "主候选按2025-12-27信号终点重跑后若任一IS硬门槛失败则停止本批；基线只做诊断，不因其结果选择新参数。",
        },
        "source_and_transfer": (
            "Barucci et al., Market impact and efficiency in cryptoassets markets, Digital Finance (2023), "
            "DOI 10.1007/s42521-023-00095-9。该研究在2019-2020 BTC/ETH等现货市场发现"
            "USDT交易对的短周期订单流影响与其他市场异质，且滞后流量可有库存反转；"
            "这只支持把信息流与暂时压力作为竞争解释，不直接证明本研究的perp截面3日收益。"
        ),
    },
}

DATA_PLAN: dict = {
    "input_mode": "daily_from_5m_features",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "outputs/factor_mine_intraday_flow_20261004/source_snapshot.json",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), exactly 288 closed bars per symbol-day",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3",
    "window_units": {"intraday": "within-day 5m bars", "smoothing": "20 calendar days"},
    "quality_policy": (
        "closed_utc_288_v2; invalid/missing/excluded symbol-days remain NaN; "
        "20-day mean requires 20 finite daily values; no fill"
    ),
    "aggregation_version": "closed_utc_288_v2",
}

TYPE = "regular"

META = {
    "factor_name": "Intraday_Large_Volume_Flow_Factor",
    "author": "local",
    "level": "daily",
    "category": "order_flow",
    "description": "20d mean of signed taker-flow difference on high-activity vs other 5m bars",
}

SETTING = {
    "data_needed": ["large_volume_flow_5m_daily"],
    "data_frequency": "daily",
    "universe": "historical_top50",
    "warmup_bars": 19,
    "preprocessing": "none",
    "params": {"window_days": 20},
    "factor_direction": 1,
}


def calc_factor(data_ctx):
    """Return the trailing 20-day mean of the fixed GA large-activity-flow terminal."""
    daily_flow_difference = data_ctx["large_volume_flow_5m_daily"].astype("float64")
    window = SETTING["params"]["window_days"]
    return daily_flow_difference.rolling(window=window, min_periods=window).mean()
