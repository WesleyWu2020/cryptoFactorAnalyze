"""Funding-settlement window squeeze vs deleverage (raw 5m -> daily, rb=3).

Batch batch_5m_fundingsession_20261007 / A: Binance USDT perps settle funding
every 8h on the canonical UTC 00/08/16 grid for the modal contract (6h cadence
at 04/12/20 exists for a subset; fixed windows are a registered proxy
limitation — for non-8h coins the window statistic degrades to generic
session behavior). When funding > 0, longs pay shorts: crowded longs have an
incentive to deleverage into settlement. If the pre-settlement sell pressure is
ABSORBED (price holds while taker sell volume prints ahead of settlement), the
squeeze continues and the coin should outperform over the next 3 days
(direction=+1). If the sell pressure is NOT absorbed, deleverage continues
down (competing explanation; distinguishes the two tails of the interaction).

Score = rank_cs(funding_D) * absorption_D:
- absorption_D = fraction of the day's taker sell volume that printed inside
  pre-settlement windows (UTC [06:00,08:00), [14:00,16:00), [22:00,24:00))
  whose window return (first-bar close -> last-bar close) was >= 0.
- funding_D = daily mean funding rate (T3, D-day settlement mean — usable as
  signal; the settlement schedule is data-derived, not exchange-official).

Signal available after D 23:59:59.999 UTC; executed D+1 00:00 open; held 3
days; 5 groups; IS 2024-01-01..2025-12-31.
"""
import numpy as np
import pandas as pd

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "hypothesis": "funding>0 时多头每 8h 付费，结算前（UTC 00/08/16 前 2h）拥挤多头有减仓动机；"
                  "若该窗口 taker 卖压大但价格收涨（被承接），说明空头无力/有被动买盘，结算后"
                  "挤压延续，未来 3 日跑赢。事件×状态：rank(funding)×卖压承接比例，direction=+1。",
    "change": "新建因子：raw 5m 全天矩阵，取三个结算前窗口 [06,08)/[14,16)/[22,24)；"
              "absorption_D = Σ_w sell_share_w × 1[r_w≥0]（r_w=窗口首 bar close→末 bar close）；"
              "score = rank_cs(funding_D) × absorption_D。全日 288 bar 与三窗口各 24 bar 须完整，"
              "全日卖压>0，否则币日 NaN。",
    "expected": "高 funding×高承接 → 3 日 next-open 收益为正（挤压延续）；高 funding×低承接 → "
                "最差（去杠杆延续）。对照（DIAGNOSTIC_ONLY）：funding 主效应、absorption 主效应。",
    "factor_family": "taker",
    "evidence_plan_ref": "outputs/factor_mine_fundingsession_20261007/evidence_plan_fundingsettle.json#ep_fundingsettle_rb3_20261007_v1",
    "is_result": "REJECTED(STATISTICAL_REJECT) 2026-10-07: rb=3 IS RankIC -0.0116 (t=-1.38) 与事前 +1 "
                 "相反但不显著；trading_net 年化 -0.25 / sharpe -1.53 / maxdd 0.50 / turnover 0.48，"
                 "全门槛 FAIL。funding×承接交互在 rb=3 口径下无排序信息；未翻号、未跑 OOS。",
}

SEMANTIC_PLAN: dict = {
    "event": {"id": "taker_imbalance",
              "statement": "结算前窗口的 taker 卖压（taker 主动卖 = q − taker_buy_quote）"},
    "context": {"id": "funding_crowding",
                "statement": "funding>0 的多头拥挤度（t 日已知日均值）作为状态"},
    "qualities": [],
    "direction": {"id": "continuation",
                  "statement": "拥挤多头+卖压被承接 → 挤压延续（+）；卖压未承接 → 去杠杆（组合另一端）"},
    "output": {"id": "rank", "statement": "rank_cs(funding) × absorption 连续分数，每日截面排序"},
    "mechanism": "永续资金费结算机制驱动的时间性压力：结算前的被动卖压是否被承接，区分挤压与"
                 "去杠杆两种状态；区别于 funding 水平/溢价类因子（已测且拒）。",
    "fields": ["funding", "close", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "3d",
    "invalidation": "高 funding×高承接组合稳定跑输高 funding×低承接 → 机制局部反证；"
                    "交互无区分度而主效应单独有 → 交互结构无效。",
    "search_mode": "explore",
    "semantic_key": "taker_imbalance|funding_crowding|-|continuation|rank",
}

MECHANISM_CARD: dict = {
    "mechanism_id": "funding_settlement_squeeze",
    "proxy_id": "funding_rank_x_preshape_window_absorption",
    "actors_and_constraint": "拥挤多头（funding>0 时付费的一方，推测为杠杆散户/投机资金，无账户"
                             "数据）在结算前有减仓动机；约束：结算时刻为交易所规则固定，不可推迟。",
    "payoff_channel": "卖压被承接说明存在反向被动买盘（做市/套利），挤压延续使价格上行；"
                      "未被承接则去杠杆出清继续压低价格。",
    "state_and_timing": "状态 = t 日已知的 funding 日均水平 + t 日已完成窗口的承接证据；效应留到 "
                        "D+1 开盘后 3 日窗口：结算压力释放在随后交易日完成重定价。",
    "observable_mapping": "funding 日均值(T3) → 拥挤方向；窗口 taker 卖压份额与窗口收益 → 承接"
                          "证据（proxy，无订单簿身份）；证据级别：proxy。",
    "competing_explanation": "结算前卖压 = 知情去杠杆（知情者先跑），其应延续下跌——该解释预测"
                             "'高 funding×低承接'端跑输，与主预测构成组合两端区分，非翻号关系。",
    "novel_prediction": "相对已测 funding 因子（水平/carry/波动溢价，均拒）与 flow 族：结算窗口"
                        "时间结构下的 funding×承接交互排序预测 3 日收益为正。",
    "minimal_test": {
        "batch_id": "batch_5m_fundingsession_20261007",
        "candidates": ["funding_settlement_squeeze_factor"],
        "controls": ["funding 主效应（DIAGNOSTIC_ONLY）", "absorption 主效应（DIAGNOSTIC_ONLY）"],
        "direction": 1, "rebalance_days": 3, "n_groups": 5,
        "is_start": "2024-01-01", "is_end": "2025-12-31",
        "formal_evaluations": 1,
        "support": "全日 288 bar 完整、三窗口各 24 bar 完整、全日卖压>0；覆盖率 ≥ 60%",
        "decision": "过 IS 全门槛才跑一次 OOS（split 2026-01-01, 同 rb=3）；对照仅诊断。",
    },
    "source_and_transfer": "永续资金费结算机制为交易所规则推演（非特定论文）；固定 8h 窗口对 "
                           "6h/4h 档币退化为普通时段统计（已核实时刻分布并登记局限）；UTC 时段"
                           "为规则时刻，无股票开收盘类比。",
}

DATA_PLAN: dict = {
    "input_mode": "raw_5m_to_daily",
    "source": "data/crypto_quant_5m",
    "source_snapshot_ref": "data/crypto_quant_5m/manifest.json + quality_exclusions.json (run-date check); funding_events 时刻分布已核实",
    "source_bar_frequency": "5m",
    "output_frequency": "daily",
    "bar_scope_utc": "D [00:00,24:00), 288 closed bars; pre-settlement windows [06:00,08:00), [14:00,16:00), [22:00,24:00) (2h before canonical 00/08/16 UTC settlement)",
    "signal_available_at": "after D 23:59:59.999 UTC bar close",
    "execution": "D+1 00:00 open; rebalance_days=3; n_groups=5",
    "window_units": {"intraday": "5m bars (24 per pre-settlement window)", "smoothing": "none (same-day structure only)"},
    "quality_policy": "explicit per-bar mask: finite OHLC, q>0, b in [0,q]; full-day 288-bar support and per-window 24-bar support required; day sell total > 0; no fill; funding daily mean broadcast, first() per day",
    "aggregation_version": "custom raw_5m settlement-window v1",
}

TYPE = "regular"

META = {"factor_name": "funding_settlement_squeeze_factor", "author": "local",
        "level": "daily", "category": "taker",
        "description": "Funding-crowding x pre-settlement-window sell-pressure absorption; squeeze continuation (rb=3)"}

SETTING = {"data_needed": ["funding", "close", "quote_volume", "taker_buy_quote_volume"],
           "data_frequency": "5m", "intraday_window_minutes": 1440,
           "universe": "historical_top50", "warmup_bars": 0,
           "preprocessing": "none", "params": {"pre_settlement_hours": 2},
           "factor_direction": 1}

_WINDOWS = ((6, 8), (14, 16), (22, 24))


def calc_factor(data_ctx):
    close = data_ctx["close"]
    q = data_ctx["quote_volume"]
    b = data_ctx["taker_buy_quote_volume"]
    fund = data_ctx["funding"]

    day = close.index.normalize()
    days = pd.DatetimeIndex(day.unique(), name="date")
    hour = close.index.hour

    valid = (np.isfinite(close) & np.isfinite(q) & np.isfinite(b)
             & (q > 0) & (b >= 0) & (b <= q))
    sell = (q - b).where(valid)

    day_count = valid.groupby(day).sum().reindex(days)
    total_sell = sell.groupby(day).sum(min_count=1).reindex(days)

    logc = np.log(close.where(valid))
    funding_day = fund.groupby(day).first().reindex(index=days, columns=close.columns)

    absorption = None
    complete = day_count.eq(288).reindex(days)
    for start_h, end_h in _WINDOWS:
        mask = (hour >= start_h) & (hour < end_h)
        d = day[mask]
        win_sell = sell.loc[mask].groupby(d).sum(min_count=24).reindex(days)
        win_first = logc.loc[mask].groupby(d).first().reindex(days)
        win_last = logc.loc[mask].groupby(d).last().reindex(days)
        r_w = win_last - win_first
        contrib = (win_sell / total_sell.where(total_sell > 0)) * (r_w >= 0)
        contrib = contrib.where(win_sell.notna() & r_w.notna())
        absorption = contrib if absorption is None else absorption + contrib

    absorption = absorption.where(complete & (total_sell > 0))
    funding_rank = funding_day.rank(axis=1, pct=True)
    factor = funding_rank * absorption
    factor = factor.where(funding_rank.notna() & absorption.notna())
    factor.index.name, factor.columns.name = "date", None
    return factor


if __name__ == "__main__":
    from factor_common.loader import load_factor
    spec = load_factor(__file__)
    print("loader ok:", spec.factor_id, spec.setting["factor_direction"])
