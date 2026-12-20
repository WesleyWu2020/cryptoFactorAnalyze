import os

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "vol_spike", "statement": "当日实现波动率（1m 对数收益平方和开根）/ 过去 20d 中位数，RV 骤升倍数"},
    "context":   {"id": "vol_regime", "statement": "市场级 RV 状态（全截面 RV 中位数 / 其 20d 中位数）；"
                  "最低 30% 分位的压缩波动日置 NaN 不出手——低波动状态里的 spike 是个股噪声"},
    "qualities": [
        {"id": "breadth_confirm", "statement": "截面广度逐币确认：顺市场广度方向的 spike 币放大 (1+bstr)，"
                  "逆向币压到 0——只有单边市（bstr→1）才满仓位，分裂市（bstr→0）整体减半"},
    ],
    "direction": {"id": "continuation", "statement": "spike 当日收益方向次日延续（恐慌/狂热延续）"},
    "output":    {"id": "binary_condition", "statement": "仅 log spike ≥ 0.5（RV ≥ 1.65× 20d 中位）的尾部事件"
                  "触发持仓，非尾部币置 0 不交易；触发内保留原分数再截面 rank"},
    "mechanism": "个股孤立 vol spike 是噪声（large_move 系 2 败已证伪）；但当 spike 发生在市场 vol "
                 "regime 扩张期、且截面广度单边（多数币同向）时，它是系统性 risk-on/off 事件："
                 "spike 最强的币 = beta 最高/杠杆最拥挤的币，清算瀑布与 margin cascade 使其次日延续。"
                 "breadth_confirm 把系统性事件从个股噪声里逐币分离（顺潮放大、逆潮清零），"
                 "vol_regime 软门剔除压缩波动日的纯噪声交易。与 16 轮元结论'尾部延续'同向。"
                 "M4 稀疏化：C1/M1 解剖证明毛 edge 全在尾部且是 1~3d 快信号，中段排序反预测——"
                 "只交易尾部、中段置 0，把快 edge 从成本里解放出来。",
    "fields":    ["close"],
    "expected_horizon": "1d",
    "invalidation": "(1) 净年化 <= 0（尾部快 edge 也无法穿越 0.0015 成本，vol_spike 分支关闭）；"
                    "(2) turnover > 0.5（稀疏化实现失败，归 IMPLEMENTATION_INVALID）；"
                    "(3) coverage < 0.6；"
                    "(4) prod_corr >= 0.85（与库内 vol 族 GP 因子换皮）",
    "search_mode": "exploit",
    "semantic_key": "vol_spike|vol_regime|breadth_confirm|continuation|binary_condition",
}

ITER_NOTE: dict = {
    "op_type": "modify_factor",
    "factor_family": "vol",
    "parent_factor_id": "crypto_alpha_volspike_breadth_regime_20d",
    "semantic_mutation": "vol_spike|vol_regime|breadth_confirm|continuation|rank -> "
                         "vol_spike|vol_regime|breadth_confirm|continuation|binary_condition",
    "hypothesis": "用户选 M4。C1/M1 解剖的硬事实：尾部延续毛 edge ~+26%/yr 但 1~3d 快衰减，"
                  "中段反转是慢强信号（IC IR -3.95）；平滑路线弹性≈1 已封顶。尾部稀疏化把"
                  "'中段不交易'显式编码：非尾部币分数置 0，换手由构造压到 0.15~0.30，"
                  "成本拖累降到 ~8%/yr，快 edge 只需保留 1/3 即转正。母体用 C1(ewm5 保快 edge)，"
                  "不是 s20（慢化已证伪）。",
    "change": "单点：score 尾部触发——log spike < 0.5（RV < 1.65× 20d 中位）的币置 0 不交易，"
              "触发币保留 sign(ret)*spike*breadth_mult 原分数；ewm(5) 自然形成衰减退出。"
              "事件定义、breadth 权重、regime 软门、平滑全部冻结。",
    "expected": "turnover 0.80→0.15~0.30，净年化 -17.8%→+3%~+12%（成本 44%→~8%，毛 edge "
                "保留 1/3~1/2），ls_netir → 0.3~0.9，RankIC 不重要（中段置 0 后 IC 只反映尾部），"
                "coverage 0.9+，maxdd < 0.4。判据：净年化 > 0 = 尾部稀疏化成立可继续提质；"
                "净年化 < -5% = 快 edge 无法穿越成本，vol_spike 分支关闭。",
    "result": "REJECTED / STATISTICAL_REJECT（触发关闭条款，vol_spike 分支关闭）。turnover 0.244 达标"
              "但净年化 -9.2%(<-5% 判据)；反推毛 edge 仅 +4%/yr（C1 +26% → M1 +12.5% → M4 +4%）——"
              "证明 C1 的毛 edge 在中段非单调结构而非极端尾部，'vol_spike 尾部延续'被直接证伪"
              "（更正 C1 的'第五源互证'误判）。RankIC -0.0217 仍负：尾部内部排序也反预测。"
              "coverage 0.9975，prod_corr 0.2572 PASS。分支结论：vol_spike 在 perp_1d+0.0015 "
              "下三种表达（全rank/慢化/尾部稀疏）全负，无可货币化方向，永久关闭。",
}


TYPE = "regular"

RV_SLOW_DAYS = 20        # spike 分母：RV 的 20d 中位数
REGIME_DAYS = 20         # 市场 regime 的 20d 中位数
REGIME_QWINDOW = 60      # 软门分位数的滚动窗口
REGIME_Q = 0.30          # 最低 30% 波动状态日置 NaN
TAIL_TH = 0.5            # 尾部触发阈值：log spike >= 0.5 (RV >= 1.65x 20d 中位)
SMOOTH_SPAN = 5
MINUTES_PER_DAY = 1440
WARMUP_BARS = (RV_SLOW_DAYS + REGIME_QWINDOW + 10) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_volspike_breadth_regime_20d_tail",
    "author": "wesleywu",
    "level": "minutes",
    "tag": "vol_spike_breadth_regime",
    "category": "vol",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "tradable_mask",
    "pasteurization": True,
    "warmup_bars": WARMUP_BARS,
}


def _chunk_columns(columns: list[str], chunk_size: int):
    chunk_size = max(int(chunk_size), 1)
    for i in range(0, len(columns), chunk_size):
        yield columns[i:i + chunk_size]


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    close = data_ctx["close"]
    day = close.index.normalize()
    day_s = pd.Series(day, index=close.index)
    first_bar = day_s.ne(day_s.shift(1))

    # 分块分钟级日聚合：日收盘价 + 日内 RV（1m 对数收益平方和，剔隔夜跳空）
    close_parts, rv_parts = [], []
    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        c = close.loc[:, cols]
        close_parts.append(c.groupby(day).last())
        logret = np.log(c / c.shift(1))
        logret[first_bar] = np.nan  # 隔夜 gap 不计入日内 RV
        rv_parts.append((logret ** 2).groupby(day).sum())
        del c, logret

    close_daily = pd.concat(close_parts, axis=1)[close.columns]
    rv_daily = np.sqrt(pd.concat(rv_parts, axis=1)[close.columns])
    del close_parts, rv_parts

    ret_d = close_daily.pct_change(fill_method=None)

    # event vol_spike: RV / 20d 中位数，log 对称化
    rv_slow = rv_daily.rolling(RV_SLOW_DAYS, min_periods=RV_SLOW_DAYS).median()
    spike = np.log(rv_daily / (rv_slow + EPS) + EPS).clip(-2.0, 2.0)

    # direction continuation: spike 当日收益方向延续
    base = np.sign(ret_d) * spike

    # quality breadth_confirm（逐币）：顺市场广度方向放大、逆向压零
    up_frac = (ret_d > 0).mean(axis=1)
    market_dir = np.sign(up_frac - 0.5)
    breadth_str = (up_frac - 0.5).abs() * 2.0  # 0=分裂市 1=单边市
    breadth_mult = 1.0 + np.sign(ret_d).mul(market_dir, axis=0).mul(breadth_str, axis=0)
    score = base * breadth_mult

    # context vol_regime（软门）：市场 RV 状态最低 30% 分位的日子置 NaN
    market_rv = rv_daily.median(axis=1)
    regime_ratio = market_rv / (market_rv.rolling(REGIME_DAYS, min_periods=REGIME_DAYS).median() + EPS)
    regime_th = regime_ratio.rolling(REGIME_QWINDOW, min_periods=REGIME_QWINDOW).quantile(REGIME_Q)
    score = score.where(regime_ratio >= regime_th)

    # M4 尾部稀疏化：非尾部事件币置 0 不交易（中段反预测信号不参与组合）
    score = score.where(spike >= TAIL_TH, 0.0)

    # output rank 中心化 + 换手控制
    factor_daily = score.rank(axis=1, pct=True) * 2.0 - 1.0
    factor_daily = factor_daily.ewm(span=SMOOTH_SPAN, adjust=False).mean()
    factor_daily = factor_daily.shift(1)  # 只用已完成交易日

    # 分块广播回分钟级
    factor = pd.DataFrame(index=close.index, columns=close.columns, dtype=np.float32)
    for cols in _chunk_columns(list(close.columns), CHUNK_SIZE):
        part = factor_daily[cols].reindex(day)
        part.index = close.index
        factor.loc[:, cols] = part.astype(np.float32)

    return factor.replace([np.inf, -np.inf], np.nan)
