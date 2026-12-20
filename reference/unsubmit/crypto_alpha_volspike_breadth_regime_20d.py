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
    "output":    {"id": "rank", "statement": "截面 rank 中心化 [-1,1]"},
    "mechanism": "个股孤立 vol spike 是噪声（large_move 系 2 败已证伪）；但当 spike 发生在市场 vol "
                 "regime 扩张期、且截面广度单边（多数币同向）时，它是系统性 risk-on/off 事件："
                 "spike 最强的币 = beta 最高/杠杆最拥挤的币，清算瀑布与 margin cascade 使其次日延续。"
                 "breadth_confirm 把系统性事件从个股噪声里逐币分离（顺潮放大、逆潮清零），"
                 "vol_regime 软门剔除压缩波动日的纯噪声交易。与 16 轮元结论'尾部延续'同向。",
    "fields":    ["close"],
    "expected_horizon": "1d",
    "invalidation": "(1) RankIC <= 0 或 |RankIC| < 0.01（系统性 spike 延续假设证伪）；"
                    "(2) coverage < 0.6（regime 软门设计失败，归 IMPLEMENTATION_INVALID 改阈值重试）；"
                    "(3) turnover > 0.6（spike 快衰减打乱 ewm，需更长平滑）；"
                    "(4) prod_corr >= 0.85（与库内 vol 族 GP 因子换皮）",
    "search_mode": "explore",
    "semantic_key": "vol_spike|vol_regime|breadth_confirm|continuation|rank",
}

ITER_NOTE: dict = {
    "op_type": "add_factor",
    "factor_family": "vol",
    "parent_factor_id": None,
    "semantic_mutation": None,
    "hypothesis": "轨迹审查四问后选定的三空白维度组合（vol_spike / vol_regime / breadth_confirm "
                  "均为 22 轮未触或浅触区域）。假设：RV 骤升的延续性以'系统性'为条件——市场 vol "
                  "regime 非压缩 + 广度单边时，spike 尾部币次日延续；压缩波动日/分裂市里的 spike "
                  "无系统性背书，是噪声。逐币 breadth 权重（顺潮 1+bstr、逆潮 1-bstr）是该假设的"
                  "可检验核心：若 RankIC>0 且主要来自顺潮日子，机制成立。",
    "change": "新因子。data_needed 仅 close(1m)。RV=日内 1m 对数收益平方和开根（剔除隔夜跳空）；"
              "spike=RV/RV.rolling(20).median；breadth_mult=1+sign(ret)*sign(up_frac-0.5)*2|up_frac-0.5|；"
              "regime 软门=市场 RV 中位数/其 20d 中位数 < 滚动 60d 30% 分位时置 NaN；"
              "rank 中心化 + ewm(5) + shift(1)。分块日聚合 + 分块广播（OOM 防线）。",
    "expected": "RankIC +0.01~+0.03（延续先验），ls_netir 0.5~0.9（日频简单构造毛 edge 上界 "
                "7~13%/yr 的元结论），turnover 0.2~0.4，coverage 0.65~0.75（软门代价），"
                "prod_corr < 0.6（vol 族库内多为低波 premium，方向性 spike 延续语义距离远）。",
    "result": "REJECTED / STATISTICAL_REJECT（死因=换手，非方向）。RankIC -0.0176(IR -3.3) 稳定为负："
              "中段反预测结构性存在；但 ls 毛收益为正(~+26%/yr)——尾部延续在 vol_spike 事件上第五次"
              "互证成立。turnover 0.80 × cost ≈ 44%/yr 拖累 → 净 -17.8%，五年全负，maxdd 0.62。"
              "coverage 0.95（regime 软门成功），prod_corr 0.2765 PASS。demeaned 分组倒 U"
              "（G3 最佳 G1/G2 最差）→ 不可翻符号。下一单点：ewm 5→20 压换手（M1）。",
}


TYPE = "regular"

RV_SLOW_DAYS = 20        # spike 分母：RV 的 20d 中位数
REGIME_DAYS = 20         # 市场 regime 的 20d 中位数
REGIME_QWINDOW = 60      # 软门分位数的滚动窗口
REGIME_Q = 0.30          # 最低 30% 波动状态日置 NaN
SMOOTH_SPAN = 5
MINUTES_PER_DAY = 1440
WARMUP_BARS = (RV_SLOW_DAYS + REGIME_QWINDOW + 10) * MINUTES_PER_DAY
CHUNK_SIZE = int(os.getenv("FACTOR_CHUNK_SIZE", "8"))
EPS = 1e-12

META = {
    "factor_name": "crypto_alpha_volspike_breadth_regime_20d",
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
