"""脆弱性/彩票错误定价三腿等权组合因子（Fragility Premium Composite）。

组合（compose_factor，2026-09-25）：

    leg1 IVOL          = sqrt(var_60(ret) - cov_60(ret,mkt)^2 / var_60(mkt))   [同 Idio_Vol_Factor ACCEPTED 版]
    leg2 RetailFriction= log1p(mean_60(|ret|/(quote_volume+eps) * trade_count)) [同 Retail_Friction_Illiquidity_Factor ACCEPTED 版]
    leg3 KyleLambda    = slope_120(ret ~ signed_flow), signed_flow = 2*taker_buy_quote_volume/quote_volume - 1
                         [语义日志 2026-09-17 kyle_lambda_factor 登记构造，direction 翻转后 -1]
    factor             = mean(逐日截面 pct_rank(leg1), pct_rank(leg2), pct_rank(leg3))，三腿全有才有效

经济机制：三个库内证据最强的同源负 premium——博彩偏好资金系统性高估"脆弱"币。
IVOL 度量剔除市场共变后的纯彩票型投机波动（Ang et al. 2006）；
Retail Friction 度量散户小额单冲击（单位成交额绝对收益 × 笔数）；
Kyle lambda 度量净 signed taker 流的价格冲击弹性（盘口脆弱度）。
三腿测量噪声相互独立（各自相关性门控均未触及 0.6 WARN 上限彼此区域），
单腿 LS 的绑定约束都是组合端尾部（sharpe 1.103 / 1.011 / 0.524）而非 IC
（rankIC -0.066 / -0.062 / -0.044，均 |t|>2.8）。等权 rank 平均在不牺牲 IC
的前提下分散单腿回撤时段，组合 sharpe 应高于最强单腿。

计算只使用当日及历史数据，无未来函数。截面 MAD 去极值与按日 rank 由
factor_common 框架的 ``mad_rank`` 预处理完成；腿内逐日截面 pct_rank 是
组合的必需标准化（三腿量纲不同），只用当日截面信息。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "idio_vol+illiquidity_level+kyle_lambda",
                  "statement": "三事件源组合：残差波动 + 散户摩擦非流动性 + 冲击弹性，"
                               "同为 fragile/lottery 高估的三面测量"},
    "context":   {"id": "-", "statement": "-"},
    "qualities": [],
    "direction": {"id": "premium",
                  "statement": "脆弱性折价：做空被博彩资金高估的 fragile 币（factor_direction=-1）"},
    "output":    {"id": "rank", "statement": "三腿逐日截面 pct_rank 等权平均，mad_rank 预处理"},
    "mechanism": "博彩偏好资金同时哄抬高 IVOL、高散户摩擦、高冲击弹性的币；三种测量噪声独立，"
                 "等权 rank 组合以分散化提升 LS sharpe，而非发现新信息维度。",
    "fields":    ["close", "quote_volume", "trade_count", "taker_buy_quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "(1) IS |rankIC| < 0.02 或符号反；(2) trading_net sharpe < 1；"
                    "(3) 与任一股成分腿截面 corr >= 0.85 且无 sharpe 增量（组合无意义）；"
                    "(4) OOS 反号或衰减 >50%",
    "search_mode": "exploit",
    "semantic_key": "idio_vol+illiquidity_level+kyle_lambda|-|-|premium|rank",
}

ITER_NOTE: dict = {
    "op_type":    "compose_factor",
    "parent_iter": "Retail_Friction_Illiquidity_Factor ACCEPTED(2026-09-13, sharpe 1.103) + "
                   "Idio_Vol_Factor Iter1 ACCEPTED(2026-09-14, sharpe 1.011) + "
                   "kyle_lambda_factor(2026-09-17 STATISTICAL_REJECT: IC 真实 rankIC -0.044/t -2.81 "
                   "但 net sharpe 0.524 不可货币化)",
    "hypothesis": "三腿同一机制（fragile/lottery 高估，premium 做空）的三面独立测量，IS 证据均"
                  "方向已验证（rankIC -0.0655/-0.0620/-0.0443，|t| 4.69/2.89/2.81）。单腿的绑定"
                  "约束全是组合端尾部而非排序信息：friction sharpe 1.103、idio_vol 1.011 刚过线，"
                  "kyle 0.524 差一半，且三者 maxdd/回撤时段不同源。等权 rank 平均 = 以测量分散化"
                  "平滑 LS 尾部，组合 sharpe 应高于最强单腿（1.103），IC 维持 -0.06 量级。",
    "change":     "新建因子文件：逐日截面 pct_rank(ivol_60, friction_60, kyle_slope_120) 等权平均"
                  "（min_count=3，三腿全有才有效）。腿构造逐份复刻 ACCEPTED 成分文件与语义日志"
                  "登记的 kyle 构造（window 60/60/120），不改任何成分内部参数。",
    "expected":   "rankIC -0.065±0.01，ICIR |·| ≥ 0.30，t ≤ -3.5，net 年化 ≥ 30%，sharpe ≥ 1.25，"
                  "maxdd ≤ 0.22，turnover ≤ 0.12。探针实测（tmp/kyle_leg_reconstruct_probe.py，IS 段）："
                  "三腿两两 corr ivol-friction +0.385 / ivol-kyle +0.358 / friction-kyle -0.016（近正交），"
                  "按等权 rank 平均推论 ICIR ≈ (0.276+0.276+0.159)/sqrt(3+2Σr) ≈ 0.34；组合与成分腿"
                  "corr 预计 0.64~0.83（WARN 区）——论证：compose 的目标即测量分散化，成分腿各自是"
                  "库内 factor，组合的增量体现在 sharpe/ICIR 而非低相关；若 corr ≥ 0.85 且无 sharpe "
                  "增量则组合无意义。",
    "reasoning":  "轨迹审查（语义日志 141 条）：单因子第八席两轮 GP 搜索已判低垂果实穷尽，"
                  "taker_imbalance/large_move/anchor_distance 等 event 区扫穿；两条已 ACCEPTED "
                  "慢 premium 腿 + 一条 IC 真实但货币化失败的 kyle 腿，是库内唯一三腿方向一致、"
                  "测量口径互不重叠的组合候选。dispersion 预期来源：kyle 的 t=-2.81 与 idio_vol "
                  "的 t=-2.89 排序信息不重叠（corr_max 各 0.566/0.726，且彼此对象不同）。",
    "semantic_mutation": None,
    "corr_note":  "全库 271 缓存逐日截面 Spearman（tmp/fragility_corr_gate.py）：max|rho|=0.806 vs "
                  "idio_vol_factor（WARN 区，预论证成立——成分腿 by construction，增量看 sharpe/ICIR："
                  "组合 sharpe 1.253 vs 最强腿 1.103，rankIC -0.0763 vs 最强腿 -0.0655）；"
                  "其余 WARN 均为同族正常邻域（range_level_premium -0.791 / corwin_schultz 0.757 / "
                  "lottery_memory 0.700 / kyle 0.657 / max_lottery 0.632）；与 retail_friction 仅 0.584。"
                  "无 >= 0.85 REDUNDANCY。",
    "is_result":  "IS（2024~2025, rb=1, 5 组, trading_net）全门槛 PASS：rankIC -0.0763、ICIR -0.2615"
                  "（Pearson icir -0.1371）、t -3.703、net +33.06%/yr、sharpe 1.2532、maxdd 0.1987、"
                  "turnover 0.1275、coverage 0.9695；all_costs +30.81%/yr 为正（非成本敏感）；"
                  "gross +42.68% vs net +33.06%，成本侵蚀 ~9.6pct。双门禁 status=complete。",
    "oos_result": "reject（2026-09-25 一次性验证，tmp/fragility_oos_validate.py）：OOS rankIC -0.0546 "
                  "同号、衰减 28.8%（IC 端验证门两项全过，rank_icir OOS -0.265 甚至不降），但 OOS "
                  "trading_net 年化 -2.9% < 0（gross +3.7%、all_costs -11.7%）→ 第三项可盈利门 FAIL，"
                  "OOS_REJECT。排序信息 OOS 存活、LS 尾部货币化失败——与 GP 侧'illiq/quote_per_trade "
                  "水平族 2026 货币化死亡'互相印证；fragility premium 单因子 LS 在 2026 段不可交易，"
                  "谱系 OOS 预算 1/3。因子文件保留为研究记录，不入 ACCEPTED 池。",
}


TYPE = "regular"

META = {
    "factor_name": "Fragility_Premium_Composite_Factor",
    "author": "local",
    "level": "daily",
    "category": "composite",
    "description": "Equal-weight rank composite of IVOL + retail friction illiquidity + Kyle lambda: short fragile/lottery overpricing (direction -1)",
}

SETTING = {
    "data_needed": ["close", "quote_volume", "trade_count", "taker_buy_quote_volume"],
    "universe": "historical_top50",
    "warmup_bars": 130,
    "preprocessing": "mad_rank",
    "params": {"ivol_window": 60, "friction_window": 60, "kyle_window": 120, "eps": 1e-5},
    "factor_direction": -1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回三腿等权截面 rank 组合的因子矩阵。

    ``data_ctx`` 为 date(升序) × instrument 的矩阵字典；``rolling`` 与
    ``pct_change`` 沿时间轴（axis 0）进行，每个值只依赖当日及之前的数据；
    腿内 ``rank(axis=1)`` 只用当日截面信息。
    """

    p = SETTING["params"]
    for key in ("ivol_window", "friction_window", "kyle_window"):
        w = p[key]
        if isinstance(w, bool) or not isinstance(w, int) or w < 2:
            raise ValueError(f"SETTING.params.{key} must be an integer >= 2")
    eps = p["eps"]

    close = data_ctx["close"].astype("float64")
    quote_volume = data_ctx["quote_volume"].astype("float64")
    trade_count = data_ctx["trade_count"].astype("float64")
    taker_buy_quote_volume = data_ctx["taker_buy_quote_volume"].astype("float64")

    ret = close.pct_change(periods=1)

    # leg1: IVOL（与 Idio_Vol_Factor ACCEPTED 版逐式一致）
    w_ivol = p["ivol_window"]
    mkt = ret.mean(axis=1)
    var_i = ret.rolling(window=w_ivol, min_periods=w_ivol).var()
    cov_im = ret.rolling(window=w_ivol, min_periods=w_ivol).cov(mkt)
    mvar = mkt.rolling(window=w_ivol, min_periods=w_ivol).var()
    resid_var = var_i - cov_im.pow(2).div(mvar.replace(0.0, np.nan), axis=0)
    ivol = np.sqrt(resid_var.clip(lower=0.0))

    # leg2: Retail Friction（与 Retail_Friction_Illiquidity_Factor ACCEPTED 版逐式一致）
    w_fr = p["friction_window"]
    friction_raw_1d = (ret.abs() / (quote_volume + eps)) * trade_count
    friction = np.log1p(friction_raw_1d.rolling(window=w_fr, min_periods=w_fr).mean())

    # leg3: Kyle lambda = rolling slope of ret on signed net taker flow
    w_kyle = p["kyle_window"]
    signed_flow = 2.0 * taker_buy_quote_volume / (quote_volume + eps) - 1.0
    cov_rf = ret.rolling(window=w_kyle, min_periods=w_kyle).cov(signed_flow)
    var_f = signed_flow.rolling(window=w_kyle, min_periods=w_kyle).var()
    kyle = cov_rf.div(var_f.replace(0.0, np.nan))

    # 三腿逐日截面 pct_rank 等权平均；任一腿 NaN 则当日该币组合为 NaN（三腿全有才有效）
    composite = (
        ivol.rank(axis=1, pct=True)
        .add(friction.rank(axis=1, pct=True))
        .add(kyle.rank(axis=1, pct=True))
        .div(3.0)
    )
    return composite
