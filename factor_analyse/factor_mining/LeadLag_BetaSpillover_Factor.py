"""先行组-滞后响应扩散因子（lead-lag information diffusion / Hong-Stein 慢扩散）。

公式（本批唯一主候选 V2；V1 gap 版已探针否决不建仓）：

    lead 组   = trailing 60d(min 40) mean quote_volume 排名前 10（只用当时历史）
    r_lead_i  = 先行组当日等权收益，自身若在组内则剔除自身后再取均值
    beta_i(t) = trailing 60d(min 40) 回归 ret_i(s) ~ r_lead_i(s-1) 的斜率
                （显式滚动矩估计：Cov/Var，见 calc_factor）
    factor    = beta_i(t) * r_lead_i(t)      （factor_direction=+1：溢出延续）

经济机制：市场级信息先在 BTC/ETH 等高活跃币上完成价格发现（知情资金与做市商
在这些币上交易），边缘币的边际交易者以日频关注度处理信息，对先行币当日移动的
响应滞后到 t+1。先行组大幅移动日扩散需求最强：高 beta 币（历史上对先行移动
响应快）次日继续向先行方向漂移。来源：Boudoukh et al. 1994 / Hou-Moskowitz
2005 股票市场信息扩散证据的本地日频 top50 推演。

计算只使用 t 日收盘及历史数据：lead 组用 t 日及之前的 quote_volume，beta 用
[t-60, t-1] 窗口，r_lead 用 t 日收益（t 收盘已知），信号于 t+1 开盘成交，
无未来函数。截面 MAD 去极值与按日 rank 由框架 mad_rank 预处理完成。

批次 leadlag_diffusion_20260926 预登记与探针结论见 ITER_NOTE.batch。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "beta_exposure", "statement": "个币对先行组（历史活跃度 top10）收益的滞后 1 日回归斜率 beta，即扩散负载/滞后响应速度"},
    "context":   {"id": "btc_trend", "statement": "先行组当日大幅移动=市场方向日，信息扩散需求最强的状态"},
    "qualities": [],
    "direction": {"id": "continuation", "statement": "先行组当日移动向高 beta 币次日溢出延续（反应不足/滞后的后续漂移），factor_direction=+1"},
    "output":    {"id": "rank", "statement": "截面 rank（mad_rank 预处理）"},
    "mechanism": "信息在币间扩散不均：高活跃币价格发现先行，边缘币边际交易者反应不足，"
                 "先行币当日移动尚未完全传导至的高 beta 币次日继续漂移。",
    "fields":    ["close", "quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "(1) IS |rankIC| < 0.02 或符号与 direction 相反；"
                    "(2) trading_net sharpe < 1；"
                    "(3) 与库内因子 max|rho| >= 0.85；"
                    "(4) 区分性：大 |r_lead| 日的 IC 不高于平静日（扩散机制的条件预测不成立）",
    "search_mode": "explore",
    "semantic_key": "beta_exposure|btc_trend|-|continuation|rank",
    "MECHANISM_CARD": {
        "mechanism_id": "leadlag_information_diffusion",
        "proxy_id": "lagged_leader_beta_x_leader_ret_60d",
        "actors_and_constraint": "先行组（历史成交额 top10，主要是 BTC/ETH/大市值）是市场级信息的先到者——做市商与知情资金在此交易使价格发现先完成；边缘币边际交易者受注意力/跟踪覆盖约束，对先行币当日移动只能次日反应。注：'先行'与'市值/流动性'高度耦合是代理混杂，D1 静态 beta 溢价探针部分控制。",
        "payoff_channel": "先行币大幅移动后，高 beta 币的 t+1 漂移支付给在先行信号出现时提前布局扩散的交易者；不能立即套利：跨币传导在日频粒度下需要日历时间。",
        "state_and_timing": "先行组当日大幅移动时扩散需求最强；r_lead(t)≈0 时信号≈0 无扩散信息。效应留到 t+1：t 日收盘后才确认先行动向，t+1 开盘才可交易边缘币漂移。",
        "observable_mapping": "quote_volume 活跃度→先行组（proxy，非真实关注度）；close 收益→收益（direct 价格数据）；beta=滞后 1 日回归斜率→响应速度（proxy）。局限：日频无法观测日内传导时序；先行组固定为成交额头部，'先行'与市值混杂。",
        "competing_explanation": "(a) 信号只是静态 beta/耦合溢价（BAB 反向）——区分：信号日截面排名应随 r_lead(t) 符号翻转，且 D1 静态 beta 水平 IC≈0（探针证实 t=0.79）已排除；(b) 1 日反转残留——V1 gap 版已被探针以与 n_day_momentum corr -0.977 否决，V2 为纯 beta*r_lead 构造，与全库 max|rho|=0.041。",
        "novel_prediction": "相对已测的 price_delay（静态延迟度水平，REJECT）、market_coupling（静态耦合水平）、taker_flow_leads_price（资金流领先，REJECT）：本实验是先行组收益×滞后 beta 的动态交互，预测大 |r_lead| 日 IC 高于平静日且为正。",
        "minimal_test": "方向 +1 事前固定；期限 1d；IS 2024-01-01..2025-12-31；先行组 10 币、beta 窗 60d(min 40)；批次预算：V1 探针否决（0 次 IS）、V2 主候选 1 次 IS、不扫 horizon、不扫先行组规模。",
        "source_and_transfer": "Boudoukh et al. 1994 / Hou-Moskowitz 2005 股票市场信息扩散；本地前提：top50 内 BTC/ETH 先行 plausible，但 2024-2025 山寨季信息可能反向传导（meme 币领涨）——若 IC 符号不稳须记代理混杂而非机制否定。",
    },
}

ITER_NOTE: dict = {
    "op_type":    "add_factor",
    "parent_iter": None,
    "hypothesis": "市场级信息在 top50 内扩散不均：先行组（历史成交额 top10）当日大幅移动后，"
                  "高滞后 beta 币（历史上对先行移动响应快）在 t+1 继续向先行方向漂移"
                  "（反应不足/慢扩散延续，Hou-Moskowitz 机制）。",
    "change":     "新建因子：lead 组=trailing 60d mean quote_volume top10（自剔除），"
                  "beta=60d(min 40) 滞后 1 日回归斜率（显式滚动矩），factor=beta*r_lead，"
                  "direction +1。",
    "expected":   "有依据的可检验差异（不虚构精确区间）：大 |r_lead| 日的 rankIC 应高于平静日"
                  "且为正（探针实际：大|lead|日 0.0058 vs 全期 0.0097——条件预测方向不符，"
                  "强度低于 0.02 门槛）；若 IC 集中于平静日则机制归因失败。",
    "reasoning":  "research-frontier.md 关系#2。探针（tmp/leadlag_diffusion_probe.py，IS 段）："
                  "V1 gap=beta*r_lead-ret 版与 n_day_momentum 逐日相关 -0.977（>=0.85 红线），"
                  "且退化检查显示平静日 corr(gap,-ret)=0.990、归因显示 gap 的 IC 全靠 -ret 分量"
                  "且该分量在大 |r_lead| 日归零（IC -0.0011）——V1 探针否决，不烧 IS 评估。"
                  "V2 纯扩散项与全库近零相关（max|rho| 0.041），全期 rankIC 0.0097(t=1.22)、"
                  "大|lead|日 0.0058(t=0.43)——强度不足以过门槛，但方向与机制一致且非换皮，"
                  "按预登记走完正式 IS 留痕。D1 静态 beta 水平 IC 0.0064(t=0.79) 无静态溢价。",
    "batch": {
        "batch_id": "leadlag_diffusion_20260926",
        "preregistered": [
            "V1 gap（主）=beta*r_lead-ret → 探针否决：与 n_day_momentum corr -0.977 + 退化 0.950/0.990",
            "V2 beta*r_lead（主候选）=本文件 → 正式 IS 1 次",
            "D1 静态 beta 水平=诊断不建仓 → 探针完成 IC 0.0064(t=0.79)",
        ],
        "budget": "V1: 0 次 IS（探针否决）; V2: 1 次 IS; 不扫 horizon/不扫先行组规模; OOS 仅在 V2 IS 全过时一次性",
        "stop_rule": "V2 IS 任一硬门槛 FAIL → STATISTICAL_REJECT，批次结束（OOS 预算不动）",
    },
    "semantic_mutation": None,
    "corr_note": "探针预览 max|rho|=0.041（vs n_day_momentum）——正式门控以 IS 评估后缓存重算为准。",
    "oos_result": None,
}


TYPE = "regular"

META = {
    "factor_name": "LeadLag_BetaSpillover_Factor",
    "author": "local",
    "level": "daily",
    "category": "momentum",
    "description": "lead-group (top10 by 60d quote_volume) return x lagged beta spillover continuation",
}

SETTING = {
    "data_needed": ["close", "quote_volume"],
    "universe": "historical_top50",
    "warmup_bars": 75,
    "preprocessing": "mad_rank",
    "params": {"lead_n": 10, "beta_window": 60, "beta_min_periods": 40, "qv_window": 60, "qv_min_periods": 40},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回 beta_i(t) * r_lead_i(t)：滞后响应负载乘先行组当日收益。

    ``data_ctx`` 为 date(升序) × instrument 的矩阵字典；所有 rolling/shift
    沿时间轴（axis 0）进行，每个值只依赖当日及之前的数据。
    """

    p = SETTING["params"]
    lead_n = p["lead_n"]
    w, minp = p["beta_window"], p["beta_min_periods"]

    close = data_ctx["close"].astype("float64")
    qv = data_ctx["quote_volume"].astype("float64")
    ret = close.pct_change(periods=1)

    qv_mean = qv.rolling(window=p["qv_window"], min_periods=p["qv_min_periods"]).mean()
    lead_rank = qv_mean.rank(axis=1, ascending=False)
    in_lead = (lead_rank <= lead_n) & qv_mean.notna()

    in_lead_ret = ret.where(in_lead)
    lead_sum = in_lead_ret.sum(axis=1)
    n_lead = in_lead_ret.notna().sum(axis=1)
    # 行对齐广播：剔除自身（若在组内）后再取组均值
    excl_sum = in_lead_ret.fillna(0.0).rsub(lead_sum, axis=0)
    excl_n = in_lead.astype("float64").rsub(n_lead, axis=0)
    r_lead = excl_sum.div(excl_n.replace(0, np.nan), axis=0)

    r_lead_lag = r_lead.shift(1)
    mx = ret.rolling(w, min_periods=minp).mean()
    my = r_lead_lag.rolling(w, min_periods=minp).mean()
    mxy = (ret * r_lead_lag).rolling(w, min_periods=minp).mean()
    my2 = (r_lead_lag * r_lead_lag).rolling(w, min_periods=minp).mean()
    cov_xy = mxy - mx * my
    var_y = (my2 - my * my).clip(lower=0.0)
    beta = cov_xy.div(var_y.replace(0.0, np.nan), axis=0)

    return beta * r_lead
