"""压力后逐币恢复漂移因子（post-stress per-coin recovery gap / unwind persistence）。

公式（批次 stress_response_reaudit_20260926 主候选；TASK A 审计结论见日志）：

    mkt     = close.pct_change 全面板等权均值
    stress  = mkt <= -2.5%（绝对阈值，事前固定）
    s(t)    = 截至 t 最近一个 stress 交易日；k = t - s；1 <= k <= 10 否则 NaN
    beta_i  = trailing 60d(min40) ret_i 对 mkt 回归斜率（显式滚动矩，t 时点已知）
    drift_i = close_i(t)/close_i(s) - 1
    drift_m = 等权市场指数 cumret 比值 (s→t)
    excess_drift = drift_i - beta_i * drift_m        （压力后剔除市场与其 beta 的漂移）
    vol_i   = trailing 60d(min40) 日收益 std
    factor  = excess_drift / (vol_i * sqrt(k))        （vol 标准化，factor_direction=+1）

经济机制（post_stress_unwind_persistence）：市场压力日各币超额崩溃后的恢复
路径不同。解释 (i) 平仓延续：拥挤杠杆仓位退出受冲击成本约束而缓慢，压力后
仍未恢复（漂移深负）的币继续失血——高漂移币应多、低漂移币应空（+1）。
解释 (ii) 过度反应反转：超额崩溃是恐慌过冲，深跌者随后反弹最猛（符号相反）。
TASK A 衰减桶证据（beta_down 对象）：压力日/次日 IC 为负、第 2~6 天翻正——
市场层面呈"先失血后恢复"，两解释的竞争由本因子的逐币恢复路径在
正式口径下裁决。与 1 日/5 日反转家族 preview corr ~0.6（WARN 区）：
本因子仅活在压力后 10 日窗口且按 beta 剔除市场漂移，属事件条件响应而非
无条件反转水平。

无未来函数：s(t)/k 只数历史 stress 日；beta/vol 用 t 收盘及历史；
drift 用 t 与 s 收盘（均 <=t）；信号 t 收盘生成、t+1 开盘成交。
预登记与预算见 ITER_NOTE.batch；探针 tmp/stress_reaudit_and_unwind_probe.py。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SEMANTIC_PLAN: dict = {
    "event":     {"id": "large_move", "statement": "市场级压力日（mkt<=-2.5%）作为触发事件，逐币进入其后 k=1..10 恢复窗口"},
    "context":   {"id": "vol_regime", "statement": "压力后恢复期状态：市场级坏状态的后续演化阶段"},
    "qualities": [],
    "direction": {"id": "continuation", "statement": "压力后超额漂移的延续：已恢复（漂移>=0）币继续占优、未恢复者继续失血，factor_direction=+1"},
    "output":    {"id": "rank", "statement": "截面 rank（mad_rank 预处理）"},
    "mechanism": "压力后逐币恢复路径分歧：拥挤仓位缓慢退出（延续）与恐慌过冲修复（反转）的逐币表达。",
    "fields":    ["close"],
    "expected_horizon": "1d",
    "invalidation": "(1) IS |rankIC| < 0.02 或符号与 +1 相反；(2) trading_net sharpe < 1；"
                    "(3) 与库内因子 max|rho| >= 0.85；(4) 与反转家族 WARN 区相关但窗口内 IC 无增量",
    "search_mode": "explore",
    "semantic_key": "large_move|vol_regime|-|continuation|rank",
    "MECHANISM_CARD": {
        "mechanism_id": "post_stress_unwind_persistence",
        "proxy_id": "per_coin_recovery_gap_10d_volstd",
        "actors_and_constraint": "压力日持有拥挤高 beta 币的杠杆多头在冲击后受冲击成本/保证金约束只能逐步退出；其对手是等待恐慌盘的低吸资金。注：杠杆持仓不可直接观测（无 OI），参与者身份为推测，代理为价格恢复路径。",
        "payoff_channel": "若延续解释成立：未恢复币的继续失血支付给在压力日就已减仓的交易者；若反转解释成立：反弹支付给承接恐慌盘的逆向资金。两解释方向相反、可由同一因子裁决。",
        "state_and_timing": "仅压力后 k<=10 交易日窗口内有效（再远压力信息陈旧）；t 收盘可知全部输入，t+1 开盘成交。",
        "observable_mapping": "close（direct 价格）→ 逐币恢复漂移；mkt 等权收益（proxy 市场状态）；beta/vol 为 trailing 估计（proxy）。局限：无 OI/强平数据，无法直接区分被迫卖出与恐慌卖出。",
        "competing_explanation": "(i) 平仓延续（+1：未恢复者续跌）vs (ii) 过度反应反转（-1：深跌者反弹）。TASK A 市场级衰减桶（k=0,1 负 → k=2-6 正）提示两阶段结构存在，逐币恢复路径是裁决工具。",
        "novel_prediction": "相对已测的 beta_down 水平（探针否决，preview corr 仅 -0.031）与无条件反转族（preview corr ~0.6）：本因子排序只由逐币自身压力后恢复状态驱动，压力窗口外无信号（NaN）。",
        "minimal_test": "方向 +1 事前固定；期限 1d；窗口 k∈[1,10]；IS 2024-2025；预算：设计检查 0 looks + 正式 IS 1 次；不扫 k 窗/不扫阈值。",
        "source_and_transfer": "Brunnermeier-Pedersen 流动性螺旋与杠杆 unwind 文献的本地日频推演；压力阈值沿用本仓库 stress 口径（mkt<=-2.5%）。",
    },
}

ITER_NOTE: dict = {
    "op_type":    "add_factor",
    "parent_iter": None,
    "hypothesis": "压力日后逐币超额恢复漂移区分后续收益：恢复已完成（漂移>=0）的币"
                  "继续占优、仍未恢复（漂移深负）的币继续失血（平仓延续解释 +1）；"
                  "若数据支持反转解释则 IC 反号。",
    "change":     "新建：最近压力日 s、窗口 k=1..10；excess_drift=drift_i-beta_i*drift_m；"
                  "factor=excess_drift/(vol_i*sqrt(k))。注：预登记卡中的 crash_excess(s) "
                  "项在实现中不使用（因子完全由压力后漂移项定义），此为对卡片的实现注记。",
    "expected":   "有依据的可检验差异：若延续解释成立，+1 方向 rankIC >= 0.02 且 IC 集中于 "
                  "k 较小段；若反转解释成立则 IC 显著为负。不虚构精确区间；若 |IC|<0.02 即拒。",
    "reasoning":  "v4 规则13要求的 NEXT_HYPOTHESIS：来源 = downside_stress 批 IS 诊断"
                  "（beta_down 压力日 IC -0.036 且 k=1 桶 -0.084 强、t=+2.1）——响应方向"
                  "只在事件后窗口明显（hypothesis-engine 表第1行：区分事件消退与持续）。"
                  "旧版同代理证据范围：beta_down 水平式（pooled |IC| 0.016 不足门槛）、"
                  "crash_resid（无信号）——本因子为逐币事件状态响应，与两者排序不同"
                  "（preview corr -0.031 / 未直接对 crash_resid，与反转族 ~0.6 WARN 待论证）。"
                  "TASK A 审计（6 looks）：beta_down/crash_resid 的 close_to_close 否决在正式"
                  "标签 open[t+2]/open[t+1]-1 下维持（pooled -0.016 t=-1.91 / 0.0037 t=0.46）。",
    "batch": {
        "batch_id": "stress_response_reaudit_20260926",
        "preregistered": [
            "TASK A 标签对齐审计（6 looks，0 正式）——结论：两候选否决维持",
            "TASK B 本因子：设计检查 0 looks（max|ρ| preview 0.616 < 0.85 通过）→ 正式 IS 1 次",
        ],
        "budget": "label_looks: 6(审计)+1(本因子 IS)=7；formal_is_evaluations: 1；不扫 k 窗/阈值；OOS 仅 IS 全过一次性",
        "stop_rule": "IS 任一硬门槛 FAIL → STATISTICAL_REJECT（正式依据）批次结束； corr WARN 区须在门控后于日志论证增量",
    },
    "semantic_mutation": None,
    "corr_note": "preview max|rho|=0.616 vs vol_adj_short_reversal_5d（WARN 区）；正式门控以 IS 后缓存重算为准，若落 WARN 区以机制卡 novel_prediction 论证增量。",
    "oos_result": None,
}


TYPE = "regular"

META = {
    "factor_name": "Unwind_Recovery_Persistence_Factor",
    "author": "local",
    "level": "daily",
    "category": "event_driven",
    "description": "post-stress per-coin excess recovery drift, vol-standardized, k in [1,10]",
}

SETTING = {
    "data_needed": ["close"],
    "universe": "historical_top50",
    "warmup_bars": 80,
    "preprocessing": "mad_rank",
    "params": {"stress_th": -0.025, "k_min": 1, "k_max": 10, "beta_window": 60, "beta_min_periods": 40, "vol_window": 60, "vol_min_periods": 40},
    "factor_direction": 1,
}


def calc_factor(data_ctx: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回逐币压力后超额恢复漂移（vol 标准化）。

    ``data_ctx`` 为 date(升序) × instrument 的矩阵字典；所有 rolling/shift
    沿时间轴（axis 0）进行，每个值只依赖当日及之前的数据。
    """

    p = SETTING["params"]
    close = data_ctx["close"].astype("float64")
    ret = close.pct_change(periods=1)
    mkt = ret.mean(axis=1)

    stress_np = (mkt <= p["stress_th"]).fillna(False).values
    n_rows = len(stress_np)
    idx = np.arange(n_rows)
    last_stress = np.full(n_rows, -10**9, dtype=np.int64)
    last_seen = -10**9
    for i, s_ in enumerate(stress_np):
        if s_:
            last_seen = i
        last_stress[i] = last_seen
    k = idx - last_stress
    valid = (k >= p["k_min"]) & (k <= p["k_max"]) & (last_stress > -10**8)

    # beta：trailing 显式滚动矩回归斜率（t 时点，含 t，t 收盘已知）
    w, minp = p["beta_window"], p["beta_min_periods"]
    mx = ret.rolling(w, min_periods=minp).mean()
    my = mkt.rolling(w, min_periods=minp).mean()
    mxy = ret.mul(mkt, axis=0).rolling(w, min_periods=minp).mean()
    my2 = (mkt * mkt).rolling(w, min_periods=minp).mean()
    var_m = (my2 - my * my).clip(lower=0.0)
    beta = (mxy - mx.mul(my, axis=0)).div(var_m.replace(0.0, np.nan), axis=0)

    # 市场指数与个币的 cumret 比值 (s→t)
    cum_i = (1.0 + ret.fillna(0.0)).cumprod()
    cum_m = (1.0 + mkt.fillna(0.0)).cumprod()
    pos = np.where(valid, last_stress, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        win_i = cum_i.values / cum_i.values[pos] - 1.0
        win_m = cum_m.values / cum_m.values[pos] - 1.0
    drift_i = pd.DataFrame(win_i, index=close.index, columns=close.columns)
    drift_m = pd.Series(win_m, index=close.index)
    excess_drift = drift_i - beta.mul(drift_m, axis=0)

    vol = ret.rolling(p["vol_window"], min_periods=p["vol_min_periods"]).std()
    scale = vol.mul(np.sqrt(np.maximum(k, 1).astype(float)), axis=0)

    factor = excess_drift.div(scale.replace(0.0, np.nan), axis=0)
    factor[~valid] = np.nan
    return factor
