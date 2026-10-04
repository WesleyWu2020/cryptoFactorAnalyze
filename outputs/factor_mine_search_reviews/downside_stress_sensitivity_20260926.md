# SEARCH_REVIEW — downside_stress_sensitivity_20260926

日期：2026-09-26 ｜ 机制：downside_state_risk_compensation（research-frontier.md 关系#5）
预算：V1/V2 各 1 次 IS（预登记上限 2）｜ 实际消耗：**0 次**（两候选探针决定性否决）
OOS 预算：未动（全部谱系共享）

## 已测试范围

- 关系：回报来自承担坏状态（市场压力日）风险（+），还是个币暂时性错价/拥挤（−）。
- 代理：mkt=全面板等权收益；stress=mkt ≤ −2.5%（绝对阈值，事前固定）；
  V1=过去 252 交易日 stress 子样本条件 beta（Cov/Var，≥20 个 stress 观测）；
  V2=stress 日子样本 mean(ret − beta_tot·mkt)（崩溃残差）；horizon=1d。
- 诊断基线：D1 总 beta（60d）水平 IC；库内 BAB（beta_exposure，已 REJECT）对照。

## 局部证据

1. **V1 探针决定性否决（STATISTICAL_REJECT，未建仓）**：pooled rankIC −0.0164，
   与预登记 +1 反号，且 |IC|<0.02、ICIR 0.073<0.10、t 1.96<2——换号也无救援空间。
   **条件 IC 回答了本关系的原始问题**：压力日次日 rankIC −0.0365(t=−2.07) 显著、
   平静日 −0.0096(t=−1.01) 不显著——效应确实集中在压力后续期（机制的条件预测
   成立），但符号支持"高压力 beta=拥挤杠杆多头，压力后继续失血"，与库内
   IVOL/fragility 负溢价定价体制一致，**反对**风险补偿假说。
2. **D1 总 beta 基线 rankIC −0.0566(t=−4.39)**：负 beta 溢价体制的再次确认
   （与 BAB 已录 rankIC −0.056 一致；BAB 当时 LS 货币化失败 net sharpe 0.42——
   IC 真实但 5 分组执行不出 sharpe 的"喇叭口"模式）。
3. **V2 探针否决**：pooled 0.0039(t=0.49) 无信号；压力日次日 +0.0178(t=1.13)
   方向像"过度崩溃反弹"且集中，但统计不可用。
4. 冗余分流：V1 vs BAB 0.405、V2 max 0.331，均 <0.6，若进 IS 不会因冗余被拒
   （未消耗该信息）。

## 未检验与不可识别

- 事件驱动表达：压力日持仓/平静日空仓的择时版（V2 的条件 IC 形态提示可能
  有事件 alpha，但需新预登记，且 t=1.13 强度存疑）。
- stress 定义变体：自适应分位（trailing 252d 20% 分位）替代绝对 −2.5%。
- V1 的 −1 方向变体：探针 pooled 指标不足以过门槛，但若未来以"库内定价体制
  先验"重新预登记（非本轮翻案），事件条件版（−1 × 压力日）是唯一有统计痕迹
  的形态（t=−2.07）。

## 下一步与停止原因

- 停止原因：local_search_stalled + budget_reached（两个预登记候选均探针
  决定性否决；IS/OOS 预算零消耗）。
- frontier 关系#1~#5 现已全部有数据结论：#1 压力×流动性（predictive_failure）、
  #2 先行组滞后响应（predictive_failure，日频硬边界）、#3 funding 承压
  （三击关闭）、#4 信息离散度（FIP 关闭）、#5 坏状态风险（符号反证，拥挤
  解释胜）。这是 frontier 表的局部清空，**不构成"日频 top50 机制已穷尽"**
  （规则 10）。
- 下一轮建议（新批次决策）：(a) 关系#5 的"−1 × 压力日事件版"新预登记；
  (b) 回到 accepted 谱系做条件化（IVOL/Retail_Friction × 压力状态——注意
  上轮已证 funding tilt 是稀释先例，须先写区分性预测）；(c) 全新机制：
  量价弹性/冲击响应族（kyle_lambda 已有词条未充分测试）或 weekend/session
  结构（weekend_exposure 词条未用）。
