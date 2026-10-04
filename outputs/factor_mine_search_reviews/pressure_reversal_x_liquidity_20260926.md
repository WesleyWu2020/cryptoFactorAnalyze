# SEARCH_REVIEW — 批次 pressure_reversal_x_liquidity_20260926

日期：2026-09-26（本地） ｜ 状态：批次按预登记停止条件结束（主候选 IS 未过门槛）

## 已测试范围

- 样本/口径：IS 2024-01-01..2025-12-31，rb=1，n_groups=5，trading_net（fee 0.0005 + slippage 0.001 固定）
- 机制预测（1 条）：`taker_flow_pressure_response` —— 暂时性主动流压力的价格响应方向随事前非流动性状态翻转（research-frontier.md 关系#1）
- 代理（2 个实现）：
  - V1 基线 `signed_taker_flow_5d_baseline`：-pct_rank(5d signed net taker flow)，direction +1（DIAGNOSTIC_ONLY）
  - V3 交互 `signed_taker_flow_5d_x_amihud_60d`：(0.5−pct_rank(flow_5d))×(pct_rank(amihud_60)−0.5)，direction +1（主候选）
  - V2 状态主效应：复用 retail_friction_illiquidity_factor（ACCEPTED）与 crypto_alpha_illiq_premium_20d 既有证据，未重复评估（对照复用注明来源）
- 预算消耗：1 探针 + 2 IS 评估 + 2 相关性门控；OOS 0 次（预登记：仅 V3 IS 全过才跑，未触发）

## 局部证据

- V1 基线：rankIC -0.0089（|·|<0.02）、t -2.69、net -49.1%/yr —— 无条件 5d 压力-反转不存在，符号弱延续（与 Net_Order_Flow_Factor 20d +1 一致）。诊断：insufficient_evidence（基线无信号，不否定交互假设）。
- V3 交互：rankIC +0.0057、ICIR 0.035、t 1.77、net -8.0%/yr、sharpe -0.44 —— 多门槛 FAIL。诊断：predictive_failure（区分性预测被 IS 否定）。
- 构造有效性自证：V3 为双居中纯交互，与全库 271 缓存 max|ρ|=0.345（WARN 数 0）——信号缺失不是换皮伪影；探针阶段否决过 collapsed 构造（未耗评估预算）。
- 证据引用：reports/TakerPressure_*_1d_*.html ×2、tmp/pressure_reversal_liquidity_probe.py。

## 未检验与不可识别

- 压力窗口 10d/20d 的条件响应（先验弱：20d 基线延续证据已存在）
- 状态代理替换：trade_count 结构 / kyle 冲击弹性替代 amihud 的条件响应
- rb=3/5 下的响应翻转（IS FAIL 不触发成本磨损分支）
- 不可识别（本地缺数据）：做市商库存与压力信息性的直接分离（需账户/盘口数据，词汇表已标 unavailable 类）
- 关系#2~#5（传播先后、funding×流动性、信息到达方式、坏状态风险）仍未检验

## 下一步与停止原因

- 停止原因：预登记停止条件触发（主候选 IS 未过门槛），批次预算边界暂停；非空间穷尽声明。
- 下一步候选（下批须重新预登记，通常 3 个、≥2 条关系）：关系#2（先行组滞后响应，纯 T1 可实现）、
  关系#4（同等累计收益下的到达方式比较，需先解决与动量的正交化）、或关系#5（市场压力日敏感度，
  可用 accepted IVOL 做基线对照）。
