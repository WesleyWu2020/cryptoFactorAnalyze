# SEARCH_REVIEW — leadlag_diffusion_20260926

日期：2026-09-26 ｜ 机制：leadlag_information_diffusion（research-frontier.md 关系#2）
预算：V1 0 次 IS（探针否决）+ V2 1 次 IS ｜ 实际消耗：1 次 IS 评估 ｜ OOS 预算：未动

## 已测试范围

- 关系：市场级信息在 top50 内币间扩散不均，先行组（历史成交额 top10）当日移动
  尚未传导至的高滞后 beta 币次日继续漂移。
- 代理：lead 组=trailing 60d(min40) mean quote_volume top10（自剔除）；
  beta=60d(min40) 滞后 1 日回归斜率（显式滚动矩）；horizon=1d；固定口径
  （trading_net, n_groups=5, IS 2024–2025）。
- 版本：V1 gap（beta*r_lead − ret，向隐含值回归）→ 探针否决；
  V2 pure（beta*r_lead，溢出延续）→ 正式 IS；D1 静态 beta 水平 → 探针诊断。

## 局部证据

1. **V1 探针否决（REDUNDANCY_REJECT，未建仓）**：与 n_day_momentum 逐日相关
   −0.977；退化检查平静日 corr(gap,−ret)=0.990；IC 归因：gap rankIC 0.025 全由
   −ret 分量贡献，且该分量在大 |r_lead| 日归零（−0.0011）——机制条件预测不成立。
2. **V2 STATISTICAL_REJECT**（reports/LeadLag_BetaSpillover_Factor_1d_ca4ee890760f01ea.html）：
   RankIC 0.0098/ICIR 0.0453/t 1.26，net 年化 −34.6%、Sharpe −1.81、maxdd 0.583、
   turnover 1.12。gross +21.0%/Sharpe 0.99 形式触发成本磨损分支，但 IC 三项不足
   门槛一半 + 探针 IC 半衰期 2 天 → 按预登记 stop_rule 不烧 rb=3/5。
   门控 max|ρ|=0.085（alpha48），极干净非换皮。
3. **D1 静态 beta 水平无溢价**：rankIC 0.0064(t=0.79)——排除"静态耦合/负载溢价"
   竞争解释，支持信号（若有）应来自动态交互。
4. 机制内归因：大 |r_lead| 日（244 天）beta*r_lead 分量 IC 0.0058(t=0.43)，
   方向与机制一致但统计上不可用。

## 未检验与不可识别

- **不可识别**：日内/小时级传导时序（数据纯日频）——先行组 beta 的"滞后"只
  能以日为粒度测量，真实扩散若发生在小时内则完全被平均掉。这是本地硬边界。
- 未检验（有理由保留）：先行组改用收益贡献（对当日市场收益贡献 top）定义；
  山寨季/山寨领涨段先行组倒挂的分状态检验；beta 用更长窗（120d）更稳但
  响应更慢的变体。注：这些是同机制的代理变体，V2 的失败只约束
  "60d 滞后 beta × 日频 horizon" 这个具体代理，按规则 10 不构成关系全称否定。
- 与已有记录的互证：price_delay（静态延迟度，REJECT）与 market_coupling 的
  "主流币溢价"证据暗示本 universe 中"滞后/被忽视"更多意味着死币而非便宜；
  本批动态交互结果（弱正 IC、无静态溢价）与之一致。

## 下一步与停止原因

- 停止原因：batch budget_reached（预登记 1 次 IS 已用）+ local_search_stalled
  （机制在本代理下 predictive_failure，剩余变体均为同代理微调）。
- 下一轮候选（新批次再决策，不消耗本批预算）：research-frontier.md 关系#5
  （市场压力日个币敏感度，用已 ACCEPTED 的 IVOL 做基线对照）；或关系#4
  （渐进反馈 vs 集中冲击的收益到达方式，information_discreteness FIP 已登记
  词表但 fip_momentum_factor 已存在——需先查其语义再定是否增量）。
- 不宣称：日频 top50 的扩散类关系已穷尽；仅本批代理与 horizon 下的局部结论。
