# Semantic Memory — 语义研究日志契约（本地版）

> 每轮实验结束后（无论 ACCEPTED / REJECTED / CRASH），向
> `outputs/factor_mine_semantic_log.jsonl` **追加一行** JSON。
> 本仓库没有 eval 自动落 jsonl 的机制，这份日志同时承担实验记录职能——
> 因子文件可能回滚删除，但这份日志必须留住"研究过什么、结论是什么"。

## 记录格式（一行一个 JSON；保留旧字段，新实验增加研究范围字段）

```json
{
  "ts": "2026-09-13T08:00:00+00:00",
  "factor_id": "funding_extreme_revert_20d",
  "parent_factor_id": null,
  "op_type": "add_factor",
  "search_mode": "explore",
  "semantic_key": "funding_extreme|-|persistence|reversal|rank",
  "semantic_mutation": null,
  "assessment_basis": "formal_is",
  "label_contract": "next_open_to_next_open, rebalance_days=1, IS 2024-01-01..2025-12-31",
  "formal_is_evaluations": 1,
  "label_looks": 1,
  "mechanism_id": "funding_pressure_price_response",
  "proxy_id": "daily_funding_mean_extremity",
  "research_diagnosis": ["predictive_failure"],
  "conclusion_scope": {
    "sample": "IS 2024-01-01..2025-12-31",
    "tested_prediction": "该日均费率极端化代理在预设 1d 期限对应价格反转",
    "tested_variants": ["funding_extreme_revert_20d, rb=1"],
    "evidence_refs": [],
    "remaining_unknowns": ["其它测量方式及与流动性状态的关系尚未检验"]
  },
  "decision_class": "STATISTICAL_REJECT",
  "rankic": -0.0100,
  "rankicir": -0.11,
  "ls_sharpe": -0.4,
  "ls_annual_return": -0.129,
  "turnover": 0.9,
  "coverage": 0.89,
  "maxdd": 0.41,
  "corr_max": 0.62,
  "corr_factor": "Volume_Stability_Factor",
  "conclusion": "此为格式示例，未实际运行；该代理版本的 IS 指标未过门槛，不能据此否定全部资金费相关机制。"
}
```

## 字段规则

- `parent_factor_id`：本轮基于哪个因子/哪轮实验；全新方向填 `null`
- `search_mode`：`explore`（新维度）/ `exploit`（深挖已验证区域）/ `mutate`（单点语义修改）
- `semantic_mutation`：五维变化时记 `before_key -> after_key`，否则 `null`
- `assessment_basis`：`formal_is / exploratory_probe / algebraic_proof /
  implementation_check / legacy_unverified`，表示本条淘汰/诊断依据；
  仅含数学恒等的结论记录必要条件与能覆盖的具体表达式，不凭此封禁整个机制
- `label_contract`：未来收益标签、持有期、IS 范围及关键有效资产口径；
  与 `factor_common.labels.make_labels` 不一致时明确记 `diagnostic_mismatch`，
  不把该探针的 IC 与正式门槛等同。未看未来标签的设计证明填 `null`
- `formal_is_evaluations / label_looks`：分别是正式 IS 次数和看过未来收益、
  IC、条件表现以作研究选择的次数；两数描述不同维度，不相加当作总次数。
  “0 正式评估”不代表“0 IS 搜索”。旧记录缺失时为未知，不自动补 0
- `decision_class`：`ACCEPTED` / `STATISTICAL_REJECT` / `REDUNDANCY_REJECT` /
  `IMPLEMENTATION_INVALID` / `OOS_REJECT`（实现有效、IS 过门槛、OOS 验证失败）/
  `DIAGNOSTIC_ONLY`（预先登记的 IS 对照、探针或设计分析，无投资接受含义），
  与工作流第 6 步分类一致；探针只算部分指标时不得记正式 STATISTICAL_REJECT，
  对照的门槛失败写入研究诊断，若实现错误仍记 IMPLEMENTATION_INVALID
- metrics 字段口径（全部 IS 段、trading_net 场景）：
  - `rankic` / `rankicir`：`samples.<is>.ic.rank_ic_mean` / `icir`
  - `ls_sharpe` / `ls_annual_return`：`scenarios.trading_net.<is>.sharpe` / `annual_return`
  - `turnover` / `maxdd`：同 scenario 块；`coverage`：`samples.<is>.coverage`
  - `corr_max` / `corr_factor`：相关性门控结果（未做填 null）
- `OOS_REJECT` 记录时：metrics 字段抄 IS 段结果，`conclusion` 必须写 OOS 关键数字
  与衰减幅度（例："IS RankIC 0.021 → OOS 0.006，衰减 71%，谱系 OOS 预算剩 1 次"）
- `conclusion`：一两句话说明该版本在已测范围内学到什么，不只写 REJECTED，
  不从局部失败外推全字段/机制失败。分支关闭也必须写明是哪组实现与口径
- `mechanism_id / proxy_id`：见 research-frontier.md 的机制卡；已有同类标识沿用。
  新实验必填，旧记录缺失不重写、不凭名字猜测；研究汇总中记 unresolved
- `research_diagnosis`：与投资门槛 decision_class 分开记录，可多选：
  `implementation_invalid / proxy_failure / insufficient_evidence / predictive_failure /
  cost_failure / redundant / mechanism_contradicted / alternative_explained /
  incremental_support / diagnostic_mismatch / rank_null_expression / unresolved`。
  未过门槛不自动选择 mechanism_contradicted；它要求可信代理、足够样本和事前
  区分性预测的反证。小幅毛收益为正不自动证明毛 alpha，必要时同时记 insufficient_evidence
- `conclusion_scope`：新实验填写样本、tested_prediction、tested_variants、
  evidence_refs（真实输出路径/实验记录）和 remaining_unknowns；示例的空证据列表
  不可充当已完成实验。未实际评估的变体不得填入 tested_variants
- OOS 信息与上述研究诊断隔离：诊断、remaining_unknowns 和下一轮选题只用 IS 与先验；
  读取 conclusion 时跳过其中 OOS 数字，不将其作为探索路线的依据
- 指标缺失（评估 null）就如实写 null，禁止填 0

## 轨迹审查时的用法（每 ~5 轮，配合 SKILL.md 轨迹审查）

回答以下问题再决定下一轮：

1. 真正检验了哪些机制预测、代理与状态？多个文件/窗口是否只是同一次局部搜索？
2. 未解决的竞争解释和未检验关系是什么？词表覆盖不等于经济机制覆盖。
3. 失败属于实现、标签不一致、测量、样本、成本、预测还是冗余？近似代理重复失败可降权，
   不再用“同一 key 失败两次”封禁整个区域；同名 key 不能代替证据审查。
4. 新方案是否只有故事/符号/名字变化，最终截面排序与旧方案一样？
5. 若本批结束，按 research-frontier.md 输出 SEARCH_REVIEW 的有限结论与研究空白。

历史记录出现“字段信息已穷尽”“相邻区域被证伪”时，保留原记录但不继承此断言；
按 `hypothesis-engine.md` 审查原探针/报告后只继承有效的局部证据。
尤其核对是否把收盘到收盘的探针 IC 当成正式次日开盘标签的决定性否决，
以及“零 IS”是否仅指零正式回测。没有合格新命题时可以暂停，不强行重跑失败变体。

## 边界

- 本日志只用于**研究决策参考**（选下一轮研究什么），不构成 accept/reject 依据——
  最终门槛永远以 SKILL.md"接受门槛" + 当轮评估结果为准
- 样本量不足前禁止用本日志训练任何排序模型；先做统计观察
