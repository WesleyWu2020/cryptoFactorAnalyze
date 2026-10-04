# ITER_NOTE — 实验便签强制模板（本地版）

每次改因子文件，同步更新文件顶层的 `ITER_NOTE: dict`。缺一不跑。

## 必填四字段

```python
ITER_NOTE: dict = {
    "op_type":    "modify_factor",  # 见 op-types.md
    "hypothesis": "...",            # 为什么觉得这个改动会改善指标（经济 or 统计含义）
    "change":     "...",            # 具体改了什么（一句话能说清）
    "expected":   "...",            # 可区分的方向/状态预测 + 副作用；有依据才给数值区间
}
```

## 推荐字段（强烈建议）

```python
ITER_NOTE.update({
    "parent_iter": 7,               # 当前 best 来自第几次实验（对应语义日志行号）
    "reasoning":   "...",           # 更深的因果链：上一轮报告诊断发现了什么 → 这一轮做什么
})
```

> **IS/OOS 纪律**：`hypothesis` / `reasoning` 引用的证据只能来自 IS 段
> （2024~2025）评估或先验机制，禁止引用 OOS 段结果作为改动依据
> （见 `is-oos-protocol.md` §4）。OOS 验证结果在当轮实验结束后补记到
> ITER_NOTE 的 `"oos_result"` 字段（如 `"pass: rankic 0.021->0.014"` 或
> `"reject: 衰减 71%"`），供轨迹审查追溯。

## op_type 特定字段

| op_type | 推荐字段 |
|---|---|
| `add_factor` | `factor_family`: "liq"（所属因子族，见 factor-families.md）；且必须先建 `SEMANTIC_PLAN`（见下节） |
| `compose_factor` | 同 `add_factor`，必须先建 `SEMANTIC_PLAN` |
| `modify_factor` | `old_param`、`new_param` |
| `transform_factor` | `transform`: "mad_rank" / "none"（preprocessing 切换）或截面处理说明 |
| `preprocess` | 改了哪个预处理项（warmup_bars / 缺失值策略） |

## SEMANTIC_PLAN（add_factor / compose_factor 强制）

新建或组合因子时，写代码前先在因子文件顶部建立 `SEMANTIC_PLAN: dict`。
五维 id **只能取自 `schema-vocabulary.md`**；modify_factor 默认继承原 plan 不重写。

```python
SEMANTIC_PLAN: dict = {
    "event":     {"id": "taker_imbalance", "statement": "日频主动买卖压力代理"},
    "context":   {"id": "liquidity_bucket", "statement": "冲击前的非流动性状态"},
    "qualities": [],
    "direction": {"id": "reversal", "statement": "压力方向的后续恢复，交互符号事前固定"},
    "output":    {"id": "rank", "statement": "每币每日一个分数"},
    "mechanism": "暂时性交易压力在供给不足时可能产生更大价格偏离及后续恢复；信息性交易可能相反",
    "fields":    ["close", "quote_volume", "taker_buy_quote_volume"],
    "expected_horizon": "1d",
    "invalidation": "可信代理、足够事件日期下，预设恢复关系与对照预测相反才构成局部反证；不显著先检查样本与测量",
    "search_mode": "explore",          # explore / exploit / mutate
    "semantic_key": "taker_imbalance|liquidity_bucket|-|reversal|rank",
}
```

规则：

- `semantic_key` 格式 `event|context|qualities(排序)|direction|output`，无 context/quality 记 `-`
- `fields` 只能填 signal-contract.md 列出的本地可得字段
- `modify_factor` 只改窗口/参数/平滑 → key 不变，plan 原样保留
- 改动导致任一五维字段实质变化 → 本轮 ITER_NOTE 加 `"semantic_mutation": "before_key -> after_key"`
- 累计 mutation 改变核心经济机制 → 按 SKILL.md 规则 6 身份漂移处理：改名 + add_factor 重建档
- "删掉某个 quality/context 成分"也算 semantic diff（结构性简化），触发轨迹审查的退化收敛检查

## MECHANISM_CARD 与批次范围（新建/组合时必填）

在 SEMANTIC_PLAN 附 `MECHANISM_CARD`，字段与说明见
`research-frontier.md` 的机制卡一节；上方代码仅演示五维结构，缺机制卡不能开跑。
它必须回答：谁受什么约束、为何有收益、何时生效、代理测到了什么、
怎样区分最强的竞争解释。已有同义机制/代理标识沿用，不能靠换名重置研究历史。

`minimal_test` 写明本批 `batch_id`、有限试验上限、候选与对照、方向、horizon、
IS 日期范围、有效事件日期及每日期截面支持标准、对照比较的判定方法。
这些在看结果前确定；事件/状态单独未过投资门槛，仍可完成已登记的交互实验。
结束时记录 research_diagnosis 与 conclusion_scope；格式见 semantic-memory.md。

修改既有因子时继承机制卡；没有旧卡则补记已知事实，未知项明确标注，
不补造来源或实验，也不把基于旧回测选择的方案说成事前登记。

### NEXT_HYPOTHESIS（继续或局部停滞时，开新批次前写）

先按 `hypothesis-engine.md` 核查旧结论和 IS 诊断，再写一条简短可执行说明：

1. **诊断来源**：哪份 IS 报告/探针，原标签口径及证据资格；若读了未来收益，
   已记入本批 label_looks。旧记录只留下宽泛结论时，先找原始输出或标 unresolved。
2. **区别性的预测**：旧方案没有区分什么？新方案预期哪些币在信号日后表现不同？
   竞争解释给出何种相反或减弱的预测？不要求新经济机制名称。
3. **表达与检查**：本地已有字段如何在 t 日以前测量，为什么最终每日币间排序/
   五组成员会变，哪些行为仍无法直接观测？设计检查不读未来收益即可做。
4. **最小实验**：一个主候选、必要基线、固定方向和持有期、有效事件日期及
   截面支持条件；预登记正式 IS 与未来标签探针预算、停止条件。

若发现已登记的完全相同测试，引用其**原始证据范围**；若方案缺必要数据或
纯数学上与旧排序恒等，具体写出阻断理由并转下一个有证据的诊断问题。
不能因为词表/示例清单用完便要求用户替自己提供“全新经济关系”。
不得用 OOS 数字、看过测试结果后的错误模式或事后亏损日期生成新假设。

## 完整示例

```python
ITER_NOTE: dict = {
    "op_type":    "modify_factor",
    "hypothesis": "IS 报告显示 turnover=1.8 超过门槛且换手 spikes 与 trading_net 回撤对齐；"
                  "把动量窗口从 20 日拉到 60 日应能压换手持平 gross 收益。",
    "change":     "SETTING['params']['window'] 20 -> 60，warmup_bars 同步 20 -> 70；其它不动。",
    "expected":   "turnover 1.8 -> 1.0 以下；RankIC 微降（0.028 -> 0.022±0.004）；trading_net sharpe 升。",
    "parent_iter": 7,
    "reasoning":  "第 7 轮 gross 好 net 差（gross-to-net gap 大），成本是主失败模式，先压换手再谈信号增强。",
    "old_param":  20,
    "new_param":  60,
}
```

## 为什么强制

没写 ITER_NOTE 的实验 = 没有假设的实验 = 蒙对了也无法复用。
ACCEPTED 时 ITER_NOTE 随因子文件归档；REJECTED 时把失败原因补进便签再回滚，
让 `outputs/factor_mine_semantic_log.jsonl` + git 历史构成完整思考链。

## 反模式

| 反模式 | 修复 |
|---|---|
| `hypothesis: "试试看"` | 写清参与者约束、价格响应与竞争解释；taker 只直接反映主动方向，不直接识别知情交易 |
| `expected: "提升"` | 给可区分的方向/状态关系及副作用；没有依据时不编精确指标区间 |
| `change: "优化代码"` | 说清楚改了哪一行 / 哪个参数 |
| 把"改窗口 + 换 preprocessing"挤一个 ITER_NOTE | 拆两次实验，两个 ITER_NOTE |
