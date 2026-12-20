# Daily genetic-algorithm workflow

项目目标、已确定方案、最新进度与下一步计划统一维护在 [PROJECT_STATUS.md](PROJECT_STATUS.md)；开发和实验约定见 [AGENTS.md](AGENTS.md)。以下按时间保留历史功能说明，当前配置与状态以项目进度文档和冻结实验产物为准。

可选日内聚合版本 `closed_utc_realized_moments_v5` 的双幂变差、跳跃式变差占比代理和四次变差，见[定义与使用边界](../docs/ga_intraday_realized_moments_20261104.md)；旧配置不会自动启用。

## 先选择研究入口和口径

下面的入口用于不同协议，**不能混用阶段或直接比较结果**。表格中的配置为示例，实际运行须检查本次冻结的设计、配置、数据与源码；历史设计的源码承诺失效时，应另建新设计，不修改旧哈希。所有命令从仓库根目录执行。

| 用途 | 入口和配置 | 执行与数据口径 | 结果如何解释 |
| --- | --- | --- | --- |
| 当前显式日历研究 | 专用市场对照入口 [`scripts/run_ga_market_discovery_pilot.sh`](../scripts/run_ga_market_discovery_pilot.sh) 或 [`scripts/run_ga_parent_budget.sh`](../scripts/run_ga_parent_budget.sh)；显式日历配置示例 [`configs/explicit_calendar_progress_3d_library.json`](configs/explicit_calendar_progress_3d_library.json) | 当前方案为次日开盘、3 日持仓、5 组；2024Q2 校准，2024Q3–2025Q2 搜索评分，2025Q3 筛选，2025Q4 联合检验 | 先冻结全部搜索候选，再访问筛选及联合检验区间。2025 已被反复研究，结果属于历史研究证据；默认不访问 2026。入口脚本使用各自冻结设计，表中的配置示例不代表脚本默认配置，也不保证旧设计仍能启动。 |
| 旧版年度流程 / 历史复现 | `python -m Genetic_Algorithm search → validate → freeze`；旧示例 [`configs/default.json`](configs/default.json)；[`scripts/run_ga_factor_library.sh`](../scripts/run_ga_factor_library.sh) 则默认使用 [`configs/daily_5groups_robust_library.json`](configs/daily_5groups_robust_library.json) | `default.json` 为 1 日、10 组、`legacy_ic`；脚本默认配置为 1 日、5 组、`all_costs_sharpe`。阶段固定为 2024 train、2025 validation、2026 test。 | 用于旧协议研究或复现，不能直接称为当前 3 日显式日历。**如果启用 `cross_regime_elites=true`，搜索期间会读取 2025 validation 收益并影响精英选择，因此该段不是独立验证集。** 对其他配置也须核实既有访问历史，不能只依据阶段名称宣称样本外。 |
| 旧版滚动回看 | [`scripts/run_ga_chronological.sh`](../scripts/run_ga_chronological.sh)，默认使用 [`configs/daily_5m_chronological_3d_library.json`](configs/daily_5m_chronological_3d_library.json) | 3 日、5 组；按旧季度协议依次执行搜索、晋升、筛选和外层回看 | 历史诊断，不等于全新未见样本或自动入库。它与当前 `research_stage_plan` 专用的筛选/联合检验流程不同，不能用这个入口承载显式日历配置。 |

**当前显式日历的入口边界：**带 `chronological_search=true` 的配置不能传给年度 `search`；带 `research_stage_plan` 的配置也不能交给普通 `walk-forward` 命令。应使用支持该计划的专用研究入口；每次新实验先冻结假设、对照、预算和访问范围。入口详情、当前状态与限制见 [AGENTS.md](AGENTS.md) 和 [PROJECT_STATUS.md](PROJECT_STATUS.md)。

可先只查看帮助，不启动训练：

```bash
./.venv/bin/python -B -m Genetic_Algorithm --help
bash scripts/run_ga_parent_budget.sh --help
bash scripts/run_ga_market_discovery_pilot.sh --help
bash scripts/run_ga_chronological.sh --help
```

下方保留的说明和命令按历史时间记录，除非本节另有说明，不代表当前研究默认值。2026 中已经访问过的区间也不能重新称为从未见过的测试集。

## 2026-09-27：信号覆盖、独立收益与受控变异

默认启动配置 `configs/daily_5groups_robust_library.json` 对新运行增加三道检查；
旧运行的冻结产物和其他配置不会被追溯修改。

* 训练 Q2–Q4 与验证 2025 年逐日检查最大同值块、实际净多空人数和并列抵消后的
  毛敞口。至少 80% 有效日需同时满足：最大同值块不超过 40%，两侧人数各为
  理论组大小的 0.5–1.5 倍，净毛敞口不低于目标的 80%。大量零值的公式在
  训练阶段即不能成为精英。
* 已通过基础训练评分的候选，以及每个参数扰动邻域，另以相同 Q2–Q4 区间、
  冻结方向和成本规则检查 3 日执行；训练质量取 1 日与 3 日稳健目标的较低者。
  2025 年验证要求风格残差净收益/夏普为正，同时要求 3 日执行净收益/夏普为正。
  这些是单因子入库门槛，不计算组合增量。
* 停滞只由“新晋升且不重复的稳健精英”判定。进入恢复期后变异概率封顶 50%，
  窗口/字段/剪枝/子树权重为 0.25/0.30/0.25/0.20；随机新公式预算保持 30%。
  `progress.json` 额外记录新增精英数和每次独立评估的晋升比例。

这些阈值是事前筛选规则，不能把已看过的 2026 年重新称为未见样本外；
也不保证未来表现。若门槛导致零候选，应如实记录，而非事后按 2026 结果调阈值。

## 2026-09-26：保守净收益目标、参数平台与自适应探索（历史配置说明）

启动脚本现在默认读取 `configs/daily_5groups_robust_library.json`；
`GA_CONFIG` 可显式选择旧配置。旧配置与默认 API 行为不变。

1. **目标函数**：2024 Q1 固定方向，Q2–Q4 连续全成本账本上取
   `min(Sharpe - HAC_SE, 季度 Sharpe 的 25% 分位数, 去最佳季度 Sharpe)`，
   再扣连续/季度最大回撤及每个节点 0.01 的复杂度成本。HAC 使用 10 日
   Bartlett 权重和 Sharpe 的 delta-method influence function，考虑收益自相关
   与波动率估计误差；不允许负自相关把误差缩至独立日估计以下。
   `z=1` 是事前固定的保守评分，不是多重检验后的显著性保证。
2. **晋升适应度**：逐窗口 ±20% 扰动也计算完全相同的目标，方向、成本、
   评分窗口不变。最终质量为 `min(原始质量, 邻域质量的 25% 分位数)`；
   邻域有无法认证的回测即不晋升，至少 75% 邻域需通过完整目标资格门。
   不再混合“收益差 + 夏普差”扣分。无可扰动窗口时保留基础评分并明确记录不适用。
3. **变异和预算**：开启有量纲约束的结构化变异；初始交叉/变异/复制为
   0.60/0.40/0.00，窗口/字段/剪枝/子树变异权重为 0.15/0.20/0.30/0.35。
   已检查精英最佳质量连续 3 代无提升后，交叉/变异变为 0.35/0.65，
   子树变异权重升至 0.55、新公式预算从 30% 升至 50%；精英保留容量不缩减。
   连续 8 代无提升则早停，最多 200 个体 ×20 代，最大 11 节点。
   改善后恢复初始提案比例；目标函数与验证门不随代数变化。

研究登记：op_type=search_engine_regularization；假设是短账本的估计误差与
窄参数峰值会被大量公式搜索放大；预期提高邻域与时间稳健性，可能更少甚至
没有候选。固定 seed=44，不扫种子。2025 只验证训练短名单，不重新排序；
2026 不参与本次训练、验证或自动测试。此前已看过 2026，之后复评不能再称
其为从未见过的测试集。DSR 仍仅作诊断，不能宣称已消除搜索选择偏差。

`progress.json` 增加最佳已检查质量、停滞代数、自适应比例和早停标志。
回归检查：`./.venv/bin/python -m pytest tests/genetic_algorithm/test_robust_library.py -q`。

## 因子库模式：质量、低冗余与稳健晋升

新配置 `configs/daily_5groups_factor_library.json` 面向独立因子入库。
`training_reference_objective=similarity_only` 在训练与验证中只检查参考因子
重复程度，不计算组合增量，也不从质量评分里扣除相似度。旧配置保留其原有模式。

`quality_diversity_elites=true` 复用分层精英池：每代从基础质量合格者中
提名至多 `training_parameter_stability_top_k` 个未检查候选；完成参数扰动、
满足正收益邻域比例且调整后评分为正，才有资格晋升。未检查者仅在探索池
参与繁殖，不能挤掉已检查精英或进入最终短名单。探索预算由
`exploration_fraction` 保留；默认每代检查 10 个，探索比例 30%。

每代按调整后质量排序，先与固定参考库比较，再对候选的训练期净收益和
同方向持仓去重，相似者保留更强代表。剩余候选采用质量与收益新颖度两个
目标的 Pareto 选择，复用现有非支配排序和拥挤距离。新颖度定义为
`1 - max(0, 与参考库及其他非重复代表的收益相关性)`，不取收益相关性的
绝对值；持仓重合独立用于重复检查。家族均衡仍可用于生成和探索，
该模式的精英及入库短名单不再受家族数量硬配额限制。最终仍保留因子值
Spearman 去重及短名单计算预算。验证通过者沿用训练质量顺序，不按验证
Sharpe 重新争夺冻结名额。

训练 Q1 固定方向，Q2–Q4 使用一条连续全成本账本，统一计算季度表现、
收益集中度和剔除最佳季度后的表现；扰动基准、邻域回测和精英相似度也使用
同一 Q2–Q4 窗口。基础训练资格同时检查最差季度和去最佳季度后收益。
验证沿用同样的连续账本统计方法，时间范围为整个 2025 年。
风格残差与期限分析仍为诊断，未升级为入库门槛。

固定参考由 `reference_factor` 配置。可额外传入 `search --archive`
指定通过哈希校验的 `training_candidates.json`；其当前语义版本的公式
与冻结方向会在当前训练数据上重算账本，并在每代精英保留时参与比较。
不会用库里的历史收益或验证结果代替本次训练证据。
每代结果写入 `search_research.json` 的 `quality_diversity`；
`generations.jsonl`/进度文件记录精英数量、待检查数量和相似度淘汰数量。

```bash
bash scripts/run_ga_factor_library.sh --smoke  # 8 个体 × 2 代，流程检查
bash scripts/run_ga_factor_library.sh         # 200 个体 × 20 代
```

脚本执行 search → validate → freeze。每次运行的外层目录保存
`run.log`、`progress.json`、`status.txt` 和 `input_config.json`，
`artifacts/` 子目录保存不可覆盖的训练、验证与冻结产物；
不会自动运行 2026 测试或导出因子。通过 `GA_ARCHIVE` 指定额外训练归档，
`GA_RUN_DIR` 指定全新运行目录，`GA_SEED`/`GA_POPULATION`/`GA_GENERATIONS`
覆盖预算；旧目录拒绝覆盖。本次另提供 `/tmp/run_ga_factor_library.sh` 副本。
运行时代码哈希变化后需新建 run；历史验证已被查看，后续重评属于研究证据。

验证：`./.venv/bin/python -m pytest tests/genetic_algorithm/test_factor_library.py -q`。

变更文件：`Genetic_Algorithm/config.py`、`data.py`、`cost_fitness.py`、
`incremental.py`、`research.py`、`evolution.py`、`selection.py`、`cli.py`、
`configs/daily_5groups_factor_library.json`、本说明，以及
`tests/genetic_algorithm/test_factor_library.py`、`test_cli.py`、
`scripts/run_ga_factor_library.sh` 和 `/tmp/run_ga_factor_library.sh`。

## 第三批：预测期限与执行周期

`configs/daily_5groups_all_costs.json` 已启用 `horizon_diagnostics`。2025 验证
结果的 `horizon_execution` 分开记录两组预先确定的对照：

- `prediction_horizons=[1,3,7,14]`：信号日 `t` 在 `t+1` 开盘入场、持有
  指定天数的 Rank IC。按退出日剔除验证尾部标签，方向沿用训练结果。
- `execution_intervals=[1,3,7]`：按固定锚点每隔指定天数调仓，保留相同的
  下一日开盘执行、五分组、手续费、滑点和资金费。每条账本都在阶段末日
  之前平仓，空仓日补零后按同一验证日历计算可比 Sharpe。

两组结果只作诊断；正式回放和入选仍固定每天调仓、`hold_days=1`。
多日标签彼此重叠，其 IC 均值不作为独立样本显著性检验。测试多个期限
不能据此挑选 2025 表现最好的周期再声称它是未调参的结果。
可在新运行配置中调整两个有序周期列表，且都必须包含 1 日基线。
本批变更：`Genetic_Algorithm/horizon.py`、`cost_fitness.py`、`config.py`、
`cli.py`、`search.py`、`configs/daily_5groups_all_costs.json`、本说明及
`tests/genetic_algorithm/test_horizon_execution.py`、`test_cli.py`。

## 第二批：风格暴露与残差信号验证

新运行的配置可设 `"exposure_residual_mode": "diagnostic"`，在 2025 验证阶段
把 Barra 九类当日风格暴露及残差写入 `validation.json` 每个候选的
`exposure_residual`。改为 `"gate"` 时，残差必须有足够的共同样本，且扣除
手续费、滑点和资金费后总收益及 Sharpe 均为正，候选才可入选；默认 `off`。
`configs/daily_5groups_all_costs.json` 已显式开启诊断模式，不改变原有
入选门槛；确认数据覆盖后可按需切换为 `gate`。

风格数据按验证阶段末日截断，一次加载并供该阶段所有候选复用。原信号和残差
只在残差有效的同一批日期、币种上比较，沿用训练确定的方向、五分组等执行
设置；记录联合回归 R²、有效天数、同样本 IC 与两条完整费用账本指标。
样本或回归不足会写明原因，`gate` 模式下拒绝候选。该检查增加验证耗时，
并改变验证判据，需在新运行目录重新完成搜索及验证，不能复用旧冻结结果。
标准化后日残差标准差不高于 `1e-8` 时按数值零处理，避免纯浮点误差
形成可交易排序。
本批主要变更：`Genetic_Algorithm/exposure.py`、`config.py`、`cli.py`、
`selection.py`、`search.py`、`configs/daily_5groups_all_costs.json`、本说明，
以及 `tests/genetic_algorithm/test_exposure_residual.py`、`test_cli.py`。

## GP 计算语义 v2

新运行统一使用 `symmetric_fractional` 同值分组：跨分组边界的同值标的
平均分配对应名额；全部同值时多空目标为零，抵消后不重新放大敞口。
训练、正式回放、导出因子的默认设置和报告采用相同口径。通用回测默认仍为
`legacy_instrument`，旧 `assign_groups` 整数分组接口保持不变。

`rolling_hit_rate` 将缺失与非有限输入保留为 NaN，窗口必须完整；真实零值
按未命中处理。表达式校验保守推导值域，拒绝对严格正数排名或恒非正输入
计算正值占比等确定退化组合；非负输入仍可通过零值频率表达信息。

导出记录语义版本及运行时哈希，加载与调用时检查兼容性。无版本的旧 GP
导出由标准 loader 拒绝；旧运行应使用原代码环境复现，或在新的输出目录
重新导出、评估。不要覆盖旧结果，也不要复用旧适应度或冻结结论。
训练归档版本升至 `daily-gp-search-v2`；冻结和多种子实验指纹包含共享分组、
执行 profile 与相关回放代码。源码版本变化后需新建实验目录。

验证：`./.venv/bin/python -m pytest tests/genetic_algorithm/test_signal_semantics.py -q`。

本批变更文件（路径相对仓库根目录）：

- 计算与诊断：`Genetic_Algorithm/operators.py`、`expression.py`、`cost_fitness.py`。
- 分组与报告：`factor_common/grouping.py`、`profiles.py`、`loader.py`、`manager.py`、`reporting.py`。
- 运行与版本：`Genetic_Algorithm/export.py`、`replay.py`、`search.py`、`cli.py`、`experiment.py` 及本说明。
- 回归：`tests/genetic_algorithm/test_signal_semantics.py`、`test_cli.py`、`test_end_to_end.py`，以及 `tests/factor_common/test_profiles.py`。

回放同时检查市场数据末日覆盖指定阶段末日，避免缺少执行尾部数据时被标为完成。

### 历史年度命令示例（不是当前显式日历入口）

The following legacy annual workflow searches causal daily cross-sectional formulas.  A formula at day
`t` may use only data available at `t` or earlier: rolling windows are trailing,
membership is point-in-time, and labels are never inputs to the formula.
Its fixed stages are 2024 training, 2025 validation, and 2026 test. Stage names
do not imply unseen data: 2025 and parts of 2026 have already been researched.
When `cross_regime_elites=true`, the legacy search itself uses 2025 returns for
elite selection, so 2025 is not independent validation. The example's
`default.json` uses 1-day holding, 10 groups and `legacy_ic`.

Run each stage explicitly; `search` and `validate` never invoke `test`.

```bash
./.venv/bin/python -m Genetic_Algorithm audit --stage train --h5 data/crypto_quant.h5 --output Genetic_Algorithm/runs/audit_train.json
./.venv/bin/python -m Genetic_Algorithm search --config Genetic_Algorithm/configs/default.json --h5 data/crypto_quant.h5 --run-dir Genetic_Algorithm/runs/daily_001
./.venv/bin/python -m Genetic_Algorithm validate --run-dir Genetic_Algorithm/runs/daily_001 --h5 data/crypto_quant.h5
./.venv/bin/python -m Genetic_Algorithm freeze --run-dir Genetic_Algorithm/runs/daily_001
./.venv/bin/python -m Genetic_Algorithm test --manifest Genetic_Algorithm/runs/daily_001/frozen.json --h5 data/crypto_quant.h5
./.venv/bin/python -m Genetic_Algorithm export --manifest Genetic_Algorithm/runs/daily_001/frozen.json --output-dir factor_analyse/factor_mining
```

`configs/smoke.json` is a deliberately small smoke configuration; it confirms
the pipeline, not factor quality.  A successful pipeline is not evidence of a
useful factor.  `no_candidates` is a successful, informative outcome when all
candidates fail quality, novelty, or validation gates.

## Data, costs, and quality

Prices and volumes are daily Binance panels.  Quality eligibility excludes
unknown membership, placeholders, and incomplete klines.  Replay uses the
standard `perp_1d` profile: costs are fractions of gross notional (fee `0.0005`
and slippage `0.001` per side) and funding is enabled in strict mode.  Metrics
come from the certified `all_costs` ledger; an incomplete ledger is a failure,
not a zero return.

## Artifacts and reproduction

The run directory contains `config.json`, `audit_train.json`, `provenance.json`,
`training_candidates.json`, `generations.jsonl`, `deduplication.json`,
`validation.json`, and `frozen.json`.  Replay wrappers and their reports stay
under that run directory.  Exports alone are written to `factor_analyse/factor_mining`.
Before loading holdout data, `test` writes an immutable
`test_access_commitment_<manifest_sha256>.json` beside `frozen.json`. A second
access for the same manifest in that directory is rejected, even if the first
was interrupted. Completed receipts in `test_receipts/` link to the commitment.
Keep the frozen manifest and its access records together when archiving the run.

`training_candidates.json` holds training-only ASTs and diagnostics;
`deduplication.json` records novelty comparisons; `validation.json` holds stage
results and gate decisions; `frozen.json` binds selected ASTs, stage
fingerprints, configuration, profile, selection record, and runtime hashes.
New runs record the shared runtime inventory, including nested daily/intraday
operators and shared data and backtest modules. Runtime drift blocks
`validate`, `freeze`, `test`, and `export`. Keep the original runtime and H5
snapshot with historical runs. Review the recorded receipt for a previously
accessed holdout and use the original runtime for a historical export.

Exported factor modules depend on `Genetic_Algorithm.evaluator`,
`Genetic_Algorithm.expression`, and the normal `factor_common` point-in-time
context (including `__eligible__`).

## 稳健训练模式

`configs/daily_5groups_no_reports.json` 默认启用 `fitness_mode=robust_ic`；
`default.json`、`smoke.json` 及未指定该字段的旧配置仍使用 `legacy_ic`。
历史临时入口 `tmp/run_full_daily_gp.sh` 已不随仓库维护。当前年度因子库入口为
`bash scripts/run_ga_factor_library.sh`，配置以脚本的 `GA_CONFIG` 和实际生成的
`input_config.json` 为准；历史运行参数不是当前默认值。

稳健模式仅使用 2024 年：Q1 的平均 Rank IC 确定一次方向，Q2–Q4
沿用该方向。每个季度剔除标签退出日期超过季度末的样本；默认下一日
开盘交易、持有一天，因此剔除季度最后两天的标签。

设 Q2–Q4 的有向季度平均 Rank IC 为 `q`，节点数为 `n`：

```text
robust_ic = median(q) - 0.5 * std(q)
            - 1.0 * max(0, -min(q)) - 0.001 * n
score = (robust_ic, min(q), -n)
```

三个权重分别为 `stability_penalty`、`worst_quarter_penalty`、
`complexity_penalty`，是初始研究参数，并未根据 2026 收益拟合。
仍采用 Pareto 选择及相关性去重，保留覆盖率和每季度有效天数门槛；
另外要求稳健评分大于零、Q2–Q4 至少两个季度 IC 为正。
`score[0]` 在该模式下是稳健 IC，而非全年平均 IC；`score[1]` 是 Q2–Q4 最差 IC。

这是训练期内的时间分段稳定性目标，三个后续季度会反复参与进化，
不属于独立样本外或完整的逐折重新训练 walk-forward。
训练数据没有完整资金费率与持仓账本，因此训练评分不是净收益 Sharpe。
2025 正式回测仍用完整 `all_costs` 账本要求 `total_return > 0` 且
`Sharpe > 1`；2026 仅在显式请求时测试。已经查看的 2026 不能用于宣称
新方案通过未见数据检验。此修改不会自动重跑或修改历史 run。

因子表达式仅处理当日及历史特征；未来收益只用于评分。
相关防前视回归测试包括季度标签尾部污染、方向固定和表达式截断一致性。

## 全成本 Sharpe 训练与逐折重新训练

新配置 `configs/daily_5groups_all_costs.json` 使用 `all_costs_sharpe`。
它替代 IC 作为进化主目标，旧配置仍可用于复现 IC 实验。
五分组、每日调仓、手续费 0.0005、滑点 0.001、严格资金费率、
单位总敞口与正式 `replay` 一致。直接复用 `factor_common.run_backtest`
及账本指标计算；资金费率只用于评分，绝不加入表达式特征。

训练窗口必须由连续四个完整季度组成，可跨自然年。首季度的 Rank IC
固定方向；后三季度分别回测，在各季度内部清仓。IC 仅用于方向校准及
覆盖率初筛，不再要求季度 IC 为正。对每个通过初筛的唯一公式执行完整
成本评估（由搜索缓存避免重复公式回测），结果直接参与当代和后续亲代选择。

```text
S = 后三个季度的 all_costs Sharpe
fitness = median(S) - 0.5 * std(S) - 1.0 * max(0, -min(S))
          - 1.0 * max(季度最大回撤) - 0.001 * 节点数
```

权重是可配置的初始研究参数，尚未证明最优。合格输出还要求全年训练
`all_costs total_return > 0`、`Sharpe > 1`、后三季度多数净盈利、fitness > 0。
全年指标包含方向校准季度，只是训练内验收，不能被称为样本外证据。
不完整资金费率账本、空账本、未清仓或无效 Sharpe 不允许按零成本或零收益替代。
有限但未过门槛的评分用于探索；输出只包含达标候选。优先按是否达标、
fitness、最差季度 Sharpe 排序，并保留相关性去重。

`walk-forward` 默认执行以下四折，每折从头独立搜索，缓存不跨折复用：

| 训练窗口 | 独立验证 | 冻结后测试窗口 |
|---|---|---|
| 2023 Q4–2024 Q3 | 2024 Q4 | 2025 Q1 |
| 2024 Q1–Q4 | 2025 Q1 | 2025 Q2 |
| 2024 Q2–2025 Q1 | 2025 Q2 | 2025 Q3 |
| 2024 Q3–2025 Q2 | 2025 Q3 | 2025 Q4 |

训练去重后的至多 20 个候选先写入不可覆盖的 `shortlist.json`，再读取独立
验证季度。验证仅作 all_costs 收益 > 0、Sharpe > 1 的门槛，不反馈给进化、
方向或排名。通过者仍按训练排名选择，并检查训练期净收益 Pearson 相关性
及同方向持仓重叠，默认达到 0.8 或 0.7 即拒绝重复候选。
持仓重叠按每日同方向共同持仓数的两倍除以双方持仓总数计算，再对活跃日
取均值；不用不同币种的原始数量比较。检查仅使用训练数据。

允许下一折使用已经发生的上一折行情重新训练；当前折不能读取随后测试
季度的数据来选公式、方向或权重。每折在测试数据加载前写入不可覆盖的
`frozen.json`，训练/验证/测试均由独立 DataProvider 截止时间约束。最多取
通过验证和交易去重的 `frozen_limit` 个候选，等初始资金分配给各自独立持仓账本，
季度内不做额外的子策略资金再平衡，季度末清仓。没有候选的折记为空仓；
某候选评估失败则该折失败，不能删除失败候选后重新平均或拼出成功总收益。

每折输出 `training.json`（含成本评分及逐季度指标）、`shortlist.json`、
`validation.json`（含逐候选门槛及交易去重证据）、`frozen.json`、
`test.json`（含每日净收益）；根目录 `experiment.json` 固定配置与代码哈希，
`summary.json` 汇总净值、Sharpe、回撤、盈利折比例、失败及空仓折数。
整体通过条件为：无失败折、合并全成本收益 > 0、Sharpe > 1、多数折盈利。
这些历史年份已被研究过，结果属于历史向前验证，不宣称全新未见样本。
涉及 2026 的测试折必须传入 `--allow-2026-test`，只允许完整 Q1、Q2。
Q1 使用 2024 Q4–2025 Q3 训练、2025 Q4 验证；Q2 使用 2025 全年训练、
2026 Q1 验证。已查看的 2026 结果只能作为重复研究证据。

```bash
./.venv/bin/python -m Genetic_Algorithm walk-forward \
  --config /Users/dmiwu/work/PythonProject/cryptoFactorAnalyze/Genetic_Algorithm/configs/daily_5groups_all_costs.json \
  --h5 /Users/dmiwu/work/PythonProject/cryptoFactorAnalyze/data/crypto_quant.h5 \
  --run-dir /Users/dmiwu/work/PythonProject/cryptoFactorAnalyze/Genetic_Algorithm/runs/walk_forward_costs_001
```

以下是已不随仓库维护的临时入口 `tmp/run_full_daily_gp.sh` 的历史
`GP_WORKFLOW=single-split` 流程记录：2024 全成本训练、2025 全年验证筛选并冻结，
随后测试 2026-01-01 至 2026-09-01，输出 `test_summary.json`；全部阶段成功后删除
该次运行的 `factor_results`。当前年度入口 `scripts/run_ga_factor_library.sh` 只执行
`search → validate → freeze`，不会自动进入 2026 测试或清理结果。当前显式日历研究
另按 `AGENTS.md` 的研究协议执行，不能与下列历史年度流程混用。
此模式下 `all_costs_sharpe` 验证保留覆盖率门槛，要求全年净收益 > 0、
Sharpe > 1；IC 仅作诊断，不再要求正 IC 和三个正 IC 季度。
默认配置现在启用 `family_diversity`：随机生成/变异先均匀抽取价格、波动、
量额、主买家族，再在家族内构造子树；交叉仍可产生混合公式。种群按纯家族及
混合桶轮流保留候选，各桶内按原全成本适应度排序，为其他家族保留探索机会。
训练候选清单每家族最多 ceil(validation_limit / 4) 个，最终每家族最多
`family_candidate_limit=2` 个。混合公式计入每个引用家族；价格的标准差也计入
波动家族。结构分类是保守代理，不能替代收益相关性和持仓检查；数据覆盖不足
或适应度不合格者不会因家族配额被送入验证。
默认配置启用 `validation_stability`：2025 四个季度分别在季度内清仓回测，
至少三个季度净收益为正，最差季度收益 >= -10%，最大正季度收益除以所有
正季度收益之和 <= 60%。这些独立季度账本不是全年连续净值的收益归因。
再以手续费、滑点各 1.5 倍回测 2025 全年，要求净收益和 Sharpe 均 > 0，
资金费保持真实值。季度指标、集中度、压力指标、原因和家族标签写入
`validation.json`。这些阈值为事先设定的研究参数，不是已证明最优值。
候选按 2025 净 Sharpe 排序，使用 2024 的净收益和持仓去重后最多保留五个。
2026 只报告所有冻结候选的测试结果，不反馈筛选；已查看的数据属于重复研究。
零候选时记录空冻结清单，不把没有交易称为因子通过。
原始价格、成交量、成交金额、笔数、主动买入量/金额与八个衍生字段均保留。
设 `GP_WORKFLOW=walk-forward` 运行上述 2025 四折；`GP_WORKFLOW=holdout-2026`
运行 2026 两折，均为可选流程。
家族与全年稳定性规则目前仅接入固定年份流程；运行旧滚动流程需要使用
关闭 `family_diversity`、`validation_stability` 的配置，否则入口会明确拒绝。
walk-forward 的训练及测试账本在内存中计算，不产生 HTML 或 `factor_results`。
全成本回测比 IC 评分昂贵，四折需四次独立搜索；先用小种群配置验证运行耗时。

验证命令：`./.venv/bin/python -m pytest tests/genetic_algorithm -q`。
新增验证覆盖正式回放指标一致性、资金费率缺失拒绝、季度标签截断、
净 Sharpe 排序与门槛、逐折重新训练及先冻结后读取、失败/空仓折不被遗漏。

### 固定基准增量研究与邻近参数检验

`daily_5groups_all_costs.json` 现默认固定三个已通过候选作为基准：
`064185107a8f267e + a37c60cf4492e9f1 + 0006a47b612eaf9b`。
及 `validation_parameter_stability=true`，原 bash 入口自动读取此配置。
基准公式与方向（-1）固定在 `incremental.py`，不从旧测试收益文件加载。
训练只用 2024。默认训练目标为原扣费后 Sharpe 目标减去
`reference_similarity_penalty * max(0, 收益相关性, 同向持仓重合度)`；
设置 `training_reference_objective=portfolio_incremental_sharpe` 时，保留原有单因子
收益、Sharpe、季度稳定性、回撤和覆盖率门槛，并改为按候选加入固定参考组合后的
2024 年扣费后 Sharpe 增量排序。默认值 `similarity_penalty` 保持旧行为不变；
相关性达到 0.8 或持仓重合度达到 0.7 时拒绝候选。基准账本每阶段缓存一次。

2025 保留原全年、季度、成本压力及家族筛选，再要求与基准不过度相似，
且固定组合的扣费后 Sharpe 严格高于基准（默认增量阈值 0）。三个基准按
初始资本等权分别运行，候选加入后四个账户初始各占 25%；不跨账户再平衡，
不调整候选方向或优化权重。组合收益从各自已扣费净值合成，不代表合并持仓
净额后的执行模拟。训练时候选分别与三个基准计算收益相关和持仓重合度。

逐个窗口做 ±20% 扰动（四舍五入、去重、保持正窗口），默认至少 75% 的
变体净收益和 Sharpe 均 > 0。保持原公式及方向，不选择表现最好的变体。
无可变窗口时记录不适用；超出预热预算的变体按失败计入分母，不静默丢弃。
每个变体的 AST、指标及失败原因写入 `validation.json` 的 `parameter_stability`；
基准、组合及增量指标写入 `incremental`。缺失新增证据时拒绝冻结候选。

新功能仅支持固定年份流程；旧滚动流程还需关闭这两个新开关。
2026 不参与上述计算或门槛调整。由于基准是查看过 2026 后选出的，整个流程
仍属于重复研究，新增筛选不能恢复历史测试的独立性，也可能筛出零个候选。
邻近参数每个窗口最多增加两次验证回测；本次代码修改不自动启动完整训练。

### 连续账本稳定性与固定多种子实验

配置 `stability_mode=continuous_leave_best_out` 后，2024 Q1 仅用于冻结方向，
Q2–Q4 使用一条连续的全成本账本评分。2025 也从全年连续账本计算季度收益、
财富利润贡献和集中度。集中度超过配置值只产生适应度惩罚；验证新增硬门槛：
删除利润贡献最大季度的日收益后，剩余净收益和 Sharpe 必须分别超过
`validation_min_remaining_return` 与 `validation_min_remaining_sharpe`。
组合诊断用同一组删除日期比较参考组合与加入候选后的 Sharpe，避免区间错位。

`tmp/run_multi_seed_daily_gp.sh` 默认预先冻结种子 47–51、搜索预算、代码哈希、
2024 数据指纹和历史归档哈希。各种子独立读取同一个历史归档，不串行继承新结果；
全部完成后仅合并各自 `deduplication.accepted`，按 2024 因子值跨种子去重，
最多选 20 个候选统一进行一次 2025 验证。候选来源记录在
`pooled/candidate_sources.json`，实时代数进度记录在各 seed 目录的
`search_progress.json`，汇总状态为 `experiment_progress.json`。

```bash
bash /Users/dmiwu/work/PythonProject/cryptoFactorAnalyze/tmp/run_multi_seed_daily_gp.sh
```

可通过 `GP_SEEDS`、`GP_EXPERIMENT_DIR`、`GP_CONFIG` 和 `GP_ARCHIVE` 覆盖默认值。
同一实验目录允许跳过已完成种子并续跑后续阶段；清单冻结后源码变化会终止合并，
需要新建实验目录。

### 训练期邻近参数稳定性 A/B

配置 `training_parameter_stability=true` 后，每代先按原适应度选择尚未检查的前
`training_parameter_stability_top_k` 个含窗口公式。每个窗口分别做一次约 -20%
和 +20% 的单点扰动，只读取固定 2024 训练阶段，并沿用原公式已经冻结的方向。
变体使用相同全成本账本；中位净收益退化、中位 Sharpe 退化和正收益变体比例不足
共同形成只减不加的适应度惩罚。公式 hash 的结果在整个搜索内缓存，不重复回测。
每代检查公式数和实际新增扰动回测数分别写入 `generations.jsonl` 与进度文件。

`daily_5groups_continuous_multiseed_parameter_stability.json` 是实验组配置；原
`daily_5groups_continuous_multiseed.json` 保持对照组行为。下面的入口固定用相同
两个 seed（默认 52、53）、种群、代数、历史归档和 2025 验证规则依次运行两组：

```bash
bash /Users/dmiwu/work/PythonProject/cryptoFactorAnalyze/tmp/run_parameter_stability_ab.sh
```

两组使用相同种群、代数和尝试上限，但缓存命中和无效公式比例可能不同，因此实际
唯一公式评估数不保证相等。实验组还会额外执行扰动回测；这些调用被单独计数。

### 可选实验：局部变异、行为分区、分层精英与 DSR 诊断

`configs/daily_5groups_behavior_elites.json` 开启下面所有功能；默认配置的开关均为
关闭，保留原算法。该配置沿用原 2025 验证与 2026 报告规则，不自动启动训练。
各开关可单独消融；分层精英必须同时开启训练参数稳定性。

* `structured_mutation`：在原变异概率之内，用 `mutation_weights` 选择窗口、字段、
  剪枝、子树四类变异（默认 35%/25%/15%/25%）。窗口取相邻的合法配置值；字段
  必须同家族且同量纲；剪枝只移除一层同量纲的一元节点，再重新评估，不能视为
  数学等价化简。无合法修改时返回父代，日志记录 attempts/changed，不冒充新公式。
* `semantic_generation`：复用现有 `expression_dimension`，在生成和交叉阶段检查
  类型，禁止任何子表达式为 mixed。`dimensionless_probability=0.75` 是生成目标
  偏好，不保证最终种群恰好占 75%。最多尝试 24 次后回退到合法字段。该约束也会
  排除原量纲系统将输出标为 mixed 的 safe_log/signed_sqrt 等算子，这是实验限制。
* `behavior_diversity`：用 2024 评分账本的换手率、与固定参考因子的最大有符号
  收益相关、最大同侧持仓重叠、市场 beta 划分固定格子。市场代理是前一日已知
  成分的等权开盘到开盘收益；不用未来成分、不填充缺价。无参考时相关与重叠进入
  缺失格子，不当成零。分区边界固定在 `research.BEHAVIOR_BINS`，不能按2025/2026
  调整。保留时优先各格最优者，每格最多 `behavior_cell_capacity=2`，父代先均匀
  抽格子再在格内竞赛。不是完整 MAP-Elites；是有容量上限的行为分区精英实现。
  行为分区开启时替代训练种群的字段家族轮流配额，最终家族筛选仍然生效。
* `layered_elites`：探索池按未扣扰动惩罚的基础分排序，每代至多检查 top_k 个
  尚未检查的合格候选（按行为分区分配名额）。精英池只比较已检查后的分数；
  扣分后不再大于零的个体不能成为精英。无窗口公式记录不适用、零扰动成本。
  每个公式只检查一次，最终仅输出已检查精英。探索保留至少30%的种群名额，
  每代先生成 ceil(population*0.30) 个缓存中不存在的合法随机公式，再生成其余
  子代；小种群至少保留一个精英位置。新结构名额不足时明确报错。早期精英不足
  时探索池补位；分区容量可能使实际保留人数小于 population，但每代评估池仍
  以 population 为目标。旧精英也参与下一代分区竞争。
* `dsr_diagnostics`：只记录诊断，不改适应度、方向、候选门槛或验证规则。
  `search_research.json` 对 `dsr_effective_trials=[1,10,100]` 分别报告条件 DSR。
  用日频 Sharpe、偏度、非超额峰度和所有有账本试验（含拒绝候选）的 Sharpe
  离散度，假设零均值原假设。有效试验次数是外部假设，绝非公式数的替代名字；
  超过可用试验数量的情景标为 unavailable。没有估计真实独立试验数，也没有
  校正完整自适应搜索、收益序列自相关或覆盖率过滤后的存活偏差。因此不能解释
  为未来盈利概率，不能用单次公式统计宣称整个搜索已经消除过拟合。

新增诊断只接受固定 2024 训练阶段。2025 不参与分区、繁殖或 DSR 统计。
`cost_fitness.json` 保留每个公式的 behavior、return_moments 和扰动前后分数；
`search_research.json` 保存最终分区及 DSR 假设。`generations.jsonl` 和进度文件
新增累计公式评估/扰动检查/扰动回测数、已选合格数、精英/探索人数、分区数和
局部变异计数。原 unique_evaluations / parameter_stability_* 字段仍是单代值。
这些新增源码也纳入训练与冻结清单的源码指纹。

验证命令：

```bash
./.venv/bin/python -m pytest tests/genetic_algorithm/test_research_search.py -q
```

已有多种子入口可通过 GP_CONFIG 指向此新配置；应另建实验目录。要判断具体机制
的贡献，分别关闭其余新开关进行单变量对照，并同时报告实际公式数与扰动回测成本。

### 3 日跨状态与资金费分项实验

`configs/daily_5groups_3d_regime_library.json` 是独立实验配置。`hold_days=3`
同时决定 GP 标签、主适应度、参数扰动、2025 验证 replay 和最终 replay 的
执行间隔。先要求 2024 Q2–Q4 的 3 日交易净收益与 Sharpe 为正，再使用含资金费
账本的连续季度稳健分数排序；2025 精英检查重复同样的分账要求。对资金费造成
日收益拖累的日期单独复算含资金费收益，亏损不得超过配置的 10%。

此配置的 `reference_factor=GP_Factor` 会读取
`factor_analyse/factor_mining/GP_Factor/` 中所有成对的 `.py` 与
`.export_manifest.json`，校验公式、冻结方向、封装脚本和运行时哈希。
每代精英及 2025 验证与整个目录比较同一 3 日全成本账本的收益相关性和持仓重合度；
运行产物的 `reference_library.json` 固定参考库清单，验证时若目录变化则拒绝继续。
当前重复门槛为收益相关性 0.6、同向持仓重合度 0.7；若需要更严格的低相关目标，
应在下一次训练前固定新阈值。

只有通过 2024 参数扰动的候选才进入跨状态精英检查。状态采用前一日可见的
市场 20 日波动率、币种 beta 离散度、市场中位流动性；高低分界由 2024 Q2–Q4
中位数固定，2025 沿用，不重新拟合。分别记录六个状态下的 3 日含资金费收益、
多空 beta/波动率/流动性标准化暴露在前后半期的变化。候选需达到配置的状态
正收益比例。Barra 残差仍进入验证报告，但仅是诊断。

本实验明确把 2025 用作精英选择期，所以 `training_candidates.json` 中的 2024
因子值仍是训练数据，但最终分数已经受 2025 筛选影响；不能再将 2025 绩效解释
为未见样本。`search_research.json` 固定记录 2025 数据与资金费指纹，后续验证会
复核。2026 不在启动脚本中读取，须冻结后单独运行最终检验；此前已看过的
2026 因子报告也不能视为完全未见的盲测。

```bash
bash /private/tmp/run_ga_factor_library.sh
```
