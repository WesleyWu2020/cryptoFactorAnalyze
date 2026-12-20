# Crypto DFQ

东方证券《DFQ 强化学习因子组合挖掘系统——因子选股系列之九十五》核心算法的本地 Crypto 复现。实现带类型的 RPN、共享 Transformer 的 Maskable PPO、按实算组合 Pearson IC 给奖励的增量因子池、逐种子检查点选择、等权合成、同预算随机对照及 factor_common 回测。股票与 Crypto 的公式、数据和评估差异见 [SPEC.md](SPEC.md)，本机预算与日期见 [RUN_PLAN.md](RUN_PLAN.md)，本轮实测见 [RESULTS.md](RESULTS.md)。

## 安装与验证

从仓库根目录运行，沿用项目虚拟环境和本地日频 HDF5。

```bash
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip install -r Reinforcement_Learning/requirements.txt
OPENBLAS_NUM_THREADS=1 ./.venv/bin/python -m pytest -q Reinforcement_Learning/tests tests/factor_common/test_future_leak.py tests/factor_common/test_funding.py
./.venv/bin/python -m compileall -q Reinforcement_Learning
mkdir -p Reinforcement_Learning/runs
OPENBLAS_NUM_THREADS=1 ./.venv/bin/python -m Reinforcement_Learning.benchmark --out Reinforcement_Learning/runs/local_benchmark_recheck.json
```

## 训练、冻结与评估

`train` 要求新的运行目录。以下命令使用新目录，已交付的运行见 `Reinforcement_Learning/runs/crypto_cpu_5x4096`。程序在候选生成结束后读取验证窗口来选择检查点。测试段在冻结后打开。论文参考配置可将 `--config` 改为 `Reinforcement_Learning/configs/paper_reference.json`，计算量见运行计划。

```bash
export OPENBLAS_NUM_THREADS=1
DFQ_RUN=Reinforcement_Learning/runs/crypto_cpu_reproduction
./.venv/bin/python -m Reinforcement_Learning.runner train --config Reinforcement_Learning/configs/crypto_cpu_5x4096.json --run "$DFQ_RUN"
./.venv/bin/python -m Reinforcement_Learning.runner export --run "$DFQ_RUN"
./.venv/bin/python -m Reinforcement_Learning.runner snapshot --run "$DFQ_RUN"
DFQ_H5="$DFQ_RUN/market_snapshot.h5"
./.venv/bin/python -m Reinforcement_Learning.runner evaluate --run "$DFQ_RUN" --data "$DFQ_H5"
./.venv/bin/python -m Reinforcement_Learning.runner cutoff --run "$DFQ_RUN" --data "$DFQ_H5"
./.venv/bin/python -m Reinforcement_Learning.runner replay --run "$DFQ_RUN" --data "$DFQ_H5"
./.venv/bin/python -m Reinforcement_Learning.runner loader-replay --run "$DFQ_RUN" --data "$DFQ_H5"
```

缺省行情路径是 `data/crypto_quant.h5`。正式训练读取本地更新库的历史范围，冻结后 `snapshot` 复制四张历史表并保存校验。回放从冻结 AST 与权重重算全部组合、IC 和成本账本，并检查配置、词表、实现及输入的指纹。再次回放已交付运行时可用 `--out "$DFQ_RUN/replay_check"` 指定新输出目录。

`export/crypto_dfq_frozen.py` 是常规因子模块。它通过 `context_eligible=True` 获取框架的历史池与质量过滤，再计算日频值。可直接传给 `FactorManager.evaluate`，用 `as_of="2025-12-31"`、`rebalance_days=3`、`n_groups=5` 及明确的信号区间复算。期末成熟日 2025-12-31 对应最晚信号日 2025-12-27。常规入口使用同一持有期的原始收益计算 IC。

## 公式与产物

特征包括 OHLC、币本位数量 `volume`、USDT 成交额、成交笔数、主动买入成交额、日资金费均值，以及 `ret1`、`amihud`、相对成交额对数、高低价差比例和主动买入成交额占比。词表记录各动作 ID 和运算元签名。窗口重复十次，规范化 RPN 保留相同窗口含义。`BEG close volume 10 TsMean 20 TsCorr Rank SEP` 对应 `Rank(TsCorr(close, TsMean(volume, 10), 20))`。

- 一元截面 `Abs`、`Neg`、`Log`、`Rank`、`CsZ`。
- 二元截面 `Add`、`Sub`、`Mul`、`Div`。
- 四元截面 `VwapReversal`。
- 一元带窗口 `Lag`、`Delta`、`TsPct`、`TsMean`、`TsStd`、`TsMin`、`TsMax`、`TsSum`。
- 二元带窗口 `TsCorr`。

| 文件 | 内容 |
| --- | --- |
| `config.json`、`vocabulary.json`、`provenance.json` | 展开后的配置、词表、源码与输入指纹、环境版本 |
| `initial_pool.json`、`frozen.json` | 人工公式的冻结尝试、三个比较对象、验证选点、最终 AST 与权重 |
| `dfq_<seed>/`、`random_<seed>/` | 候选 JSONL、检查点因子池与两两 Pearson、DFQ 的 SB3 checkpoint |
| `export/formulas.json`、`export/crypto_dfq_frozen.py` | 可读公式和权重、标准 loader 因子 |
| `evaluation/metrics.json`、`evaluation/ledgers/` | IC、RankIC 和成本指标、每日账本与有效币数 |
| `cutoff.json`、`loader_replay/receipt.json`、`replay/metrics.json` | 防前视证据和新进程复算收据 |

`candidates.jsonl` 中的 `single_train_pearson_ic` 是候选单因子训练 IC，`combination_train_pearson_ic` 是实算组合训练 IC，`delta_combination_train_pearson_ic` 是组合 IC 的变化，`reward` 是传给策略的奖励。相关性或语法拒绝的奖励为 0，长度边界不完整时为 −1。RankIC 随冻结评估逐日计算。

## 2026 四段历史实验（独立运行）

`runs/dfq_2026_four_stage` 是一次只改变研究日历的独立实验：训练 2024、验证 2025 全年选点、测试一 2026 H1、测试二 2026-07-01 至 12-01。它复用本目录的 `grammar`/`pool`/`ppo`/`market`/`runner` 与 factor_common 回测链路，新增代码在 `dfq_2026/`（日历、冻结、评估、审计、配对推断与报告），不改动 v1 的 `.py`，因此 `runs/crypto_cpu_5x4096` 的复算指纹保持不变。

```bash
export OPENBLAS_NUM_THREADS=1
RUN=Reinforcement_Learning/runs/dfq_2026_four_stage
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 plan --config Reinforcement_Learning/dfq_2026/configs/four_stage_2026.json --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 precheck --config Reinforcement_Learning/dfq_2026/configs/four_stage_2026.json --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 train --config Reinforcement_Learning/dfq_2026/configs/four_stage_2026.json --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 snapshot --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 evaluate --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 audit --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 replay --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 checkpoints --run $RUN
./.venv/bin/python -m Reinforcement_Learning.dfq_2026 report --run $RUN
```

预登记、授权与结论见该目录的 `PLAN.md`、`AUTHORIZATION.md`、`RESULTS.md`；两段测试在 `frozen.json` 中一次登记，冻结后才打开，并以新进程回放核对。

### 严格开盘与账户状态

常规 `runner evaluate`、`dfq_2026 evaluate` 和正式四段 evaluator 均使用严格开盘，并在各自输出目录生成 `RESULTS.md`。首页列明账户完成状态、最后记账日和全成本收益。直接用 `FactorManager.evaluate` 加载既有冻结模块时，在 `params` 中显式传 `strict_execution_prices=True`。其他因子调用保留默认行为。

正式四段归档可仅复核 2024 训练段及 2025 验证段，使用独立输出目录：

```bash
OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 ./.venv/bin/python -m Reinforcement_Learning.dfq_2026.strict_run.evaluation replay --run Reinforcement_Learning/runs/dfq_2024_train_2026_heldout --stage train --stage validation --out Reinforcement_Learning/research/execution_price_audit/recheck
```

历史勘误、FTMUSDT 中止和对照差见 [严格执行修复报告](research/execution_price_audit/RESULTS.md)。
