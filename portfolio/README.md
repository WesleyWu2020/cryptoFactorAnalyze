# Portfolio Research

## Incremental selection and short-side risk controls

```bash
./.venv/bin/python -m portfolio.main_improvement --workers 4
```

固定实验登记在 `reports/portfolio/incremental_risk_20261003/PLAN.md`，默认复用
`quarterly_sharpe_oos_20260701_20261002` 的冻结输入及校验后的因子面板。
8 个方案对照增量筛选、空头风险约束、同敞口缩放、5/10 分组、纯训练最大夏普
和等权收缩/季度稳定性配权。训练从 2024 年开始，季度更新，连续交易
2025-01-01～2026-10-02；筛选最多移除一个因子，保持原七因子的共同币池。
风险规则只用已知日线，在次日开盘执行，不模拟跳涨发生前的止损。
阈值和搜索预算事先登记，测试结果不会自动改写生产配置。

输出 `report.html`、分期间 `metrics.csv`、归因和集中度、全部季度候选/权重、
截止审计和三种成本场景账本。训练检查点自动恢复，但须匹配计划、代码和输入哈希。
2026 年已被研究查看，所有比较标记 `DEVELOPMENT_DIAGNOSTIC`，不认证严格策略 OOS。

```bash
./.venv/bin/python -m pytest tests/test_portfolio_improvement.py tests/test_portfolio_walkforward.py -q
```

## Quarterly composite-weight comparison

```bash
./.venv/bin/python -m portfolio.main_walkforward \
  --train-start 2024-01-01 --test-start 2025-01-01 --test-end 2026-06-30 \
  --candidates 16 --workers 4 \
  --run-dir reports/portfolio/quarterly_sharpe_20261003_v1
```

这是独立离线研究入口，不发布信号。默认读取
`daily_pipeline/configs/portfolio_composite_daily1.json` 的 7 因子日频合成策略，
比较等权、季度 expanding、季度最近 12 个月 rolling。保持公式、方向、币池、
分组、配置中的调仓周期及风控限制一致；优化综合评分分组选币后的完整策略净夏普，
不把单因子收益线性加权当作合成策略收益。

每季度固定搜索 16 组权重，包含等权和上季度权重，固定随机种子；
权重在 1%～30% 之间、合计为 1。该结果是有限候选中的最优，
不保证全局最优。训练账本不完整、有效天数少于 180 或夏普不可定义时，
候选不进入选择；全部候选不合格则明确记录回退等权。
不因测试期结果调整搜索预算、约束或训练窗口。

执行季度 D 的权重写到 D-1 信号；账本日包含当日全天资金费，
因此训练账本最多到 D-2，训练信号到 D-4，预留两个已知边界完成训练账户清仓。
例如 2025-01-01 生效的权重：训练从 2024-01-01 开始，账本至
2024-12-30，最后训练信号为 2024-12-28。训练账户的初始和终止成本
均进入候选评分。测试账户从 2025-01-01 连续运行，季度边界不重置净值或持仓。
测试末日在 `test_end` open 清仓并扣终止成本；最后一天不再开新仓。

成本默认沿用共享 perp profile：单边手续费 5bps、滑点 10bps，
按原始资金费事件结算，严格检查覆盖；365 天年化、零无风险利率。
`--fee-rate`、`--slippage`、`--rolling-months`、`--seed`、
`--min-weight`、`--max-weight`、`--min-training-days` 可在实验开始前固定。

可通过 `--strategy-config` 使用其他固定因子集合及调仓周期。23 因子的三日持仓、
10 分组研究示例与冻结规则见 `docs/superpowers/plans/2026-10-04-factor23-combination.md`。
季度 walk-forward 组合对每个币、每个信号日仅合成有值因子，并将其权重重新归一至 1；
不沿用旧值或给缺失因子打零分。可用复合分数的币少于 `min_valid_instruments` 时空仓。
季度权重在前一日信号上启用，实际交易等到固定 anchor 日历的下一次调仓；
测试期末另行清仓，最后一段持仓可能短于完整调仓周期。
`min_training_days` 同时约束账本天数和有效**日信号**天数，不代表独立交易次数。
因子值阶段按同一 as-of 缓存 K 线质量标记，避免重复做无关的资金费尾部核对；
正式交易账本仍通过原 provider 在准确区间核对完整资金费覆盖。

运行复制 H5 为独立输入快照，保存代码 SHA-256、配置 SHA-256、H5 SHA-256、
环境版本及 Parquet 输入校验。结果保存在运行目录：

- `report.html`：交互净值、完整期间指标、季度指标和季度权重。
- `metrics.json`、`quarter_metrics.csv`、`quarter_weights.csv`、`net_equity.csv`。
- `equal/`、`expanding/`、`rolling/`：权重、目标持仓、风险诊断，
  以及 gross/trading_net/all_costs 三种情景的账本、订单、持仓和资金费。
- `fit_*.json`：每次训练的全部候选、评分、选择与回退原因。
- `experiment.json`、`manifest.json`、`audit.json`：来源、状态及 cutoff 审计。

默认在 2026-04-15 截断重新读取数据、计算因子并重放净账本，
核对已发生的全部训练输入；第一季度所有候选另行重新评分并核对选择。
可重复传 `--audit-cutoff YYYY-MM-DD` 指定其他测试期内日期。
使用自定义测试区间时，应同时提供区间内审计日期。
截断重放保留缺少尾部清仓数据的状态，不人为提前平仓以通过检查。
`--resume` 配合相同 `--run-dir`、参数和代码可复用校验通过的输入及训练检查点。

因子集合和方向是在当前时点固定的回溯输入；本实验不认证它们在 2025 年前
就已确定。`strict_strategy_oos` 始终为 false；季度配权无泄漏不等于整个
因子挖掘和筛选过程无选择偏差。

最小验证：

```bash
./.venv/bin/python -m pytest tests/test_portfolio_walkforward.py tests/factor_common -q
./.venv/bin/python -m py_compile portfolio/walkforward.py portfolio/walkforward_data.py \
  portfolio/main_walkforward.py factor_common/backtest.py
```

日频固定组合的新入口是 `./.venv/bin/python -m portfolio.main_fixed`。
它按明确模块路径加载因子，合并各成员的方向多空目标，使用共享严格账本。
仅支持永续多空研究；不接实盘下单，也不模拟保证金和强平。
`freeze`、`run`、`audit` 均应在新 Python 进程执行；修改代码后不能沿用 notebook
已缓存的旧模块来宣称运行了新代码，必须重启解释器并重新冻结。

流程为 `freeze` → `run` → `audit`。`freeze` 记录代码版本和固定资本权重，
不执行因子选择；任何代码变化都需要生成新配置，旧配置不会被覆盖。
所有成员使用同一日频调仓日历，信号日 t 的目标在 t+1 open 基准执行。
缺失成员不沿用过期信号，也不把其预算重新分配给其他成员。

结果写入 `reports/portfolio/<run_id>/`。检查 `manifest.json` 的运行状态、
`metrics.json` 的各情景状态、订单/资金费/风险诊断，再查看 HTML。
`artifact_complete.json` 仅表示落盘完成；cutoff 审计以独立 audit JSON 为凭证，
必须核对其中 `configuration`、`code_hashes`、`source_stat` 与运行 manifest 一致。

固定组合结果中的 `artifact_complete` 表示文件集已经写完，`strategy_certified`
始终表示尚未通过实盘策略认证；两者不是同一个状态。研究账本不连接交易所 API，
也不模拟保证金、强平、最小订单、数量精度或盘口冲击。

最小流程示例（只生成配置，不自动运行大型 H5 回测）：

```bash
./.venv/bin/python -m portfolio.main_fixed freeze \
  --h5 data/crypto_quant.h5 --factor path/to/factor.py --allocation 1 \
  --start 2024-01-01 --end 2024-01-31 --as-of 2024-02-02 \
  --output reports/portfolio/frozen.json
./.venv/bin/python -m portfolio.main_fixed run \
  --config reports/portfolio/frozen.json --output-root reports/portfolio
./.venv/bin/python -m portfolio.main_fixed audit \
  --config reports/portfolio/frozen.json --cutoff 2024-01-15 \
  --output reports/portfolio/audit.json
```

旧 `main.py`、`main_hedged.py`、`main_pathB.py` 仅用于 legacy research 历史复现。
它们与新入口具有不同的持仓、计费、时间和异常数据规则，结果不可直接拼接。
旧测试通过不代表可用于实盘；旧入口不属于新固定组合的验收范围。

## Legacy research

Multi-factor portfolio construction, backtesting, and reporting for Crypto assets.

## Overview

This layer sits on top of `factor_analyse/` and provides:
- **Factor loading & alignment** across multiple factor CSVs
- **Cross-sectional normalization** (winsorize → rank → z-score)
- **Symmetric orthogonalization** (optional, removes factor correlations)
- **IC/IC_IR weighting** (rolling, double-lag cutoff, no future leak)
- **Top-N equal-weight portfolio** construction
- **Drift-adjusted backtester** with transaction costs
- **HTML report** with equity curve and performance metrics

## Directory Structure

```
portfolio/
├── factor_pool/       # Load, align, label factors
│   ├── loader.py
│   ├── aligner.py
│   └── label_builder.py
├── combiner/          # Normalize, orthogonalize, weight, synthesize
│   ├── normalizer.py
│   ├── orthogonalizer.py
│   ├── ic_ir_weighter.py
│   └── synthesizer.py
├── portfolio_builder/ # Universe + Top-N selection
│   ├── constraints.py
│   ├── universe.py
│   └── topn_equal.py
├── backtester/        # Fees, metrics, engine
│   ├── fees.py
│   ├── metrics.py
│   └── engine.py
├── reporter/          # HTML report
│   └── html_renderer.py
├── config.py          # PortfolioConfig dataclass
├── pipeline.py        # End-to-end pipeline
└── main.py            # CLI entry point
```

## Quick Start

```bash
# Step 1: Generate factor data (run existing factor scripts)
./.venv/bin/python factor_analyse/factor_mining/momentum_factor.py

# Step 2: Run portfolio pipeline
./.venv/bin/python portfolio/main.py \
  --factors momentum=data/factor_data/momentum.csv \
             reversal=data/factor_data/reversal.csv \
  --kline data/kline_data/kline_data_1d.csv \
  --universe data/binance_coingecko_top100_marketcap_historical.csv \
  --top-n 10 \
  --ic-window 20 \
  --output portfolio/output/report.html
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `top_n` | 10 | Number of top instruments to hold |
| `ic_window` | 20 | Rolling IC window (days) |
| `label_period` | 1 | Forward return period (days) |
| `fee_rate` | 0.001 | One-way transaction fee (10bps) |
| `winsorize_pct` | (0.01, 0.99) | Winsorize bounds |
| `orthogonalize` | True | Enable symmetric orthogonalization |
| `output_dir` | portfolio/output | Default report output directory |

## Pipeline

```
Factor CSVs → load_many() → align_factors()
                                    ↓
kline CSV → build_future_ret()  normalize_cross_section()
                    ↓                   ↓
            [orthogonalize()]    compute_ic_ir_weights()
                                        ↓
universe CSV → build_universe() → synthesize() → build_topn_weights()
                                                        ↓
                                              run_backtest() → render_html()
```

## Future Leakage Policy

All components are verified no-leak by `tests/test_portfolio_cutoff_antileak.py`.
IC/IR weights use strict double-lag cutoff: window ends at `t-1`, never `t`.
