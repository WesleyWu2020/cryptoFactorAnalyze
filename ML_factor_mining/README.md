# Quarterly ML factor mining

This package runs quarterly, model-level out-of-sample factor experiments. A
run first validates the requested optional model backends, copies the HDF5
market store and factor catalog into an immutable `inputs/` snapshot, and
records package versions, source hashes, and the Git revision in
`manifest.json`. Every quarter then performs fit-only feature admission,
candidate selection, refit, and daily inference.

## Run

From the repository root:

```bash
./.venv/bin/python -m ML_factor_mining.cli run \
  --config ML_factor_mining/configs/default.json \
  --factor-dir data/factor_results \
  --h5 data/crypto_quant.h5 \
  --output outputs/ml_runs/$(date +%Y%m%d_%H%M%S)
```

`--evidence-end YYYY-MM-DD` can be supplied to run only through an evidence
cutoff. Use `--no-evaluate` when only model and prediction artifacts are
needed. A successful run has `state.json` with `status: "complete"`; a failed
run retains the directory, writes `state.json` with the exception and
traceback, and writes `failed_candidates.json` when candidate diagnostics are
available.

## Verify

```bash
./.venv/bin/python -m ML_factor_mining.cli verify outputs/ml_runs/<run>
```

Verification checks immutable input and code-provenance hashes, scans the
provenance sources for prohibited future-data operations, and performs a
fresh cutoff replay. Cutoff replay calls the training pipeline again at each
cutoff; it never slices a full-run prediction table. A replay is accepted only
when its prefix keys and factor values match the full run within the reported
absolute tolerance. The complete result is saved as `verification.json`.

## Input catalog

Each factor requires a `<factor_id>.parquet` table and a matching
`<factor_id>.meta.json` sidecar. The sidecar must declare
`source_type: "module"` and `settings.universe: "historical_top50"`. Parquet
tables use the canonical `date`, `instrument`, and `factor` columns.

The model candidates are deterministic. Validation uses signed cross-sectional
RankIC and certified net Sharpe, then the winning candidate is refit on all
available pre-retrain observations. Future labels are evaluation-only and are
never admitted to feature construction, ranking, or inference.

## Paired selection against the frozen portfolio baseline

The offline comparison reuses the seven-factor portfolio's hashed panel,
common intersection universe, daily five-group construction, 50% gross
exposure, and existing limits/cost accounting. Each quarter trains the same
six LightGBM regression candidates once. One selector uses signed validation
RankIC; the other uses validation all-costs portfolio Sharpe. Both use the
same RMSE early stopping and rank-return target. This changes model selection,
not the training loss.

```bash
./.venv/bin/python -m ML_factor_mining.comparison \
  --source reports/portfolio/quarterly_sharpe_oos_20260701_20261002 \
  --output reports/portfolio/<fresh-ml-comparison>
```

Use a fresh output directory. Register the research plan before running;
the fixed experiment is documented in
`reports/portfolio/ml_rankic_sharpe_20261003/PLAN.md`. Artifacts include all
candidates, fitted models, predictions, continuous cost ledgers, metrics,
HTML/Markdown reports, and a fresh real-quarter cutoff retraining audit.
The original equal-weight and Expanding ledgers must reproduce exactly.

The frozen panel remains usable when the raw HDF5 has been removed; its
historical raw-factor audit is then recorded as prior evidence rather than
claimed as a new raw-factor recomputation. New ML preprocessing, candidate
selection/refitting, and prediction/target prefixes are independently replayed.
The historical factor shortlist and already-inspected 2026 results make this
a development diagnostic, not an untouched strategy test.

## Seven versus the existing factor directory

The fixed 2×2 breadth comparison keeps the original seven-factor pool,
rank-return labels, six candidates and execution costs. Both the seven and
extended inputs are evaluated under RankIC and net-Sharpe selection. Extended
features enter only when their quarterly fit coverage is at least 90% and
they are nonconstant; extra missing values do not shrink the coin pool.

```bash
./.venv/bin/python -m ML_factor_mining.breadth_comparison \
  --reuse-seven \
  --output reports/portfolio/ml_feature_breadth_20261003
```

This command requires a preregistered `PLAN.md` and `catalog.json` in a fresh
run directory; the documented run freezes 67 loader-compatible formulas
recursively from `factor_analyse/factor_mining`, excluding its two utilities.
`breadth_inputs.discover_sources` builds this catalog. When raw HDF5 is absent,
the runner recovers Binance daily candles into the run's `inputs/market` and
requires exact agreement with frozen baseline opens. Frozen contemporaneous
quality supplies member availability. Missing pre-2024 eligibility is bridged
only by source/settings-matched caches with prior cutoff evidence and verified
overlap; otherwise the early extra feature remains missing. These limits are
recorded in `inputs/feature_receipts.json`.

Outputs include per-quarter feature admission and model gain/split importance,
all candidate models/predictions, continuous accounts, metrics and reports.
The old seven-feature ML results must reproduce exactly. Raw-input cutoff
recomputation of additional formulas and fresh quarter-level retraining audit
the expanded pipeline. This is a retrospective development diagnostic.
`--reuse-seven` reuses the immutable prior ML control after rechecking its
causal preparation receipts, predictions/candidates and recomputed accounts;
omit it to retrain the same seven-feature control as well.

## Model complexity, training and normalization comparison

`model_comparison` reuses the audited breadth experiment and changes only the
model. Its preregistered bank tests greater tree capacity, lower learning rate
with longer training, stronger regularization, daily RankIC stopping, Ridge,
and same-date winsorized Zscores against the original rank-normalized model.
Each family has both RankIC and all-cost Sharpe candidate selectors. No direct
Sharpe loss is trained. The original expanded model is retrained and must match
its candidates, predictions and ledger. Features, pool, costs and risk stay fixed.

```bash
./.venv/bin/python -m ML_factor_mining.model_comparison \
  --output reports/portfolio/ml_model_optimization_20261003
```

Register `PLAN.md` in a fresh directory before running. The two selectors each
choose a model family from an isolated 2025 account before 2026 training starts.
Outputs include train/validation RMSE, RankIC and R2, learning histories, two
IS-only forced-long-training probes, all arms' accounts, immutable model files,
and fresh physically truncated preprocessing/model replays. The parent raw
factor audit is reused and identified explicitly. This remains a development
diagnostic because the historical catalog and 2026 period have been inspected.

## Fit-only screening and nested chronological selection

`robust_comparison` compares the original expanded control, screening plus a
compact Ridge/shallow-tree bank, separate temporal early-stopping/scoring
windows, and both changes together. Every inner fitting interval independently
screens mature-label IC stability, daily rank redundancy and residual increment.
Final subsets are recomputed using mature outer training labels. The primary
combined net-Sharpe arm is fixed before execution; RankIC variants are secondary.

```bash
./.venv/bin/python -m ML_factor_mining.robust_comparison \
  --output reports/portfolio/ml_robust_selection_20261003
```

A fresh directory with preregistered `PLAN.md` is required. Three consecutive
2-month scoring windows each follow a separate 45-day stopping window;
label exits are purged and all coins on a date stay in the same partition.
Selection rewards average performance, penalizes variability and poor windows,
and prefers simpler models in near ties. The single-window complexity control
retains legacy shared stopping/scoring to isolate the validation change.
All candidates and screening decisions are preserved, including unstable cases.
Two physically truncated quarter retraining audits compare screens, choices,
predictions and targets; eight prior controls must have exact ledger matches.
No production settings or factor formulas are changed. The already-observed
2026 sample is development evidence, not a pristine final strategy test.

For independent saved-quarter verification, preserve the launching source as
`runner_source.py` in the run directory (copy it after registration and before
training), then run `python -m ML_factor_mining.robust_audit --output <run>`.
This auditor checks the snapshot hash and numerical-function AST identity,
rebuilds both cutoff quarters, compares ranks/targets within prediction
floating tolerance, reloads every winner and recomputes all control scenarios.
It supports recovery from an audit-only metadata failure without replacing
immutable trained quarter artifacts. Numerical training changes are rejected.
# 收益幅度标签与交易层对照

`target_execution_comparison.py` 复用 `ml_robust_selection_20261003` 的历史特征名单，
用同一 Ridge bank 对比 rank/raw 收益标签及 1/3/5 日期限。收益幅度目标只在
拟合样本估计 1%/99% 裁剪界限；前45日未见预测用于收益单位校准，随后才评分。
季度选模使用三个已经结束的净夏普窗口，交易层门控/成本缓冲预先固定。
NaN 目标行表示不下单、保留实际数量，零行表示次日开盘平仓；h 日调仓与
跳过调仓期间的实际敞口会漂移，因此目标限额不代表持续持仓限额。

四组主对照为 `original / target / execution / combined`，另有固定期限、
排名标签选择期限及原 Expanding 控制。2026已反复查看，结果属于开发诊断。
所有费用按原账户口径，不能调低；无交易账户的 Sharpe 是 null，不能写成 0。

```bash
# 全新目录先放 PLAN.md；已有实验目录不覆盖
./.venv/bin/python -m ML_factor_mining.target_execution_comparison --output reports/portfolio/<fresh_run>
# 审计已保存模型/完整账户，物理截断新拟合，不替换原生模型
./.venv/bin/python -m ML_factor_mining.target_execution_audit --output reports/portfolio/<run>
./.venv/bin/python -m ML_factor_mining.target_execution_analysis --output reports/portfolio/<run>
./.venv/bin/python -m pytest -q tests/ml_factor_mining/test_target_execution_comparison.py
```

`runner_source.py` 保存训练版本，独立审计禁止训练/校准/选择/执行逻辑变化；
只容许审计函数的机械比较修复并明确记录源码哈希。截断矩阵与完整矩阵
按固定市场列对齐，截止日之后才入池的币保持 NaN，不能填出历史持仓。
# Quarterly rolling versus expanding comparison

`rolling_comparison.py` compares 12-calendar-month and expanding Ridge training
with identical quarterly dates, one-day fit-only feature screening, six return
candidates, three historical scoring windows, calibration and trading rules.
Each inner fit/refit has its own rolling lower bound. Both plain and gated
execution are retained to distinguish prediction changes from abstention.
The expanding paths and all three cost ledgers must reproduce the previous
target/execution experiment. The already researched 2026 period is diagnostic.

Write `PLAN.md` in a fresh output directory before running:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./.venv/bin/python scripts/run_ml_rolling_comparison.py \
  --output reports/portfolio/ml_rolling_expanding_20261004
```

The launcher restores hash-matched historical `factor_common` sources into
`<output>/runtime/`, leaving the live checkout untouched. `runtime.json` records
the Git source revisions, live hashes and active runtime hashes. Input cache
fingerprint checks remain enabled. Use `--audit-only` with the same command to
retrain both modes at two physical cutoffs and reload all 96 native models.
Outputs include features/windows, candidate evidence, continuous cost ledgers,
actual exposure, reconciled cash attribution, audit and a self-contained report.

If live `portfolio` sources change while a run is training, its source guard
stops completion. Preserve the saved models/accounts and recover the exact
launching source bytes into a separate audit runtime:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./.venv/bin/python scripts/audit_ml_rolling_comparison.py \
  --output reports/portfolio/ml_rolling_expanding_20261004
```

This verifies active imported modules against launching hashes, reruns both
cutoff fits and records `source_recovery.json`; it does not accept new training
algorithms or overwrite the live checkout. The initial interruption stays in
`run.log`.
