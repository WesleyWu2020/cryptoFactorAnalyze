# 首小时动量与 5 分钟输入适配验证

已将 5 分钟 Parquet 输入接入现有日频因子框架。输入可为分钟数据，输出、历史成分筛选、收益标签和成交仍是日频。两个 notebook 已接入示例；原有日频模块无需修改。未修改原始 H5 或 5 分钟数据。

## 日期与公式

按 UTC 定义每天前 1 小时，即北京时间 08:00–09:00。公式是 D 日 `close[00:55] / open[00:00] - 1`，需要首小时完整 12 根 K 线。缺任意一个开盘/收盘观察或遇到质量排除日期则 NaN，不填充。设置为 `data_frequency="5m"`、`intraday_window_minutes=60`、`META.level="daily"`；`warmup_bars` 继续表示日历天数。

输出日期 D 是日频信号标签，值在 D 01:00 才可知。原框架在 D+1 00:00 执行，1 日标签在 D+2 00:00 结束。无需在因子中再次 shift。此报告不代表在 D 01:00 交易；模拟该交易时刻需要另行适配成交价格、标签和资金费时间轴。

BTCUSDT 2024-01-02 独立核对：首小时开盘 44230.3，末根收盘 45179.8，因子 0.021467184260563377；2024-01-03 开盘成交价格 44979.7，2024-01-04 开盘退出价格 42849.5，1 日标签 −0.04735914201295244。实际订单表首个成交日是 2024-01-03。

## 验证与结果

- 真实数据区间：2024-01-02 至 2024-03-31，1 天调仓、5 分组，成本仍为每边 fee=0.0005、slippage=0.001。
- 回测 `status=complete`；90 日 × 每日 50 个有效成分，共 4500 个有效值，eligible 4500、missing 0。
- 直接读原始 Parquet 独立重算全部 4500 个值，`max_abs_diff=0`，首小时均有完整 12 根观察。
- 无非成分有效因子值；成分生效日期、未来才知道的成员和缺失小时有专门测试。
- 因子静态检查未发现负向 shift、居中 rolling、bfill/backfill 或 forward merge_asof。动态 cutoff 为 2024-02-15 和 2024-03-30；前缀 NaN 掩码一致，`max_abs_diff=0`。
- `tests/factor_common`：382 passed；212 条 NumPy 常量序列相关性警告，未影响测试通过。新增的 12 项测试覆盖 5m 模板、UTC 边界、未完成 K 线、缺失小时、异常日期、成分日期、cutoff、缓存数据变更、新文件源保护及非法设置。
- 两个 notebook 在 2024-02-01 至 2024-02-15 全部单元格执行成功，并保存独立的执行版 notebook。
- H5 SHA256 与下载前相同：`49301cfb48795f2b207144770bec1e1f460f7e541cdb0d5785dee3160fe827b9`。
- Q1 示例 RankIC=0.0060094，交易成本后总收益 −16.94%。本次是兼容性验证，未作完整 IS/OOS alpha 接受判断。39 个现有重叠缓存的相关性仅为诊断，未重算全库，不能认证完整相关性门控。

## 执行命令

```bash
./.venv/bin/python -m pytest tests/factor_common -q
./.venv/bin/python -m py_compile factor_common/data_provider.py factor_common/value_engine.py factor_common/loader.py factor_common/manager.py factor_analyse/main.py factor_analyse/factor_mining/First_Hour_Momentum_Factor.py tests/factor_common/test_intraday.py
git diff --check
./.venv/bin/python factor_analyse/main.py factor_analyse/factor_mining/First_Hour_Momentum_Factor.py 1 --groups 5 --start 2024-01-02 --end 2024-03-31
```

Notebook 使用现有 `nbclient.NotebookClient` 顺序执行，kernel 为 venv 下的 `python3`，注入 `FACTOR_COMMON_START=2024-02-01`、`FACTOR_COMMON_END=2024-02-15`，两个 notebook 的输出目录相互独立。日志为 `logs/first_hour_momentum_notebooks.log`；其他验证日志为 `logs/first_hour_momentum_tests.log`、`logs/first_hour_momentum_cli.log` 和 `logs/first_hour_momentum_alignment.log`。

## 核心输出

- 报告：`reports/First_Hour_Momentum_Factor_1d_3ae519775e9181be.html`
- 值与元数据：`data/factor_results/first_hour_momentum_factor.parquet`、`data/factor_results/first_hour_momentum_factor.meta.json`
- 评估与订单/账本：`data/factor_results/first_hour_momentum_factor.evaluation.json` 及同前缀表文件。
- 独立核对记录：`outputs/first_hour_momentum_compatibility/verification.json`
- 执行后的 notebook：`outputs/first_hour_momentum_compatibility/factor_common_usage.executed.ipynb`、`outputs/first_hour_momentum_compatibility/factor_common_template_usage.executed.ipynb`

## 本次变更文件

| 文件 | 作用 |
| --- | --- |
| `factor_common/data_provider.py` | 5 分钟批量读入、UTC 网格、异常日期屏蔽、源文件/目录保护 |
| `factor_common/loader.py` | 输入频率和窗口设置验证、5m 输入模板创建 |
| `factor_common/value_engine.py` | 5m 上下文、日频输出和历史成分校验 |
| `factor_common/manager.py` | intraday_dir、输入哈希、缓存与 cutoff 使用同一数据源 |
| `factor_common/templates/regular_daily_from_5m.py.tmpl` | 5m 输入、日频首小时动量模板 |
| `factor_analyse/factor_mining/First_Hour_Momentum_Factor.py` | 按模板创建的固定首小时动量示例与诊断便签 |
| `factor_analyse/main.py` | 可选 --intraday-dir |
| `factor_analyse/factor_common_usage.ipynb` | 保留原示例，新增 5m 输入演示和日期说明 |
| `factor_analyse/factor_common_template_usage.ipynb` | 默认首小时示例、模板创建与执行、保留自动重载保护 |
| `tests/factor_common/test_intraday.py` | 日期、质量、cutoff、缓存及契约测试 |
| `tests/factor_common/test_manager.py` | 既有 provider spy 转发新增构造参数 |
| `docs/factor_common.md` | 输入频率、日频执行及日期契约 |
| `docs/first_hour_momentum_compatibility.md` | 本验证记录 |
| `docs/superpowers/specs/2026-10-04-first-hour-momentum-design.md` | 设计范围 |
| `docs/superpowers/plans/2026-10-04-first-hour-momentum.md` | 实施与验证清单 |
| `outputs/factor_mine_semantic_log.jsonl` | 追加一条 DIAGNOSTIC_ONLY 记录，保留此前记录 |

工作区原有的 `factor_common/backtest.py` 和其他研究改动未在本任务修改；未提交 Git、未添加依赖。
