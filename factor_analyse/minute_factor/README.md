# minute_factor — 基于本地 5 分钟数据的因子

本目录因子由 `reference/unsubmit/` 的 1 分钟线因子批量改造而来，统一使用本地
5m 数据库（`data/crypto_quant_5m/`，Binance USD-M 永续），输出日频信号，走
`factor_common` 的 `data_frequency="5m"` 通道（5m 宽表输入、日频宽表输出、
框架 D+1 开盘执行）。改造规则如下，新因子必须逐条遵守。

## 模块契约（loader 强制）

- 文件名 == `META.factor_name`（安全标识符）；`TYPE = "regular"`。
- `META` 五键：`factor_name/author/level/category/description`，`level="daily"`。
- `SETTING` 六键：`data_needed / universe="historical_top50" / warmup_bars(自然日)
  / preprocessing("none"|"mad_rank") / params / factor_direction(±1)`，
  另加 `"data_frequency": "5m"`。`params` 值必须不可变（用 tuple 不用 list）。
- `calc_factor(data_ctx) -> pd.DataFrame`：**日频宽表**，index = 完整日历来日
  （UTC-naive 午夜，含 warmup 前缀，不得跳日），columns 与 ctx 完全一致
  （不增不减不换序）。NaN 表示无值；不得自己做宇宙掩码（引擎后置处理）。
- 模块 import 必须无副作用；文件必须完全自包含（不得 import 其他因子或
  本目录共享模块）。

## 字段映射（对齐本地数据库）

| 原字段（外部库） | 本地 5m 字段 | 说明 |
|---|---|---|
| open/high/low/close/volume | 同名 | 直接用 |
| quote_volume | 同名 | 直接用 |
| turnover | `quote_volume` | 原库 turnover 即 USDT 成交额 |
| dollar_volume | `quote_volume` | 同为美元成交额口径 |
| trade_count / taker_buy_quote_volume | 同名 | 直接用 |
| funding | `funding` | 日频 funding_rate_mean，框架自动广播到 5m 网格（日 D 的 bar 携带日 D 值）；只能聚合进日 D 输出 |
| tradable_mask | **删除** | 引擎自动做宇宙成员掩码；NaN 即不可交易 |
| returns_1m / open_interest / mark/index/premium / xbinance_* | 不存在 | 不得使用 |

## 时序与可得性规则（防未来函数）

1. **信号日 = 最后数据日**：用日 D（UTC）数据算出的日度指标，输出日期就是 D。
   框架已在 D+1 开盘执行，**禁止再额外 shift(1)**。原版的
   `rolling(W)...shift(1)` 广播到分钟是分钟级回测的写法；改造时保留
   `rolling(W)`、**去掉 shift**，输出日期取指标所用的最后一天。
2. **日内连续信号**（原版逐分钟出值）：取每日最后一根 bar 的值
   （`groupby(day).last()`），即日 D 23:55 时刻的信号状态。
3. **时段（session）口径保持不变**：原版用 `America/New_York` 等时区切
   session 的，改造后继续用同一时区切（`tz_localize("UTC").tz_convert(tz)`），
   保留 between_time 边界与 inclusive 约定。**重新定日**：每个 session 日的
   指标，其输出日 = 该指标最后一根贡献 bar 所在的 UTC 日
   （`groupby(session_day).max()` 后转 UTC normalize）。美东日内 session
   （如 09:30–16:00 ET）落在同一 UTC 日；跨午夜 session（如 20:00–03:00 ET）
   会落到下一 UTC 日，这是必须的保守处理，不得为了"对齐"而提前。
4. 日 D 输出允许使用日 D 全天 288 根 bar（因为 D+1 开盘才执行）。日内
   峰值/极值检测等"日内回看"操作在日度口径下不构成未来函数，但实现时
   **不得使用** `shift(-k)`、`rolling(center=True)`、`bfill/backfill`、
   `merge_asof(direction="forward")`（静态扫描硬禁止，用 numpy 切片实现）。
5. 截面操作（cs_zscore / cs_rank / 中性化）从分钟截面改为**日频截面**
   （`axis=1`），语义不变。

## 工程规则

- **禁止环境变量**：原版 `os.getenv("FACTOR_*")` 全部固化进 `SETTING["params"]`
  （取原版默认值，不得调参——防过拟合），`calc_factor` 内从 `SETTING` 读取。
- **禁止 numba**：本地 venv 无 numba。`@njit` 核一律改写为 numpy 向量化
  （逐币种的列循环可用纯 numpy 遍历，保持数值口径一致）。
- **分块/线程**：原版的 `_chunk_columns` / ThreadPoolExecutor 可去掉，直接
  对整个宽表向量化计算；内存敏感时再按列分块（分块大小写进 params）。
- **warmup_bars**（自然日）= ceil(原 warmup 分钟数 / 1440) + 2 天缓冲；
  原 warmup 不足的按公式实际需要写足（长窗口如 180d/242d 必须保证）。
- **符号方向**：复刻原版最终输出的符号（含原版 `return -raw` 之类的取负），
  `factor_direction` 设 1。原版 `FACTOR_OUTPUT_MODE=alpha` 的取 alpha 口径。
- **preprocessing**：默认 `"none"`（保留原始量纲）；原版末尾本就做了截面
  rank 到 [-1,1] 的也保持 `"none"`（内部已 rank）。
- `ITER_NOTE`/`SEMANTIC_PLAN` 等原版元信息不搬运；在模块 docstring 里写清：
  来源文件、公式口径、字段映射、可得性时点、与原版的已知差异。
- 完整日网格：用 `days = pd.DatetimeIndex(ctx.index.normalize().unique(), name="date")`
  生成输出索引（ctx 网格本身就是完整日历），最后
  `factor.index.name, factor.columns.name = "date", None`。
- 除零保护：`x / y.replace(0, np.nan)` 或加 eps（沿用原版口径）；inf 在
  return 前 `replace([np.inf, -np.inf], np.nan)`。

## 已知需修复的原版缺陷

- `crypto_alpha_us_up_asia_down_consistency_USA.py:85`：`asia_return.shift(-1)`
  真实未来函数。修复：改为同日日历内已完成的 Asia session 与 US session
  配对（两者都在 UTC 日 D 内完成），去掉 shift(-1)。
- `crypto_alpha_price_peak_minutes_120d.py`：日内 `shift(-1)` 峰值检测 +
  日度计数未 shift 直接广播。日度口径下改为：峰值检测用 numpy 切片
  （允许日内回看，因为输出按日 D 出、D+1 执行），日度计数按规则 1 定日。
- 9 个文件 META.factor_name ≠ 文件名（改造后一律 = 文件名）；
  `volume_ratio_USA_ASIA` 的 factor_name 与 `volume_ratio_1_5_USA` 撞名，
  改造后自动消解。

## 验证

```bash
# 契约 + 静态扫描（全目录）
./.venv/bin/python factor_analyse/minute_factor/_validate_all.py   # 见下，由批任务生成
# 单因子端到端
./.venv/bin/python factor_analyse/main.py factor_analyse/minute_factor/<name>.py 1 --groups 5
```
