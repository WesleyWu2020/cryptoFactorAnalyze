# Crypto Market-Cap Top50 Data Pipeline

This is the point-in-time CoinMarketCap/Binance workflow. It writes the normalized research store to `data/crypto_quant.h5`; the existing CSV workflow remains separate.

## Daily commands

```bash
./.venv/bin/python data/update_crypto_quant.py backfill
./.venv/bin/python data/update_crypto_quant.py update
./.venv/bin/python data/update_crypto_quant.py validate
./.venv/bin/python data/update_crypto_quant.py inspect
./.venv/bin/python data/update_crypto_quant.py rebuild-derived
```

Mutation commands accept `--as-of 2026-09-03T00:20:00Z`, `--store PATH`, and `--reset-staging`. `--as-of` must include a timezone and is normalized to UTC; without it, the current UTC time is used.

## HDF5 layout

The store keys are `/cmc100_daily`, `/cmc100_constituents`, `/futures_contracts`, `/klines_daily`, `/funding_events`, `/universe_monthly`, `/research_panel_daily`, and `/_metadata`.

## Five-minute historical candles

The five-minute source layer is separate from the daily H5 and daily factor contract:

```bash
./.venv/bin/python data/update_crypto_quant.py backfill-5m --workers 6
./.venv/bin/python data/update_crypto_quant.py update-5m --workers 6
./.venv/bin/python data/update_crypto_quant.py validate-5m --workers 6
```

`backfill-5m` and `update-5m` use the same resumable workflow. Run the daily `update` first to extend membership/reference history, then `update-5m` to collect the newly required candles. These commands do not change `crypto_quant.h5`, install a schedule, or run factor research. Both return 2 if any partition has missing data or fails validation, and 1 for setup/runtime errors.

The default scope is every symbol ever present in the stored `universe_monthly`, covering its available raw daily history, including pre-entry warmup. Explicit flat zero-volume daily placeholders do not request artificial intraday candles. Zero-volume candles actually published in an archive are preserved. Use `--symbols BTCUSDT ETHUSDT`, `--start YYYY-MM-DD`, `--end YYYY-MM-DD`, `--store PATH`, or `--output PATH` for a bounded run. Start/end dates are inclusive UTC days, bounded by the available daily reference.

Files are stored under `data/crypto_quant_5m/`:

- `klines/<symbol>/<YYYY-MM>.parquet`: canonical source candles, compressed with Zstandard.
- Corresponding `.metadata.json`: source URLs and SHA256 checksums, Parquet checksum, reference fingerprint and partition quality.
- `archives/<symbol>/`: official monthly/daily ZIPs and verified `.CHECKSUM` files for reproducible reruns.
- `manifest.json`, `progress.json`, `validation.json`: coverage, progress and the independent audit.
- `quality_exclusions.json`: symbol/UTC-day exclusions for conservative research, with separate reasons for confirmed frequency differences, unresolved differences, and invalid structure.

Columns match the daily kline adapter: `date`, `symbol`, `open`, `high`, `low`, `close`, `volume`, `close_time`, `quote_volume`, `trade_count`, `taker_buy_base_volume`, `taker_buy_quote_volume`. `date` retains the **five-minute candle-open timestamp**, never a normalized day. Both timestamps are UTC-naive `datetime64[ns]`. A completed 5m candle closes at its open plus 299,999 milliseconds.

Historical downloads prefer checksum-verified Binance USD-M monthly archives, then daily archives; missing or inconsistent observations are retried through the REST kline endpoint. REST responses have a content hash but no official archive checksum, and are identified separately in partition provenance. No missing candles are synthesized. Validation checks finite values, candle bounds/duration/alignment, duplicate keys, within-day gaps, required-day coverage, and daily aggregation of every OHLC/volume/trade/taker field against the existing H5. Short boundary days are explicitly recorded in `partial_days`; they are accepted only if their observed bars have no internal gaps and their aggregation agrees with the daily reference.

Read only the needed symbol/date range:

```python
from pathlib import Path
from data.crypto_quant.intraday import read_intraday_klines

bars = read_intraday_klines(
    Path("data/crypto_quant_5m"), "BTCUSDT",
    "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z",
)
```

Some historical Binance 5m totals differ from Binance's own 1d totals. A discrepancy becomes an explicit source warning only when a separate 5m REST response corroborates the saved 5m candles and a separate 1d REST response corroborates the H5 reference. Both response hashes and both sets of values are retained in `frequency_discrepancies`. Nothing is rescaled or rewritten. `source_complete` describes structural coverage; `daily_consistency_ok` separately records cross-frequency agreement. An unresolved difference still fails validation, while a corroborated source discrepancy is accepted with this warning.

When the official archive and official REST candles themselves disagree, preserve the checksum-verified archive and record both aggregates, response hashes, differing-candle count and daily-reference comparison in `source_conflicts`. A third frequency is not used to choose an arbitrary winner among conflicting valid observations. These unresolved days keep `ok=false`, even if `source_complete=true`: a complete download is distinct from reconciled data. `quality_exclusions.json` includes both confirmed and unresolved differences so that initial research can conservatively exclude all affected symbol-days. For example, after reading a bounded symbol history, remove rows whose `date.dt.normalize()` belongs to that symbol's exclusions. Apply historical membership separately.

If the official 5m candle itself has structurally invalid fields and the 5m API does not repair it, the updater attempts exact aggregation of observed 1m API candles. It requires consecutive complete one-minute observations, five per resulting bucket, and validates the reconstructed result. Such days are separately recorded in `reconstructed_days`, with the minute-response hash; original 5m ZIPs remain in the archive cache. For these days the independent source is the 1m response, not the invalid 5m archive. Cross-frequency discrepancies still require separate confirmation of the daily reference.

The reader includes only candles completed by the end/cutoff timestamp. Collection of the historical symbol union is not trading eligibility: factor research must still apply the historical monthly memberships and their effective dates. Quality flags computed after a day closes must not be used for that day's opening decision.

### Backfill result: 2026-10-04

The complete collection and independent re-read audit cover 106 historical crypto50 symbols, 3,358 symbol/month partitions and 28,396,225 candles. The combined date range is 2023-07-05 00:00:00 through 2026-10-03 23:59:59.999 UTC; individual symbols follow their available daily-history ranges. ZIP archives, Parquet files and reports occupy about 2.8 GB. All 98,616 required symbol/day observations are represented, with zero missing required days, duplicate keys or internal missing bars. There are 35 explicitly reported partial lifecycle days and 2,708 published flat zero-volume candles; these are preserved rather than filled.

The daily H5 SHA256 remained `49301cfb48795f2b207144770bec1e1f460f7e541cdb0d5785dee3160fe827b9` throughout collection and independent validation. A bounded live read at `2026-09-01T00:15:00Z` returned only the three completed BTC candles, ending at 00:14:59.999.

Daily aggregation disagrees on 116 symbol-days (approximately 0.12% of required observations): 73 independently confirmed frequency discrepancies and 43 unresolved archive/REST conflicts. The unresolved conflicts occur on 2023-09-20 (1 symbol), 2023-11-10 (38 symbols) and 2023-11-14 (4 symbols), affecting 41 monthly partitions. Accordingly, `source_complete=true`, `daily_consistency_ok=false`, and `ok=false`; the commands exit 2 to preserve these unresolved quality failures. Initial research should exclude all 116 symbol-days listed in `quality_exclusions.json`.

Three structurally invalid source days were reconstructed from observed complete 1m candles: DOTUSDT and SUIUSDT on 2023-11-10, and FILUSDT on 2023-11-14. Their remaining frequency differences are separately confirmed and recorded. An additional independent check of `quote_volume / volume` against each candle's low/high found six violations, all already covered by the exclusion list; see `additional_sanity.json`.

Executed collection/audit commands:

```bash
./.venv/bin/python data/update_crypto_quant.py backfill-5m --workers 6
./.venv/bin/python data/update_crypto_quant.py validate-5m --workers 6
./.venv/bin/python -m pytest tests/test_crypto_quant_intraday.py tests/test_crypto_quant_binance.py tests/test_update_crypto_quant_cli.py -q
./.venv/bin/python -m py_compile data/crypto_quant/intraday.py data/crypto_quant/binance.py data/update_crypto_quant.py tests/test_crypto_quant_intraday.py tests/test_update_crypto_quant_cli.py
git diff --check
```

The targeted tests passed (52 tests), as did syntax and whitespace checks. The broader compatibility run passed 279 tests and encountered two existing failures: `test_cmc_historical_gap_survives_incremental_overlap` and `test_validate_store_rejects_missing_and_empty_stores`. Both failures were reproduced with the original HEAD Binance normalizer restored in memory. The affected pipeline/store validation code was not changed. Logs are under `logs/crypto_quant_5m_*.log`; the independent data audit is `data/crypto_quant_5m/validation.json`.

Files changed for this addition:

- `data/crypto_quant/intraday.py`: collection, validation, provenance, bounded reads and exclusions.
- `data/crypto_quant/binance.py`: vectorized normalization, preserving the existing candle schema.
- `data/update_crypto_quant.py`: the three 5m commands.
- `tests/test_crypto_quant_intraday.py`, `tests/test_update_crypto_quant_cli.py`: meaningful data/CLI regression coverage.
- `.gitignore`: exclude the generated intraday dataset.
- `docs/crypto_quant_data.md`: commands, schema, actual results and limitations.
- `docs/superpowers/specs/2026-10-04-crypto-5m-backfill-design.md`, `docs/superpowers/plans/2026-10-04-crypto-5m-backfill.md`: scope and execution record.

No factor calculation, return label, daily H5 table, scheduler or unrelated existing workspace change was modified.

## Daily reference tables

The daily kline and research-panel schemas use the canonical `quote_volume` name for Binance's quote-asset volume. `open_time` is not stored; `date` is derived from Binance's candle-open timestamp and `close_time` is retained. Existing stores must be backfilled or updated once after this schema change so that historical `quote_volume` values are fetched again.

Example query:

```python
import pandas as pd

with pd.HDFStore("data/crypto_quant.h5", mode="r") as store:
    print(store.keys())
    panel = store.select(
        "research_panel_daily",
        where="date >= Timestamp('2026-08-01')",
    )
```

## Cron

The daily update runs at 08:20 Asia/Shanghai:

```cron
20 8 * * * cd /Users/dmiwu/work/PythonProject/cryptoFactorAnalyze && ./.venv/bin/python data/update_crypto_quant.py update >> logs/crypto_quant_update.log 2>&1
```

Cron inherits a minimal environment. The entry therefore uses an absolute `cd` and the repository's absolute virtual-environment path. Set `CMC_PRO_API_KEY` (or `CMC_API_KEY`) in the cron environment if the CMC endpoint requires authentication, and ensure `logs/` exists.

## Recovery and validation

On a non-zero run, inspect `logs/crypto_quant_update.log` and rerun the same command; the staged HDF5 is designed to resume from checkpoints. Use `--reset-staging` only when configuration, mapping rules, or the requested `--as-of` target changed and the existing staging state should be discarded. Run `validate` and require a zero exit code before consuming data. `validate` returns 2 for validation errors; source, store, and runtime failures return 1.

### 资金费与占位行情质量（2026-09-05）

原始 `funding_events` 的费率、缺失价格和零价格保持原样，不填补、不删除。
`panel.annotate_funding_prices(events)` 返回副本并增加 `mark_price_valid`：仅有限且大于零的价格为有效。
日频面板新增 `funding_invalid_price_count`，价格无效不影响有效费率聚合；需要按数量计算实际资金费时，必须检查价格标记，不能将缺失金额视为零。
费率自身缺失或非有限值时，该日聚合费率为 NaN，事件计数仍保留。

`funding_coverage_status` 按交易对和 UTC 日期标记：

- `unknown`：有事件，但缺少可靠的应结算时刻表，不能证明完整。
- `no_events`：无事件且没有应结算时刻表；不等于零资金费，也不直接断言漏采。
- `complete`：可信时刻表与实际事件一一匹配，且费率有效。
- `missing`：已知应结算时刻表下事件数量不足。
- `not_applicable`：时刻表明确该日无需结算，且没有事件。
- `schedule_mismatch`：事件数或时间与时刻表冲突。
- `invalid_rate`：实际费率缺失或非有限值。

`has_complete_funding` 仅在 `complete` 时为 True。旧的 `funding_complete_through` 参数保留调用兼容，但不再用于证明完整性。
采集 checkpoint 与 `last_successful_funding_time` 仍描述请求覆盖，不能作为结算完整性的证明。
交易所未发布历史结算周期表，因此标准管线使用 `panel.build_funding_schedule(universe, funding, panel_end)` 生成的**数据派生时刻表**：按交易对从事件历史学习每种日事件数的结算时刻模板（支持 8h/4h/2h/1h 混合周期），用众数模板检验缺失或残缺日。该时刻表比逐日观测强（能识别掉采事件），但弱于交易所官方历史日程——系统性漏采且与模板自洽的区间可能自证为 `complete`。官方日程可得时应替换该派生时刻表；不得用当前周期或临时猜测的周期冒充历史规则。

`build_research_panel(..., funding_schedule=...)` 接受 `date, symbol, expected_times` 三列的可信日程，每日每标的一行，`expected_times` 为该日全部 UTC 应结算时刻；空列表明确表示不适用，缺行表示未知。允许一秒以内的历史时间戳漂移，一对一匹配；拒绝重复及跨日时刻。标准 HDF 管线在 `data/crypto_quant/pipeline.py` 中已接入上述数据派生时刻表；也可通过该参数显式传入外部核验日程。
这些状态描述该日结束后的数据质量，不能提前用于当日开仓决策。

`has_placeholder_kline` 标记成交量为零且 OHLC 全部相等的行情。这是无交易行情识别，不是推定下架日期。
月度选币在原有有效期约束之外，排除决策日前一天的此类完整 K 线；下一次出现有效行情时可以重新入选。不会依据今天的合约状态删除其全部历史。
持有期内出现占位行情时保留成员与行情行，将 `has_complete_kline` 设为 False，不追溯删除持仓。

重建仅处理派生表：`./.venv/bin/python data/update_crypto_quant.py rebuild-derived`。
验证使用 `./.venv/bin/python -m pytest tests/test_crypto_quant*.py -q`，并比较重建前后原始表哈希与按 cutoff 截断后的选币、面板结果。
