# Crypto five-minute backfill implementation plan

**Goal:** Populate and verify five-minute historical candles for every historical crypto50 symbol.

**Architecture:** Read membership and raw daily history from the existing H5. Download checksum-verified Binance archives into a resumable cache and atomically publish symbol/month Parquet partitions. Keep the existing daily pipeline independent.

**Tech stack:** Existing Python, pandas, requests, pyarrow, pytest and single-writer locking.

1. Add `tests/test_crypto_quant_intraday.py` covering archive headers, preservation of intraday timestamps, conflicting duplicates, pre-membership warmup planning, placeholder exclusions, causal reads, aggregation mismatches, gaps, and idempotent publication. Run `./.venv/bin/python -m pytest tests/test_crypto_quant_intraday.py -q` and confirm the missing-module failure.
2. Implement `data/crypto_quant/intraday.py`: `normalize_archive`, `plan_partitions`, `validate_partition`, `ArchiveClient`, `backfill_intraday`, `validate_intraday`, and `read_intraday_klines`. Reuse the Binance candle normalizer and store lock. Bound HTTP retries/concurrency; preserve SHA256 provenance. Add CLI dispatch in `data/update_crypto_quant.py` and the vectorized normalization needed for archive-sized batches.
3. Run the new tests and the existing crypto-quant/CLI tests. Verify import and CLI help. Run a small live BTC partition to check source checksums and daily aggregation before full download.
4. Run `./.venv/bin/python data/update_crypto_quant.py backfill-5m --workers 6`, monitor progress, and resolve actual download/validation failures without filling missing source observations. Run `validate-5m` over every partition and independently inspect counts, date boundaries, and the unchanged daily H5 hash.
5. Update `docs/crypto_quant_data.md` with data paths, schemas, backfill/update/validation and a bounded read example. Report the actual coverage, exceptions, validation and changed files. Leave unrelated existing workspace changes untouched.

Completed 2026-10-04: all 3,358 partitions collected and independently re-read, covering 28,396,225 candles and 106 historical symbols. Structural coverage passes with unchanged daily H5 SHA256. Reconciliation remains explicitly failed for 43 official-source conflict days; 73 other frequency differences are independently confirmed. All 116 affected symbol-days are exported for conservative exclusion. Three source days were reconstructed from observed 1m candles. Targeted tests: 52 passed; two unrelated baseline compatibility failures were reproduced. Exact commands, results and changed files are recorded in `docs/crypto_quant_data.md`.
