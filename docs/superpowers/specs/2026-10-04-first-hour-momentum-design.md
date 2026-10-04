# Five-minute inputs for daily factors

The requested example is a framework compatibility check, not an alpha acceptance experiment. Keep daily factor outputs, historical_top50 membership, daily labels, costs, and next-day-open execution unchanged. Support `SETTING.data_frequency="5m"` with an optional `intraday_window_minutes=60` to read the first UTC hour without building full-day matrices. `warmup_bars` remains calendar days.

Read local symbol/month Parquet into a complete UTC-naive five-minute grid; unfinished, absent, or excluded bars remain NaN. A day cutoff includes only bars closed by that UTC day's end. Cutoff replay rebuilds both intraday history and historical membership. Cache fingerprints cover actual input matrices, intraday reader code, Parquet sources, and the exclusion list.

The daily first-hour factor is `close[00:55] / open[00:00] - 1`. Require all twelve open/close observations, preserve missing calendar days, never shift the factor date, and apply same-day historical membership. It becomes observable at UTC 01:00; daily signal date D executes at D+1 00:00, with a one-day label ending at D+2 00:00. This does not test execution at D 01:00.

Expose an optional intraday directory on FactorManager and the CLI, add a five-minute-input template, and update both notebooks with the UTC contract and the compatibility example. Keep existing daily usage and kernel reload safeguards. Validate boundary bars, incomplete hours, exclusion handling, membership transitions, cutoff invariance, source/cache changes, legacy daily tests, notebook execution, and one real-data CLI report in 2024 (IS only).
