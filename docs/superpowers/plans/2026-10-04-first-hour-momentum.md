# First-hour momentum implementation plan

**Goal:** Feed five-minute observations into the existing daily framework and verify the first-hour example end to end.

**Architecture:** Add an explicit input frequency while retaining daily outputs and execution. Batch-read local Parquet fields into a complete UTC grid, reduce to daily values in the factor, and replay with the same configured intraday source. Extend existing input fingerprints and source-stat guards.

**Tech stack:** Existing pandas, NumPy, PyArrow, pytest, nbclient, and factor_common; no new dependencies.

- [x] Add failing tests in `tests/factor_common/test_intraday.py`: loader/template, UTC boundary/closed bars, missing hours, exclusions, member dates, daily output rejection, cache invalidation, and cutoff replay.
- [x] Extend `factor_common/data_provider.py`, `loader.py`, `value_engine.py`, and `manager.py` and add `factor_common/templates/regular_daily_from_5m.py.tmpl`; run targeted tests red then green.
- [x] Generate `factor_analyse/factor_mining/First_Hour_Momentum_Factor.py` through the template and retain the fixed first-hour formula and diagnostic-only note.
- [x] Add CLI intraday directory and update both requested notebooks and `docs/factor_common.md` with input frequency, UTC windows, missing values, and D+1 execution.
- [x] Run relevant factor_common regression tests, syntax/static scan, and dynamic cutoff comparisons. Run `./.venv/bin/python factor_analyse/main.py factor_analyse/factor_mining/First_Hour_Momentum_Factor.py 1 --groups 5 --start 2024-01-02 --end 2024-03-31` and execute both notebooks on a bounded IS interval. Preserve reports and compact verification evidence.
- [x] Record commands, changed files, quality limitations, raw formula checks, and the distinction between compatibility and alpha acceptance.

Completed: 382 framework tests pass; both notebooks executed; all 4500 real-data values independently matched with zero error; static scan clean; cutoff differences zero. See docs/first_hour_momentum_compatibility.md and outputs/first_hour_momentum_compatibility/verification.json.
