"""Audit and backfill CMC100 Bybit daily candles and funding settlements."""

import json
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import backfill_bybit_cmc50_oi5m_full as native
from scripts import pull_bybit_cmc50 as api

ROOT = Path("data/bybit_cmc100_backfill")
OUT = Path("outputs/bybit_cmc100_backfill")
LEGACY = [Path("data/bybit_cmc50"), Path("data/cmc100_p0_backfill/bybit")]
SPECS = {
    "kline_d": (api.pull_kline, ["open", "high", "low", "close", "volume", "turnover"]),
    "funding": (api.pull_funding, ["funding_rate"]),
}


def cleaned(frame, grid, dataset, columns):
    good = np.isfinite(frame[columns].astype(float)).all(axis=1)
    good &= frame.ts.isin(grid)
    if dataset == "kline_d":
        good &= frame.low.gt(0) & frame.volume.ge(0) & frame.turnover.ge(0)
        good &= frame.low.le(frame[["open", "close"]].min(axis=1))
        good &= frame.high.ge(frame[["open", "close"]].max(axis=1))
    return frame.loc[good, ["ts", *columns]].drop_duplicates("ts")


def run_one(dataset, key, parts):
    binance, symbol, contract = key
    grid = np.unique(np.concatenate(parts))
    if dataset == "kline_d":
        days, counts = np.unique(grid // native.DAY, return_counts=True)
        grid = days[counts == 288] * native.DAY
    pull, columns = SPECS[dataset]
    empty = pd.DataFrame(
        {
            name: pd.Series(dtype="int64" if name == "ts" else "float64")
            for name in ["ts", *columns]
        }
    )
    if not len(grid):
        return [], dict(dataset=dataset, symbol=binance, api_rows=0, error="")
    legacy = []
    for source, root in zip(("existing_cmc50", "existing_cmc100_p0"), LEGACY):
        path = root / dataset / f"{symbol}.parquet"
        if path.exists():
            old = cleaned(pd.read_parquet(path), grid, dataset, columns)
            if len(old):
                legacy.append(old.assign(source=source))
    before = (
        pd.concat(legacy, ignore_index=True).drop_duplicates("ts") if legacy else empty
    )
    error = ""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.parquet"
        try:
            pull(symbol, int(grid[0]), int(grid[-1]), path=path)
        except Exception as exc:
            error = str(exc)
        new = (
            cleaned(pd.read_parquet(path), grid, dataset, columns)
            if path.exists()
            else empty
        )
    frames = [new.assign(source="bybit_v5"), before]
    result = (
        pd.concat([x for x in frames if len(x)], ignore_index=True)
        if any(len(x) for x in frames)
        else empty
    )
    result = result.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    added = result.loc[~result.ts.isin(before.ts)]
    path = ROOT / dataset / symbol / str(contract) / "history.parquet"
    if len(result):
        native.atomic(
            result.assign(
                binance_symbol=binance, bybit_symbol=symbol, contract_id=contract
            ),
            path,
        )
        assert len(pd.read_parquet(path, columns=["ts"])) == len(result)

    def counts(frame):
        return (frame.ts // native.DAY).value_counts().to_dict()

    old, after, additions, api_rows = map(counts, (before, result, added, new))
    days = np.unique(grid // native.DAY)
    coverage = [
        (
            dataset,
            binance,
            int(day),
            old.get(day, 0),
            after.get(day, 0),
            additions.get(day, 0),
            api_rows.get(day, 0),
        )
        for day in days
    ]
    overlap = before.merge(new, on="ts", suffixes=("_old", "_api"))
    changed = sum(
        not np.allclose(
            overlap[f"{col}_old"], overlap[f"{col}_api"], rtol=1e-10, atol=1e-12
        )
        for col in columns
    )
    receipt = dict(
        dataset=dataset,
        symbol=binance,
        bybit_symbol=symbol,
        contract_id=contract,
        api_rows=len(new),
        before_rows=len(before),
        rows=len(result),
        added_rows=len(added),
        overlap_rows=len(overlap),
        differing_overlap_fields=changed,
        sha256=native.signed(path) if len(result) else "",
        error=error,
    )
    return coverage, receipt


def sample():
    for dataset, minimum in [("kline_d", 31), ("funding", 93)]:
        pull, columns = SPECS[dataset]
        lo, hi = native.ms("2024-01-01"), native.ms("2024-02-01")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.parquet"
            pull("BTCUSDT", lo, hi - 1, path=path)
            new = cleaned(pd.read_parquet(path), native.grid(lo, hi), dataset, columns)
            old = pd.read_parquet(LEGACY[0] / dataset / "BTCUSDT.parquet")
            joined = new.merge(
                old[["ts", *columns]], on="ts", suffixes=("_api", "_old")
            )
            assert len(new) == minimum and len(joined) == len(new)
            for column in columns:
                np.testing.assert_allclose(
                    joined[column + "_api"], joined[column + "_old"], rtol=1e-10
                )
    print("daily and funding samples passed", flush=True)


def run_daily(tasks, expected):
    sample()
    parts = defaultdict(list)
    for key, values in tasks.items():
        parts[key[:3]].append(values)
    rows, receipts = [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [
            pool.submit(run_one, dataset, key, values)
            for dataset in SPECS
            for key, values in parts.items()
        ]
        for index, future in enumerate(as_completed(futures), 1):
            coverage, receipt = future.result()
            rows.extend(coverage)
            receipts.append(receipt)
            if index % 50 == 0 or index == len(futures):
                print("daily", index, len(futures), flush=True)
    fields = [
        "dataset",
        "symbol",
        "day",
        "before_rows",
        "rows",
        "added_rows",
        "api_rows",
    ]
    seen = (
        pd.DataFrame(rows, columns=fields)
        .groupby(fields[:3])[fields[3:]]
        .sum()
        .reset_index()
    )
    member = pd.DataFrame(
        [(s, day) for (s, day), n in expected.items() if n == 288],
        columns=["symbol", "day"],
    )
    coverage = member.merge(pd.DataFrame({"dataset": list(SPECS)}), how="cross")
    coverage = coverage.merge(
        seen.assign(eligible=1), how="left", on=fields[:3]
    ).fillna(0)
    coverage["date"] = pd.to_datetime(coverage.pop("day"), unit="D").dt.strftime(
        "%Y-%m-%d"
    )
    coverage["month"] = coverage.date.str[:7]
    coverage["observed"] = coverage.rows.gt(0)
    coverage["before"] = coverage.before_rows.gt(0)
    output = OUT / "daily"
    output.mkdir(exist_ok=True)
    coverage.to_csv(output / "coverage_by_coin_day.csv", index=False)
    coverage.loc[~coverage.observed].to_csv(output / "remaining_gaps.csv", index=False)
    coverage.groupby(["dataset", "month"]).agg(
        member_days=("date", "size"),
        eligible_days=("eligible", "sum"),
        before_days=("before", "sum"),
        observed_days=("observed", "sum"),
        added_rows=("added_rows", "sum"),
    ).to_csv(output / "coverage_by_month.csv")
    pd.DataFrame(receipts).to_csv(output / "receipts.csv", index=False)
    summarize_daily(coverage, pd.DataFrame(receipts), output)


def summarize_daily(coverage, receipts, output):
    summary = {}
    for dataset, group in coverage.groupby("dataset"):
        summary[dataset] = dict(
            member_days=len(group),
            eligible_days=int(group.eligible.sum()),
            before_days=int(group.before.sum()),
            observed_days=int(group.observed.sum()),
            before_symbols=group.loc[group.before, "symbol"].nunique(),
            observed_symbols=group.loc[group.observed, "symbol"].nunique(),
            average_daily_breadth=group.groupby("date")["observed"].sum().mean(),
            api_errors=int(
                receipts.loc[receipts.dataset.eq(dataset), "error"]
                .fillna("")
                .ne("")
                .sum()
            ),
            added_rows=int(
                receipts.loc[receipts.dataset.eq(dataset), "added_rows"].sum()
            ),
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
