"""Resumable native Bybit 5m OI backfill on dated CMC50 membership."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from data.crypto_quant.reader import _membership_by_date
from scripts import pull_bybit_cmc50 as api

DATA = Path("data/bybit_cmc50_oi5m_full")
OUT = Path("outputs/bybit_cmc50_oi5m_full")
OLD = Path("data/bybit_cmc50/oi_5m")
MAP = Path("outputs/cmc100_dual_venue_mapping/symbol_mapping.csv")
BRIDGE = Path("outputs/cmc50_oi_month_boundary/mapping_bridges.csv")
HDF = Path("data/crypto_quant.h5")
START = pd.Timestamp("2024-01-01")
BAR = 300000
DAY = 86400000
COLS = ["ts", "oi", "oi_value", "single_oi", "source"]


def ms(t):
    return pd.Timestamp(t).value // 1_000_000


def grid(lo, hi):
    return np.arange((lo + BAR - 1) // BAR * BAR, hi, BAR, dtype=np.int64)


def intervals(x):
    x = np.asarray(x, dtype=np.int64)
    for batch in np.split(x, np.flatnonzero(np.diff(x) > BAR) + 1):
        if len(batch):
            yield int(batch[0]), int(batch[-1]) + BAR


def signed(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def api_rows(symbol, lo, hi):
    d = {}
    end = hi - 1
    while end >= lo:
        # Page backward on the oldest timestamp, with explicit bounded windows.
        data = api.get(
            "/v5/market/open-interest",
            dict(
                category="linear",
                symbol=symbol,
                intervalTime="5min",
                startTime=lo,
                endTime=end,
                limit=200,
            ),
        )
        assert not data.get("symbol") or data["symbol"] == symbol
        batch = data.get("list") or []
        if not batch:
            break
        times = []
        for row in batch:
            t = int(row["timestamp"])
            if not lo <= t <= end:
                raise ValueError(
                    f"{symbol} API returned a timestamp outside the requested window"
                )
            times.append(t)
            try:
                oi = float(row["openInterest"])
                value = float(row.get("openInterestValue") or "nan")
                single = float(row.get("singleOpenInterest") or "nan")
            except (TypeError, ValueError, KeyError):
                continue
            if t % BAR == 0 and np.isfinite(oi) and oi >= 0:
                value = value if np.isfinite(value) and value >= 0 else np.nan
                single = single if np.isfinite(single) and single >= 0 else np.nan
                d[t] = (t, oi, value, single, "bybit_v5")
        end = min(times) - 1
        if not data.get("nextPageCursor") and len(batch) < 200:
            break
    return pd.DataFrame(sorted(d.values()), columns=COLS)


def live_registry():
    cursor = ""
    rows = {}
    while True:
        p = dict(category="linear", status="Trading", limit=1000)
        if cursor:
            p["cursor"] = cursor
        result = api.get("/v5/market/instruments-info", p)
        for x in result.get("list", []):
            if (
                x["contractType"] == "LinearPerpetual"
                and x["quoteCoin"] == x["settleCoin"] == "USDT"
            ):
                key = (x["symbol"], int(x["symbolId"]))
                rows[key] = x
        cursor = result.get("nextPageCursor")
        if not cursor:
            return rows


def plan(end, member=None, additional_mappings=None):
    if member is None:
        universe = pd.read_hdf(HDF, "universe_monthly", mode="r")
        member = _membership_by_date(
            universe, START, (end - pd.Timedelta(milliseconds=1)).normalize()
        )
    per_symbol = {}
    expected = {}
    for day, codes in member.items():
        start = ms(day)
        stop = min(ms(day) + DAY, ms(end))
        for symbol in codes:
            per_symbol.setdefault(symbol, set()).add(start // DAY)
            expected[symbol, start // DAY] = len(grid(start, stop))
    latest = live_registry()
    metadata = pd.read_csv(
        MAP,
        parse_dates=[
            "segment_start_utc",
            "segment_end_utc",
            "bybit_launch_utc",
            "bybit_delisting_utc",
        ],
        date_format="mixed",
    )
    matched = metadata[metadata.status.str.startswith("matched")].copy()
    supplemental = pd.read_csv(BRIDGE, parse_dates=["date"])
    supplemental = supplemental[supplemental.reason.eq("accepted")]
    registry = pd.read_csv(
        MAP.with_name("bybit_contract_registry.csv"),
        parse_dates=["launch", "end"],
        date_format="mixed",
    )
    # Independent contract registry is authoritative for each one-day patch.
    for b in supplemental.itertuples(index=False):
        if (
            b.binance_symbol not in per_symbol
            or ms(b.date) // DAY not in per_symbol[b.binance_symbol]
        ):
            continue
        row = registry[
            registry.symbol.eq(b.bybit_symbol)
            & registry.id.eq(b.bybit_instrument_id)
            & registry.launch.le(b.date)
            & (registry.end.isna() | registry.end.ge(b.date + pd.Timedelta(days=1)))
        ]
        if len(row) != 1:
            continue
        entry = row.iloc[0]
        matched.loc[
            len(matched) + 1_000_000,
            [
                "binance_symbol",
                "bybit_symbol",
                "bybit_instrument_id",
                "segment_start_utc",
                "segment_end_utc",
                "bybit_launch_utc",
                "bybit_delisting_utc",
            ],
        ] = [
            b.binance_symbol,
            b.bybit_symbol,
            b.bybit_instrument_id,
            b.date,
            b.date + pd.Timedelta(days=1),
            entry.launch,
            entry.end,
        ]
    if additional_mappings is not None:
        matched = pd.concat([matched, additional_mappings], ignore_index=True)
    horizon = metadata.segment_end_utc.max()
    if end > horizon:
        for i, row in matched[matched.segment_end_utc.eq(horizon)].iterrows():
            if pd.isna(row.bybit_instrument_id):
                continue
            key = (row.bybit_symbol, int(row.bybit_instrument_id))
            current = latest.get(key)
            if (
                current
                and pd.notna(row.bybit_launch_utc)
                and int(current["launchTime"]) == ms(row.bybit_launch_utc)
            ):
                delivery = int(current.get("deliveryTime") or 0)
                matched.at[i, "segment_end_utc"] = (
                    min(end, pd.Timestamp(delivery, unit="ms")) if delivery else end
                )
    by_partition = {}
    for row in matched.itertuples(index=False):
        sym = row.binance_symbol
        if (
            sym not in per_symbol
            or pd.isna(row.bybit_instrument_id)
            or pd.isna(row.bybit_launch_utc)
        ):
            continue
        lo = max(ms(START), ms(row.segment_start_utc), ms(row.bybit_launch_utc))
        bounds = [ms(end), ms(row.segment_end_utc)]
        if pd.notna(row.bybit_delisting_utc):
            bounds.append(ms(row.bybit_delisting_utc))
        hi = min(bounds)
        if lo >= hi:
            continue
        for day in range(lo // DAY, (hi - 1) // DAY + 1):
            if day not in per_symbol[sym]:
                continue
            period = str(pd.Timestamp(day, unit="D").to_period("M"))
            key = (sym, row.bybit_symbol, int(row.bybit_instrument_id), period)
            by_partition.setdefault(key, []).append(
                grid(max(lo, day * DAY), min(hi, (day + 1) * DAY))
            )
    confirmed = {}
    tasks = {}
    for key, pieces in by_partition.items():
        ts = np.unique(np.concatenate(pieces))
        if not len(ts):
            continue
        tasks[key] = ts
        days, counts = np.unique(ts // DAY, return_counts=True)
        for day, n in zip(days, counts):
            d = (key[0], int(day))
            confirmed[d] = confirmed.get(d, 0) + int(n)
            assert confirmed[d] <= expected[d], d
    return tasks, expected, confirmed


def atomic(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def run_partition(task, *, data_root=DATA, reusable_root=None):
    (binance, symbol, contract, month), expected = task
    folder = data_root / symbol / str(contract)
    path = folder / f"{month}.parquet"
    receipt = folder / f"{month}.json"
    old = OLD / f"{symbol}.parquet"
    frames = []
    if path.exists():
        existing = pd.read_parquet(path)
        if existing.ts.is_unique and existing.ts.isin(expected).all():
            frames.append(existing[COLS])
    if reusable_root is not None:
        reusable = reusable_root / symbol / str(contract) / f"{month}.parquet"
        if reusable.exists():
            x = pd.read_parquet(reusable)
            assert (
                x.contract_id.eq(contract).all() and x.binance_symbol.eq(binance).all()
            )
            x = x.loc[x.ts.isin(expected) & x.oi.ge(0) & np.isfinite(x.oi), COLS]
            if len(x):
                frames.append(x.assign(source="existing_cmc50_full"))
    if old.exists():
        x = pd.read_parquet(old)
        x = x.loc[
            x.ts.isin(expected) & x.oi.ge(0) & np.isfinite(x.oi),
            ["ts", "oi", "oi_value"],
        ].copy()
        if len(x):
            frames.append(x.assign(single_oi=np.nan, source="existing_study_window"))
    present = (
        np.unique(np.concatenate([x.ts.to_numpy(dtype=np.int64) for x in frames]))
        if frames
        else []
    )
    needed = expected[~np.isin(expected, present)]
    errors = []
    # Shorter independent windows limit the impact of a remote response failure.
    for lo, hi in intervals(needed):
        for start in range(lo, hi, DAY * 4):
            stop = min(start + DAY * 4, hi)
            try:
                x = api_rows(symbol, start, stop)
                if len(x):
                    frames.append(x)
            except Exception as exc:
                errors.append(dict(start_ts=start, end_ts=stop, error=str(exc)))
    if frames:
        out = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates("ts", keep="first")
            .sort_values("ts")
            .reset_index(drop=True)
        )
    else:
        out = pd.DataFrame(columns=COLS)
    assert out.ts.is_unique and out.ts.isin(expected).all()
    if len(out):
        atomic(
            out.assign(
                binance_symbol=binance, bybit_symbol=symbol, contract_id=contract
            ),
            path,
        )
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(
        json.dumps(
            dict(
                binance_symbol=binance,
                bybit_symbol=symbol,
                contract_id=contract,
                month=month,
                expected=len(expected),
                rows=len(out),
                reused=int(out.source.str.startswith("existing_").sum())
                if len(out)
                else 0,
                errors=errors,
                sha256=signed(path) if len(out) else "",
            ),
            default=int,
        )
    )
    return len(out), len(needed), len(errors)


def validate_sample(output=OUT):
    rows = []
    for symbol in ("BTCUSDT", "ETHUSDT", "EOSUSDT"):
        lo = ms(START)
        x = api_rows(symbol, lo, lo + DAY)
        np.testing.assert_array_equal(x.ts.to_numpy(), grid(lo, lo + DAY))
        rows.append((symbol, "2024-01-01", len(x), 0))
    overlapped = pd.read_parquet(OLD / "BTCUSDT.parquet")
    lo = ms("2026-06-08")
    x = api_rows("BTCUSDT", lo, lo + DAY)
    old = overlapped.loc[overlapped.ts.between(lo, lo + DAY - 1)].sort_values("ts")
    np.testing.assert_array_equal(x.ts.to_numpy(), old.ts.to_numpy())
    np.testing.assert_allclose(x.oi, old.oi, rtol=0, atol=0)
    rows.append(("BTCUSDT", "2026-06-08", len(x), 0))
    pd.DataFrame(rows, columns=["symbol", "date", "rows", "mismatch"]).to_csv(
        output / "sample_validation.csv", index=False
    )


def summarize(tasks, expected, confirmed, cutoff, *, data_root=DATA, out_root=OUT):
    seen = {}
    receipts = []
    missing = []
    for (binance, symbol, contract, month), ts in tasks.items():
        parent = data_root / symbol / str(contract)
        info = json.loads((parent / f"{month}.json").read_text())
        receipts.append(info)
        if info["rows"]:
            path = parent / f"{month}.parquet"
            x = pd.read_parquet(
                path, columns=["ts", "oi", "source", "contract_id", "binance_symbol"]
            )
            assert len(x) == info["rows"] and info["sha256"] == signed(path)
            assert (
                x.ts.is_monotonic_increasing and x.ts.is_unique and x.ts.isin(ts).all()
            )
            assert (
                x.contract_id.eq(contract).all() and x.binance_symbol.eq(binance).all()
            )
            days, n = np.unique(x.ts.to_numpy() // DAY, return_counts=True)
            for day, count in zip(days, n):
                key = (binance, int(day))
                seen[key] = seen.get(key, 0) + int(count)
            absent = ts[~np.isin(ts, x.ts)]
        else:
            absent = ts
        for lo, hi in intervals(absent):
            missing.append(
                dict(
                    binance_symbol=binance,
                    bybit_symbol=symbol,
                    contract_id=contract,
                    start_utc=pd.Timestamp(lo, unit="ms", tz="UTC"),
                    end_exclusive_utc=pd.Timestamp(hi, unit="ms", tz="UTC"),
                    missing_slots=(hi - lo) // BAR,
                    reason="source_gap_or_request_error",
                )
            )
    rows = []
    for (symbol, day), n in expected.items():
        mapped = confirmed.get((symbol, day), 0)
        done = seen.get((symbol, day), 0)
        assert done <= mapped <= n
        rows.append(
            dict(
                symbol=symbol,
                date=str(pd.Timestamp(day, unit="D").date()),
                member_slots=n,
                confirmed_slots=mapped,
                observed_slots=done,
                unmapped_slots=n - mapped,
                source_gaps=mapped - done,
            )
        )
    all_days = pd.DataFrame(rows).sort_values(["date", "symbol"])
    all_days["month"] = all_days.date.str[:7]
    all_days.to_csv(out_root / "coverage_by_coin_day.csv", index=False)
    all_days[(all_days.unmapped_slots > 0) | (all_days.source_gaps > 0)].to_csv(
        out_root / "remaining_gaps.csv", index=False
    )
    all_days[all_days.unmapped_slots.gt(0)].to_csv(
        out_root / "mapping_or_lifecycle_gaps.csv", index=False
    )
    pd.DataFrame(
        missing,
        columns=[
            "binance_symbol",
            "bybit_symbol",
            "contract_id",
            "start_utc",
            "end_exclusive_utc",
            "missing_slots",
            "reason",
        ],
    ).to_csv(out_root / "source_gap_intervals.csv", index=False)
    assert sum(x["missing_slots"] for x in missing) == all_days.source_gaps.sum()
    nums = [
        "member_slots",
        "confirmed_slots",
        "observed_slots",
        "unmapped_slots",
        "source_gaps",
    ]
    for key in ["month", "symbol"]:
        by = all_days.groupby(key)[nums].sum()
        by["confirmed_coverage"] = by.observed_slots / by.confirmed_slots
        by["member_coverage"] = by.observed_slots / by.member_slots
        by.to_csv(out_root / f"coverage_by_{key}.csv")
    pd.DataFrame(receipts).to_csv(out_root / "partition_receipts.csv", index=False)
    totals = {k: int(n) for k, n in all_days[nums].sum().items()}
    totals.update(
        cutoff_utc=str(cutoff) + " UTC (exclusive)",
        partitions=len(tasks),
        reused_rows=sum(x["reused"] for x in receipts),
        error_intervals=sum(len(x["errors"]) for x in receipts),
    )
    return totals


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    key = OUT / "run_cutoff.json"
    if key.exists():
        cutoff = pd.Timestamp(json.loads(key.read_text())["cutoff_utc"])
    else:
        cutoff = pd.Timestamp.now(tz="UTC").floor("5min").tz_localize(None)
        key.write_text(json.dumps({"cutoff_utc": str(cutoff)}, indent=2))
    protected = [
        HDF,
        MAP,
        BRIDGE,
        *OLD.glob("*.parquet"),
        Path("outputs/cmc100_h5_snapshot/cmc100_binance_bybit_20261218_v1.h5"),
    ]
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in protected]
    api.LIMITER = api.RateLimiter(90)
    validate_sample()
    print("sample verified", flush=True)
    tasks, expected, confirmed = plan(cutoff)
    print(
        "partitions",
        len(tasks),
        "member/confirmed slots",
        sum(expected.values()),
        sum(confirmed.values()),
        flush=True,
    )
    total = [0, 0, 0]
    # Start with recent partitions for faster tail validation.
    queue = sorted(tasks.items(), key=lambda x: x[0][-1], reverse=True)
    with ThreadPoolExecutor(max_workers=48) as pool:
        futures = [pool.submit(run_partition, task) for task in queue]
        for i, future in enumerate(as_completed(futures), 1):
            total = [a + b for a, b in zip(total, future.result())]
            if i % 75 == 0:
                print(
                    "completed",
                    i,
                    len(queue),
                    "observed/queried/errors",
                    total,
                    flush=True,
                )
    totals = summarize(tasks, expected, confirmed, cutoff)
    assert before == [(p.stat().st_size, p.stat().st_mtime_ns) for p in protected]
    totals["protected_stats_unchanged"] = True
    (OUT / "summary.json").write_text(json.dumps(totals, indent=2))
    print(totals, flush=True)


if __name__ == "__main__":
    main()
