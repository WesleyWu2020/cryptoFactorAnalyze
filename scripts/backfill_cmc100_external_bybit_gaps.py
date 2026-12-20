"""Fill confirmed Bybit source gaps and obtain pre-membership warmup bars."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts import backfill_bybit_cmc50_oi5m_full as native
from scripts import pull_bybit_cmc50 as api
from scripts.backfill_cmc100_external_gaps import DATA, OUT


def verified_windows():
    columns = [
        "binance_symbol",
        "bybit_symbol",
        "bybit_instrument_id",
        "segment_start_utc",
        "segment_end_utc",
        "bybit_launch_utc",
        "bybit_delisting_utc",
    ]
    dates = columns[3:]
    base = pd.read_csv(native.MAP, parse_dates=dates, date_format="mixed")
    base = base.loc[base.status.str.startswith("matched"), columns]
    additions = pd.read_csv(
        "outputs/bybit_cmc100_backfill/verified_mapping_additions.csv",
        parse_dates=dates,
        date_format="mixed",
    )
    return pd.concat([base, additions], ignore_index=True)


def plan(gaps, windows):
    day = pd.Timedelta(days=1)
    for symbol, section in gaps.groupby("symbol"):
        possible = windows.loc[windows.binance_symbol.eq(symbol)]
        for row in section.itertuples(index=False):
            t = row.date
            overlap = possible.segment_end_utc.gt(t) & possible.segment_start_utc.lt(
                t + day
            )
            if row.reason == "warmup":
                overlap = possible.segment_start_utc.le(pd.Timestamp("2024-01-02"))
            elif row.source == "oi_5m" and not overlap.any():
                # The next day's confirmed mapping can supply the previous day's lag,
                # provided that exact contract was already live and no other ID conflicts.
                overlap = possible.segment_start_utc.eq(t + day)
                earlier = possible.loc[
                    possible.segment_end_utc.eq(t), "bybit_instrument_id"
                ].unique()
                if len(earlier):
                    overlap &= possible.bybit_instrument_id.isin(earlier)
            valid = possible.loc[
                overlap
                & possible.bybit_launch_utc.lt(t + day)
                & (
                    possible.bybit_delisting_utc.isna()
                    | possible.bybit_delisting_utc.gt(t)
                )
            ]
            contracts = valid.drop_duplicates(["bybit_symbol", "bybit_instrument_id"])
            if len(contracts) != 1:
                continue
            contract = contracts.iloc[0]
            lo = max(t, contract.bybit_launch_utc)
            hi = t + day
            if pd.notna(contract.bybit_delisting_utc):
                hi = min(hi, contract.bybit_delisting_utc)
            if row.source == "kline_d" and (lo != t or hi != t + day):
                continue
            yield (
                row.source,
                symbol,
                contract.bybit_symbol,
                int(contract.bybit_instrument_id),
                t,
                native.ms(lo),
                native.ms(hi),
            )


def recover(group):
    (source, binance, bybit, contract, month), rows = group
    frames, attempts = [], []
    intervals = []
    for row in rows.sort_values("lo").itertuples():
        if intervals and intervals[-1][1] == row.lo:
            intervals[-1] = (intervals[-1][0], row.hi)
        else:
            intervals.append((row.lo, row.hi))
    for lo, hi in intervals:
        length = 4 * native.DAY if source == "oi_5m" else 32 * native.DAY
        for begin in range(lo, hi, length):
            end = min(hi, begin + length)
            error = ""
            try:
                if source == "oi_5m":
                    frame = native.api_rows(bybit, begin, end)
                else:
                    pull = api.pull_funding if source == "funding" else api.pull_kline
                    with TemporaryDirectory() as temp:
                        path = Path(temp) / "data.parquet"
                        pull(bybit, begin, end - 1, path=path)
                        frame = (
                            pd.read_parquet(path) if path.exists() else pd.DataFrame()
                        )
                    if len(frame):
                        frame = frame.loc[frame.ts.between(begin, end - 1)]
                        if source == "kline_d":
                            frame = frame.loc[
                                frame.close.gt(0)
                                & frame.turnover.ge(0)
                                & frame.ts.mod(native.DAY).eq(0)
                            ]
                        else:
                            frame = frame.loc[np.isfinite(frame.funding_rate)]
                if len(frame):
                    frames.append(frame)
            except Exception as exc:
                error = str(exc)
            attempts.append((source, binance, bybit, contract, begin, end, error))
    if frames:
        result = (
            pd.concat(frames, ignore_index=True).drop_duplicates("ts").sort_values("ts")
        )
        path = DATA / source / binance / f"{contract}-{month}.parquet"
        native.atomic(
            result.assign(
                binance_symbol=binance, bybit_symbol=bybit, contract_id=contract
            ),
            path,
        )
        assert pd.read_parquet(path, columns=["ts"]).ts.equals(
            result.ts.reset_index(drop=True)
        )
        counts = result.groupby(result.ts // native.DAY).size()
    else:
        counts = {}
    seen = [
        (
            source,
            binance,
            str(row.date.date()),
            int(counts.get(native.ms(row.date) // native.DAY, 0)),
        )
        for row in rows.itertuples()
    ]
    return seen, attempts


def main():
    gaps = pd.read_csv(OUT / "source_gap_plan.csv", parse_dates=["date"])
    gaps = gaps.loc[gaps.source.isin(["oi_5m", "funding", "kline_d"])]
    work = pd.DataFrame(
        plan(gaps, verified_windows()),
        columns=["source", "symbol", "bybit", "contract", "date", "lo", "hi"],
    )
    work["month"] = work.date.dt.strftime("%Y-%m")
    work.to_csv(OUT / "bybit_confirmed_requests.csv", index=False)
    api.LIMITER = api.RateLimiter(75)
    queue = list(work.groupby(["source", "symbol", "bybit", "contract", "month"]))
    queue.sort(
        key=lambda item: (not item[0][-1].startswith("2024"), item[0][-1], item[0][0])
    )
    receipts, requests = [], []
    with ThreadPoolExecutor(max_workers=42) as pool:
        futures = [pool.submit(recover, group) for group in queue]
        for index, future in enumerate(as_completed(futures), 1):
            results, attempts = future.result()
            receipts.extend(results)
            requests.extend(attempts)
            if index % 100 == 0 or index == len(futures):
                print("Bybit", index, len(futures), flush=True)
    pd.DataFrame(receipts, columns=["source", "symbol", "date", "rows"]).to_csv(
        OUT / "bybit_receipts.csv", index=False
    )
    pd.DataFrame(
        requests, columns=["source", "symbol", "bybit", "contract", "lo", "hi", "error"]
    ).to_csv(OUT / "bybit_request_log.csv", index=False)


if __name__ == "__main__":
    main()
