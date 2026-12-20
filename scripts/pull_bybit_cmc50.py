"""Pull Bybit public market data for the CMC50 research roster (cross-venue orthogonal data).

Endpoints (public, no key required):
  /v5/market/funding/history      -> funding/{symbol}.parquet   (ts, funding_rate)
  /v5/market/open-interest        -> oi_1h/{symbol}.parquet     (ts, oi, oi_value)   intervalTime=1h
                                     oi_5m/{symbol}.parquet     (ts, oi, oi_value)   windowed or incremental
  /v5/market/kline                -> kline_d/{symbol}.parquet   (ts, open, high, low, close, volume, turnover)
  /v5/market/account-ratio        -> ratio_1d/{symbol}.parquet  (ts, buy_ratio, sell_ratio)
  /v5/market/tickers              -> snapshots/tickers_{date}.parquet

Design:
  * resumable / incremental: merges with existing per-symbol parquet, dedupes by ts
  * token-bucket rate limit, retries with backoff
  * writes coverage.csv + summary.json under the dataset root
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT = Path("data/bybit_cmc50")
AUDIT = Path("outputs/cmc50_source_audit")
BASE = "https://api.bybit.com"
ROSTER = AUDIT / "oi_cmc50_final_coverage.csv"
DEFAULT_START = "2024-01-01"
DAY_MS = 86_400_000

LOCAL = threading.local()


class RateLimiter:
    def __init__(self, rate_per_s: float = 8.0):
        self.interval = 1.0 / rate_per_s
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            if now < self.next_at:
                delay = self.next_at - now
            else:
                delay = 0.0
            self.next_at = max(now, self.next_at) + self.interval
        if delay > 0:
            time.sleep(delay)


LIMITER = RateLimiter()


def session():
    if not hasattr(LOCAL, "s"):
        s = requests.Session()
        LOCAL.s = s
    return LOCAL.s


def get(path: str, params: dict, retries: int = 5):
    last = None
    for attempt in range(retries):
        LIMITER.wait()
        try:
            r = session().get(BASE + path, params=params, timeout=(8, 25))
            r.raise_for_status()
            payload = r.json()
            code = payload.get("retCode")
            if code == 0:
                return payload.get("result", {})
            if code in (10006, 10018):  # rate limit
                time.sleep(1.5 * (attempt + 1))
                last = f"retCode={code} {payload.get('retMsg')}"
                continue
            raise RuntimeError(f"retCode={code} {payload.get('retMsg')}")
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"request failed after {retries} tries: {path} {params}: {last}")


def to_ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


def fmt_ms(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def merge_write(path: Path, frame: pd.DataFrame, schema: pa.Schema):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        old = pq.read_table(path).to_pandas()
        frame = pd.concat([old, frame], ignore_index=True)
    frame = frame.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    tmp.replace(path)
    return len(frame)


def last_ts(path: Path, default: int) -> int:
    if path.is_file():
        table = pq.read_table(path, columns=["ts"])
        if table.num_rows:
            return int(table.column("ts").to_pandas().max())
    return default


FUNDING_SCHEMA = pa.schema([("ts", pa.int64()), ("funding_rate", pa.float64())])
OI_SCHEMA = pa.schema([("ts", pa.int64()), ("oi", pa.float64()), ("oi_value", pa.float64())])
KLINE_SCHEMA = pa.schema(
    [(n, pa.float64()) for n in ("open", "high", "low", "close", "volume", "turnover")] + [("ts", pa.int64())]
)
RATIO_SCHEMA = pa.schema([("ts", pa.int64()), ("buy_ratio", pa.float64()), ("sell_ratio", pa.float64())])


def pull_funding(symbol: str, start_ms: int, end_ms: int, *, path: Path | None = None):
    if path is None:
        path = ROOT / "funding" / f"{symbol}.parquet"
    rows, end = [], end_ms
    while True:
        res = get(
            "/v5/market/funding/history",
            dict(category="linear", symbol=symbol, limit=200, endTime=end),
        )
        batch = res.get("list") or []
        if not batch:
            break
        ts = [int(x["fundingRateTimestamp"]) for x in batch]
        for x in batch:
            rows.append(dict(ts=int(x["fundingRateTimestamp"]), funding_rate=float(x["fundingRate"])))
        if min(ts) <= start_ms or len(batch) < 200:
            break
        end = min(ts) - 1
    frame = pd.DataFrame(rows, columns=["ts", "funding_rate"])
    if not frame.empty:
        frame = frame.loc[frame.ts.ge(start_ms) & frame.ts.le(end_ms)]
        # merge with existing (incremental)
        if path.is_file():
            old = pq.read_table(path).to_pandas()
            frame = pd.concat([old, frame], ignore_index=True)
        frame = frame.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
        table = pa.Table.from_pandas(frame, schema=FUNDING_SCHEMA, preserve_index=False)
        write_table(path, table)
    return dict(symbol=symbol, rows=len(frame), path=str(path))


def write_table(path: Path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    tmp.replace(path)


def pull_oi(symbol: str, interval: str, start_ms: int, end_ms: int, folder: str, incremental: bool):
    path = ROOT / folder / f"{symbol}.parquet"
    cursor = None
    rows = []
    while True:
        params = dict(category="linear", symbol=symbol, intervalTime=interval, limit=200)
        if cursor:
            params["cursor"] = cursor
        else:
            params["endTime"] = end_ms
        res = get("/v5/market/open-interest", params)
        batch = res.get("list") or []
        if not batch:
            break
        ts = []
        for x in batch:
            t = int(x["timestamp"])
            ts.append(t)
            rows.append(dict(ts=t, oi=float(x["openInterest"]), oi_value=float(x.get("openInterestValue") or "nan")))
        lo = min(ts)
        if lo <= start_ms:
            break
        cursor = res.get("nextPageCursor")
        if not cursor:
            break
    frame = pd.DataFrame(rows, columns=["ts", "oi", "oi_value"])
    if not frame.empty:
        frame = frame.loc[frame.ts.ge(start_ms) & frame.ts.le(end_ms)]
        if path.is_file():
            old = pq.read_table(path).to_pandas()
            frame = pd.concat([old, frame], ignore_index=True)
        frame = frame.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
        write_table(path, pa.Table.from_pandas(frame, schema=OI_SCHEMA, preserve_index=False))
    return dict(symbol=symbol, rows=len(frame), path=str(path))


def pull_kline(symbol: str, start_ms: int, end_ms: int, *, path: Path | None = None):
    if path is None:
        path = ROOT / "kline_d" / f"{symbol}.parquet"
    rows, end = [], end_ms
    while True:
        res = get(
            "/v5/market/kline",
            dict(category="linear", symbol=symbol, interval="D", start=start_ms, end=end, limit=1000),
        )
        batch = res.get("list") or []
        if not batch:
            break
        ts = [int(x[0]) for x in batch]
        for x in batch:
            rows.append(
                dict(
                    ts=int(x[0]),
                    open=float(x[1]),
                    high=float(x[2]),
                    low=float(x[3]),
                    close=float(x[4]),
                    volume=float(x[5]),
                    turnover=float(x[6]),
                )
            )
        # Bybit returns klines newest-first within [start, end]; page backwards from the oldest row
        if min(ts) <= start_ms or len(batch) < 1000:
            break
        end = min(ts) - DAY_MS
        if end < start_ms:
            break
    frame = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "turnover"])
    if not frame.empty:
        frame = frame.loc[frame.ts.ge(start_ms) & frame.ts.le(end_ms)]
        if path.is_file():
            old = pq.read_table(path).to_pandas()
            frame = pd.concat([old, frame], ignore_index=True)
        frame = frame.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
        write_table(path, pa.Table.from_pandas(frame, schema=KLINE_SCHEMA, preserve_index=False))
    return dict(symbol=symbol, rows=len(frame), path=str(path))


def pull_ratio(symbol: str, start_ms: int, end_ms: int):
    path = ROOT / "ratio_1d" / f"{symbol}.parquet"
    rows, cursor = [], None
    while True:
        params = dict(category="linear", symbol=symbol, period="1d", limit=500)
        if cursor:
            params["cursor"] = cursor
        res = get("/v5/market/account-ratio", params)
        batch = res.get("list") or []
        if not batch:
            break
        ts = []
        for x in batch:
            t = int(x["timestamp"])
            ts.append(t)
            rows.append(dict(ts=t, buy_ratio=float(x["buyRatio"]), sell_ratio=float(x["sellRatio"])))
        if min(ts) <= start_ms:
            break
        cursor = res.get("nextPageCursor")
        if not cursor:
            break
    frame = pd.DataFrame(rows, columns=["ts", "buy_ratio", "sell_ratio"])
    if not frame.empty:
        frame = frame.loc[frame.ts.ge(start_ms) & frame.ts.le(end_ms)]
        if path.is_file():
            old = pq.read_table(path).to_pandas()
            frame = pd.concat([old, frame], ignore_index=True)
        frame = frame.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)
        write_table(path, pa.Table.from_pandas(frame, schema=RATIO_SCHEMA, preserve_index=False))
    return dict(symbol=symbol, rows=len(frame), path=str(path))


def snapshot_tickers():
    res = get("/v5/market/tickers", dict(category="linear"))
    batch = res.get("list") or []
    frame = pd.DataFrame(batch)
    out = ROOT / "snapshots" / f"tickers_{datetime.now(timezone.utc).strftime('%Y%m%d')}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    return dict(rows=len(frame), path=str(out))


def symbol_map():
    roster = pd.read_csv(ROSTER, usecols=["symbol"]).drop_duplicates().sort_values("symbol")
    tot, cursor = [], None
    while True:
        params = dict(category="linear", limit=1000)
        if cursor:
            params["cursor"] = cursor
        res = get("/v5/market/instruments-info", params)
        tot += res.get("list") or []
        cursor = res.get("nextPageCursor")
        if not cursor or len(res.get("list") or []) < 1000:
            break
    bybit = {x["symbol"]: x for x in tot}
    rows = []
    for sym in roster.symbol:
        info = bybit.get(sym)
        rows.append(
            dict(
                binance_symbol=sym,
                bybit_symbol=sym if info else None,
                available=bool(info),
                launch_ts=int(info["launchTime"]) if info else None,
                funding_interval_min=int(info.get("fundingInterval") or 0) if info else None,
                status=info.get("status") if info else "not_listed",
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "meta" / "symbols.csv", index=False)
    return frame


def _incremental(folder: str, symbol: str, step_ms: int, start_ms: int) -> int:
    path = ROOT / folder / f"{symbol}.parquet"
    if path.is_file():
        table = pq.read_table(path, columns=["ts"])
        if table.num_rows:
            return max(start_ms, int(table.column("ts").to_pandas().max()) + step_ms)
    return start_ms


REFRESH = False


def run_task(args):
    task, symbol, extra = args
    if task == "funding":
        s = extra["start_ms"] if REFRESH else _incremental("funding", symbol, 1, extra["start_ms"])
        return pull_funding(symbol, s, extra["end_ms"])
    if task == "oi1h":
        s = extra["start_ms"] if REFRESH else _incremental("oi_1h", symbol, 3_600_000, extra["start_ms"])
        return pull_oi(symbol, "1h", s, extra["end_ms"], "oi_1h", True)
    if task == "kline":
        s = extra["start_ms"] if REFRESH else _incremental("kline_d", symbol, DAY_MS, extra["start_ms"])
        return pull_kline(symbol, s, extra["end_ms"])
    if task == "ratio1d":
        s = extra["start_ms"] if REFRESH else _incremental("ratio_1d", symbol, DAY_MS, extra["start_ms"])
        return pull_ratio(symbol, s, extra["end_ms"])
    if task == "oi5m":
        return pull_oi(symbol, "5min", extra["start_ms"], extra["end_ms"], "oi_5m", False)
    raise ValueError(task)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="funding,kline,ratio1d,oi1h,oi5m,tickers")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD; default: incremental from local max or 2024-01-01")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD (inclusive end-of-day UTC); default: now")
    parser.add_argument("--oi5m-start", default="2026-06-08")
    parser.add_argument("--oi5m-end", default="2026-09-22")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--refresh", action="store_true", help="ignore existing parquet and re-pull the full range")
    args = parser.parse_args()
    global LIMITER, REFRESH
    LIMITER = RateLimiter(args.rate)
    REFRESH = args.refresh

    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "meta").mkdir(parents=True, exist_ok=True)
    symbols = symbol_map()
    avail = symbols.loc[symbols.available].bybit_symbol.tolist()
    start_ms = to_ms(args.start or DEFAULT_START)
    end_ms = to_ms(args.end) + DAY_MS - 1 if args.end else int(time.time() * 1000)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"symbols available={len(avail)}/{len(symbols)} tasks={tasks}", flush=True)

    results = []
    for task in tasks:
        if task == "tickers":
            r = snapshot_tickers()
            print("tickers snapshot", r, flush=True)
            continue
        t_start, t_end = start_ms, end_ms
        if task == "oi5m":
            t_start, t_end = to_ms(args.oi5m_start), to_ms(args.oi5m_end) + DAY_MS - 1
        jobs = [(task, s, dict(start_ms=t_start, end_ms=t_end)) for s in avail]
        done = 0
        with ThreadPoolExecutor(args.workers) as pool:
            for res in pool.map(run_task, jobs):
                results.append(dict(task=task, **res))
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    print(f"{task}: {done}/{len(jobs)}", flush=True)
    pd.DataFrame(results).to_csv(ROOT / "coverage_partial.csv", index=False)
    summary = dict(
        finished_at=datetime.now().isoformat(timespec="seconds"),
        tasks=tasks,
        symbols_available=len(avail),
        symbols_total=len(symbols),
        start=args.start or DEFAULT_START,
        end=args.end or "now",
        row_counts=pd.DataFrame(results).groupby("task").rows.sum().to_dict() if results else {},
    )
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
