"""Recover missing exchange observations for the CMC100 external daily panel."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZipFile
import hashlib
import io

import numpy as np
import pandas as pd

from scripts import backfill_bybit_cmc50_oi5m_full as native
from scripts import backfill_cmc100_p0 as p0
from scripts import backfill_cmc50_premium_5m as premium
from scripts import backfill_cmc50_spot_5m as spot
from scripts import build_cmc100_external_daily as panel
from scripts import parse_cmc50_metrics_extra as metrics

OUT = Path("outputs/cmc100_external_gap_repair")
DATA = Path("data/cmc100_external_gap_repair")
BASE = Path("data/external_daily_cmc100")
WARMUP = pd.Timestamp("2023-07-05")
DAY = pd.Timedelta(days=1)
SOURCE_FIELDS = {
    "metrics": "oi_chg_intraday_1d",
    "premium": "premium_mean_1d",
    "spot": "spot_taker_quote_ratio_1d",
    "oi_5m": "bybit_oi_chg_intraday_1d",
    "funding": "bybit_funding_mean_1d",
    "kline_d": "bybit_price_gap_1d",
}


def plan():
    dates = pd.date_range(panel.START, panel.END)
    first = pd.read_parquet(BASE / "oi_chg_intraday_1d.parquet")
    active = panel.universe_mask(dates, first.columns)
    warm_symbols = active.loc["2024-01-02"]
    rows = []
    for source, field in SOURCE_FIELDS.items():
        current = pd.read_parquet(BASE / f"{field}.parquet").reindex_like(active)
        need = ~np.isfinite(current) & active
        if source in {"metrics", "oi_5m"}:
            prev_needed = active.set_axis(active.index - DAY).reindex(
                active.index, fill_value=False
            )
            need |= ~np.isfinite(current) & prev_needed
        for date, symbol in need.stack().loc[lambda x: x].index:
            rows.append(
                (source, symbol, date, "month_start" if date.day == 1 else "source_gap")
            )
        for symbol in warm_symbols[warm_symbols].index:
            for date in pd.date_range(WARMUP, panel.START, inclusive="left"):
                rows.append((source, symbol, date, "warmup"))
    return pd.DataFrame(
        rows, columns=["source", "symbol", "date", "reason"]
    ).sort_values(["date", "symbol"])


def spot_archive(symbol, month):
    name = f"{symbol}-5m-{month}.zip"
    url = f"{spot.VISION}/data/spot/monthly/klines/{quote(symbol, safe='')}/5m/{quote(name, safe='')}"
    payload = p0.download(url)
    if (
        hashlib.sha256(payload).hexdigest()
        != p0.download(url + ".CHECKSUM").decode().split()[0]
    ):
        raise ValueError("spot checksum mismatch")
    with ZipFile(io.BytesIO(payload)) as archive:
        (name,) = archive.namelist()
        return (
            pd.read_csv(archive.open(name), header=None, dtype=str)
            .fillna("")
            .to_numpy()
            .tolist()
        )


def spot_identity(symbol, rows, reference):
    frame = pd.DataFrame(rows, columns=spot.COLUMNS)
    if frame.empty or symbol not in reference:
        return False
    date = pd.to_datetime(frame.open_time_ms, unit="ms").dt.normalize()
    spot_close = frame.sort_values("open_time_ms").groupby(date).close.last()
    ratios = (spot_close / reference[symbol]).dropna()
    return bool(len(ratios) >= 3 and ratios.between(0.7, 1.3).mean() >= 0.9)


def recover(task, reference):
    (source, symbol, month), subset = task
    results, frames = [], []
    month_frame = None
    month_error = ""
    lower = native.ms(month)
    upper = native.ms(pd.Timestamp(month) + pd.offsets.MonthBegin())
    if source == "spot":
        if symbol == "LITUSDT":
            month_error = "same code has different spot asset"
        else:
            try:
                rows, _ = spot.validate(spot_archive(symbol, month), lower, upper)
                found = [
                    row
                    for ts, row in rows.items()
                    if not (symbol == "SUSDT" and ts < native.ms("2025-01-16 08:00"))
                    and not (
                        symbol == "FTMUSDT" and ts >= native.ms("2025-01-13 03:00")
                    )
                ]
                if not spot_identity(symbol, found, reference):
                    raise ValueError("spot identity lacks matching perpetual prices")
                month_frame = pd.DataFrame(found, columns=spot.COLUMNS)
            except Exception as error:
                month_error = str(error)
    if source == "premium":
        try:
            month_frame = p0.candle_frame(
                p0.archive(symbol, "premium_5m", "monthly", month), "premium_5m"
            )
        except Exception as error:
            month_error = str(error)
    for entry in subset.itertuples(index=False):
        date = entry.date.strftime("%Y-%m-%d")
        lo = native.ms(entry.date)
        hi = lo + native.DAY
        error = month_error
        frame = pd.DataFrame()
        try:
            if source == "metrics":
                content = p0.archive(symbol, "metrics_5m", "daily", date)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / symbol / f"{symbol}-metrics-{date}.zip"
                    path.parent.mkdir()
                    path.write_bytes(content)
                    rows, meta = metrics.parse_zip(path)
                    frame = pd.DataFrame(rows, columns=metrics.COLS)
                    error = meta["error"]
                frame = frame.loc[frame.ts.mod(native.BAR).eq(0)]
            elif source == "spot":
                if month_frame is not None:
                    frame = month_frame.loc[
                        month_frame.open_time_ms.between(lo, hi - 1)
                    ]
            else:
                if month_frame is not None:
                    frame = month_frame.loc[month_frame.ts.between(lo, hi - 1)]
                if len(frame) < 288:
                    try:
                        extra = p0.candle_frame(
                            p0.archive(symbol, "premium_5m", "daily", date),
                            "premium_5m",
                        )
                        frame = pd.concat(
                            [frame, extra], ignore_index=True
                        ).drop_duplicates("ts")
                    except Exception as exc:
                        error = str(exc)
                if len(frame) < 288:
                    try:
                        raw, _ = premium.rest(symbol, date)
                        values, _ = premium.validate(raw, lo, hi, "rest")
                        extra = pd.DataFrame(
                            values.values(),
                            columns=[
                                "ts",
                                "open",
                                "high",
                                "low",
                                "close",
                                "close_ts",
                                "source",
                            ],
                        )
                        frame = pd.concat(
                            [frame, extra], ignore_index=True
                        ).drop_duplicates("ts")
                    except Exception as exc:
                        error = str(exc)
                if len(frame):
                    frame = frame.loc[frame.ts.between(lo, hi - 1)]
        except Exception as exc:
            error = str(exc)
        usable = (
            len(frame)
            if source != "premium" or frame.empty
            else int(frame.close.ne(0).sum())
        )
        results.append((source, symbol, date, entry.reason, len(frame), usable, error))
        if len(frame):
            frames.append(frame)
    if frames:
        timestamp = "open_time_ms" if source == "spot" else "ts"
        native.atomic(
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(timestamp)
            .sort_values(timestamp),
            DATA / source / symbol / f"{month}.parquet",
        )
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = plan()
    tasks.to_csv(OUT / "source_gap_plan.csv", index=False)
    print(tasks.groupby(["source", "reason"]).size(), flush=True)
    from factor_common.data_provider import DataProvider

    provider = DataProvider(str(panel.H5))
    reference = provider.get_single_data("close", start=WARMUP, end=panel.END)
    selects = tasks[tasks.source.isin(["metrics", "premium", "spot"])].copy()
    selects["month"] = selects.date.dt.strftime("%Y-%m")
    groups = list(selects.groupby(["source", "symbol", "month"]))
    groups.sort(key=lambda item: (not item[0][2].startswith("2024"), item[0]))
    cols = ["source", "symbol", "date", "reason", "rows", "usable", "error"]
    with (
        (OUT / "binance_receipts.csv").open("w") as handle,
        ThreadPoolExecutor(max_workers=22) as pool,
    ):
        pd.DataFrame(columns=cols).to_csv(handle, index=False)
        work = partial(recover, reference=reference)
        futures = [pool.submit(work, group) for group in groups]
        for index, job in enumerate(as_completed(futures), 1):
            pd.DataFrame(job.result(), columns=cols).to_csv(
                handle, index=False, header=False
            )
            if index % 100 == 0 or index == len(futures):
                handle.flush()
                print("Binance", index, len(futures), flush=True)


if __name__ == "__main__":
    main()
