"""Fill available Binance spot days in the still unpublished monthly partition."""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from factor_common.data_provider import DataProvider
from scripts import backfill_cmc50_spot_5m as spot
from scripts import build_cmc100_external_daily as panel
from scripts import backfill_bybit_cmc50_oi5m_full as native
from scripts.backfill_cmc100_external_gaps import DATA, OUT, spot_identity

MONTH = "2026-12"


def work(item, reference):
    symbol, group = item
    results, all_rows = [], {}
    if symbol == "LITUSDT":
        return [
            (symbol, str(day.date()), 0, "spot identity unconfirmed")
            for day in group.date
        ]
    bounds = spot.spot_bounds(symbol)
    if bounds[0] is None:
        return [(symbol, str(day.date()), 0, bounds[2]) for day in group.date]
    eligible = sorted(
        native.ms(t)
        for t in group.date
        if native.ms(t) <= bounds[1] and native.ms(t) + native.DAY > bounds[0]
    )
    windows = []
    for lo in eligible:
        if windows and windows[-1][1] == lo and lo - windows[-1][0] < 3 * native.DAY:
            windows[-1] = (windows[-1][0], lo + native.DAY)
        else:
            windows.append((lo, lo + native.DAY))
    for lo, hi in windows:
        bars, _ = spot.validate(spot.spot_api(symbol, lo, hi, 1000), lo, hi)
        all_rows.update(bars)
    confirmed = spot_identity(symbol, list(all_rows.values()), reference)
    if confirmed:
        frame = pd.DataFrame(all_rows.values(), columns=spot.COLUMNS).sort_values(
            "open_time_ms"
        )
        native.atomic(frame, DATA / "spot" / symbol / f"{MONTH}-rest.parquet")
    for day in group.date:
        lo = native.ms(day)
        count = sum(lo <= ts < lo + native.DAY for ts in all_rows) if confirmed else 0
        results.append(
            (
                symbol,
                str(day.date()),
                count,
                "" if confirmed else "spot identity unavailable",
            )
        )
    return results


def main():
    tasks = pd.read_csv(OUT / "source_gap_plan.csv", parse_dates=["date"])
    tasks = tasks.loc[
        tasks.source.eq("spot") & tasks.date.dt.strftime("%Y-%m").eq(MONTH)
    ]
    reference = DataProvider(str(panel.H5)).get_single_data(
        "close", start=MONTH + "-01", end=panel.END
    )
    output = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = {
            pool.submit(work, task, reference): task for task in tasks.groupby("symbol")
        }
        for future, (symbol, group) in jobs.items():
            try:
                output.extend(future.result())
            except Exception as error:
                output.extend(
                    (symbol, str(day.date()), 0, str(error)) for day in group.date
                )
    pd.DataFrame(output, columns=["symbol", "date", "rows", "error"]).to_csv(
        OUT / "spot_tail_receipts.csv", index=False
    )


if __name__ == "__main__":
    main()
