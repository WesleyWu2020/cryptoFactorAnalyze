"""Backfill Bybit native market history for confirmed historical CMC100 contracts."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import pandas as pd

from scripts import backfill_bybit_cmc50_oi5m_full as oi
from scripts import pull_bybit_cmc50 as api

UNIVERSE = Path("outputs/cmc100_expansion/universe_monthly_cmc100.csv")
OUT = Path("outputs/bybit_cmc100_backfill")
ROOT = Path("data/bybit_cmc100_backfill")


def membership(universe, cutoff):
    members = defaultdict(set)
    stop = cutoff.ceil("D")
    for row in universe.itertuples(index=False):
        end = (
            min(stop, row.effective_end_date)
            if pd.notna(row.effective_end_date)
            else stop
        )
        for day in pd.date_range(row.effective_date, end, inclusive="left"):
            members[day].add(row.binance_symbol)
    return members


def run_oi(tasks, expected, confirmed, cutoff):
    output = OUT / "oi_5m"
    output.mkdir(exist_ok=True)
    oi.validate_sample(output)
    assert len(tasks) == len({key[1:] for key in tasks})
    print("OI sample passed, partitions", len(tasks), flush=True)
    work = partial(oi.run_partition, data_root=ROOT / "oi_5m", reusable_root=oi.DATA)
    queue = sorted(tasks.items(), key=lambda item: item[0][-1], reverse=True)
    observed = queried = errors = 0
    with ThreadPoolExecutor(max_workers=48) as pool:
        futures = [pool.submit(work, task) for task in queue]
        for index, future in enumerate(as_completed(futures), 1):
            rows, missing, failed = future.result()
            observed += rows
            queried += missing
            errors += failed
            if index % 100 == 0 or index == len(futures):
                print("OI", index, len(futures), observed, queried, errors, flush=True)
    totals = oi.summarize(
        tasks, expected, confirmed, cutoff, data_root=ROOT / "oi_5m", out_root=output
    )
    (output / "summary.json").write_text(json.dumps(totals, indent=2))
    print(totals, flush=True)


def verified_aliases(cutoff):
    pairs = [
        ("PUMPUSDT", 36507, "PUMPFUNUSDT", 2356, 1),
        ("NEIROUSDT", 32521, "1000NEIROCTOUSDT", 616, 1000),
        ("LITUSDT", 39125, "LITUSDT", 124, 1),
        ("LAYERUSDT", 35429, "SOLAYERUSDT", 2220, 1),
    ]
    registry = pd.read_csv(
        oi.MAP.with_name("bybit_contract_registry.csv"),
        parse_dates=["launch", "end"],
        date_format="mixed",
    )
    segments = pd.read_csv(
        oi.MAP,
        parse_dates=["segment_start_utc", "segment_end_utc"],
        date_format="mixed",
    )
    daily = pd.read_hdf("data/crypto_quant_cmc100.h5", "klines_daily", mode="r")
    live = oi.live_registry()
    published, evidence = [], []
    for binance, cmc_id, bybit, contract, multiplier in pairs:
        (record,) = registry.loc[
            registry.symbol.eq(bybit) & registry.id.eq(contract)
        ].itertuples(index=False)
        current = live[bybit, contract]
        assert int(current["launchTime"]) == oi.ms(record.launch)
        periods = segments.loc[
            segments.cmc_id.eq(cmc_id)
            & segments.binance_symbol.eq(binance)
            & segments.status.isin({"identity_review", "outside_bybit_contract"})
        ]
        assert len(periods)
        start = max(periods.segment_start_utc.min(), record.launch)
        stop = (
            min(cutoff.floor("D"), record.end)
            if pd.notna(record.end)
            else cutoff.floor("D")
        )
        reply = api.get(
            "/v5/market/kline",
            dict(
                category="linear",
                symbol=bybit,
                interval="D",
                limit=1000,
                start=oi.ms(start),
                end=oi.ms(stop) - 1,
            ),
        )
        assert reply.get("symbol", bybit) == bybit
        bybit_prices = pd.Series(
            {
                pd.Timestamp(int(row[0]), unit="ms"): float(row[4])
                for row in reply["list"]
            },
            name="bybit",
        ).sort_index()
        binance_prices = (
            daily.loc[daily.symbol.eq(binance) & daily.volume.gt(0)]
            .set_index("date")
            .close
        )
        paired = pd.concat(
            [binance_prices, bybit_prices], axis=1, join="inner"
        ).sort_index()
        in_scope = pd.Series(False, index=paired.index)
        for period in periods.itertuples():
            in_scope |= (paired.index >= period.segment_start_utc) & (
                paired.index < period.segment_end_utc
            )
        paired = paired.loc[in_scope]
        ratios = paired.bybit / paired.close / multiplier
        q05, q50, q95 = ratios.quantile([0.05, 0.50, 0.95])
        correlation = paired.pct_change().bybit.corr(paired.pct_change().close)
        assert len(paired) >= 20 and q05 >= 0.95 and q95 <= 1.05 and correlation > 0.98
        evidence.append(
            dict(
                binance_symbol=binance,
                bybit_symbol=bybit,
                contract_id=contract,
                cmc_id=cmc_id,
                bybit_price_multiplier=multiplier,
                matched_days=len(paired),
                normalized_ratio_p05=q05,
                normalized_ratio_median=q50,
                normalized_ratio_p95=q95,
                daily_return_correlation=correlation,
            )
        )
        for period in periods.itertuples():
            lower = max(period.segment_start_utc, record.launch)
            upper = period.segment_end_utc
            if pd.notna(record.end):
                upper = min(upper, record.end)
            if lower < upper:
                published.append(
                    dict(
                        binance_symbol=binance,
                        bybit_symbol=bybit,
                        bybit_instrument_id=contract,
                        segment_start_utc=lower,
                        segment_end_utc=upper,
                        bybit_launch_utc=record.launch,
                        bybit_delisting_utc=record.end,
                    )
                )
    result = pd.DataFrame(published)
    result.to_csv(OUT / "verified_mapping_additions.csv", index=False)
    pd.DataFrame(evidence).to_csv(OUT / "mapping_price_evidence.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["oi_5m", "daily"])
    parser.add_argument("--verify-aliases", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp("2026-12-18 13:10")
    universe = pd.read_csv(
        UNIVERSE, parse_dates=["effective_date", "effective_end_date"]
    )
    api.LIMITER = api.RateLimiter(85 if args.dataset == "oi_5m" else 12)
    additions = verified_aliases(cutoff) if args.verify_aliases else None
    tasks, expected, confirmed = oi.plan(
        cutoff, membership(universe, cutoff), additions
    )
    if args.dataset == "oi_5m":
        run_oi(tasks, expected, confirmed, cutoff)
    else:
        from scripts.backfill_bybit_cmc100_daily import run_daily

        run_daily(tasks, expected)


if __name__ == "__main__":
    main()
