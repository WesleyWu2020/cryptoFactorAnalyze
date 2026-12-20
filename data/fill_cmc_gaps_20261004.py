"""定向回补 cmc100_daily / cmc100_constituents 的历史缺口。

只重抓缺口所在区间（2024-03-01 ~ 2025-12-31），复用 pipeline 的
日期裁剪、有效性校验与按日 upsert 逻辑，不触碰其他表。
"""

import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from data.crypto_quant.store import CryptoQuantStore
from data.update_crypto_quant import build_pipeline

START, END = date(2024, 3, 1), date(2025, 12, 31)
STORE_PATH = PROJECT_ROOT / "data" / "crypto_quant.h5"


def main():
    pipeline = build_pipeline(STORE_PATH, cmc_keyless=True)
    store = CryptoQuantStore(STORE_PATH)

    added = {"cmc100_daily": 0, "cmc100_constituents": 0}
    skipped = {"daily_bad": 0, "members_empty": 0}

    def merge(daily: pd.DataFrame, members: pd.DataFrame, _through: date | None = None) -> None:
        daily = pipeline._clip_date_frame(daily, "date", START, END)
        members = pipeline._clip_date_frame(members, "date", START, END)
        # 缺口日期 CMC 历史接口只返回 99/100 个成分（pipeline 的严格校验会整
        # 日拒绝）。这里改用宽松口径：指数快照唯一且 index_value 有效即入库；
        # 成分按接口原样写入（99 成员也写，只对校验可见的配对起增量作用）。
        daily_dates = pd.to_datetime(daily["date"], errors="coerce", utc=True).dt.date
        good = []
        for current in sorted(set(daily_dates.dropna())):
            snap = daily.loc[daily_dates == current]
            if len(snap) == 1 and pd.notna(snap["index_value"].iloc[0]):
                good.append(current)
            else:
                skipped["daily_bad"] += 1
        daily = daily[daily_dates.isin(good)]
        member_dates = pd.to_datetime(members["date"], errors="coerce", utc=True).dt.date
        members = members[member_dates.isin(set(good))]
        if not daily.empty:
            pipeline._replace_cmc_dates(store, "cmc100_daily", daily)
            added["cmc100_daily"] += len(daily)
        if members.empty:
            skipped["members_empty"] += 1
        else:
            pipeline._replace_cmc_dates(store, "cmc100_constituents", members)
            added["cmc100_constituents"] += len(members)

    daily, members = pipeline.cmc_source.fetch_history(START, END, on_page=merge)
    merge(daily, members)
    print(f"回补完成: cmc100_daily {added['cmc100_daily']} 行, "
          f"cmc100_constituents {added['cmc100_constituents']} 行, "
          f"跳过 {skipped}")


if __name__ == "__main__":
    main()
