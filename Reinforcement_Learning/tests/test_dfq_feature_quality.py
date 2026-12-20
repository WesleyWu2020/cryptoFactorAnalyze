import numpy as np
import pandas as pd

from Reinforcement_Learning.dfq_improvements.feature_quality import assess, resolve, synchronize


def bars(days=3):
    stamps = pd.date_range("2025-08-28", periods=288 * days, freq="5min")
    open_price = 100 * np.exp(np.arange(len(stamps)) * .0001)
    return pd.DataFrame({
        "date": stamps, "close_time": stamps + pd.Timedelta(minutes=5, milliseconds=-1),
        "open": open_price, "close": open_price, "high": open_price, "low": open_price,
        "quote_volume": 100., "volume": 1., "trade_count": 1,
        "taker_buy_base_volume": .5, "taker_buy_quote_volume": np.resize([20., 40., 80.], len(stamps)),
    })


def assess_fixture(frame):
    return assess(frame, (), pd.Timestamp("2025-08-28"), pd.Timestamp("2025-08-30"))


def test_synchronous_zero_keeps_fields_only_in_d2():
    frame = bars()
    frame.loc[300:302, ["quote_volume", "volume", "trade_count", "taker_buy_base_volume",
                        "taker_buy_quote_volume"]] = 0
    item = assess_fixture(frame)
    events = synchronize({str(i): item for i in range(20)})
    assert events.index.tolist() == frame.date.iloc[300:303].tolist()
    d1, checks = resolve(item, events, allow_synchronous=False)
    d2, resolved = resolve(item, events, allow_synchronous=True)
    assert d1.loc["2025-08-29"].isna().all()
    assert checks.loc["2025-08-29", "rv_5m"] == "synchronous_zero"
    assert pd.isna(d1.loc["2025-08-30", "overnight_gap"])
    assert d2.loc["2025-08-29"].notna().all()
    assert resolved.loc["2025-08-29", "share_pairs"] == 283


def test_missing_duplicate_and_constant_legs():
    frame = bars()
    frame.loc[:287, ["taker_buy_quote_volume"]] = 50.
    frame.loc[300, "date"] = frame.loc[299, "date"]
    item = assess_fixture(frame.drop(index=800))
    d1, q = resolve(item, synchronize({"A": item}), allow_synchronous=False)
    assert q.loc["2025-08-28", "rv_5m"] == "valid"
    assert q.loc["2025-08-28", "taker_imbalance_autocorr"] == "insufficient_field_data"
    assert d1.loc["2025-08-29":].isna().all(axis=None)


def test_prefix_and_prior_calendar_day():
    frame = bars()
    wide = assess_fixture(frame)
    earlier = assess_fixture(frame.iloc[:288])
    broken = assess_fixture(frame.drop(index=range(288, 576)))
    events = synchronize({"A": wide})
    full = resolve(wide, events, allow_synchronous=False)[0]
    prefix = resolve(earlier, events, allow_synchronous=False)[0]
    pd.testing.assert_frame_equal(full.iloc[:1], prefix.iloc[:1])
    assert pd.isna(resolve(broken, events, allow_synchronous=False)[0].loc["2025-08-30", "overnight_gap"])
