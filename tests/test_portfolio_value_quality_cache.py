import numpy as np
import pandas as pd

import portfolio.walkforward_data as data
from factor_common.loader import load_factor
from factor_common.value_engine import compute_factor


class Provider:
    def __init__(self, end):
        self.dates = pd.date_range("2023-12-25", end, name="date")
        self.prices = pd.DataFrame(np.arange(len(self.dates) * 3).reshape(-1, 3) + 10.,
                                   index=self.dates, columns=["A", "B", "C"])
        self.quality_calls = 0

    def get_single_data(self, field, *, start, end):
        return self.prices.loc[start:end].copy()

    def get_universe(self, *, start, end):
        return self.prices.loc[start:end].notna()

    def get_quality(self, *, start, end, symbols):
        self.quality_calls += 1
        dates = self.prices.loc[start:end].index
        index = pd.MultiIndex.from_product([dates, symbols], names=["date", "instrument"])
        result = pd.DataFrame({"has_complete_kline": True, "has_placeholder_kline": False,
                               "funding_coverage_status": "complete"}, index=index)
        result.loc[(pd.Timestamp("2024-01-03"), "B"), "has_placeholder_kline"] = True
        return result


def test_value_quality_cache_reuses_flags_across_warmups_without_mutating_raw_provider():
    raw = Provider("2024-01-10")
    cached = data._ValueQualityCache(raw, start="2023-12-25", end="2024-01-10")
    a = cached.get_quality(start="2023-12-27", end="2024-01-08", symbols=["A", "B", "C"])
    b = cached.get_quality(start="2024-01-01", end="2024-01-10", symbols=["B", "A"])
    assert raw.quality_calls == 1
    expected = raw.get_quality(start="2024-01-01", end="2024-01-10", symbols=["B", "A"])
    pd.testing.assert_frame_equal(b, expected[list(data._ValueQualityCache.FIELDS)])
    assert b.loc[(pd.Timestamp("2024-01-03"), "B"), "has_placeholder_kline"]
    b.iloc[0, 0] = False
    assert cached.get_quality(start="2024-01-01", end="2024-01-10", symbols=["B", "A"]).iloc[0, 0]
    # The raw account provider retains the complete funding-quality contract.
    assert "funding_coverage_status" in raw.get_quality(start="2024-01-01", end="2024-01-10", symbols=["A"])


def test_cached_quality_preserves_factor_values_and_cutoff_replay(tmp_path):
    module = tmp_path / "quality_example.py"
    module.write_text("TYPE='regular'\nMETA=dict(factor_name='quality_example',author='test',level='daily',category='test',description='test')\n"
                      "SETTING=dict(data_needed=['close'],universe='historical_top50',warmup_bars=3,preprocessing='none',params={},factor_direction=1,context_eligible=True)\n"
                      "def calc_factor(ctx):\n    return ctx['close'].where(ctx['__eligible__']).rolling(3,min_periods=3).mean()\n")
    spec = load_factor(module)
    raw = Provider("2024-01-10")
    cached = data._ValueQualityCache(raw, start="2023-12-25", end="2024-01-10")
    original, original_diag = compute_factor(spec, raw, start="2024-01-01", end="2024-01-10")
    full, diag = compute_factor(spec, cached, start="2024-01-01", end="2024-01-10")
    pd.testing.assert_frame_equal(full, original)
    assert diag == original_diag
    cut = data._ValueQualityCache(Provider("2024-01-06"), start="2023-12-25", end="2024-01-06")
    replay, _ = compute_factor(spec, cut, start="2024-01-01", end="2024-01-06")
    pd.testing.assert_frame_equal(full.loc[:"2024-01-06"], replay)
