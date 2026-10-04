import numpy as np
import pandas as pd

from outputs.superalpha_three_leg_20260930.SuperAlpha_GP_ThreeLeg_Factor import combine_rank_legs


def test_combine_rank_legs_orients_and_requires_all_three():
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    cols = ["A", "B", "C"]
    first = pd.DataFrame([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]], index=dates, columns=cols)
    second = pd.DataFrame([[1.0, 2.0, 3.0], [1.0, np.nan, 3.0]], index=dates, columns=cols)
    third = pd.DataFrame([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], index=dates, columns=cols)

    got = combine_rank_legs((first, second, third), (-1, 1, 1))

    assert got.loc[dates[0], "C"] == 1.0
    assert got.loc[dates[0], "A"] == 1.0 / 3.0
    assert np.isnan(got.loc[dates[1], "B"])


def test_combine_rank_legs_early_dates_ignore_later_rows():
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    base = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], index=dates, columns=["A", "B", "C"])
    full = combine_rank_legs((base, base, base), (1, 1, 1))
    truncated = combine_rank_legs((base.iloc[:1], base.iloc[:1], base.iloc[:1]), (1, 1, 1))

    pd.testing.assert_series_equal(full.iloc[0], truncated.iloc[0], check_names=False)
