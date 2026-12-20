import numpy as np
import pandas as pd

from factor_common.profiles import resolve_profile
from Reinforcement_Learning import dfq_b1_controls as controls
from test_dfq_b1_factor import bars, shock


def test_frozen_d_contract_and_known_per_coin_quality_defect():
    ctx = bars(n=2)
    for coin in range(2):
        shock(ctx, 20, -1, .5, coin)
        ctx["close"].iloc[287, coin] = 103.
    ctx["low"] = ctx["close"] * .99
    ctx["high"] = ctx["close"] * 1.01
    ctx["trade_count"].iloc[100, 1] = np.nan
    assert controls.direct_control(ctx).notna().all().all()
    assert controls.event_controls(ctx).C_status.tolist() == ["triggered_nonzero", "input_missing"]


def test_placebo_exact_strata_and_prefix():
    a = pd.Timestamp("2024-06-30")
    dates = pd.date_range(a, periods=2)
    input_rows = pd.DataFrame({"date": dates.repeat(12), "instrument": [f"C{i:02d}" for i in range(12)]*2,
                               "C": np.tile(np.arange(12, dtype=float), 2), "quote_volume": 1.,
                               "sign": 1, "event_bar": 37})
    full = controls.placebo(input_rows)
    for _, row in full.groupby("date"):
        assert sorted(row.C) == sorted(row.P)
    assert full.P.ne(full.C).any()
    later_symbol = input_rows.iloc[[-1]].assign(instrument="NEW")
    extended = controls.placebo(pd.concat([input_rows, later_symbol]))
    pd.testing.assert_frame_equal(full[full.date.eq(a)], extended[extended.date.eq(a)])
    assert controls.persistence(full, "P", [(dates[0], dates[-1])]) == [1.]


def test_seven_targets_label_isolation_and_effective_membership(monkeypatch):
    from factor_common import backtest
    from factor_common.manager import FactorManager

    def error(*args, **kwargs):
        raise AssertionError("Return evaluation forbidden")
    monkeypatch.setattr(backtest, "run_target_backtest", error)
    monkeypatch.setattr(FactorManager, "evaluate", error)
    monkeypatch.setattr(pd, "read_hdf", error)
    ctx = bars(n=12)
    for i in range(12):
        shock(ctx, 25, -1, (i+1)/13, i)
        ctx["close"].iloc[24, i] = 100*np.exp((12-i)/130)
    ev = controls.event_controls(ctx)
    c = ev.pivot(index="date", columns="instrument", values="C")
    s = ev.pivot(index="date", columns="instrument", values="S")
    b, d = c**2, c**3
    yes = c.notna()
    profile = resolve_profile("perp_1d", {"n_groups": 5, "group_tie_policy": "symmetric_fractional"})
    frozen = controls.D.read_bytes()
    changed = dict(ctx)
    changed["validation_labels"] = object()
    changed["confirmation_labels"] = object()
    pd.testing.assert_frame_equal(controls.event_controls(changed), ev)
    result = controls.target_accounts(b,c,d,s,yes,yes,yes,ev,profile)
    assert len(result["target"]) == 7 and result["support_pass"].all()
    pd.testing.assert_frame_equal(result["score"]["B"], result["score"]["Z"])
    pd.testing.assert_frame_equal(result["target"]["B"], result["target"]["Z"])
    for frame in result["target"].values():
        np.testing.assert_allclose(frame.abs().sum(axis=1), 1)
        np.testing.assert_allclose(frame.sum(axis=1), 0, atol=1e-12)
    # Synthetic membership changes and delisting/quality exclusions act before z-scoring.
    pit = yes.copy()
    pit.iloc[0, 0] = False
    quality = yes.copy()
    quality.iloc[0, 1] = False
    limited = controls.target_accounts(b,c,d,s,pit,quality,yes,ev,profile)
    assert limited["support"].to_numpy().sum() == 10
    assert not limited["support"].iloc[0, :2].any()
    assert controls.D.read_bytes() == frozen
