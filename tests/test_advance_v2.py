import json
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from Reinforcement_Learning import advance_v2 as advance


def segments():
    return tuple(
        advance.Fold(start, start + pd.Timedelta(days=60))
        for start in pd.date_range("2024-04-01", periods=4, freq="61D")
    )


def sample():
    dates = pd.date_range("2024-04-01", periods=244)
    noise = np.random.default_rng(8).normal(0, 100, len(dates))
    return pd.Series(noise - noise.mean(), index=dates), pd.Series(0.05, index=dates)


def test_pure_and_near_threshold():
    net, ic = sample()
    settings = advance.Thresholds(3, 2, 1.80, draws=600)
    args = (ic, segments(), 4, 103, settings)
    first = advance.assess(net, *args)
    assert json.dumps(first, allow_nan=False) == json.dumps(advance.assess(net, *args))
    cutoff = max(first["z"] * first["bootstrap_se_bp"], first["economic_cutoff_bp"])
    below, above = [advance.assess(net + cutoff + offset, *args) for offset in (-1e-6, 1e-6)]
    assert [below["status"], above["status"]] == ["not_passed", "passed"]
    for key in ("z", "s_floor", "economic_cutoff_bp"):
        assert below[key] == above[key]


@pytest.mark.parametrize("defect", ["constant", "missing_ic", "one_block", "too_few_rebalances",
                                      "executed_rebalances", "zero_se"])
def test_insufficient_without_interval(defect):
    net, ic = sample()
    settings = advance.Thresholds(3, 2, 1.80, draws=600)
    folds = segments()
    if defect == "constant":
        net[:] = 100
    if defect == "missing_ic":
        ic.iloc[20] = np.nan
    if defect == "one_block":
        folds = (replace(folds[0], end=folds[0].start + pd.Timedelta(days=4)), *folds[1:])
    if defect == "too_few_rebalances":
        settings = replace(settings, holding_days=10)
    if defect == "executed_rebalances":
        folds = (replace(folds[0], executed_rebalances=9), *folds[1:])
    if defect == "zero_se":
        result = advance.assess_summary(100, 0, 0.1, [20]*4, [12]*4, 4, 103, settings)
    else:
        result = advance.assess(net, ic, folds, 4, 103, settings)
    assert result["status"] == "insufficient"
    assert "lower_bp" not in result


def test_self_consistency():
    net, ic = sample()
    with pytest.raises(ValueError, match="条件不可满足"):
        advance.assess(net, ic, segments(), 4, 103, advance.Thresholds(3, 2, 1.16))


def test_grid_switch():
    settings = advance.Thresholds(3, 2, 1.80)
    slope, intercept = 230, -7.5
    theory = (settings.s_floor * 103 / np.sqrt(365) - intercept) / slope
    grid = [(ic, [advance.assess_summary(slope*ic+intercept, 4.9, ic, [20]*4, [12]*4,
                                         4, 103, settings)] * 20)
            for ic in (0.001, 0.011, 0.028, 0.048, 0.077)]
    result = advance.grid_switch(grid, theory)
    assert result["valid"]
    assert result["relative_deviation"] <= .20
    assert not advance.grid_switch(grid + [(0.09, grid[0][1])], theory)["valid"]


def test_outside_folds_and_gap_guard():
    net, ic = sample()
    settings = advance.Thresholds(3, 2, 1.80, draws=600)
    args = (segments(), 4, 103, settings)
    base = advance.assess(net, ic, *args)
    tail = pd.Series(1e9, index=pd.date_range("2025-01-01", periods=30))
    assert advance.assess(pd.concat([net, tail]), pd.concat([ic, tail]), *args) == base
    assert advance.assess(net.drop(net.index[30]), ic, *args)["status"] == "insufficient"


def test_real_placebo_and_sealed_panel(tmp_path, monkeypatch):
    from Reinforcement_Learning import advance_v2_report as report

    def forbid(*args, **kwargs):
        raise AssertionError("label access")

    from Reinforcement_Learning.dfq_v6 import flow
    from factor_common import data_provider
    monkeypatch.setattr(flow, "stage", forbid)
    monkeypatch.setattr(flow.windows, "stage_for", forbid)
    monkeypatch.setattr(data_provider.DataProvider, "__init__", forbid)
    monkeypatch.setattr(pd, "read_parquet", forbid)
    digest = report.verify_panel()
    assert len(digest) == 64
    (tmp_path / "panel.json").write_text(json.dumps({"sha256": digest}))
    (tmp_path / "panel.parquet").write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        report.verify_panel(tmp_path)
    settings, sigma, folds = report.audit_parameters()
    assert report.read_arm("placebo", settings, sigma, folds)["status"] == "not_passed"


def test_archived_nonmonotonicity_stops_before_candidate(monkeypatch):
    from Reinforcement_Learning import advance_v2_report as report

    read = report.read_arm

    def reject_candidate(role, *args):
        assert role != "candidate"
        return read(role, *args)

    monkeypatch.setattr(report, "read_arm", reject_candidate)
    settings, sigma, folds = report.audit_parameters()
    cal = report.load(report.HORIZON / "horizon_calibration.json")
    archive = report.load(report.FIX / "block_sensitivity.json")["horizons"]
    fit = report.regressions(cal)[3]
    derived = report.derivation(settings, sigma, report._se(archive, 3), fit, 244)
    result = report.validate(cal, archive, derived, settings, sigma, folds)
    assert result["status"] == "unusable"
    assert result["grid"]["relative_deviation"] <= .20
    assert not result["grid"]["monotone"]
    assert result["candidate_descriptive"]["status"] == "skipped"


def test_family_reserves_slots():
    settings = advance.Thresholds(3, 2, 2)
    assert advance.critical(4, settings) == pytest.approx(NormalDist().inv_cdf(.975))
    with pytest.raises(ValueError, match="family"):
        advance.critical(5, settings)
