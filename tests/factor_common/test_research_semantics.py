import json

import numpy as np
import pandas as pd
import pytest

from factor_common.research.semantics import evaluate_oracle
from factor_common.research.evidence import paired_account_evidence


def test_raw_formula_oracle_detects_wrong_units_and_nan_masks(tmp_path):
    source = tmp_path / "synthetic.py"
    source.write_text('''
TYPE="regular"
META={"factor_name":"synthetic","author":"test","level":"daily","category":"volume","description":"flow ratio"}
SETTING={"data_needed":["volume","taker_buy_base_volume"],"universe":"historical_top50",
         "warmup_bars":0,"preprocessing":"none","params":{},"factor_direction":1}
def calc_factor(data_ctx):
    return data_ctx["taker_buy_base_volume"] / data_ctx["volume"].replace(0, float("nan"))
''')
    def frame(values):
        return {"index": ["2024-01-01", "2024-01-02"], "columns": ["A", "B"], "values": values}
    cases = [{"name": "zero_volume_and_asymmetric_pressure", "data_ctx": {
        "volume": frame([[10, 20], [0, 5]]),
        "taker_buy_base_volume": frame([[2, 12], [0, 4]])},
        "expected": frame([[.2, .6], [None, .8]])}]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases))
    assert evaluate_oracle(source, path)["status"] == "verified_registered_cases"
    cases[0]["expected"]["values"][0][0] = 2
    path.write_text(json.dumps(cases))
    with pytest.raises(AssertionError):
        evaluate_oracle(source, path)


def test_portfolio_pair_rejects_different_contracts_dates_and_missing_cashflows():
    dates = pd.date_range("2025-01-01", periods=100)
    baseline = pd.Series(np.sin(np.arange(100)) * .001, index=dates)
    combined = baseline + .001
    contract = {"universe": "historical_top50", "horizon": 1, "data_snapshot": "frozen",
                "costs": {"fee": .0005, "slippage": .001}, "combiner": "frozen-equal"}
    sequence, result = paired_account_evidence(baseline, combined,
        baseline_contract=contract, combined_contract=contract, repeats=199)
    assert result["status"] == "SUPPORTED"
    assert sequence.index.equals(dates)
    with pytest.raises(ValueError, match="contract"):
        paired_account_evidence(baseline, combined, baseline_contract=contract,
                                combined_contract={**contract, "horizon": 3})
    with pytest.raises(ValueError, match="calendar"):
        paired_account_evidence(baseline, combined.iloc[1:], baseline_contract=contract,
                                combined_contract=contract)
    combined.iloc[1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        paired_account_evidence(baseline, combined, baseline_contract=contract, combined_contract=contract)
