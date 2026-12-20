"""Small hand-computable raw-formula cases, independent of return labels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_common.loader import load_factor


def _matrix(payload):
    frame = pd.DataFrame(payload["values"], index=pd.to_datetime(payload["index"]),
                         columns=payload["columns"], dtype=float)
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError("oracle axes must be unique")
    return frame


def evaluate_oracle(factor_path, cases_path, *, atol=1e-12):
    """Verify explicitly registered cases of the RAW formula, before preprocessing.

    The cases' expected values are researcher-supplied oracles. Passing them
    neither proves a mechanism nor replaces provider cutoff/quality replay.
    """
    spec = load_factor(factor_path)
    cases = json.loads(Path(cases_path).read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("nonempty named semantic cases required")
    names = [case["name"] for case in cases]
    if len(set(names)) != len(names):
        raise ValueError("oracle case names must be unique")
    for case in cases:
        context = {name: _matrix(value) for name, value in case["data_ctx"].items()}
        if not set(spec.setting["data_needed"]) <= set(context):
            raise ValueError("oracle context lacks required fields")
        actual = spec.calc_factor(context)
        expected = _matrix(case["expected"])
        if not isinstance(actual, pd.DataFrame):
            raise AssertionError(f'{case["name"]}: formula did not return a DataFrame')
        pd.testing.assert_index_equal(actual.index, expected.index, check_names=False)
        pd.testing.assert_index_equal(actual.columns, expected.columns, check_names=False)
        np.testing.assert_allclose(actual.to_numpy(dtype=float), expected.to_numpy(),
                                   atol=atol, rtol=0, equal_nan=True, err_msg=case["name"])
    return {"status": "verified_registered_cases", "case_names": names,
            "n_cases": len(names), "label_looks": 0,
            "scope": "raw formula outputs on supplied synthetic contexts; no market labels"}
