"""The narrow empty-bank recovery path must fail closed."""
import importlib.util
from pathlib import Path

import pytest


_DRIVER = Path(__file__).resolve().parents[2] / "scripts" / "resume_ga_diagnostics.py"
_SPEC = importlib.util.spec_from_file_location("ga_diagnostic_recovery", _DRIVER)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_empty_search_requires_original_training_fingerprint():
    record = {"fingerprint": "training-a", "candidates": []}
    _MODULE.require_empty_search(record, "training-a")
    assert record == {"fingerprint": "training-a", "candidates": []}


@pytest.mark.parametrize(
    "record, fingerprint",
    [
        ({"fingerprint": "training-a", "candidates": [{"expression_id": "candidate"}]}, "training-a"),
        ({"fingerprint": "training-b", "candidates": []}, "training-a"),
    ],
)
def test_recovery_refuses_nonempty_bank_or_different_training(record, fingerprint):
    with pytest.raises(ValueError, match="original fingerprint and an empty committed search"):
        _MODULE.require_empty_search(record, fingerprint)
