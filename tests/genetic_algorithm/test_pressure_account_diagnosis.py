"""Observer checks: cash units reconcile and immutable inputs reject tampering."""
import os

import numpy as np
import pandas as pd
import pytest

from scripts.diagnose_ga_pressure_accounts import cashflow_summary, check_inputs, digest


def ledger():
    return pd.DataFrame({'equity': [1.08, 1.04], 'return': [.08, 1.04 / 1.08 - 1],
        'price_pnl': [.1, -.03], 'funding_cashflow': [0., .01], 'fee': [.01, .01],
        'slippage': [.01, .01], 'trade_notional': [20., 20.]})


def test_fees_and_funding_reconcile_within_each_account():
    result = cashflow_summary(ledger(), 1.)
    assert result['final_equity'] == 1.04
    assert result['max_cashflow_residual'] < 1e-12
    assert result['fee'] == .02 and result['funding_cashflow'] == .01


@pytest.mark.parametrize('column,change', [('price_pnl', .01), ('fee', .01), ('return', .01), ('equity', np.nan)])
def test_invalid_cashflows_or_returns_fail_instead_of_cost_attribution(column, change):
    frame = ledger()
    frame.loc[0, column] += change
    with pytest.raises(ValueError):
        cashflow_summary(frame, 1.)


def test_input_byte_changes_and_hardlinks_rejected(tmp_path):
    target = tmp_path / 'input.bin'
    target.write_bytes(b'frozen')
    manifest = {'files': [{'path': target.name, 'size': 6, 'sha256': digest(target)}]}
    target.chmod(0o444)
    check_inputs(tmp_path, manifest)
    os.link(target, tmp_path / 'alias')
    with pytest.raises(ValueError):
        check_inputs(tmp_path, manifest)
    (tmp_path / 'alias').unlink()
    target.chmod(0o644)
    target.write_bytes(b'broken')
    target.chmod(0o444)
    with pytest.raises(ValueError):
        check_inputs(tmp_path, manifest)
