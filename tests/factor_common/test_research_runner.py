import json
from pathlib import Path

import pytest

from Genetic_Algorithm.artifacts import read_verified_manifest
from factor_common.research.plan import draft_plan, freeze_plan, verify_plan
from factor_common.research.runner import run_candidate
from factor_common.research.ledger import ResearchLedger


SOURCE = '''
TYPE = "regular"
META = {{"factor_name": "{name}", "author": "test", "level": "daily",
        "category": "price", "description": "synthetic close score"}}
SETTING = {{"data_needed": ["close"], "universe": "historical_top50",
           "warmup_bars": 0, "preprocessing": "none", "params": {{}},
           "factor_direction": 1}}
def calc_factor(data_ctx):
    return {formula}
'''


def frozen(tmp_path, h5_fixture, *, n_groups=5):
    a, b = tmp_path / "candidate.py", tmp_path / "baseline.py"
    a.write_text(SOURCE.format(name="candidate", formula='data_ctx["close"]'))
    b.write_text(SOURCE.format(name="baseline", formula='-data_ctx["close"]'))
    if n_groups == 10:
        a.write_text(a.read_text() + '\nSETTING["group_tie_policy"]="symmetric_fractional"\n')
    draft = draft_plan([a], [b], h5_path=h5_fixture, research_id="fixture_shared",
                       batch_id="first", horizon=1, n_groups=n_groups)
    draft["window"] = {"start": "2024-01-06", "maturity_end": "2024-01-12"}
    draft["diagnostic_only"] = True
    draft["correlation_support"] = {"min_assets": 5, "min_dates": 2, "min_date_coverage": .6}
    draft["evidence"]["incremental"]["enabled"] = False
    draft["reference_pool_complete"] = True
    draft["candidates"][0].update(
        semantic_key="price|-|level|continuation|raw", lineage_id="price-root",
        mechanism_id="synthetic_price", proxy_id="raw_close",
        iter_note={"op_type": "add_factor", "hypothesis": "synthetic fixture oracle",
                   "change": "raw close", "expected": "higher score predicts positive return"})
    path = tmp_path / "frozen.json"
    freeze_plan(draft, path)
    return path, a


def test_plan_rejects_changed_costs_or_missing_registration_before_data_read(tmp_path):
    draft = draft_plan([], [], h5_path=tmp_path / "absent.h5",
                       research_id="x", batch_id="x")
    draft["profile"]["slippage"] = 0
    with pytest.raises(ValueError, match="profile"):
        freeze_plan(draft, tmp_path / "no.json")
    draft["profile"]["slippage"] = .001
    with pytest.raises(ValueError, match="candidate"):
        freeze_plan(draft, tmp_path / "no.json")
    assert not (tmp_path / "no.json").exists()


def test_frozen_source_drift_is_rejected(tmp_path, h5_fixture):
    plan_path, source = frozen(tmp_path, h5_fixture)
    source.write_text(source.read_text() + "\n# changed after freeze\n")
    with pytest.raises(ValueError, match="source"):
        verify_plan(plan_path)


def test_fixture_is_run_is_bounded_persisted_reusable_and_oos_denied(tmp_path, h5_fixture):
    plan_path, _ = frozen(tmp_path, h5_fixture)
    root = tmp_path / "runs"
    ledger_path = tmp_path / "ledger.sqlite"
    result = run_candidate(plan_path, "candidate", output_dir=root, ledger_path=ledger_path, plot=False)
    assert result["window"]["signal_end"] == "2024-01-10"
    assert result["window"]["as_of"] == "2024-01-12"
    assert result["profile"]["n_groups"] == 5
    assert result["profile"]["fee_rate"] == .0005
    assert result["profile"]["slippage"] == .001
    assert result["decision_class"] == "DIAGNOSTIC_ONLY"
    assert result["evidence_results"]["search"]["status"] == "UNAVAILABLE"
    assert result["oos_exposure"]["new_queries"] == 0
    assert result["oos_exposure"]["research_queries_total"] is None
    assert result["evaluation_id"]
    counts = ResearchLedger(ledger_path).counts("fixture_shared")
    reused = run_candidate(plan_path, "candidate", output_dir=root, ledger_path=ledger_path, plot=False)
    assert reused == result
    assert ResearchLedger(ledger_path).counts("fixture_shared") == counts
    artifact = Path(result["artifact_path"])
    assert read_verified_manifest(artifact)["evaluation_id"] == result["evaluation_id"]
    with pytest.raises(ValueError, match="IS|OOS"):
        run_candidate(plan_path, "candidate", output_dir=root, ledger_path=ledger_path,
                      phase="oos", plot=False)
    assert ResearchLedger(ledger_path).counts("fixture_shared")["oos"] == 0


def test_alias_cannot_reset_lineage_rejections(tmp_path):
    ledger = ResearchLedger(tmp_path / "ledger.sqlite")
    assert ledger.bind_lineage("formula-hash", "original") == "original"
    assert ledger.bind_lineage("formula-hash", "renamed") == "original"


def test_ten_groups_are_frozen_executed_and_part_of_comparison_identity(tmp_path, h5_fixture):
    from copy import deepcopy
    from factor_common.research.plan import comparison_contract
    from factor_common.storage import FactorStorage
    import pandas as pd
    from data.crypto_quant.panel import build_research_panel
    from data.crypto_quant.store import CryptoQuantStore
    calendar = pd.date_range('2024-01-01', '2024-01-12')
    symbols = [f'S{i:02}USDT' for i in range(24)]
    universe = pd.DataFrame([dict(decision_date='2024-01-01', effective_date='2024-01-02',
        effective_end_date=pd.NaT, cmc_id=i+1, cmc_symbol=s[:-4], binance_symbol=s,
        market_cap_rank=i+1, cmc_weight=1/24) for i,s in enumerate(symbols)])
    rows = []
    for t, day in enumerate(calendar):
        for i, symbol in enumerate(symbols):
            price = 100. + i + t + 5*((i+t)%3)
            rows.append(dict(date=day,symbol=symbol,close_time=day+pd.Timedelta(hours=23,minutes=59),
                open=price,close=price+.2,high=price+1,low=price-1,volume=1000.,
                quote_volume=price*1000.,trade_count=10,taker_buy_base_volume=500.,
                taker_buy_quote_volume=price*500.))
    klines = pd.DataFrame(rows)
    funding = pd.DataFrame([dict(funding_time=d,symbol=s,funding_rate=0.,mark_price=100.,
                                rate_type='Regular') for d in calendar for s in symbols])
    schedule = pd.DataFrame([dict(date=d,symbol=s,expected_times=[d]) for d in calendar for s in symbols])
    panel = build_research_panel(universe,klines,funding,calendar[-1],funding_schedule=schedule)
    panel = panel.merge(universe[['binance_symbol','decision_date','market_cap_rank']],on='binance_symbol',how='left')
    store = CryptoQuantStore(tmp_path/'twentyfour.h5')
    for key,frame in [('universe_monthly',universe),('klines_daily',klines),
                      ('funding_events',funding),('research_panel_daily',panel)]:
        store.replace(key,frame)
    path, _ = frozen(tmp_path, store.path, n_groups=10)
    plan = verify_plan(path)
    five = deepcopy(plan)
    five['profile']['n_groups'] = 5
    assert comparison_contract(plan) != comparison_contract(five)
    ledger_path = tmp_path / 'ten.sqlite'
    kwargs = dict(output_dir=tmp_path / 'runs', ledger_path=ledger_path, plot=False)
    result = run_candidate(path, 'candidate', **kwargs)
    assert result['profile'] == {**plan['profile'], 'rebalance_days': 1}
    assert result['profile']['n_groups'] == 10
    directory = Path(result['artifact_path']).parent / 'factor_results'
    evaluation = FactorStorage(directory, flat=True).load_evaluation(
        'candidate', run_id=result['run_id'], evaluation_id=result['evaluation_id'])
    assert evaluation['profile']['n_groups'] == 10
    assert len(evaluation['group_returns'].columns) == 10
    assert evaluation['group_returns'].notna().all().all()
    assert len(evaluation['group_returns']) > 0
    assert evaluation['profile']['group_tie_policy'] == 'symmetric_fractional'
    ledger = evaluation['trading_net__ledger']
    assert ledger['trade_notional'].sum() > 0
    assert ledger['fee'].sum() > 0
    assert ledger['fee'].sum() == pytest.approx(.0005*ledger['trade_notional'].sum())
    assert ledger['slippage'].sum() == pytest.approx(.001*ledger['trade_notional'].sum())
    counts = ResearchLedger(ledger_path).counts('fixture_shared')
    assert run_candidate(path, 'candidate', **kwargs) == result
    assert ResearchLedger(ledger_path).counts('fixture_shared') == counts


@pytest.mark.parametrize('groups', [0, 6, 10.0, True])
def test_group_override_cannot_admit_unregistered_profiles(tmp_path, groups):
    draft = draft_plan([], [], h5_path=tmp_path / 'absent.h5', research_id='x', batch_id='x')
    draft['profile']['n_groups'] = groups
    with pytest.raises(ValueError, match='profile'):
        freeze_plan(draft, tmp_path / 'invalid.json')


def test_interrupted_query_does_not_silently_repeat(tmp_path, h5_fixture):
    plan_path, _ = frozen(tmp_path, h5_fixture)
    plan = read_verified_manifest(plan_path)
    ledger_path = tmp_path / "ledger.sqlite"
    ledger = ResearchLedger(ledger_path)
    ledger.register(plan["research_id"], plan["batch_id"], plan["sha256"], plan["budgets"])
    ledger.reserve(plan["research_id"], plan["batch_id"],
                   f'{plan["sha256"]}:candidate:is', "price-root", "is", formal_is=1, label_looks=1)
    with pytest.raises(RuntimeError, match="reserved|interrupted"):
        run_candidate(plan_path, "candidate", output_dir=tmp_path / "runs",
                      ledger_path=ledger_path, plot=False)


def test_benchmark_respects_provider_knowledge_bound(monkeypatch, tmp_path):
    import pandas as pd
    from factor_common.manager import FactorManager
    table = pd.DataFrame({"date": ["2025-12-31", "2026-01-01"], "index_value": [100., 900.]})
    class Store:
        def __init__(self, path):
            pass
        def read(self, name, *, where=None):
            assert where is not None and "2025-12-31" in where
            return table
    monkeypatch.setattr("factor_common.manager.CryptoQuantStore", Store)
    manager = FactorManager(h5_path=tmp_path / "unused", as_of="2025-12-31")
    assert manager._load_benchmark().index.max() == pd.Timestamp("2025-12-31")


def test_crashed_query_preserves_comparable_provenance_and_semantic_record(tmp_path, h5_fixture, monkeypatch):
    plan_path, _ = frozen(tmp_path, h5_fixture)
    def broken(*args, **kwargs):
        raise RuntimeError("synthetic evaluator failure")
    monkeypatch.setattr("factor_common.research.runner.FactorManager.evaluate", broken)
    ledger_path = tmp_path / "ledger.sqlite"
    log = tmp_path / "semantic.jsonl"
    with pytest.raises(RuntimeError, match="synthetic"):
        run_candidate(plan_path, "candidate", output_dir=tmp_path / "runs",
                      ledger_path=ledger_path, semantic_log=log, plot=False)
    rows = ResearchLedger(ledger_path).records("fixture_shared")
    assert rows[0]["state"] == "CRASH"
    failure = read_verified_manifest(rows[0]["payload"]["artifact_path"])
    assert failure["decision_class"] == "IMPLEMENTATION_INVALID"
    assert failure["contract"]["universe"] == "historical_top50"
    assert failure["query_counts"]["formal_is"] == 1
    assert json.loads(log.read_text())["decision_class"] == "IMPLEMENTATION_INVALID"


def test_passed_is_stays_pending_validation_and_exports_existing_decision_enum(tmp_path, h5_fixture, monkeypatch):
    plan_path, _ = frozen(tmp_path, h5_fixture)
    monkeypatch.setattr("factor_common.research.runner.is_failures", lambda *args: [])
    monkeypatch.setattr("factor_common.research.runner.correlation_diagnostics",
                        lambda *args, **kw: {"status": "complete", "max_abs_mean_rho": .3})
    result = run_candidate(plan_path, "candidate", output_dir=tmp_path / "runs",
                           ledger_path=tmp_path / "ledger.sqlite", plot=False)
    assert result["stage_status"] == "DIAGNOSTIC_ONLY"
    assert result["decision_class"] == "DIAGNOSTIC_ONLY"
    assert result["decision_class"] != "ACCEPTED"


def test_freezing_does_not_construct_price_provider(tmp_path, h5_fixture, monkeypatch):
    def no_provider(*args, **kwargs):
        raise AssertionError("registration must not load market-price panels")
    monkeypatch.setattr("factor_common.data_provider.DataProvider.__init__", no_provider)
    frozen(tmp_path, h5_fixture)


def test_content_change_with_preserved_stats_is_detected(tmp_path, h5_fixture):
    import os
    plan_path, _ = frozen(tmp_path, h5_fixture)
    stat = h5_fixture.stat()
    with h5_fixture.open("r+b") as handle:
        handle.seek(-1, 2)
        value = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([value[0] ^ 1]))
    os.utime(h5_fixture, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert h5_fixture.stat().st_size == stat.st_size
    with pytest.raises(ValueError, match="source"):
        verify_plan(plan_path)


def test_short_window_cannot_be_frozen_as_formal_is(tmp_path, h5_fixture):
    path, _ = frozen(tmp_path, h5_fixture)
    draft = json.loads(path.read_text())
    for key in ("sha256", "snapshot", "frozen_at", "boundary", "unseen_claim_permitted"):
        draft.pop(key, None)
    draft["diagnostic_only"] = False
    with pytest.raises(ValueError, match="full|diagnostic"):
        freeze_plan(draft, tmp_path / "short_formal.json")


def test_separate_ledgers_have_isolated_artifacts_and_render_report(tmp_path, h5_fixture):
    plan_path, _ = frozen(tmp_path, h5_fixture)
    root = tmp_path / 'runs'
    first = run_candidate(plan_path, 'candidate', output_dir=root,
                          ledger_path=tmp_path / 'a.sqlite', plot=True)
    second = run_candidate(plan_path, 'candidate', output_dir=root,
                           ledger_path=tmp_path / 'b.sqlite', plot=False)
    assert first['artifact_path'] != second['artifact_path']
    assert Path(first['paths']['report_path']).is_file()
    assert Path(second['artifact_path']).is_file()


@pytest.mark.parametrize("helper_name", ["_intraday_sequence.py", "util_factor.py"])
def test_comparison_contract_tracks_shared_factor_helpers_but_not_candidates(tmp_path, helper_name):
    import copy
    from factor_common.research.plan import ROOT, comparison_contract
    helper = str(ROOT / 'factor_analyse/factor_mining' / helper_name)
    candidate = str(ROOT / 'factor_analyse/factor_mining/generated_candidate.py')
    reference = str(ROOT / 'factor_analyse/factor_mining/reference.py')
    plan = {'snapshot': {'data_hashes': {}, 'runtime': {},
            'code_hashes': {helper: 'old-helper', candidate: 'candidate-v1', reference: 'ref-code'},
            'formula_ids': {reference: 'ref-formula'}}, 'boundary': {}, 'references': [reference],
            'candidates': [{'path': candidate}], 'horizon': 1}
    changed = copy.deepcopy(plan)
    changed['snapshot']['code_hashes'][helper] = 'new-helper'
    assert comparison_contract(plan) != comparison_contract(changed)
    changed = copy.deepcopy(plan)
    changed['snapshot']['code_hashes'][candidate] = 'candidate-v2'
    assert comparison_contract(plan) == comparison_contract(changed)


def test_registered_early_reject_keeps_missing_correlation_and_skips_reference_reads(tmp_path, h5_fixture, monkeypatch):
    path, _ = frozen(tmp_path, h5_fixture)
    draft = json.loads(path.read_text())
    for key in ('sha256', 'snapshot', 'frozen_at', 'boundary', 'unseen_claim_permitted'):
        draft.pop(key, None)
    draft['skip_reference_on_statistical_reject'] = True
    path = tmp_path / 'early_reject.json'
    freeze_plan(draft, path)
    monkeypatch.setattr('factor_common.research.runner.is_failures', lambda *args: ['sharpe', 'correlation'])
    def no_reference(*args):
        raise AssertionError('known hard rejection does not need another reference-bank calculation')
    monkeypatch.setattr('factor_common.research.runner._values', no_reference)
    result = run_candidate(path, 'candidate', output_dir=tmp_path/'runs',
                           ledger_path=tmp_path/'ledger.sqlite', plot=False)
    assert result['correlation']['status'] == 'UNAVAILABLE'
    assert result['correlation']['max_abs_mean_rho'] is None
    assert 'sharpe' in result['failures'] and 'correlation' in result['failures']
    assert not any(Path(r['path']).name == 'reference_values.parquet' for r in result['evidence_refs'])
    assert result['query_counts']['formal_is'] == 1
