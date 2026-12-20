"""Build private CMC100 E inputs and compare on the frozen CMC50 trading book."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.crypto_quant.panel import build_funding_schedule, build_research_panel
from data.crypto_quant.store import CryptoQuantStore
from factor_common.data_provider import DataProvider
from Reinforcement_Learning.dfq_improvements import (
    ceiling, feature_quality, ml_nested, ml_objective_monthly, panels, source_panels,
)
from Reinforcement_Learning.dfq_improvements import ml_objective_monthly_2026_eval as e
from Reinforcement_Learning.grammar import ALL_EXT_FEATURES, EXT_FEATURES
from Reinforcement_Learning.market import Stage
from Reinforcement_Learning.mining.features_5m import load_bars
from Reinforcement_Learning.mining.snapshot_ext import read_feature_panels, sha256

OUT = Path('outputs/cmc100_expansion')
SNAP = OUT / 'gbdt_inputs'
DATA = SNAP / 'market_cmc100.h5'
EXT = SNAP / 'ext_v2_cmc100.h5'
REPLAY = OUT / 'e_baseline_replay'
SOURCE = Path('data/crypto_quant_cmc100.h5')
FIVE = Path('data/crypto_quant_5m_cmc100')
BASE = source_panels.p.DATA
START, END = source_panels.START, source_panels.END
FROZEN = source_panels.INPUTS / 'ext_v2_test.h5'


def market_store(path):
    source = CryptoQuantStore(SOURCE)
    store = CryptoQuantStore(path)
    for key in ('universe_monthly', 'klines_daily', 'funding_events'):
        store.replace(key, source.read(key))
    u, k, f = (store.read(key) for key in ('universe_monthly', 'klines_daily', 'funding_events'))
    end = pd.Timestamp(END).date()
    panel = build_research_panel(u, k, f, end, funding_schedule=build_funding_schedule(u, f, end))
    ranks = u[['effective_date', 'binance_symbol', 'decision_date', 'market_cap_rank']]
    panel = panel.merge(ranks, left_on=['universe_effective_date', 'binance_symbol'],
                        right_on=['effective_date', 'binance_symbol'], validate='many_to_one')
    for name in ('funding_rate_sum', 'funding_rate_mean', 'funding_rate_last'):
        panel[name] = pd.to_numeric(panel[name], errors='coerce').astype(float)
    store.replace('research_panel_daily', panel)
    return u


def input_tree():
    combined = source_panels.combined_dir(SNAP)
    marker = combined / 'quality_exclusions.json'
    exclusions = json.loads(marker.read_text())
    gaps = pd.read_csv(OUT / 'remaining_5m_gaps.csv')
    exclusions.extend(dict(symbol=r.symbol, date=r.date, reason=r.reason)
                      for r in gaps.itertuples())
    sources = []
    for path in sorted((FIVE / 'klines').glob('*/*.parquet')):
        target = combined / 'klines' / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        # Never write through links to either archive.
        if target.exists() and target.resolve() != path.resolve():
            old = pd.read_parquet(target)
            new = pd.read_parquet(path)
            new_days = new.date.dt.normalize().unique()
            merged = pd.concat([old.loc[~old.date.dt.normalize().isin(new_days)], new])
            target.unlink()
            merged.sort_values('date').to_parquet(target, index=False)
        elif not target.exists():
            target.symlink_to(path.resolve())
        sources.append(dict(symbol=path.parent.name, partition=path.stem, sha256=sha256(path)))
    marker.write_text(json.dumps(exclusions, ensure_ascii=False, indent=2) + '\n')
    pd.DataFrame(sources).to_csv(SNAP / 'backfill_source_hashes.csv', index=False)
    return combined, exclusions


def ext_v1(combined, symbols, exclusions, start, end):
    by_symbol = {}
    for entry in exclusions:
        by_symbol.setdefault(entry['symbol'], set()).add(pd.Timestamp(entry['date']))

    def one(symbol):
        raw = load_bars(combined / 'klines', symbol, start=start, end=end)
        return symbol, feature_quality.assess(raw, by_symbol.get(symbol, ()), start, end)

    with ThreadPoolExecutor(max_workers=6) as pool:
        checked = dict(pool.map(one, symbols))
    events = feature_quality.synchronize(checked)
    values = {s: feature_quality.resolve(item, events, allow_synchronous=True)[0]
              for s, item in checked.items()}
    dates = pd.date_range(start, end)
    return {name: panels.assemble(values, dates, symbols, name) for name in EXT_FEATURES}


def make_features(combined, symbols, exclusions, start, end):
    raw = ext_v1(combined, symbols, exclusions, start, end)
    print(f'D2 features from {start} through {end}', flush=True)
    provider = DataProvider(DATA, as_of=end, intraday_dir=combined)
    for name in ALL_EXT_FEATURES:
        if name.endswith('_5m_daily_v3'):
            raw[name] = provider.get_single_data(name, start=start, end=end)
    print(f'V3 features through {end}', flush=True)
    with patch.object(source_panels.p, 'DATA', DATA):
        # Keep the historical origin for pandas' stateful rolling variance.
        # On constant-price rows, moving the origin can change round-off at zero.
        cross = source_panels.cross_asset_panels(start=START, end=end)
    raw.update({key: value for key, value in cross.items() if key in ALL_EXT_FEATURES})
    assert set(raw) == set(ALL_EXT_FEATURES)
    return raw


def build(reuse_prepared=False):
    SNAP.mkdir(parents=True, exist_ok=True)
    before = sha256(BASE)
    if reuse_prepared:
        universe = CryptoQuantStore(DATA).read('universe_monthly')
        combined = SNAP / 'intraday_combined'
        exclusions = json.loads((combined / 'quality_exclusions.json').read_text())
    else:
        universe = market_store(DATA)
        combined, exclusions = input_tree()
    symbols = sorted(set(universe.binance_symbol))
    raw = make_features(combined, symbols, exclusions, START, END)
    cutoff = '2026-06-30'
    compare_start = '2026-06-24'
    prefix = make_features(combined, symbols, exclusions, '2026-03-01', cutoff)
    audit = {}
    for name, full in raw.items():
        short = prefix[name].loc[compare_start:cutoff]
        audit[name] = panels.compare(full.reindex(index=short.index, columns=short.columns), short)
    assert all(x['mask_mismatch'] == 0 and x['max_abs_diff'] < 1e-10 for x in audit.values()), audit
    frozen = read_feature_panels(FROZEN, tuple(raw))
    provider = DataProvider(DATA, as_of=END)
    membership = DataProvider(BASE, as_of=END).get_universe(start=START, end=END)
    columns = provider.symbols
    dates = pd.date_range(START, END)
    mask = membership.reindex(index=dates, columns=columns, fill_value=False)
    for name, frame in raw.items():
        actual = frame.reindex(index=dates, columns=columns)
        prior = frozen[name].reindex(index=dates, columns=columns)
        raw[name] = actual.where(~mask, prior)
        assert raw[name].where(mask).equals(prior.where(mask))
    panels.write_panels(EXT, raw)
    assert sha256(BASE) == before
    (SNAP / 'manifest.json').write_text(json.dumps(dict(
        source_sha256=before, market_sha256=sha256(DATA), features_sha256=sha256(EXT),
        frozen_features_sha256=sha256(FROZEN), cutoff=cutoff, cutoff_compare_start=compare_start,
        cutoff_results=audit,
        excluded_gap_days=len(pd.read_csv(OUT / 'remaining_5m_gaps.csv')),
    ), indent=2) + '\n')


def compare():
    receipt = json.loads((SNAP / 'manifest.json').read_text())
    assert receipt['source_sha256'] == sha256(BASE)
    assert receipt['market_sha256'] == sha256(DATA)
    assert receipt['features_sha256'] == sha256(EXT)
    assert receipt['frozen_features_sha256'] == sha256(FROZEN)
    reference = pd.read_csv(e.RUN / 'results_2026Q1Q3.csv')
    replay = pd.read_csv(REPLAY / 'results_2026Q1Q3.csv')
    metrics = ['rank_ic', 'standalone_net_bp', 'overlay_net_bp']
    np.testing.assert_allclose(replay[metrics], reference[metrics], atol=1e-10, rtol=0)
    baseline = source_panels.data_market('test')
    config = baseline.config
    expanded = Stage(DATA, config, 'validation', feature_set='ext_v2', ext_path=EXT)
    np.testing.assert_array_equal(expanded.open.index, baseline.open.index)
    shared = baseline.eligible.reindex(columns=expanded.open.columns, fill_value=False)
    assert not (shared & ~expanded.eligible).any().any()
    ranks = ceiling.PanelData(expanded)
    base_panel = ceiling.PanelData(baseline)
    assert ranks.names == base_panel.names
    regimes = ml_nested.causal_regimes(baseline.open)
    choices = pd.read_csv(REPLAY / 'fits_2026Q1Q3.csv').set_index('month')
    prediction = np.full((base_panel.T, base_panel.N), np.nan)
    fits = []
    for outer in e.outer_months_2026():
        month = outer['month']
        start, stop = e.train_bounds(outer['test_start'])
        train = ranks.dates[(ranks.dates >= start) & (ranks.dates <= stop)]
        test = ranks.dates[(ranks.dates >= outer['test_start']) & (ranks.dates <= outer['test_end'])]
        chosen = choices.loc[month]
        features = [ranks.names.index(name) for name in chosen['features'].split(',')]
        params = next(p for p in ml_nested.SHALLOW_GRID if p['name'] == chosen['config'])
        model, _, info = ml_objective_monthly.fit_variant(
            ranks, train, test[:0], features, params, regimes)
        # Score the same frozen CMC50 feature cells and ranks as the control.
        scores = ml_nested.predict(model, base_panel, features, test)
        loc = base_panel.dates.isin(test)
        prediction[loc] = scores[loc]
        fits.append(dict(month=month, config=chosen['config'], features=chosen['features'], **info))
        print(month, info['train_rows'], flush=True)
    shortlist = e.runner.load(source_panels.RUN / 'shortlist.json')
    base = shortlist['base']
    magnitude = float((shortlist.get('magnitude') or e.net_eval.magnitude_stats(base))['new'])
    base_scores = e.source_v4.base_scores(baseline, base)
    results, daily, ic = e.evaluate(baseline, base_panel, {e.MODEL_NAME: prediction}, base_scores, magnitude)
    results['experiment'] = 'CMC100 train / CMC50 trade'
    old = replay.assign(experiment='CMC50 train / CMC50 trade')
    control_daily = pd.read_parquet(REPLAY / 'daily_2026Q1Q3.parquet')
    control_ic = pd.read_parquet(REPLAY / 'daily_ic_2026Q1Q3.parquet')
    pd.testing.assert_series_equal(daily.base_net_bp, control_daily.base_net_bp)
    paired = {}
    for name, left, right, column in (
        ('net_bp', daily, control_daily, 'standalone_net_bp'),
        ('rank_ic', ic, control_ic, 'ic'),
        ('overlay_bp', daily, control_daily, 'overlay_diff_bp'),
    ):
        paired[name] = e.joint_head.block_stats(
            left.set_index('date')[column] - right.set_index('date')[column])
    (OUT / 'gbdt_paired_deltas.json').write_text(json.dumps(paired, indent=2) + '\n')
    assert receipt['source_sha256'] == sha256(BASE)
    pd.concat([old, results]).to_csv(OUT / 'gbdt_comparison.csv', index=False)
    pd.DataFrame(fits).to_csv(OUT / 'gbdt_cmc100_fits.csv', index=False)
    daily.to_parquet(OUT / 'gbdt_cmc100_daily.parquet', index=False)
    ic.to_parquet(OUT / 'gbdt_cmc100_daily_ic.parquet', index=False)
    print(results.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'compare'])
    parser.add_argument('--reuse-prepared', action='store_true')
    args = parser.parse_args()
    if args.stage == 'build':
        build(reuse_prepared=args.reuse_prepared)
    else:
        compare()
