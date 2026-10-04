"""Recover daily market inputs and build a frozen existing-factor feature catalog.

Only research artifacts are written. Historical factor caches are used solely
to bridge unavailable pre-2024 membership context, with explicit provenance.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json

import numpy as np
import pandas as pd

from data.crypto_quant.binance import fetch_daily_klines
from data.crypto_quant.http import JsonHttpClient
from factor_common.loader import load_factor
from factor_common.validation import scan_future_leaks
from factor_common.value_engine import compute_factor
from portfolio.main_walkforward import file_hash
from .artifacts import _json_safe, _metadata_value, _settings, write_json
from .comparison import feature_panel
from .dataset import rank_panel, stack_matrix


def source_path(spec):
    return Path(spec.calc_factor.__code__.co_filename).resolve()


def discover_sources(directory):
    admitted, excluded = [], []
    for path in sorted(Path(directory).rglob('*.py')):
        try:
            spec = load_factor(path)
        except Exception as exc:
            excluded.append({'path': str(path), 'reason': str(exc)})
            continue
        admitted.append(spec)
    findings = scan_future_leaks([source_path(s) for s in admitted])
    if findings:
        raise ValueError(f'factor static findings: {findings}')
    if len({s.factor_id for s in admitted}) != len(admitted):
        raise ValueError('duplicate factor identifiers')
    return admitted, excluded


def recover_market(panel, directory):
    directory = Path(directory)
    raw_dir = directory / 'market'
    raw_dir.mkdir(parents=True, exist_ok=True)

    def fetch(symbol):
        path = raw_dir / f'{symbol}.parquet'
        if not path.exists():
            frame = fetch_daily_klines(JsonHttpClient(max_attempts=3, max_backoff=5), symbol,
                                       pd.Timestamp('2023-07-05').date(), panel.opens.index[-1].date())
            if frame.empty:
                raise ValueError(f'no recovered klines for {symbol}')
            frame.to_parquet(path, index=False)
        return symbol, path

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch, symbol) for symbol in panel.opens.columns]
        for number, future in enumerate(as_completed(futures), 1):
            symbol, _ = future.result()
            if number % 10 == 0 or number == len(futures):
                print(f'MARKET {number}/{len(futures)} ({symbol})', flush=True)
    raw = pd.concat([pd.read_parquet(raw_dir / f'{s}.parquet') for s in panel.opens.columns], ignore_index=True)
    if raw.duplicated(['date', 'symbol']).any():
        raise ValueError('duplicate recovered market rows')
    recovered = raw.pivot(index='date', columns='symbol', values='open').reindex_like(panel.opens)
    mask = panel.opens.notna()
    delta = (recovered - panel.opens).abs().where(mask)
    missing = int((mask & recovered.isna()).to_numpy().sum())
    maximum = float(delta.max().max())
    if missing or maximum > 1e-8:
        raise ValueError(f'recovered opens disagree with baseline: missing={missing}, max_abs_diff={maximum}')
    receipt = {'source': 'https://fapi.binance.com/fapi/v1/klines', 'interval': '1d',
               'start': str(raw.date.min().date()), 'end': str(raw.date.max().date()),
               'symbols': len(panel.opens.columns), 'rows': len(raw),
               'baseline_open_missing': missing, 'baseline_open_max_abs_diff': maximum,
               'hashes': {str(p): file_hash(p) for p in sorted(raw_dir.glob('*.parquet'))}}
    write_json(directory / 'market_receipt.json', receipt)
    return raw, receipt


class RecoveredProvider:
    """Physically truncate raw fields and frozen contemporaneous quality.

    Quality rows are only present for the original PIT member pool. A known
    member with a bad/placeholder bar remains a member; compute_factor applies
    quality filtering separately when context_eligible is requested. Before
    2024 membership is unknown and remains false, never backfilled.
    """
    def __init__(self, raw, panel, cutoff=None):
        end = pd.Timestamp(cutoff) if cutoff is not None else panel.opens.index[-1]
        self.raw = raw.loc[raw.date.le(end)].copy()
        self.dates = pd.date_range('2023-07-05', end, name='date')
        self.columns = panel.opens.columns.copy()
        days = panel.quality.index.get_level_values('date')
        self.quality = panel.quality.loc[days <= end].copy()
        flags = self.quality.has_complete_kline.notna()
        self.members = flags.unstack('instrument').reindex(index=self.dates, columns=self.columns,
                                                         fill_value=False).fillna(False).astype(bool)
        times = pd.to_datetime(panel.events.funding_time, utc=True).dt.tz_localize(None)
        events = panel.events.loc[times.lt(end + pd.Timedelta(days=1))].copy()
        events['date'] = times.loc[events.index].dt.normalize()
        self.funding = events.groupby(['date', 'instrument']).funding_rate.mean().unstack('instrument').reindex(
            index=self.dates, columns=self.columns)
        # DataProvider's funding field comes from member-only research_panel_daily.
        self.funding = self.funding.where(self.members)
        self.fields = {}

    def get_single_data(self, field, *, start, end):
        if field == 'funding':
            matrix = self.funding
        else:
            if field not in self.fields:
                self.fields[field] = self.raw.pivot(index='date', columns='symbol', values=field).reindex(
                    index=self.dates, columns=self.columns)
            matrix = self.fields[field]
        calendar = pd.date_range(max(pd.Timestamp(start), self.dates[0]),
                                 min(pd.Timestamp(end), self.dates[-1]), name='date')
        result = matrix.reindex(calendar)
        result.columns.name = None
        return result

    def get_universe(self, *, start, end):
        return self.members.loc[start:end].rename_axis(columns=None)

    def get_quality(self, *, start, end, symbols):
        dates = self.dates[(self.dates >= pd.Timestamp(start)) & (self.dates <= pd.Timestamp(end))]
        index = pd.MultiIndex.from_product([dates, symbols], names=['date', 'instrument'])
        return self.quality.reindex(index)


def verified_cache(spec, cache_dir, audit_dir):
    candidates = []
    for path in Path(cache_dir).glob('*.meta.json'):
        meta = json.loads(path.read_text())
        if meta.get('factor_id') != spec.factor_id:
            continue
        if _metadata_value(meta, 'source_sha256') != spec.source_sha256:
            continue
        setting = dict(_settings(meta))
        setting.setdefault('context_eligible', False)
        if _json_safe(setting) != _json_safe(spec.setting):
            continue
        validation = _metadata_value(meta, 'validation', {})
        if validation.get('cutoff', {}).get('status') != 'verified':
            continue
        if validation.get('static_scan', {}).get('findings'):
            continue
        values = path.with_name(path.name.replace('.meta.json', '.parquet'))
        if values.is_file():
            candidates.append((str(_metadata_value(meta, 'requested_end')), values, path))
    if candidates:
        _, values, meta = sorted(candidates)[-1]
        table = pd.read_parquet(values)
        matrix = table.pivot(index='date', columns='instrument', values='factor')
        return matrix, {'values': str(values), 'values_sha256': file_hash(values),
                        'evidence': str(meta), 'evidence_sha256': file_hash(meta)}
    # Prior GP audit has a matrix format rather than the catalog long format.
    audit_path = Path(audit_dir) / 'results' / f'{spec.factor_id}.json'
    values = Path(audit_dir) / 'matrices' / f'{spec.factor_id}.parquet'
    if audit_path.is_file() and values.is_file():
        meta = json.loads(audit_path.read_text())
        if (meta.get('source_sha256') == spec.source_sha256
                and meta.get('cutoff', {}).get('status') == 'verified' and not meta.get('static_findings')):
            return pd.read_parquet(values), {'values': str(values), 'values_sha256': file_hash(values),
                                           'evidence': str(audit_path), 'evidence_sha256': file_hash(audit_path)}
    return None, None


def compute_values(specs, raw, panel, bridges, cutoff=None):
    provider = RecoveredProvider(raw, panel, cutoff)
    end = provider.dates[-1]
    result = {}
    for spec in specs:
        # Original seven inputs are an immutable control, not replaced by
        # newly sourced data. Extra formulas are recomputed from raw inputs.
        if spec.factor_id in panel.names:
            continue
        matrix, _ = compute_factor(spec, provider, start='2024-01-01', end=end)
        bridge = bridges.get(spec.factor_id)
        if bridge is not None:
            cache, bridge_end = bridge
            dates = matrix.index[matrix.index < bridge_end]
            matrix.loc[dates] = cache.reindex(index=dates, columns=matrix.columns)
        result[spec.factor_id] = matrix
    return result


def build_features(panel, values):
    base, pool = feature_panel(panel)
    extended = base.copy()
    for name in sorted(values):
        matrix = values[name].reindex_like(pool).where(pool)
        extended[name] = rank_panel(stack_matrix(matrix)).reindex(base.index)
    return extended.sort_index()


def construct_features(specs, raw, panel, inputs, cache_dir, audit_dir):
    inputs = Path(inputs)
    values_dir = inputs / 'factors'
    values_dir.mkdir(parents=True, exist_ok=True)
    provider = RecoveredProvider(raw, panel)
    values, bridges, receipts = {}, {}, []
    for spec in specs:
        if spec.factor_id in panel.names:
            receipts.append({'factor': spec.factor_id, 'method': 'frozen_baseline', 'source_sha256': spec.source_sha256})
            continue
        matrix, diagnostics = compute_factor(spec, provider, start='2024-01-01', end=panel.opens.index[-1])
        receipt = {'factor': spec.factor_id, 'source_sha256': spec.source_sha256,
                   'method': 'raw_recomputed', 'diagnostics': diagnostics}
        if spec.setting.get('context_eligible', False):
            cache, provenance = verified_cache(spec, cache_dir, audit_dir)
            if cache is not None:
                # Missing pre-2024 eligibility can influence only the declared
                # finite warmup. Check recovered/cache overlap after that boundary.
                bridge_end = pd.Timestamp('2024-01-01') + pd.Timedelta(days=spec.setting['warmup_bars'] + 2)
                a, b = matrix.loc[bridge_end:].align(cache.loc[bridge_end:], join='inner')
                pd.testing.assert_frame_equal(a, b, check_names=False, check_freq=False, rtol=1e-10, atol=1e-10)
                receipts.append({**receipt, 'cache_overlap_verified': True,
                                 'bridge_end_exclusive': str(bridge_end.date()), **provenance})
                bridges[spec.factor_id] = (cache, bridge_end)
                early = matrix.index[matrix.index < bridge_end]
                matrix.loc[early] = cache.reindex(index=early, columns=matrix.columns)
            else:
                # Without early context evidence do not present contaminated
                # rolling windows as available feature observations.
                valid_start = pd.Timestamp('2024-01-01') + pd.Timedelta(days=spec.setting['warmup_bars'] + 2)
                matrix.loc[matrix.index < valid_start] = np.nan
                bridges[spec.factor_id] = (matrix.copy(), valid_start)
                receipts.append({**receipt, 'early_context_unavailable_until': str(valid_start.date())})
        else:
            receipts.append(receipt)
        values[spec.factor_id] = matrix
        matrix.to_parquet(values_dir / f'{spec.factor_id}.parquet')
        print(f'FEATURE {spec.factor_id}: {int(matrix.notna().to_numpy().sum())}', flush=True)
    frame = build_features(panel, values)
    frame.to_parquet(inputs / 'features.parquet')
    write_json(inputs / 'feature_receipts.json', _json_safe(receipts))
    return frame, values, bridges, receipts
