"""Zero-label event completion audit against already frozen v4 feature values."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def event_metadata(bars):
    """Original v4 event selection, for a single complete already-qualified day."""
    stamp = pd.DatetimeIndex(pd.to_datetime(bars.date, utc=True)).tz_localize(None)
    order = np.argsort(stamp)
    bars, stamp = bars.iloc[order], stamp[order]
    if len(bars) != 288 or not stamp.equals(pd.date_range(stamp[0].normalize(), periods=288, freq='5min')):
        raise ValueError('qualified event is missing its complete UTC day')
    close_times = pd.DatetimeIndex(pd.to_datetime(bars.close_time, utc=True)).tz_localize(None)
    if not close_times.equals(stamp + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)):
        raise ValueError('invalid close times')
    q, buy, c, o = [bars[k].to_numpy(float) for k in ('quote_volume','taker_buy_quote_volume','close','open')]
    net = (2*buy-q).reshape(24,12).sum(axis=1)
    hour = int(np.abs(net[:23]).argmax())
    event_q = q.reshape(24,12).sum(axis=1)[hour]
    previous = np.r_[o[0], c[:-1]]
    variance = np.log(c/previous)**2
    scale = np.sqrt(variance.reshape(24,12).sum(axis=1)[hour:hour+2].sum())
    if event_q <= 0 or scale <= 0 or net[hour] == 0:
        raise ValueError('frozen finite event has invalid denominator')
    return {'event_hour': hour, 'pressure': float(net[hour]/event_q),
        'response': float(np.log(c[12*(hour+2)-1]/c[12*(hour+1)-1])/scale),
        'response_completion_boundary_hour': hour+2,
        'response_to_next_open_hours': 22-hour}


def run(output, origin, support):
    output.mkdir(parents=True, exist_ok=False)
    im = read_verified_manifest(origin / 'snapshot.json')
    design = read_verified_manifest(support / 'diagnostic_design.json')
    names = ('pressure','response','response20','momentum20','pit','quality')
    for name in names:
        if digest(support / (name+'.parquet')) != design['support_artifacts'][name+'.parquet']:
            raise ValueError('frozen feature changed')
    frames = {n: pd.read_parquet(support/(n+'.parquet')) for n in names}
    p,r = frames['pressure'],frames['response']
    common = frames['pit'] & frames['quality'] & np.isfinite(p) & np.isfinite(r) & np.isfinite(frames['response20']) & np.isfinite(frames['momentum20']) & (p!=0) & (r!=0)
    records = {row['path']: row for row in im['files']}
    if im.get('training_only') is not True or im['last_loaded_stage_end'][:10] != '2025-06-30':
        raise ValueError('training-only source required')
    write_artifact(output/'plan.json',{'kind':'event_timing_zero_label_v1','source_manifest_sha256':im['sha256'],
        'frozen_support_design_sha256':design['sha256'],'script_sha256':digest(__file__),
        'calendar':['2024-07-01','2025-06-26'],'selection':'original frozen no-label common sample',
        'label_queries':0,'backtest_calls':0,'failure_policy':'stop, do not change v4 semantics'},immutable=True)
    # Explicitly prevent accidental use of labels/accounts, even on this standalone path.
    from factor_common import labels,backtest
    def forbidden(*a,**kw):
        raise AssertionError('zero-label audit cannot evaluate targets or accounts')
    labels.make_labels = backtest.run_backtest = forbidden
    rows, touched = [], {}
    for symbol in common.columns:
        dates = common.index[common[symbol]]
        for month in dates.to_period('M').unique():
            rel = 'crypto_quant_5m/klines/'+symbol+'/'+str(month)+'.parquet'
            path = origin/rel
            row = records[rel]
            if path.stat().st_nlink != 1 or path.stat().st_mode & 0o222 or digest(path) != row['sha256']:
                raise ValueError('minute source changed')
            touched[rel] = row['sha256']
            bars = pd.read_parquet(path, columns=['date','close_time','open','close','quote_volume','taker_buy_quote_volume'],
                filters=[('date','>=',dates.min()),('date','<',dates.max()+pd.Timedelta(days=1))])
            groups = dict(tuple(bars.groupby(pd.to_datetime(bars.date,utc=True).dt.tz_localize(None).dt.normalize())))
            for date in dates[dates.to_period('M')==month]:
                meta = event_metadata(groups[date])
                if not np.isclose(meta['pressure'],p.loc[date,symbol],atol=1e-12,rtol=1e-12) or not np.isclose(meta['response'],r.loc[date,symbol],atol=1e-12,rtol=1e-12):
                    raise ValueError('metadata does not reproduce frozen v4 event')
                rows.append({'date':date,'instrument':symbol,**meta,
                    'pressure_abs_diff':abs(meta['pressure']-p.loc[date,symbol]),
                    'response_abs_diff':abs(meta['response']-r.loc[date,symbol])})
    events = pd.DataFrame(rows)
    assert len(events) == int(common.to_numpy().sum())
    events.to_parquet(output/'events.parquet',index=False)
    for rel,sha in touched.items():
        if digest(origin/rel) != sha:
            raise ValueError('input changed during audit')
    summary = {'status':'complete','sample_asset_days':len(events),'raw_minute_files_read':len(touched),
        'event_hour_counts':events.event_hour.value_counts().sort_index().to_dict(),
        'response_to_next_open_hours_quantiles':events.response_to_next_open_hours.quantile([0,.1,.25,.5,.75,.9,1]).to_dict(),
        'max_pressure_abs_diff':float(events.pressure_abs_diff.max()),'max_response_abs_diff':float(events.response_abs_diff.max()),
        'current_state_and_raw_response_same_event':True,'availability':'all UTC day bars must close before signal availability',
        'latency_limit':'bar-boundary response completion to ideal next UTC open; ignores compute/order latency, no price decay inference',
        'market_label_queries':0,'physical_backtest_calls':0,'uses_2026':False,
        'input_hashes_unchanged':touched,'events_sha256':digest(output/'events.parquet')}
    write_artifact(output/'summary.json',summary,immutable=True)
    print({k:v for k,v in summary.items() if k!='input_hashes_unchanged'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('output','origin-inputs','support'):
        p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    run(a.output.resolve(),a.origin_inputs.resolve(),a.support.resolve())
