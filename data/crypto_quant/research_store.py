"""Read the versioned Binance–Bybit research snapshot with historical membership."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

_DAY = 86_400_000
_OI_STUDY_START_DAY = (pd.Timestamp('2026-06-08') - pd.Timestamp('1970-01-01')).days
_OI_STUDY_END_DAY = (pd.Timestamp('2026-09-22') - pd.Timestamp('1970-01-01')).days
_WINDOW_COLUMNS = ['cmc_id','cmc_symbol','binance_symbol','venue_symbol','start_ms','end_ms','mapping_status']
_GAP_COLUMNS = _WINDOW_COLUMNS[:4] + ['date','expected_slots','observed_slots','missing_slots','reason']
_FREQUENCIES = {300_000:'5m',3_600_000:'1h',_DAY:'1d'}
_BASE_COLUMNS = ['event_time_ms','available_at_ms','cmc_id','cmc_symbol','binance_symbol','venue_symbol','source_id']


@dataclass(frozen=True)
class ResearchRead:
    data: pd.DataFrame
    gaps: pd.DataFrame
    windows: pd.DataFrame
    dataset: str
    frequency: str


def _ms(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError('Timestamp must be present')
    timestamp = timestamp.tz_localize('UTC') if timestamp.tzinfo is None else timestamp.tz_convert('UTC')
    if timestamp.value % 1_000_000:
        raise ValueError('Timestamp must align to whole milliseconds')
    return timestamp.value // 1_000_000


def _frequency(dataset, interval):
    return _FREQUENCIES.get(interval, 'snapshot' if dataset=='tickers_snapshot' else 'events')


class ResearchStore:
    """An independent snapshot reader. All HDF5 handles are opened read-only."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with pd.HDFStore(self.path, mode='r') as store:
            self._catalog = store['/meta/datasets'].copy()
            self._mapping = store['/meta/symbol_mapping'].copy()
            self._timing = store['/meta/availability_policy'].set_index('dataset')
            self._universes = {u:store[f'/universe/{u.lower()}_monthly'] for u in ('CMC50','CMC100')}
        self._catalog['fields'] = self._catalog.fields.map(json.loads)
        self._catalog['frequency'] = [_frequency(d,n) for d,n in zip(self._catalog.dataset,self._catalog.frequency_ms)]
        self._schema = {
            (venue,dataset):set().union(*group.fields)
            for (venue,dataset),group in self._catalog.groupby(['venue','dataset'])
        }
        # The mapping snapshot has a finite final validity boundary.
        self._horizon = max(map(_ms,self._mapping.segment_end_utc))

    def catalog(self) -> pd.DataFrame:
        """Return one row per physical partition, including its native fields and frequency."""
        result = self._catalog.copy()
        result['fields'] = result.fields.map(tuple)
        return result

    def membership(self, *, universe, start, end):
        """Return historical membership by UTC date, including legacy CMC50 end days."""
        universe=universe.upper()
        if universe not in self._universes:
            raise ValueError('universe must be CMC50 or CMC100')
        lo,hi=_ms(start),_ms(end)
        if lo>=hi or hi>self._horizon:
            raise ValueError('Invalid membership interval')
        frame=self._universes[universe]
        dates=pd.date_range(pd.Timestamp(lo,unit='ms').normalize(),
                            pd.Timestamp(hi-1,unit='ms').normalize())
        start_dates=pd.to_datetime(frame.effective_date)
        end_dates=pd.to_datetime(frame.effective_end_date.replace('',pd.NaT))
        decisions=pd.to_datetime(frame.decision_date)
        result={}
        for day in dates:
            within_end=end_dates.ge(day) if universe=='CMC50' else end_dates.gt(day)
            active=frame.loc[start_dates.le(day)&decisions.le(day)&(within_end|end_dates.isna())]
            result[day]=set(active.binance_symbol)
        return result

    def read_native(self, *, venue, dataset, instruments, start, end, as_of=None, fields=None):
        """Read venue-native rows before applying membership, for warmup and exit cash flows."""
        venue=venue.lower()
        lo,hi=_ms(start),_ms(end)
        if lo>=hi or hi>self._horizon:
            raise ValueError('Invalid native read interval')
        cutoff=_ms(end if as_of is None else as_of)
        codes=[instruments] if isinstance(instruments,str) else instruments
        catalog=self._catalog.loc[self._catalog.venue.eq(venue)&self._catalog.dataset.eq(dataset)]
        if catalog.empty or dataset=='tickers_snapshot':
            raise ValueError('Expected a venue-native time series dataset')
        columns=list(dict.fromkeys(['event_time_ms','available_at_ms','venue_symbol','source_id']+
            list(fields if fields is not None else sorted(self._schema[venue,dataset]))))
        if not set(columns)<=self._schema[venue,dataset]|{'venue_symbol'}:
            raise ValueError('Unknown native market field')
        rows=[]
        with pd.HDFStore(self.path,mode='r') as store:
            for entry in catalog[catalog.symbol.isin(codes)].itertuples(index=False):
                frame=store[entry.h5_key]
                ts=frame.event_time_ms.to_numpy()
                a,b=np.searchsorted(ts,[lo,hi])
                selected=frame.iloc[a:b]
                selected=selected.loc[selected.available_at_ms.le(cutoff)]
                if len(selected):
                    rows.append(selected.assign(venue_symbol=entry.symbol).reindex(columns=columns))
        return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=columns)

    def _windows(self, universe, venue, lo, hi, instruments):
        members = self._universes[universe]
        if instruments is not None:
            members = members[members.binance_symbol.isin(instruments)]
        pairs = self._mapping.groupby(['decision_date','cmc_id'], sort=False)
        rows = []
        for member in members.itertuples(index=False):
            start = max(lo,_ms(member.effective_date))
            member_end = self._horizon if pd.isna(member.effective_end_date) or member.effective_end_date=='' else _ms(member.effective_end_date)
            if universe=='CMC50' and pd.notna(member.effective_end_date) and member.effective_end_date!='':
                member_end+=_DAY
            stop = min(hi,member_end)
            if start>=stop:
                continue
            key = (str(pd.Timestamp(member.decision_date).date()),member.cmc_id)
            segments = pairs.get_group(key) if key in pairs.groups else None
            identity = (member.cmc_id,member.cmc_symbol,member.binance_symbol)
            if segments is None:
                code = member.binance_symbol if venue=='binance' else ''
                rows.append((*identity,code,start,stop,'no_cross_venue_mapping'))
                continue
            cursor = start
            for segment in segments.sort_values('segment_start_utc').itertuples(index=False):
                left = max(start,_ms(segment.segment_start_utc))
                right = min(stop,_ms(segment.segment_end_utc))
                if left>=right:
                    continue
                if left>cursor:
                    code = member.binance_symbol if venue=='binance' else ''
                    rows.append((*identity,code,cursor,left,'no_cross_venue_mapping'))
                cursor=right
                code = ''
                if venue=='binance' and segment.status!='binance_outside_contract':
                    code=member.binance_symbol
                if venue=='bybit' and segment.status.startswith('matched'):
                    code=segment.bybit_symbol
                rows.append((*identity,code,left,right,segment.status))
            if cursor<stop:
                code = member.binance_symbol if venue=='binance' else ''
                rows.append((*identity,code,cursor,stop,'no_cross_venue_mapping'))
        return pd.DataFrame(rows,columns=_WINDOW_COLUMNS)

    def read(self, *, universe: str, venue: str, start, end, as_of=None,
             dataset: str | None = None, frequency: str | None = None,
             fields: Sequence[str] | None = None,
             instruments: Sequence[str] | None = None) -> ResearchRead:
        """Read observed rows and explicit gaps over the UTC interval [start, end).

        Instruments are historical Binance codes used by the CMC membership tables.
        The timestamp cutoff is inclusive and defaults to end. Requested fields
        with no value in a particular partition remain null.
        """
        universe,venue=universe.upper(),venue.lower()
        if universe not in self._universes:
            raise ValueError('universe must be CMC50 or CMC100')
        if venue not in ('binance','bybit'):
            raise ValueError('venue must be Binance or Bybit')
        lo,hi=_ms(start),_ms(end)
        if lo>=hi:
            raise ValueError('start must precede end')
        if hi>self._horizon:
            raise ValueError('end exceeds the snapshot mapping horizon')
        cutoff=_ms(end if as_of is None else as_of)
        requested=list(dict.fromkeys([fields] if isinstance(fields,str) else fields or []))
        catalog=self._catalog[self._catalog.venue.eq(venue)]
        if dataset is not None:
            catalog=catalog[catalog.dataset.eq(dataset)]
        if frequency is not None:
            catalog=catalog[catalog.frequency.eq(frequency)]
        candidates=[d for d in sorted(catalog.dataset.unique()) if set(requested)<=self._schema[venue,d] | set(_BASE_COLUMNS)]
        if len(candidates)!=1:
            raise ValueError(f'Select one dataset for these fields and frequency. Candidates: {candidates}')
        dataset=candidates[0]
        catalog=catalog[catalog.dataset.eq(dataset)]
        interval=int(catalog.frequency_ms.iloc[0])
        frequency=str(catalog.frequency.iloc[0])
        if not requested:
            requested=sorted(self._schema[venue,dataset]-set(_BASE_COLUMNS))
        columns=list(dict.fromkeys(_BASE_COLUMNS+requested))
        if isinstance(instruments,str):
            instruments=[instruments]
        windows=self._windows(universe,venue,lo,hi,instruments)
        lag=int(self._timing.at[dataset,'availability_lag_ms'])
        observations,gaps=[],[]
        empty_template=None
        by_symbol=catalog.set_index('symbol')
        with pd.HDFStore(self.path,mode='r') as store:
            snapshot=store[by_symbol.at['snapshot','h5_key']] if frequency=='snapshot' and len(windows) else None
            for code,segments in windows.groupby('venue_symbol',sort=False):
                frame=None
                if snapshot is not None and code:
                    frame=snapshot[snapshot.symbol.eq(code)]
                elif code in by_symbol.index:
                    frame=store[by_symbol.at[code,'h5_key']]
                if frame is not None:
                    ts=frame.event_time_ms.to_numpy()
                for w in segments.itertuples(index=False):
                    rows=None
                    if frame is not None:
                        a,b=np.searchsorted(ts,[w.start_ms,w.end_ms])
                        rows=frame.iloc[a:b]
                        rows=rows.loc[rows.available_at_ms.le(cutoff)].copy()
                        for name in ('cmc_id','cmc_symbol','binance_symbol','venue_symbol'):
                            rows[name]=getattr(w,name)
                        projected=rows.reindex(columns=columns)
                        if len(rows):
                            observations.append(projected)
                        elif empty_template is None:
                            empty_template=projected
                    if frequency!='snapshot':
                        gaps.extend(_gaps(w,rows,interval,lag,cutoff,venue,dataset))
        if observations:
            result=pd.concat(observations,ignore_index=True)
        else:
            result=empty_template if empty_template is not None else pd.DataFrame(columns=columns)
        if len(result):
            result=result.sort_values(['event_time_ms','cmc_id']).reset_index(drop=True)
        detail=pd.DataFrame(gaps,columns=_GAP_COLUMNS)
        return ResearchRead(result,detail,windows,dataset,frequency)


def _gaps(window, rows, interval, lag, cutoff, venue, dataset):
    w=window
    first_day=w.start_ms//_DAY
    last_day=(w.end_ms-1)//_DAY
    valid_last=cutoff-lag
    counts={} if rows is None else rows.event_time_ms.floordiv(_DAY).value_counts().to_dict()
    for day in range(first_day,last_day+1):
        if venue=='bybit' and dataset=='oi_5m' and not _OI_STUDY_START_DAY<=day<=_OI_STUDY_END_DAY:
            # Outside the acquired study window there is no expected grid.
            continue
        begin=max(w.start_ms,day*_DAY)
        stop=min(w.end_ms,(day+1)*_DAY)
        if interval:
            first=(begin+interval-1)//interval
            last=min(stop-1,valid_last)//interval
            expected=max(0,last-first+1)
        else:
            # Funding schedules vary by symbol and time. Only full, elapsed UTC
            # days have an auditable one-or-more-events expectation.
            expected=int(begin==day*_DAY and stop==(day+1)*_DAY and stop<=cutoff)
        count=min(expected,counts.get(day,0))
        if expected>count:
            reason='no_eligible_contract' if not w.venue_symbol else 'missing_native_slots'
            yield (w.cmc_id,w.cmc_symbol,w.binance_symbol,w.venue_symbol,
                   pd.Timestamp(day,unit='D',tz='UTC'),expected,count,expected-count,reason)
