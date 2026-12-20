"""Opt-in, campaign-scoped raw preparation accounts; no selection evidence cache."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict,is_dataclass
from datetime import date,datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
from .artifacts import read_verified_manifest,write_artifact
from .runtime_snapshot import _inventory

_ACTIVE=ContextVar('frozen_preparation_accounts',default=None)
VERSION='frozen_preparation_raw_accounts_v1'


def _sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,default=str)


def current_preparation_bundle():return _ACTIVE.get()


def frame_bytes_digest(frame):
    # Parquet encodes all cells, axes and dtype metadata. This is additional
    # to the old row hashes, not reliance on the older coarse data fingerprint.
    return hashlib.sha256(frame.to_parquet(index=True)).hexdigest()


def _encode(value,root,files):
    if isinstance(value,(pd.DataFrame,pd.Series)):
        name='frame_%04d.parquet'%len(files);frame=value.to_frame() if isinstance(value,pd.Series) else value
        frame.to_parquet(root/name,index=True);files[name]=_sha(root/name)
        index=frame.index
        return {'kind':'series' if isinstance(value,pd.Series) else 'frame','file':name,
                'name':_encode(value.name,root,files) if isinstance(value,pd.Series) else None,
                'index_freq':index.freqstr if isinstance(index,pd.DatetimeIndex) else None}
    if isinstance(value,dict):return {'kind':'dict','items':[[ _encode(k,root,files),_encode(v,root,files)] for k,v in value.items()]}
    if isinstance(value,(tuple,list)):return {'kind':'tuple' if isinstance(value,tuple) else 'list','items':[_encode(v,root,files) for v in value]}
    if value is pd.NaT:return {'kind':'nat'}
    if isinstance(value,(pd.Timestamp,datetime,date)):return {'kind':'timestamp','value':pd.Timestamp(value).isoformat()}
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float):return {'kind':'float','value':value.hex()}
    if value is None or isinstance(value,(str,int,bool)):return {'kind':'scalar','value':value}
    raise TypeError('unsupported preparation payload type: '+type(value).__name__)


def _decode(node,root,files):
    kind=node['kind']
    if kind in ('frame','series'):
        name=node['file']
        if name not in files or Path(name).name!=name or _sha(root/name)!=files[name]:raise ValueError('preparation frame hash/path mismatch')
        frame=pd.read_parquet(root/name)
        if node['index_freq'] is not None:frame.index.freq=node['index_freq']
        if kind=='series':
            value=frame.iloc[:,0];value.name=_decode(node['name'],root,files);return value
        return frame
    if kind=='dict':return {_decode(k,root,files):_decode(v,root,files) for k,v in node['items']}
    if kind in ('tuple','list'):
        result=[_decode(v,root,files) for v in node['items']];return tuple(result) if kind=='tuple' else result
    if kind=='nat':return pd.NaT
    if kind=='timestamp':return pd.Timestamp(node['value'])
    if kind=='float':return float.fromhex(node['value'])
    if kind=='scalar':return node['value']
    raise ValueError('unsupported preparation payload node')


class PreparationAccountBundle:
    def __init__(self,directory,campaign_id,run_id):
        if not all(isinstance(v,str) and v.strip() for v in (campaign_id,run_id)):
            raise ValueError('explicit campaign_id and source run_id required')
        self.directory=Path(directory).resolve();self.directory.mkdir(parents=True,exist_ok=True)
        self.campaign_id=campaign_id;self.run_id=run_id
        self.root=Path(__file__).resolve().parents[1]
        self.sources=_inventory(self.root)
        self.identities={}

    def key(self,account_identity,config,runner):
        if getattr(runner,'__closure__',None):raise ValueError('persistent preparation requires a source-defined account function without closure')
        code=getattr(runner,'__code__',None)
        if code is None:raise ValueError('persistent preparation requires a Python account function')
        source=Path(code.co_filename)
        if not source.is_file():raise ValueError('account implementation source unavailable')
        current_sources=_inventory(self.root)
        if current_sources!=self.sources:raise ValueError('runtime sources changed during preparation bundle scope')
        payload={'version':VERSION,'campaign':self.campaign_id,'account':account_identity,
            'config':asdict(config) if is_dataclass(config) else vars(config),
            'runtime_sources':current_sources,
            'runner':{'module':runner.__module__,'qualname':runner.__qualname__,
                'source_sha256':_sha(source),'bytecode':hashlib.sha256(code.co_code).hexdigest()},
            'dependencies':{n:importlib.metadata.version(n) for n in ('numpy','pandas','pyarrow')},
            'python':sys.version}
        payload=json.loads(_canonical(payload))
        key=hashlib.sha256(_canonical(payload).encode()).hexdigest()
        self.identities[key]=payload
        return key

    def read(self,key):
        directory=self.directory/key
        if not directory.exists():return None
        try:
            manifest=read_verified_manifest(directory/'manifest.json')
            if manifest['kind']!=VERSION or manifest['key']!=key or manifest['campaign_id']!=self.campaign_id or manifest['origin_physical_calls']!=1:
                raise ValueError('preparation manifest identity mismatch')
            if hashlib.sha256(_canonical(manifest['identity']).encode()).hexdigest()!=key:
                raise ValueError('preparation identity digest mismatch')
            charge=manifest['origin_charge']
            if charge['preparation_call_ordinal']<1 or charge['actual_call_ordinal']<1 or not charge['category']:
                raise ValueError('preparation origin charge missing')
            files=manifest['files']
            if set(p.name for p in directory.iterdir())!={'manifest.json',*files}:raise ValueError('preparation entry file inventory mismatch')
            for name,sha in files.items():
                if Path(name).name!=name or _sha(directory/name)!=sha:raise ValueError('preparation payload corrupt')
            return _decode(manifest['payload'],directory,files),manifest
        except Exception as exc:
            raise ValueError('frozen preparation entry rejected: '+str(exc)) from exc

    def store(self,key,result,*,origin_charge):
        temporary=Path(tempfile.mkdtemp(prefix='.prepare-',dir=self.directory))
        try:
            files={};payload=_encode(result,temporary,files)
            write_artifact(temporary/'manifest.json',{'kind':VERSION,'key':key,'campaign_id':self.campaign_id,
                'source_run_id':self.run_id,'origin_physical_calls':1,'origin_charge':origin_charge,'identity':self.identities[key],'files':files,'payload':payload},immutable=True)
            for p in temporary.iterdir():p.chmod(0o444)
            try:os.rename(temporary,self.directory/key)
            except OSError:
                if not (self.directory/key).is_dir():raise
                # A concurrent complete writer wins; never replace an existing entry.
                self.read(key)
            return self.read(key)[1]
        finally:
            if temporary.exists():shutil.rmtree(temporary)


@contextmanager
def preparation_account_bundle(directory,*,campaign_id,run_id):
    """Explicitly wrap a bounded training run; absent context is default-off.

    Only raw complete preparation accounts are persisted. Source calls belong
    to source_run_id; warm hits are inherited evidence, never fresh validation.
    """
    if _ACTIVE.get() is not None:raise ValueError('nested preparation bundle scopes unsupported')
    bundle=PreparationAccountBundle(directory,campaign_id,run_id);token=_ACTIVE.set(bundle)
    try:yield bundle
    finally:_ACTIVE.reset(token)
