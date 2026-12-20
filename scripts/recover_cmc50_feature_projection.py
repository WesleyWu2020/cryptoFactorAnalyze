"""Recover the documented CMC50 member-cell projection from the CMC100 derivative."""
import json
from pathlib import Path

import pandas as pd

from scripts.replay_cmc50_research_h5 import H5, OLD, ResearchStore, sha

OUT = Path('outputs/cmc100_h5_recovery')
SOURCE = Path('outputs/cmc100_expansion/gbdt_inputs/ext_v2_cmc100.h5')


def main():
    target = OUT/'ext_v2_cmc50_member_projection.h5'
    if target.exists():
        raise FileExistsError(target)
    manifest=json.loads(SOURCE.with_name('manifest.json').read_text())
    source_hash=sha(SOURCE)
    assert source_hash==manifest['features_sha256']
    current=json.loads(H5.with_name('manifest.json').read_text())
    assert sha(H5)==current['sha256']
    mask_source=ResearchStore(H5)
    symbols=pd.read_parquet(OLD/'scores.parquet')['A2'].columns
    temp=target.with_suffix('.partial')
    checks=[]
    before={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in [SOURCE,H5]}
    with pd.HDFStore(SOURCE,'r') as src, pd.HDFStore(temp,'w',complevel=5,complib='blosc:zstd') as out:
        keys=sorted(key for key in src.keys() if key.startswith('/ext_features/'))
        index=src[keys[0]].index
        members=mask_source.membership(universe='CMC50',start=index.min(),end=index.max()+pd.Timedelta(days=1))
        mask=pd.DataFrame([[symbol in members[d] for symbol in symbols] for d in index],index=index,columns=symbols)
        for key in keys:
            panel=src[key].reindex(index=index,columns=symbols)
            projected=panel.where(mask)
            out.put(key,projected)
            read=out[key]
            pd.testing.assert_frame_equal(read,projected,check_exact=True)
            checks.append(dict(key=key,eligible_member_cells=int(mask.to_numpy().sum()),
                               finite_cells=int(read.notna().to_numpy().sum())))
    assert before=={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in before}
    temp.replace(target)
    pd.DataFrame(checks).to_csv(OUT/'feature_projection_coverage.csv',index=False)
    (OUT/'feature_projection_manifest.json').write_text(json.dumps(dict(
        path=str(target),sha256=sha(target),source=str(SOURCE),source_sha256=source_hash,
        archived_frozen_source_sha256=manifest['frozen_features_sha256'],
        exact_frozen_file_recovered=False,feature_count=len(checks),
        interpretation='documented CMC50 membership projection from hash-verified derivative',
        first_date=str(index.min().date()),last_date=str(index.max().date())),indent=2))
    print(len(checks),index.min(),index.max(),int(mask.to_numpy().sum()))


if __name__=='__main__':
    main()
