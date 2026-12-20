"""Leave contiguous high-dispersion episodes out of frozen paired ledgers."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path('outputs/cmc50_dispersion_quarterly')
OUT = Path('outputs/cmc50_dispersion_episode_robustness')
ORIGINAL = Path('data/crypto_quant.h5')
GATE = 'High dispersion A2+E'
CONTROLS = ('A2','A2+E')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def attribution(ledger, signals, boundary):
    execution = signals.signal_day + pd.Timedelta(days=1)
    k = np.searchsorted(execution.to_numpy(), ledger.index.to_numpy(), side=boundary)-1
    k = np.maximum(k,0)
    tags = signals.episode.fillna(0).astype(int).to_numpy()[k]
    assert tags.shape == (len(ledger),)
    return tags


class PairedResampling:
    def __init__(self, tags, delta, episodes):
        self.tags=tags
        self.delta=delta
        n=len(delta)
        starts=np.random.default_rng(20261215).integers(n,size=(4000,(n+9)//10))
        ids=((starts[...,None]+np.arange(10))%n).reshape(4000,-1)[:,:n]
        self.weights=np.stack([np.bincount(row,minlength=n) for row in ids]).astype(float)
        design=(tags[:,None]==episodes).astype(float)
        self.n_draw=self.weights@design
        self.p_draw=self.weights@(design*delta[:,None])
        self.full_draw=self.weights@delta
        self.episodes=np.asarray(episodes)
        self.totals=design.T@delta
        self.counts=design.sum(axis=0)

    def estimate(self, removed):
        select=np.isin(self.episodes,removed)
        keep=~np.isin(self.tags,removed)
        draw_n=len(self.delta)-self.n_draw[:,select].sum(axis=1)
        draw_sum=self.full_draw-self.p_draw[:,select].sum(axis=1)
        lo,hi=np.quantile(draw_sum[draw_n>0]/draw_n[draw_n>0],[.05,.95])
        return dict(days=int(keep.sum()),removed_days=int((~keep).sum()),mean=self.delta[keep].mean(),
                    low90=lo,high90=hi,removed_bp_total=self.delta[~keep].sum())


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    original_hash=sha(ORIGINAL)
    filenames=('daily_net_bp.csv','triggers.csv','episodes.csv','paired.csv','protocol.json')
    hashes={key:sha(SOURCE/key) for key in filenames}
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    assert original_hash==protocol['original_sha256']
    daily=pd.read_csv(SOURCE/'daily_net_bp.csv',parse_dates=['date'])
    signals=pd.read_csv(SOURCE/'triggers.csv',parse_dates=['signal_day'])
    intervals=pd.read_csv(SOURCE/'episodes.csv')
    ids=intervals.episode.astype(int).tolist()
    known=pd.read_csv(SOURCE/'paired.csv')
    known=known.loc[known.quarter.eq('all')&known.metric.eq('net_bp')&known.treatment.eq(GATE)]
    calculators={}
    contribution=[]
    for offset,group in daily.groupby('offset'):
        ledger=group.set_index('date').sort_index()
        signal=signals.loc[signals.offset.eq(offset)].sort_values('signal_day')
        assert ledger.index.equals(pd.date_range(ledger.index.min(),ledger.index.max(),freq='D'))
        for boundary in ('right','left'):
            tags=attribution(ledger,signal,boundary)
            for control in CONTROLS:
                delta=(ledger[GATE]-ledger[control]).to_numpy()
                calc=PairedResampling(tags,delta,ids)
                calculators[boundary,offset,control]=calc
                if boundary=='right':
                    check=known.loc[known.offset.eq(offset)&known.control.eq(control)].iloc[0]
                    current=calc.estimate([])
                    np.testing.assert_allclose([current[k] for k in ('mean','low90','high90')],
                                               check[['mean','low90','high90']].astype(float).to_numpy(),
                                               atol=1e-10,rtol=0)
                for i,episode in enumerate(ids):
                    days=int(calc.counts[i])
                    contribution.append(dict(boundary=boundary,offset=offset,control=control,
                        episode=episode,ledger_days=days,
                        triggers=int(signal.episode.eq(episode).sum()),
                        contribution_sum_bp=calc.totals[i],
                        contribution_to_full_mean_bp=calc.totals[i]/len(delta),
                        mean_bp=calc.totals[i]/days if days else np.nan))
    estimates=[]
    for (boundary,offset,control),calc in calculators.items():
        indices=np.flatnonzero(calc.counts>0)
        own_order=[ids[i] for i in sorted(indices,key=lambda i:(-calc.totals[i],ids[i]))]
        shared_mean=np.mean([other.totals/len(other.delta)
                            for (clock,_,base),other in calculators.items()
                            if clock==boundary and base==control],axis=0)
        shared_order=[ids[i] for i in np.argsort(-shared_mean,kind='stable')]
        scenarios=[('full',[]),('all_triggered',own_order)]
        scenarios.extend(('leave_one',[episode]) for episode in ids)
        for n in (1,3,5):
            scenarios.extend([(f'own_top{n}',own_order[:n]),(f'shared_top{n}',shared_order[:n])])
        for scenario,removed in scenarios:
            estimates.append(dict(boundary=boundary,offset=offset,control=control,scenario=scenario,
                                  removed_episodes='|'.join(map(str,removed)),**calc.estimate(removed)))
    pd.DataFrame(contribution).merge(intervals,on='episode',validate='many_to_one').to_csv(
        OUT/'episode_contributions.csv',index=False)
    results=pd.DataFrame(estimates)
    results.to_csv(OUT/'robustness.csv',index=False)
    results.loc[results.scenario.eq('leave_one')].to_csv(OUT/'leave_one_episode_out.csv',index=False)
    assert original_hash==sha(ORIGINAL)
    assert hashes=={key:sha(SOURCE/key) for key in filenames}
    (OUT/'audit.json').write_text(json.dumps(dict(input_hashes=hashes,original_sha256=original_hash,
                                                  episodes=len(ids),full_intervals_reproduced=True),indent=2)+'\n')
    print(results.loc[results.boundary.eq('right') & results.scenario.isin(['full','own_top3','own_top5','shared_top5'])]
          [['offset','control','scenario','mean','low90','high90']].round(3).to_string(index=False))

if __name__=='__main__':
    run()
