"""Check public aggregates without the private training or gallery files."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from tier_eval import DEPTH, ARMS, contrasts

ROOT=Path(__file__).resolve().parent
def read(stage,name):
    with (ROOT/stage/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check(stage):
    tier=stage=='tier'
    steps=(360,720) if tier else (120,360)
    m={}
    for row in read(stage,'metrics'):
        ds,step,seed,ph,k=[row[x] for x in ('dataset','step','seed','phase','method')]
        key=ds,int(step),int(seed),ph,k
        assert key not in m
        m[key]=np.array([float(row[x]) for x in (('rank_pct','map_pct','filtered_pct','candidates') if tier else ('rank1_pct','map_pct','coverage_pct','candidates'))])
        assert np.isfinite(m[key]).all() and (m[key]>=0).all() and (m[key][:3]<=100).all()
    policies={k[-1] for k in m}
    if tier:assert policies=={'base'}|{f'{k}/{a}' for k in DEPTH for a in ARMS}
    else:assert len(policies)==24
    assert len(m)==len(policies)*72
    for ds in ('market','prcc'):
        phases=('clean','rect','vertical','texture') if ds=='market' else [d+'/'+p for d in ('A→B','B→A') for p in ('clean','rect','vertical')]
        for step in steps:
            for seed in (7,17,29):
                for k in policies:
                    np.testing.assert_allclose(m[ds,step,seed,'pooled',k],np.mean([m[ds,step,seed,p,k] for p in phases],0),atol=1e-8)
    pairs=read(stage,'paired')
    assert len(pairs)==(480 if tier else 312)
    for row in pairs:
        prefix=row['dataset'],int(row['step']),int(row['seed']),'pooled'
        a,b=row['comparison'].split(' vs ' if tier else '/')
        np.testing.assert_allclose((m[prefix+(a,)]-m[prefix+(b,)])[:2],[float(row['rank_pp']),float(row['map_pp'])],atol=1e-7)
    events=defaultdict(dict)
    for r in read(stage,'events'):
        k=r['dataset'],int(r['step']),int(r['seed']),r['phase'],r['method' if tier else 'comparison']
        if r['coverage']=='all':continue
        assert r['coverage'] not in events[k]
        events[k][r['coverage']]=np.array([int(r[x]) for x in (('loss','tie','win') if tier else ('losses','ties','wins'))])
    assert len(events)==60*(20 if tier else 72)
    for k,g in events.items():
        a,b=(k[-1],'5/one') if tier else k[-1].split('/')
        loss,tie,win=sum(g.values())
        n=120 if k[0]=='market' else 71
        assert loss+tie+win==n and win-loss==round((m[k[:-1]+(a,)][0]-m[k[:-1]+(b,)][0])*n/100)
    if tier:
        rows=read(stage,'added')
        assert len(rows)==60
        for r in rows:
            k=r['dataset'],int(r['step']),int(r['seed']),r['phase'],'200/one'
            v=events[k]['added']
            assert sum(v)==int(r['total']) and v[2]-v[0]==int(r['post_filter_hit'])-int(r['baseline_hit'])
            assert sum(int(r[a]) for a in ('positive_first','filtered_first','global_incumbent','other_old_negative','new_negative'))==sum(v)
    else:
        rows=read(stage,'controlled')
        assert len(rows)==1920 and all(int(r['eligible_queries'])==(113 if r['dataset']=='market' else 71) and int(r['draws'])==10 for r in rows)
    return m

if __name__=='__main__':
    depth=check('depth')
    tier=check('tier')
    for (ds,step,seed,phase,k),row in tier.items():
        if step!=360:continue
        if k=='base':ref='0'
        elif k.endswith('/one'):ref=k.split('/')[0]
        elif k.endswith('/soft5'):ref='soft'+k.split('/')[0]
        else:continue
        np.testing.assert_allclose(row[:2],depth[ds,step,seed,phase,ref][:2],rtol=0,atol=1e-4)
    print('Verified 24 evaluations including the shared 360-step anchors.')
