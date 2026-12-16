"""Verify aggregate identities. No private records needed."""
import csv
from pathlib import Path
import numpy as np
from suite_eval import PRIMARY, REFS, KS, ROUTES, routes

def read(name):
    with Path(__file__).with_name(name+'.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check():
    m={}
    for r in read('metrics'):
        k=tuple(r[x] for x in ('dataset','seed','condition','policy'))
        assert k not in m
        m[k]=np.array([float(r[x]) for x in ('rank_pct','map_pct','candidates','mean_k')])
        assert np.isfinite(m[k]).all() and all(0<=x<=100 for x in m[k][:2])
    assert len(m)==756
    policies=set(map(str,KS))|set(ROUTES)|{x+'_weighted' for x in ('5','20','adaptive','guard','continuous')}
    expected=set()
    for ds in ('market','prcc'):
        phases=('clean','rect','vertical','texture') if ds=='market' else [d+'/'+p for d in ('A→B','B→A') for p in ('clean','rect','vertical')]
        for seed in ('7','17','29'):
            for pol in policies:
                np.testing.assert_allclose(m[ds,seed,'pooled',pol],np.mean([m[ds,seed,p,pol] for p in phases],0))
            expected.update((ds,seed,a+'/'+b) for a in PRIMARY for b in REFS if a!=b)
    for r in read('contrasts'):
        ds,s,c=r['dataset'],r['seed'],r['contrast']
        expected.remove((ds,s,c))
        a,b=c.split('/')
        np.testing.assert_allclose((m[ds,s,'pooled',a]-m[ds,s,'pooled',b])[:2],[float(r['rank_pp']),float(r['map_pp'])],atol=1e-7)
    assert not expected and len(read('timings'))==72
    print('630 condition rows, 126 pooled rows, 438 paired comparisons, 72 timing rows verified')
if __name__=='__main__':check()
