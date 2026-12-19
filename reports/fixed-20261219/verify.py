"""Recompute phase-weighted development effects from aggregate rows."""
from pathlib import Path
from statistics import mean
from itertools import product
import json

def check(ok, key):
    if not ok:
        raise ValueError(key)

steps = (720, 960, 1200, 1500, 1800)
groups = {'primary': ((7,29), (720,1200,1800)), 'extra': ((7,29),(960,1500)),
          'anchor': ((17,),(720,)), 'clip': ((17,),(1200,1800))}
phases = {'market': ('clean','rect','texture','vertical'),
          'prcc': tuple(a+'/'+p for a,p in product(('A→B','B→A'),('clean','rect','vertical')))}
expected = {(g,s,t,d,p) for g,(ss,tt) in groups.items() for s,t,d in product(ss,tt,phases) for p in phases[d]}
data = {}
for line in Path(__file__).with_name('phases.jsonl').read_text(encoding='utf8').splitlines():
    g,s,t,d,p,m,e = json.loads(line)
    k = g,s,t,d,p
    check(k in expected,k)
    expected.remove(k)
    n = 120 if d=='market' else 71
    check(set(m)==set('base fixed small one gate soft reciprocal reciprocal_fixed aqe'.split()),k)
    check(all(len(v)==3 and all(0<=x<=1 for x in v) for v in m.values()),k)
    check(all(type(x) is int and x>=0 for x in e.values()),k)
    for ref in ('base','soft','reciprocal'):
        w,l,tie = [sum(e.get(f'{ref}/{b}/{a}',0) for b in ('filtered','valid')) for a in ('win','loss','tie')]
        check(w+l+tie==n and abs(w-l-n*(m['fixed'][0]-m[ref][0]))<1e-6,k)
        check(abs(sum(e.get(f'{ref}/filtered/{a}',0) for a in ('win','loss','tie'))-n*m['fixed'][2])<1e-6,k)
    data[k] = m,e
check(not expected,expected)

for d in phases:
    for t in steps:
        rows = [(m,e) for (g,s,u,a,p),(m,e) in data.items() if g in ('primary','extra') and u==t and a==d]
        def delta(ref,i):
            return 100*mean(m['fixed'][i]-m[ref][i] for m,e in rows)
        print(d,t,'Rank-1, mAP, Rank-1 vs soft, Rank-1 vs reciprocal (pp)',
              *(f'{x:+.3f}' for x in (delta('base',0),delta('base',1),delta('soft',0),delta('reciprocal',0))))
        if t==1800:
            for b in ('filtered','valid'):
                print(b,'wins/losses',*[sum(e.get(f'base/{b}/{a}',0) for m,e in rows) for a in ('win','loss')])
            for p in phases[d]:
                subset = [m for (g,s,u,a,q),(m,e) in data.items() if g=='primary' and u==t and a==d and p!=q]
                print('omit',p,round(100*mean(m['fixed'][0]-m['base'][0] for m in subset),3))
print('Verified',len(data),'phase rows')
