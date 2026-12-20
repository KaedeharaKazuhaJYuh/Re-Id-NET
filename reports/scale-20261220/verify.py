"""Verify raw K=5 paired effects. Standard library only."""
from pathlib import Path
from statistics import mean
import csv,itertools,math

root=Path(__file__).resolve().parent
base='5_dual_vote'
def require(ok,key):
    if not ok:raise ValueError(key)
rows={}
with (root/'primary.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        key=tuple(r[k] for k in ('dataset','seed','step','phase','method'))
        require(key not in rows,key)
        rows[key]={k:float(r[k]) for k in list(r)[5:]}
require(len(rows)==400,'row count')
with (root/'effects.csv').open(encoding='utf-8-sig') as f:
    effects={(r['dataset'],r['contrast']):r for r in csv.DictReader(f) if r['gallery']=='raw' and r['weight']==base}
for ds in ('market','prcc'):
    phases=('clean','rect','vertical','texture') if ds=='market' else [a+chr(8594)+b for a,b in itertools.product('AB',('clean','rect','vertical'))]
    if ds=='prcc':phases=[a+chr(8594)+b+'/'+p for a,b in ('AB','BA') for p in ('clean','rect','vertical')]
    n=120 if ds=='market' else 71
    result=[]
    for seed,step,ph in itertools.product(('7','29'),('720','960','1200','1500','1800'),phases):
        ref,pair,z,both=[rows[ds,seed,step,ph,base+k] for k in ('','_pair','_zpool','_zpair')]
        require(pair['changed']==ref['third'] and pair['third']==both['third']==0,ph)
        for r in (ref,pair,z,both):
            require(r['n']==n and all(math.isfinite(v) and 0<=v<=n for v in r.values()),ph)
            require(r['hits']-ref['hits']==r['wins']-r['losses'] and r['wins']+r['losses']<=r['changed'],ph)
        result.append([(r['hits']-ref['hits'])*100/n for r in (pair,z,both)]+[(r['ap_sum']-ref['ap_sum'])*100/n for r in (pair,z,both)])
    for i,name in enumerate(('pair_raw','scale_pool','both')):
        dr,da=(mean(r[j] for r in result) for j in (i,i+3))
        if i!=2:
            for key,value in [('rank1_pp',dr),('map_pp',da)]:require(abs(float(effects[ds,name][key])-value)<1e-7,name)
        print(ds,name,round(dr,4),round(da,4))
