import csv,sys
from pathlib import Path
src=Path(sys.argv[1])
rows=list(csv.DictReader(src.open(encoding='utf-8-sig')))
by={(r['phase'],r['k'],r['arm'],r['local'],r['weight']):r for r in rows}
assert len(by)==len(rows)==864
out=[]
for (ph,k,arm,local,w),r in by.items():
    if local!='grid' or w!='1.0':continue
    old=by[ph,k,arm,local,'0.25']
    union=by[ph,k,'union',local,w]
    i=lambda x,f:int(x[f])
    assert i(r,'coverage')==i(old,'coverage') and i(r,'hits')==i(r,'baseline')+i(r,'wins')-i(r,'losses')
    out.append(dict(phase=ph,k=k,arm=arm,base=i(r,'baseline'),quarter=i(old,'hits'),pure=i(r,'hits'),vs_quarter=i(r,'hits')-i(old,'hits'),vs_union=i(r,'hits')-i(union,'hits'),map_pp=float(r['delta_map_pp']),extra=i(r,'extra'),converted=i(r,'converted'),ceiling=i(r,'oracle_any')))
for ph in ('clean','rect','vertical'):
    vals=[x for x in out if x['phase']==ph]
    print(ph,'better/tie/worse vs quarter',*[sum((x['vs_quarter']>0)-(x['vs_quarter']<0)==j for x in vals) for j in [1,0,-1]])
    print('vs union fixed',[(x['k'],x['vs_union']) for x in vals if x['arm']=='fixed'])
with src.with_name('verifier-contrast.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
