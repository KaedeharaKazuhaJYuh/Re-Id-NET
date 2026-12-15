"""Descriptive first-entry curves and paired leave-one-identity-out bounds."""
import json, csv, sys
from pathlib import Path
from collections import Counter
from math import ceil

def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def audit(src):
    raw=json.loads(src.read_text(encoding='utf-8-sig'))
    assert raw['results']['baseline_exact'] and raw['paired_identities']==71
    data=raw['results']['adaptive']
    curves=[];summary=[];controls=[]
    for ph in ('rect','vertical'):
        h=[]
        for key,d in data.items():
            z=d[ph]
            a=Counter({int(k):v for k,v in z['entry_hist'].items()})
            assert sum(a.values())==z['E']
            for row in z['rows']:
                assert sum(v for k,v in a.items() if k>row['k'])==row['D']
            h.append(a)
        for key,a in zip(['AB','BA','pooled'],h+[h[0]+h[1]]):
            ranks=sorted(a.elements());n=len(ranks)
            cross=ranks[n//2]
            # Dropping one identity removes at most one event per direction.
            # Enumerate all removals allowed by marginal counts, including no event.
            from itertools import product
            cases=product(*[[None,*v] for v in h]) if key=='pooled' else [[x] for x in [None,*a]]
            cuts=[]
            for pair in cases:
                x=ranks.copy()
                for j in pair:
                    if j is not None:x.remove(j)
                cuts.append(x[len(x)//2])
            res=dict(phase=ph,direction=key,errors=n,first_W_gt_D=cross,delete_one_lower=min(cuts),delete_one_upper=max(cuts),
                     k80=ranks[ceil(.8*n)-1],k90=ranks[ceil(.9*n)-1],k95=ranks[ceil(.95*n)-1],k100=ranks[-1])
            summary.append(res);print(res)
            w=0
            for k in range(1,ranks[-1]+1):
                w+=a[k]
                curves.append(dict(phase=ph,direction=key,k=k,D=n-w,W=w,entered=a[k],accessible_pct=100*w/n))
        for pair in zip(*(d[ph]['rows'] for d in data.values())):
            k=pair[0]['k']; base=sum(x['pool_hits'] for x in pair)
            for arm in ('fixed','mutual'):
                arms=[x['arms'][arm] for x in pair]
                hits=sum(x['hits'] for x in arms)
                change=hits-base
                random=sum(x['random_hits'] for x in arms)
                dm=sum(x['arms'][arm]['ap_sum']-x['ap_sum'] for x in pair)*100/142
                controls.append(dict(phase=ph,k=k,arm=arm,net_hits=change,random_expected_net=random-base,excess=hits-random,delta_map_pp=dm))
        for arm in ('fixed','mutual'):
            v=[x for x in controls if x['phase']==ph and x['arm']==arm]
            print(arm,'max excess',max(v,key=lambda x:x['excess']),'nonnegative map',sum(x['delta_map_pp']>=0 for x in v))
    for tag,rows in [('curves',curves),('thresholds',summary),('controls',controls)]:write(src.with_name(src.stem+'-'+tag+'.csv'),rows)
if __name__=='__main__':audit(Path(sys.argv[1]))
